"""
Stretch goal 2 (Project A brief): a demo where a user draws a box and
receives a mask.

    python scripts/demo_app.py

Opens on http://127.0.0.1:7860. Nothing is shared: `launch()` is called
without `share=True`, so no public tunnel is created and no clinical
photograph leaves this machine.

What the page does
------------------
Two prompt modes, the same two the project measures.

    Box     draw over the lesion; the bounding rectangle of the strokes
            is the prompt. This is the `bbox` prompt of every zero-shot
            run in the report.

    Clicks  click the lesion to add a positive point, click outside for a
            negative one. The whole accumulated list is resent on every
            click, because SAM holds no state - the same mechanics as the
            NoC@80 experiment.

Beside the mask it reports three numbers:

    the model's own predicted IoU for the mask it just produced;

    the prompt-perturbation uncertainty `unc_iou` - the box is redrawn ten
    times with each edge moved independently by up to 10% of the box's own
    size, and the score is 1 minus the mean IoU of those ten masks against
    this one. This is Role 3's validated score: Spearman -0.44 against
    true Dice for SAM at this level;

    the Dice against Student 1's expert outline, whenever the photograph
    is one of the dataset images, so the demo can be checked rather than
    believed.

Embeddings
----------
The 3,000 dataset images are already encoded on disk, so choosing one
from the dropdown costs nothing. An uploaded photograph has to go through
the image encoder once (about 0.75 s); the result is then held in memory,
so every further prompt on that photograph costs about 0.011 s.

Fine-tuned decoders appear in the model list only once
scripts/finetune_decoder.py has written their checkpoints.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import groundtruth as gt                                      # noqa: E402
from embeddings import CachedPredictor, MODEL_IDS, preprocess_shape  # noqa: E402
from oralseg import metrics as M                              # noqa: E402
from prompts import jitter_series                             # noqa: E402

CKPT = PROJECT / "cache" / "finetune"
JITTER_LEVEL = 0.10
JITTER_DRAWS = 10
MASK_RGB = (255, 196, 0)        # amber, the deck's MedSAM colour
TRUTH_RGB = (22, 163, 74)       # green, the deck's expert-outline colour


def available_models():
    """Model menu: the two checkpoints, plus any fine-tuned decoder."""
    out = {"SAM (zero-shot)": ("sam", None),
           "MedSAM (zero-shot)": ("medsam", None)}
    for key, label in (("sam", "SAM"), ("medsam", "MedSAM")):
        p = CKPT / ("decoder_%s.pt" % key)
        if p.exists():
            out["%s + fine-tuned decoder" % label] = (key, p)
    return out


class Engine:
    """Models, and embeddings held in memory for the current photograph."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._models = {}
        self._predictors = {}
        self._emb = {}          # (choice, image_key) -> (tensor, (h, w))

    def predictor(self, key):
        if key not in self._predictors:
            self._predictors[key] = CachedPredictor(MODEL_IDS[key],
                                                    device=self.device)
        return self._predictors[key]

    def model(self, choice):
        if choice in self._models:
            return self._models[choice]
        from transformers import SamModel

        key, ckpt = available_models()[choice]
        m = SamModel.from_pretrained(MODEL_IDS[key]).to(self.device).eval()
        if ckpt is not None:
            state = torch.load(ckpt, map_location=self.device)
            m.mask_decoder.load_state_dict(state["mask_decoder"])
        self._models[choice] = m
        return m

    @torch.no_grad()
    def embedding(self, choice, image_key, array):
        """(tensor, (H, W)) for this photograph under this model.

        `image_key` is a dataset stem, or None for an upload. A dataset
        stem reads the disk cache; an upload runs the image encoder once
        and is then kept in memory.
        """
        key, _ = available_models()[choice]
        cached = self._emb.get((key, image_key))
        if cached is not None:
            return cached
        if image_key is not None:
            emb, hw = self.predictor(key).load(image_key)
        else:
            from PIL import Image
            pil = Image.fromarray(array)
            px = self.predictor(key).pixel_values(pil).to(self.device)
            emb = self.model(choice).get_image_embeddings(px)
            hw = (array.shape[0], array.shape[1])
        self._emb[(key, image_key)] = (emb, hw)
        return emb, hw

    @torch.no_grad()
    def run(self, choice, emb, hw, boxes_xywh=None, points=None, labels=None):
        """Work-frame masks and the model's predicted IoU for each prompt."""
        h, w = hw
        nh, nw = preprocess_shape(h, w)
        sx, sy = nw / w, nh / h
        kw = {}
        if boxes_xywh is not None:
            b = [[x * sx, y * sy, (x + bw) * sx, (y + bh) * sy]
                 for x, y, bw, bh in boxes_xywh]
            kw["input_boxes"] = torch.tensor([b], dtype=torch.float32,
                                             device=self.device)
        if points:
            pts = [[px * sx, py * sy] for px, py in points]
            kw["input_points"] = torch.tensor([[pts]], dtype=torch.float32,
                                              device=self.device)
            kw["input_labels"] = torch.tensor([[labels]], dtype=torch.int32,
                                              device=self.device)
        out = self.model(choice)(image_embeddings=emb, multimask_output=False,
                                 **kw)
        logits = out.pred_masks[0, :, 0]
        up = F.interpolate(logits[:, None], (1024, 1024), mode="bilinear",
                           align_corners=False)[..., :nh, :nw]
        masks = (up[:, 0] > 0).cpu().numpy()
        return masks, out.iou_scores[0, :, 0].cpu().numpy()


ENGINE = Engine()


# ------------------------------------------------------------- geometry
def box_from_strokes(editor_value):
    """Bounding rectangle of whatever was painted, in image pixels.

    The editor returns the background and every stroke layer at one
    resolution, which need not be the photograph's. The rectangle is
    therefore taken in relative coordinates and scaled back out by the
    caller's own (H, W).
    """
    layers = editor_value.get("layers") or []
    painted = None
    for layer in layers:
        a = np.asarray(layer)
        if a.ndim != 3 or a.shape[2] < 4:
            continue
        hit = a[:, :, 3] > 0
        painted = hit if painted is None else (painted | hit)
    if painted is None or not painted.any():
        return None
    rows = np.where(painted.any(axis=1))[0]
    cols = np.where(painted.any(axis=0))[0]
    lh, lw = painted.shape
    return (cols[0] / lw, rows[0] / lh,
            (cols[-1] + 1) / lw, (rows[-1] + 1) / lh)


def overlay(image_work, mask, truth=None):
    """Mask filled over the photograph, expert outline drawn on top."""
    import cv2

    out = image_work.astype(np.float32).copy()
    out[mask] = 0.55 * out[mask] + 0.45 * np.array(MASK_RGB, np.float32)
    out = out.astype(np.uint8)
    edge = (mask.astype(np.uint8) -
            cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)))
    out[edge > 0] = MASK_RGB
    if truth is not None:
        cont, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cont, -1, TRUTH_RGB, 3)
    return out


def to_work(array, hw):
    from PIL import Image
    nh, nw = preprocess_shape(*hw)
    return np.asarray(Image.fromarray(array).resize((nw, nh), Image.BILINEAR))


# ------------------------------------------------------------- reporting
def report(choice, score, unc=None, dice=None, n_prompt="", seconds=None):
    lines = ["**%s**" % choice,
             "- predicted IoU (the model's own confidence): **%.3f**" % score]
    if unc is not None:
        verdict = ("stable under a redrawn box" if unc < 0.15
                   else "sensitive to how the box is drawn - worth a look"
                   if unc < 0.35 else "**unstable - send this one to review**")
        lines.append("- prompt-perturbation uncertainty `unc_iou`: **%.3f** "
                     "(%s)" % (unc, verdict))
    if dice is not None:
        lines.append("- Dice against Student 1's expert outline (green): "
                     "**%.3f**" % dice)
    else:
        lines.append("- no expert outline for this photograph, so Dice "
                     "cannot be shown")
    if n_prompt:
        lines.append("- prompt: %s" % n_prompt)
    if seconds is not None:
        lines.append("- %.2f s" % seconds)
    return "\n".join(lines)


# ------------------------------------------------------------------- app
def dataset_choices():
    """Every lesion, not a prefix of the list.

    Truncating to the first N sorted by instance_id silently restricts the
    menu to one or two clinics, because the stem's leading letter is the
    clinic. The dropdown filters as you type, so the full 3,349 is no
    harder to use than 400 and is not quietly a different dataset.
    """
    rows = gt.load_lesions()
    rows.sort(key=lambda r: r["instance_id"])
    label = lambda r: "%s  (%s, %s)" % (r["instance_id"], r["class4"],
                                        r["split"])
    return [label(r) for r in rows], {label(r): r for r in rows}


def build():
    import time

    import gradio as gr
    from PIL import Image, ImageFile
    import zipfile
    import io as _io

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    labels, by_label = dataset_choices()
    models = list(available_models())

    def load_dataset_image(label):
        r = by_label[label]
        with zipfile.ZipFile(PROJECT / "Images.zip") as zf:
            raw = zf.read("Images/" + r["stem"] + ".jpg")
        from PIL import ImageOps
        img = ImageOps.exif_transpose(Image.open(_io.BytesIO(raw))).convert("RGB")
        arr = np.asarray(img)
        return arr, r

    def on_pick(label):
        if not label:
            return None, None, "", ""
        arr, r = load_dataset_image(label)
        return (arr, arr, r["instance_id"],
                "Loaded **%s** - %s, %s split, %d x %d. Its expert outline "
                "exists, so Dice will be reported."
                % (r["instance_id"], r["class4"], r["split"],
                   arr.shape[1], arr.shape[0]))

    def segment_box(editor_value, choice, instance_id, want_unc):
        if editor_value is None or editor_value.get("background") is None:
            return None, "Load or upload a photograph first."
        bg = np.asarray(editor_value["background"])[:, :, :3]
        rel = box_from_strokes(editor_value)
        if rel is None:
            return None, ("Nothing drawn yet. Pick the brush and draw over "
                          "the lesion - the rectangle around your strokes "
                          "becomes the prompt.")
        t0 = time.perf_counter()
        stem = ann_id = None
        if instance_id:
            stem, ann_id = instance_id.split("__")
        image_key = stem if (stem and ENGINE.predictor(
            available_models()[choice][0]).has(stem)) else None
        if image_key is None:
            emb, hw = ENGINE.embedding(choice, None, bg)
        else:
            emb, hw = ENGINE.embedding(choice, image_key, bg)
        h, w = hw
        x0, y0, x1, y1 = rel[0] * w, rel[1] * h, rel[2] * w, rel[3] * h
        box = (x0, y0, x1 - x0, y1 - y0)

        masks, scores = ENGINE.run(choice, emb, hw, boxes_xywh=[box])
        mask = masks[0]

        unc = None
        if want_unc:
            # jitter_box takes image_size as (width, height), not (h, w).
            series = list(jitter_series(box, JITTER_LEVEL, (w, h),
                                        JITTER_DRAWS, seed=0))
            pert, _ = ENGINE.run(choice, emb, hw, boxes_xywh=series)
            unc = 1.0 - float(np.mean([M.iou(p, mask) for p in pert]))

        truth = dice = None
        if stem and ann_id:
            try:
                truth = gt.load_mask(stem, ann_id, frame="work")
                dice = M.dice(mask, truth)
            except FileNotFoundError:
                truth = None

        work = to_work(bg, hw) if bg.shape[:2] != mask.shape else bg
        if work.shape[:2] != mask.shape:
            work = np.asarray(Image.fromarray(work).resize(
                (mask.shape[1], mask.shape[0]), Image.BILINEAR))
        img = overlay(work, mask, truth)
        txt = report(choice, float(scores[0]), unc, dice,
                     "box %d x %d px" % (box[2], box[3]),
                     time.perf_counter() - t0)
        return img, txt

    def add_click(points, evt: gr.SelectData, polarity):
        pts = list(points or [])
        pts.append((int(evt.index[0]), int(evt.index[1]),
                    1 if polarity == "lesion (positive)" else 0))
        return pts, "%d click(s): %s" % (
            len(pts), ", ".join("%s(%d,%d)" % ("+" if p[2] else "-", p[0], p[1])
                                for p in pts))

    def segment_clicks(array, points, choice, instance_id):
        if array is None:
            return None, "Load or upload a photograph first."
        if not points:
            return None, "Click the lesion to place at least one point."
        t0 = time.perf_counter()
        arr = np.asarray(array)[:, :, :3]
        stem = ann_id = None
        if instance_id:
            stem, ann_id = instance_id.split("__")
        key = available_models()[choice][0]
        image_key = stem if (stem and ENGINE.predictor(key).has(stem)) else None
        emb, hw = ENGINE.embedding(choice, image_key, arr)
        h, w = hw
        sx, sy = w / arr.shape[1], h / arr.shape[0]
        xy = [(p[0] * sx, p[1] * sy) for p in points]
        masks, scores = ENGINE.run(choice, emb, hw, points=xy,
                                   labels=[p[2] for p in points])
        mask = masks[0]
        truth = dice = None
        if stem and ann_id:
            try:
                truth = gt.load_mask(stem, ann_id, frame="work")
                dice = M.dice(mask, truth)
            except FileNotFoundError:
                truth = None
        work = to_work(arr, hw)
        if work.shape[:2] != mask.shape:
            work = np.asarray(Image.fromarray(work).resize(
                (mask.shape[1], mask.shape[0]), Image.BILINEAR))
        img = overlay(work, mask, truth)
        n_pos = sum(p[2] for p in points)
        return img, report(choice, float(scores[0]), None, dice,
                           "%d positive, %d negative"
                           % (n_pos, len(points) - n_pos),
                           time.perf_counter() - t0)

    with gr.Blocks(title="Oral lesion segmentation - SAM vs MedSAM") as demo:
        gr.Markdown(
            "# Promptable segmentation of oral lesions\n"
            "Draw a box, get a mask. SAM and MedSAM, zero-shot and with a "
            "fine-tuned mask decoder. The amber mask is the model's; the "
            "green outline, when present, is the expert's.")
        instance_id = gr.State("")

        with gr.Row():
            model = gr.Radio(models, value=models[0], label="Model")
            pick = gr.Dropdown(labels, value=None, label="Load a dataset "
                               "image (%d lesions; its expert outline is "
                               "known)" % len(labels),
                               filterable=True, scale=2)
        status = gr.Markdown("")

        with gr.Tab("Box prompt"):
            with gr.Row():
                editor = gr.ImageEditor(label="Draw over the lesion",
                                        type="numpy", height=520,
                                        brush=gr.Brush(colors=["#2563EB"],
                                                       default_size=40))
                out_box = gr.Image(label="Predicted mask", height=520)
            with gr.Row():
                want_unc = gr.Checkbox(
                    True, label="also compute the prompt-perturbation "
                    "uncertainty (10 redrawn boxes)")
                go_box = gr.Button("Segment", variant="primary")
            txt_box = gr.Markdown("")
            go_box.click(segment_box, [editor, model, instance_id, want_unc],
                         [out_box, txt_box])

        with gr.Tab("Click prompt"):
            with gr.Row():
                clicker = gr.Image(label="Click the lesion", type="numpy",
                                   height=520)
                out_clk = gr.Image(label="Predicted mask", height=520)
            points = gr.State([])
            with gr.Row():
                polarity = gr.Radio(["lesion (positive)",
                                     "not lesion (negative)"],
                                    value="lesion (positive)",
                                    label="Next click means")
                go_clk = gr.Button("Segment", variant="primary")
                reset = gr.Button("Clear clicks")
            txt_clk = gr.Markdown("")
            clicker.select(add_click, [points, polarity], [points, txt_clk])
            go_clk.click(segment_clicks, [clicker, points, model, instance_id],
                         [out_clk, txt_clk])
            reset.click(lambda: ([], "cleared"), None, [points, txt_clk])

        pick.change(on_pick, pick, [editor, clicker, instance_id, status])

    return demo


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7860,
                    help="port to serve on; use another one if 7860 is "
                         "already taken by a copy you left running")
    args = ap.parse_args()

    print("models available:", ", ".join(available_models()), flush=True)
    demo = build()
    # No share=True: no public tunnel, no clinical photograph leaves this box.
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False,
                inbrowser=False)


if __name__ == "__main__":
    main()
