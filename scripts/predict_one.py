#!/usr/bin/env python3
"""
First prediction: SAM and MedSAM on one lesion (Project A, Role 2).

This is the milestone for Role 2. It takes one photograph and one box
prompt, and produces two predicted masks - one from each model.

No ground-truth mask is needed. SAM is given the image and the rectangle
and returns pixels. The expert's trace is drawn alongside purely so you
can compare by eye; nothing here is scored. Scoring needs Student 1's
masks and Student 3's analysis.

Both models are loaded through transformers so that the code path and the
preprocessing are identical, leaving the training as the only difference:

    SAM     facebook/sam-vit-base     general photographs
    MedSAM  wanglab/medsam-vit-base   ~1.5M medical image/mask pairs

Both are ViT-B, so model size is held constant too.

Usage
-----
    python scripts/predict_one.py                 # default lesion
    python scripts/predict_one.py R-01-03
    python scripts/predict_one.py N-358-04 --device cpu
"""

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT / "Images.zip"
ANN_PATH = PROJECT / "Annotation(2).json"
CSV_PATH = PROJECT / "Imagewise_Data(2).csv"
OUT_DIR = PROJECT / "outputs" / "predictions"

CAT_LESION = 1

MODELS = {
    "SAM": "facebook/sam-vit-base",
    "MedSAM": "wanglab/medsam-vit-base",
}

COL_BOX = (255, 80, 80)       # red     - the box prompt
COL_TRUTH = (80, 255, 120)    # green   - the expert's trace
COL_PRED = (120, 170, 255)    # blue    - the model's predicted mask
COL_BG = (18, 18, 20)
COL_TEXT = (235, 235, 235)

PANEL = 760


# --------------------------------------------------------------------------
def load_lesion(stem):
    """Return (file_name, annotation, category, diagnosis) for one image."""
    with open(ANN_PATH, encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {im["id"]: im["file_name"] for im in data["images"]}

    target = stem + ".jpg"
    lesions = [a for a in data["annotations"]
               if a["category_id"] == CAT_LESION
               and id_to_name[a["image_id"]] == target]
    if not lesions:
        sys.exit("No lesion annotation found for %s "
                 "(Healthy images have none - pick another)." % target)

    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        labels = {r["Image Name"]: (r["Category"], r["Clinical Diagnosis"])
                  for r in csv.DictReader(f)}
    category, diagnosis = labels.get(stem, ("?", "?"))

    # If several lesions exist, take the largest - it is the clearest demo.
    lesion = max(lesions, key=lambda a: a["bbox"][2] * a["bbox"][3])
    return target, lesion, category, diagnosis


def read_image(file_name):
    """EXIF-corrected image, read straight from the zip."""
    with zipfile.ZipFile(ZIP_PATH) as zf:
        raw = zf.read("Images/" + file_name)
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


# --------------------------------------------------------------------------
def predict(model_id, image, box, device):
    """
    Run one model on one box prompt.

    The two stages are timed separately on purpose: the encoder is ~99% of
    the cost and depends only on the image, so it can be computed once and
    reused for every prompt on that image. That is the embedding cache.
    """
    from transformers import SamModel, SamProcessor

    processor = SamProcessor.from_pretrained(model_id)
    model = SamModel.from_pretrained(model_id).to(device).eval()

    # transformers expects boxes as [batch][n_boxes][x0, y0, x1, y1]
    x, y, w, h = box
    inputs = processor(image, input_boxes=[[[x, y, x + w, y + h]]],
                       return_tensors="pt").to(device)

    with torch.no_grad():
        # Stage 1: the heavy image encoder. Cache this.
        t0 = time.perf_counter()
        embeddings = model.get_image_embeddings(inputs["pixel_values"])
        if device == "cuda":
            torch.cuda.synchronize()
        t_encode = time.perf_counter() - t0

        # Stage 2: the light mask decoder. Replay this per prompt.
        t0 = time.perf_counter()
        outputs = model(input_boxes=inputs["input_boxes"],
                        image_embeddings=embeddings,
                        multimask_output=False)
        if device == "cuda":
            torch.cuda.synchronize()
        t_decode = time.perf_counter() - t0

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )
    mask = masks[0][0, 0].numpy().astype(bool)
    score = float(outputs.iou_scores[0, 0, 0])

    del model, embeddings, outputs
    if device == "cuda":
        torch.cuda.empty_cache()

    return mask, score, t_encode, t_decode


# --------------------------------------------------------------------------
def tint(image, mask, colour, alpha=0.45):
    """Shade the masked pixels so the prediction is visible over the photo."""
    out = np.array(image).astype(np.float32)
    layer = np.zeros_like(out)
    layer[:] = colour
    m = mask[..., None].astype(np.float32) * alpha
    return Image.fromarray((out * (1 - m) + layer * m).astype(np.uint8))


def crop_box(image, box, context=0.6):
    x, y, w, h = box
    pad = max(w, h) * context
    return (int(max(0, x - pad)), int(max(0, y - pad)),
            int(min(image.width, x + w + pad)),
            int(min(image.height, y + h + pad)))


def panel(image, window, caption, font, box=None, outline=None):
    """One captioned, fixed-size panel of the comparison strip."""
    crop = image.crop(window)
    scale = min(PANEL / crop.width, PANEL / crop.height)
    draw = ImageDraw.Draw(crop)

    if box is not None:
        x, y, w, h = box
        draw.rectangle([x - window[0], y - window[1],
                        x + w - window[0], y + h - window[1]],
                       outline=COL_BOX, width=max(2, int(4 / scale)))
    if outline is not None:
        pts = [(px - window[0], py - window[1]) for px, py in outline]
        draw.line(pts + [pts[0]], fill=COL_TRUTH, width=max(2, int(4 / scale)))

    crop = crop.resize((max(1, int(crop.width * scale)),
                        max(1, int(crop.height * scale))), Image.LANCZOS)

    cell = Image.new("RGB", (PANEL, PANEL + 30), COL_BG)
    cell.paste(crop, ((PANEL - crop.width) // 2, (PANEL - crop.height) // 2))
    ImageDraw.Draw(cell).text((8, PANEL + 6), caption, fill=COL_TEXT, font=font)
    return cell


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stem", nargs="?", default="K-023-03")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    for path in (ZIP_PATH, ANN_PATH, CSV_PATH):
        if not path.exists():
            sys.exit("Missing required file: %s" % path)

    file_name, lesion, category, diagnosis = load_lesion(args.stem)
    image = read_image(file_name)
    box = lesion["bbox"]
    seg = lesion["segmentation"]
    outline = list(zip(seg[0::2], seg[1::2]))

    print("%s  -  %s / %s" % (file_name, category, diagnosis))
    print("  image   : %d x %d" % (image.width, image.height))
    print("  box     : x=%d y=%d w=%d h=%d  (%.1f%% of the photo)"
          % (*box, 100 * box[2] * box[3] / (image.width * image.height)))
    print("  device  : %s" % args.device)
    print()

    window = crop_box(image, box)
    font = get_font(19)

    panels = [
        panel(image, window, "1. the photograph", font),
        panel(image, window, "2. expert trace (green) + box prompt (red)",
              font, box=box, outline=outline),
    ]

    for label, model_id in MODELS.items():
        print("Running %s (%s)..." % (label, model_id))
        mask, score, t_enc, t_dec = predict(model_id, image, box, args.device)
        covered = 100.0 * mask.sum() / mask.size
        print("    predicted IoU score : %.3f" % score)
        print("    mask covers         : %.1f%% of the photo" % covered)
        print("    encoder             : %6.2f s   <- cache this" % t_enc)
        print("    decoder             : %6.2f s   <- replay this per prompt"
              % t_dec)
        print("    ratio               : %.0fx" % (t_enc / max(t_dec, 1e-6)))
        panels.append(panel(tint(image, mask, COL_PRED), window,
                            "%d. %s prediction (blue)" % (len(panels) + 1, label),
                            font, box=box))

    strip = Image.new("RGB", (PANEL * len(panels), PANEL + 30), COL_BG)
    for i, cell in enumerate(panels):
        strip.paste(cell, (i * PANEL, 0))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / ("%s_sam_vs_medsam.jpg" % args.stem)
    strip.save(out, quality=90)
    print("\nWrote %s" % out)
    print("\n  Blue = what the model predicted. Green = what the expert traced.")
    print("  Compare them by eye. No score is computed here - that needs")
    print("  Student 1's masks, and it is Student 3's job.")


if __name__ == "__main__":
    main()
