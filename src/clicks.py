"""
Click simulation and the NoC metric (Project A, Role 2).

What this measures
------------------
The box prompt asks "how good is SAM given one perfect rectangle?".
That is a single number and it flatters the model, because the rectangle
came free from the annotation file and a real annotator would have had to
draw it.

Clicking asks a different and more useful question: **how much work does
the expert have to do?** Start with one click in the middle of the lesion,
look at what the model got wrong, click on the worst mistake, repeat. The
answer is a count:

    NoC@80 = number of clicks needed before Dice/IoU reaches 0.80

Lower is better. It converts segmentation quality into something a dentist
would actually care about - clicks per lesion - and it is the headline
number for an "expert-in-the-loop annotation" project.

The simulated expert
--------------------
A real study would sit a clinician in front of a screen. We cannot, so we
simulate one with the standard protocol from the interactive-segmentation
literature (used by RITM, f-BRS, and SAM's own evaluation):

    1. compare the prediction to the ground truth
    2. find the single largest connected region where they disagree
    3. click at the point deepest inside that region
    4. label it 1 if the model MISSED lesion there, 0 if it spilled OUT

Step 3 matters: clicking at the centroid can land outside a crescent-shaped
region, so we use the point furthest from the region's edge instead.

This simulated expert is deliberately optimistic - it always knows the true
answer and always clicks in the best possible place. So NoC is a lower
bound on real annotation effort. Say so in the report.

Ground truth
------------
Scoring needs Student 1's masks. `rasterise` here is a STAND-IN so this
code can be written and tested before they arrive: it fills the expert's
polygon from Annotation(2).json. When the real masks land, replace the one
call to `rasterise` in `load_lesion_gt` with a file read. Nothing else
changes.

Usage
-----
    python src/clicks.py                       # demo on 5 lesions
    python src/clicks.py --n 20 --model medsam
    python src/clicks.py --stem K-023-03 --render
    python src/clicks.py --ablate              # with vs without mask feedback
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings import (  # noqa: E402
    MODEL_IDS,
    CachedPredictor,
    preprocess_shape,
)

PROJECT = Path(__file__).resolve().parent.parent
ANN_PATH = PROJECT / "Annotation(2).json"
CSV_PATH = PROJECT / "Imagewise_Data(2).csv"
OUT_DIR = PROJECT / "outputs" / "clicks"

CAT_LESION = 1
THRESHOLD = 0.80
MAX_CLICKS = 20

__all__ = ["rasterise", "iou", "dice", "first_click", "next_click",
           "click_loop", "noc"]


# --------------------------------------------------------------------------
# Ground truth (stand-in for Student 1)
# --------------------------------------------------------------------------
def rasterise(seg, height, width, frame="original"):
    """
    Fill a flat [x, y, x, y, ...] polygon into a boolean mask.

    STAND-IN for Student 1's deliverable. Good enough to develop against,
    and it is the same geometry they will rasterise, but theirs is the
    version that goes in the report.

    frame="original"
        a (height, width) mask in the photograph's own pixels.

    frame="work"
        a mask at SAM's own working resolution: longest side 1024, aspect
        ratio kept, no padding. The polygon is simply scaled by
        resized / original. This is the frame Student 1's masks arrive in,
        and the frame to score in.

    frame="model"
        a 256x256 mask in the frame the decoder outputs. SAM resizes the
        longest side to 1024, pads the short side to make a 1024 square,
        and the decoder emits 256x256 covering that whole square. So the
        photograph occupies the top-left corner and the scale factor is
        (256 / 1024) * (resized / original) = resized / (4 * original).
    """
    from PIL import Image, ImageDraw

    xs = np.asarray(seg[0::2], dtype=np.float64)
    ys = np.asarray(seg[1::2], dtype=np.float64)

    if frame == "original":
        out_h, out_w = height, width
    elif frame == "work":
        out_h, out_w = preprocess_shape(height, width)
        xs = xs * out_w / width
        ys = ys * out_h / height
    elif frame == "model":
        new_h, new_w = preprocess_shape(height, width)
        xs = xs * new_w / (4.0 * width)
        ys = ys * new_h / (4.0 * height)
        out_h = out_w = 256
    else:
        raise ValueError("frame must be 'original', 'work' or 'model', "
                         "got %r" % frame)

    canvas = Image.new("1", (out_w, out_h), 0)
    if len(xs) >= 3:
        ImageDraw.Draw(canvas).polygon(
            list(zip(xs.tolist(), ys.tolist())), fill=1)
    return np.array(canvas, dtype=bool)


def _gt():
    """
    Student 1's ground truth, imported late.

    Deferred rather than imported at the top so that this module still
    loads, and `rasterise` below still works, on a machine where
    data/processed has not been generated yet.
    """
    import groundtruth
    return groundtruth


def load_lesions(limit=None, stem=None, seed=0):
    """
    Lesion annotations joined to their image name and clinical label.

    Returns a list of dicts with keys: stem, bbox, segmentation, ann_id,
    category, diagnosis.
    """
    with open(ANN_PATH, encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {im["id"]: im["file_name"] for im in data["images"]}

    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        labels = {r["Image Name"]: (r["Category"], r["Clinical Diagnosis"])
                  for r in csv.DictReader(f)}

    out = []
    for ann in data["annotations"]:
        if ann["category_id"] != CAT_LESION:
            continue
        name = id_to_name[ann["image_id"]]
        s = name[:-4]
        if stem is not None and s != stem:
            continue
        category, diagnosis = labels.get(s, ("?", "?"))
        out.append({"stem": s, "ann_id": ann["id"], "bbox": ann["bbox"],
                    "segmentation": ann["segmentation"],
                    "category": category, "diagnosis": diagnosis})

    if stem is None:
        # Shuffle before truncating so a small demo is not all one clinic.
        np.random.RandomState(seed).shuffle(out)
    if limit is not None:
        out = out[:limit]
    return out


# --------------------------------------------------------------------------
# Overlap metrics
# --------------------------------------------------------------------------
def iou(pred, truth):
    """Intersection over union. 0 = disjoint, 1 = identical."""
    inter = np.count_nonzero(pred & truth)
    union = np.count_nonzero(pred | truth)
    return inter / union if union else 1.0


def dice(pred, truth):
    """
    Dice coefficient, 2|A n B| / (|A| + |B|).

    Always at least as large as IoU, which is why a paper quoting Dice
    looks better than the same result quoted as IoU. Report both.
    """
    inter = np.count_nonzero(pred & truth)
    total = np.count_nonzero(pred) + np.count_nonzero(truth)
    return 2 * inter / total if total else 1.0


# --------------------------------------------------------------------------
# Choosing where to click
# --------------------------------------------------------------------------
def _largest_component(mask):
    """
    The biggest 8-connected blob in a boolean mask, and its area.

    Returns (component_mask, area), or (None, 0) if the mask is empty.
    Error regions are usually several scattered patches; clicking the
    largest one is the greedy choice the literature settles on.
    """
    n, labelled, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None, 0
    # Row 0 is the background, so search from 1.
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labelled == best, int(stats[best, cv2.CC_STAT_AREA])


def _deepest_point(mask):
    """
    The pixel furthest from the edge of a region - its visual centre.

    A distance transform gives every pixel its distance to the nearest
    zero; the maximum is the deepest point. Better than a centroid, which
    for a crescent or an L-shape can fall outside the region entirely.

    The 1-pixel pad makes the image border count as an edge, so a region
    touching the frame is not treated as infinitely deep there.
    """
    padded = np.pad(mask.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    return int(x) - 1, int(y) - 1


def model_frame_to_original(point, height, width):
    """
    Undo `rasterise(frame="model")` for a single point.

    Clicks are chosen by looking at a mask, so they come out in that mask's
    coordinate frame. When the loop runs at 256x256 for speed, the click is
    in the 256 frame - but `predict` expects original image pixels, because
    that is what a real annotator clicking on a photograph would produce.
    Convert before prompting, or every click lands in the top-left corner.
    """
    new_h, new_w = preprocess_shape(height, width)
    x, y = point
    return x * 4.0 * width / new_w, y * 4.0 * height / new_h


def frame_to_original(point, height, width, frame):
    """
    Map a point from any mask frame back to original image pixels.

    Generalises `model_frame_to_original` to the three frames `rasterise`
    and `predict` share. Each case inverts that frame's forward scaling:

        "original"  nothing to undo
        "work"      forward was  x * new_w / width        -> divide back
        "model"     forward was  x * new_w / (4 * width)  -> divide back
    """
    if frame == "original":
        return float(point[0]), float(point[1])
    new_h, new_w = preprocess_shape(height, width)
    x, y = point
    if frame == "work":
        return x * width / new_w, y * height / new_h
    if frame == "model":
        return x * 4.0 * width / new_w, y * 4.0 * height / new_h
    raise ValueError("frame must be 'original', 'work' or 'model', got %r"
                     % frame)


def first_click(truth):
    """The simulated expert's opening click: deepest point of the lesion."""
    component, _ = _largest_component(truth)
    if component is None:
        return None
    return _deepest_point(component), 1


def next_click(pred, truth):
    """
    Where the simulated expert clicks next, given the current prediction.

    Two kinds of mistake:
        truth & ~pred   the model missed lesion here  -> positive click
        pred & ~truth   the model spilled out here    -> negative click

    Whichever single blob is larger gets the click. Returns
    ((x, y), label) or None when the masks agree exactly.
    """
    missed = truth & ~pred
    spilled = pred & ~truth

    best = None
    for region, label in ((missed, 1), (spilled, 0)):
        component, area = _largest_component(region)
        if component is None:
            continue
        if best is None or area > best[0]:
            best = (area, label, component)

    if best is None:
        return None
    _, label, component = best
    return _deepest_point(component), label


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------
def click_loop(predictor, stem, truth, box=None, max_clicks=MAX_CLICKS,
               threshold=THRESHOLD, mask_size="model", feed_mask=True,
               keep_masks=False):
    """
    Simulate an expert clicking until the prediction is good enough.

    predictor   a CachedPredictor whose cache already holds `stem`
    truth       ground-truth boolean mask, in the SAME frame as mask_size
    box         optional starting box prompt. None = clicks only, which is
                the standard NoC protocol. Supplying one measures the
                realistic workflow instead: draw a rectangle, then correct
                it by clicking.
    feed_mask   pass the previous step's logits back to the model, which is
                how SAM is designed to be used interactively
    keep_masks  keep each step's predicted mask in the history. Only
                `render` needs them, and they are expensive to hold: a
                work-frame mask is 768 KB, so twenty steps across 3,351
                lesions is 49 GB. Off by default; the caller turns it on
                for the handful of lesions it intends to draw.

    Returns a list of one dict per step:
        clicks, iou, dice, score, point, label

    Note that SAM holds no state between calls, so every step re-sends the
    entire accumulated click list. The cost is in the decoder only - the
    image was encoded once, before this function ran.
    """
    opening = first_click(truth)
    if opening is None:
        return []

    _, (height, width) = predictor.load(stem)

    def to_original(pt):
        """Clicks are picked in the mask's frame; prompts want originals."""
        return frame_to_original(pt, height, width, mask_size)

    point, label = opening
    points, labels = [point], [label]
    logits = None
    history = []

    for step in range(1, max_clicks + 1):
        masks, scores, logits_out = predictor.predict(
            stem,
            boxes_xywh=[box] if box is not None else None,
            points_xy=[to_original(pt) for pt in points],
            labels=labels,
            input_mask=logits if feed_mask else None,
            mask_size=mask_size,
            return_logits=True,
        )
        pred = masks[0]
        if pred.shape != truth.shape:
            raise ValueError(
                "prediction is %s but ground truth is %s. The mask_size "
                "argument and the frame the ground truth was built in must "
                "match." % (pred.shape, truth.shape))

        history.append({"clicks": step,
                        "iou": iou(pred, truth),
                        "dice": dice(pred, truth),
                        "score": float(scores[0]),
                        "point": points[-1],
                        "label": labels[-1],
                        "mask": pred if keep_masks else None})

        if history[-1]["iou"] >= threshold:
            break

        following = next_click(pred, truth)
        if following is None:
            break
        point, label = following
        points.append(point)
        labels.append(label)
        logits = logits_out

    return history


def noc(history, threshold=THRESHOLD, max_clicks=MAX_CLICKS):
    """
    Clicks needed to reach `threshold` IoU.

    Returns max_clicks when the threshold is never reached, which is the
    usual convention. It censors the number, so always report the failure
    rate next to the mean NoC - a mean of 7.0 means something quite
    different if a third of cases never converged at all.
    """
    for step in history:
        if step["iou"] >= threshold:
            return step["clicks"]
    return max_clicks


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render(stem, history, truth, path, max_panels=6):
    """One panel per click, so the refinement can be watched."""
    import io
    import zipfile

    from PIL import Image, ImageDraw, ImageFile, ImageOps

    ImageFile.LOAD_TRUNCATED_IMAGES = True

    with zipfile.ZipFile(PROJECT / "Images.zip") as zf:
        raw = zf.read("Images/" + stem + ".jpg")
    photo = ImageOps.exif_transpose(
        Image.open(io.BytesIO(raw))).convert("RGB")

    # The masks live in the 256x256 model frame; show them over a photo
    # squeezed into that same frame so the two line up.
    new_h, new_w = preprocess_shape(photo.height, photo.width)
    base = Image.new("RGB", (256, 256), (18, 18, 20))
    base.paste(photo.resize((max(1, new_w // 4), max(1, new_h // 4)),
                            Image.LANCZOS), (0, 0))

    chosen = history[:max_panels - 1] + [history[-1]] \
        if len(history) > max_panels else history

    cell = 300
    strip = Image.new("RGB", (cell * len(chosen), cell + 26), (18, 18, 20))
    for i, step in enumerate(chosen):
        panel = base.copy()
        arr = np.array(panel).astype(np.float32)

        # blue where predicted, green outline where the truth is
        tint = np.zeros_like(arr)
        tint[..., :] = (120, 170, 255)
        alpha = step["mask"][..., None].astype(np.float32) * 0.45
        arr = arr * (1 - alpha) + tint * alpha
        panel = Image.fromarray(arr.astype(np.uint8))

        edges = cv2.Canny(truth.astype(np.uint8) * 255, 50, 150) > 0
        px = np.array(panel)
        px[edges] = (80, 255, 120)
        panel = Image.fromarray(px)

        draw = ImageDraw.Draw(panel)
        for j in range(step["clicks"]):
            x, y = history[j]["point"]
            colour = (60, 255, 120) if history[j]["label"] == 1 else (255, 70, 70)
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=colour,
                         outline=(255, 255, 255))

        panel = panel.resize((cell, cell), Image.NEAREST)
        strip.paste(panel, (i * cell, 0))
        ImageDraw.Draw(strip).text(
            (i * cell + 6, cell + 6),
            "%d click%s   IoU %.3f" % (step["clicks"],
                                       "" if step["clicks"] == 1 else "s",
                                       step["iou"]),
            fill=(235, 235, 235))

    path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(path, quality=92)
    return path


# --------------------------------------------------------------------------
def run(predictor, lesions, mask_size, threshold, max_clicks, feed_mask,
        box_first, verbose=True, keep_masks_for=0):
    """
    Run the loop over a list of lesions and summarise.

    `keep_masks_for` is how many of the first lesions keep their predicted
    masks, for `render` to draw. Every other lesion drops them as soon as
    its scores are computed, because holding all of them needs tens of
    gigabytes and the scores are all the table needs.
    """
    rows = []
    for i, lesion in enumerate(lesions, 1):
        stem = lesion["stem"]
        if not predictor.has(stem):
            if verbose:
                print("  %-14s SKIP - not in the embedding cache" % stem)
            continue

        _, (height, width) = predictor.load(stem)
        truth = _gt().load_mask(stem, lesion["ann_id"], frame=mask_size,
                                size=(height, width))
        if not truth.any():
            if verbose:
                print("  %-14s SKIP - polygon rasterises to nothing" % stem)
            continue

        history = click_loop(
            predictor, stem, truth,
            box=lesion["bbox"] if box_first else None,
            max_clicks=max_clicks, threshold=threshold,
            mask_size=mask_size, feed_mask=feed_mask,
            keep_masks=len(rows) < keep_masks_for)
        if not history:
            continue

        n = noc(history, threshold, max_clicks)
        reached = history[-1]["iou"] >= threshold
        rows.append({"stem": stem, "ann_id": lesion["ann_id"],
                     "patient": lesion.get("patient", ""),
                     "split": lesion.get("split", ""),
                     "category": lesion["class4"],
                     "diagnosis": lesion["diagnosis_group"],
                     "noc": n, "reached": reached,
                     "iou_1": history[0]["iou"],
                     "iou_final": history[-1]["iou"],
                     "dice_final": history[-1]["dice"],
                     "history": history})
        if verbose:
            print("  [%3d/%3d] %-14s %-8s IoU 1 click %.3f -> %.3f  "
                  "NoC %2d %s"
                  % (i, len(lesions), stem, lesion["class4"],
                     history[0]["iou"], history[-1]["iou"], n,
                     "" if reached else "(never reached)"))
    return rows


def summarise(rows, threshold, max_clicks, label=""):
    if not rows:
        print("No lesions ran.")
        return
    nocs = np.array([r["noc"] for r in rows])
    reached = np.array([r["reached"] for r in rows])
    print("\n%s%d lesions" % (label + ": " if label else "", len(rows)))
    print("  IoU after 1 click   : %.3f" % np.mean([r["iou_1"] for r in rows]))
    print("  IoU at the end      : %.3f" % np.mean([r["iou_final"] for r in rows]))
    print("  Dice at the end     : %.3f" % np.mean([r["dice_final"] for r in rows]))
    print("  NoC@%d mean         : %.2f clicks" % (threshold * 100, nocs.mean()))
    print("  NoC@%d median       : %.0f clicks" % (threshold * 100,
                                                   np.median(nocs)))
    print("  reached %d%% within %d : %d of %d  (%.0f%%)"
          % (threshold * 100, max_clicks, reached.sum(), len(rows),
             100 * reached.mean()))


def save_rows(out_dir, model_key, rows):
    """
    Two files, because two different things get read off this experiment.

    per_lesion.csv   one row per lesion: NoC, whether it converged, and
                     the first and final scores. This is the NoC@80 table.
    per_click.csv    one row per (lesion, click): the whole trajectory, so
                     the Dice-against-clicks curve can be drawn without a
                     GPU, and so Student 3 can use the per-step scores.

    `reached` is kept beside `noc` deliberately. A lesion that never
    converges is recorded as max_clicks, so the mean NoC is censored and
    means nothing on its own - the failure rate has to be quoted with it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["stem", "ann_id", "patient", "split", "category", "diagnosis",
            "noc", "reached", "iou_1", "iou_final", "dice_final"]

    lesion_path = out_dir / "per_lesion.csv"
    new = not lesion_path.exists()
    with open(lesion_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model"] + keys)
        for r in rows:
            w.writerow([model_key] + [r[k] for k in keys])

    click_path = out_dir / "per_click.csv"
    new = not click_path.exists()
    with open(click_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "stem", "ann_id", "split", "category",
                        "clicks", "label", "iou", "dice", "score"])
        for r in rows:
            for h in r["history"]:
                w.writerow([model_key, r["stem"], r["ann_id"], r["split"],
                            r["category"], h["clicks"], h["label"],
                            "%.6f" % h["iou"], "%.6f" % h["dice"],
                            "%.6f" % h["score"]])
    print("\nwrote %s and %s  (%d lesions)"
          % (lesion_path.name, click_path.name, len(rows)))


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sam",
                   choices=list(MODEL_IDS) + ["both"])
    p.add_argument("--n", type=int, default=None,
                   help="lesions to run. Omitted means all of them, which "
                        "is what a real run wants; a number is for smoke "
                        "tests")
    p.add_argument("--stem", default=None, help="one specific image")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--max-clicks", type=int, default=MAX_CLICKS)
    p.add_argument("--mask-size", default="model",
                   choices=["model", "work", "original"],
                   help="frame for the loop and its ground truth. 'model' "
                        "(256x256) is the default because the click loop "
                        "runs connectedComponents and distanceTransform on "
                        "every step, and 'work' has 12x the pixels. Use "
                        "'work' when scoring against Student 1's masks.")
    p.add_argument("--box-first", action="store_true",
                   help="start from the box prompt, then refine by clicking")
    p.add_argument("--no-feed-mask", action="store_true",
                   help="do not pass the previous mask back to the model")
    p.add_argument("--render", action="store_true",
                   help="write a per-click image strip")
    p.add_argument("--ablate", action="store_true",
                   help="compare with and without previous-mask feedback")
    p.add_argument("--no-save", action="store_true",
                   help="print only, write no CSV")
    args = p.parse_args()

    lesions = _gt().load_lesions(limit=args.n, seed=args.seed)
    if args.stem:
        lesions = [l for l in lesions if l["stem"] == args.stem]
    if not lesions:
        sys.exit("No lesion annotations matched.")

    keys = list(MODEL_IDS) if args.model == "both" else [args.model]
    for model_key in keys:
        _run_one(model_key, lesions, args)


def _run_one(model_key, lesions, args):
    predictor = CachedPredictor(MODEL_IDS[model_key])
    print("\nmodel     : %s" % MODEL_IDS[model_key])
    print("device    : %s" % predictor.device)
    print("frame     : %s" % args.mask_size)
    print("prompt    : %s" % ("box, then clicks" if args.box_first
                              else "clicks only"))
    print("target    : IoU %.2f in at most %d clicks\n"
          % (args.threshold, args.max_clicks))

    if args.ablate:
        for feed in (True, False):
            rows = run(predictor, lesions, args.mask_size, args.threshold,
                       args.max_clicks, feed, args.box_first, verbose=False)
            summarise(rows, args.threshold, args.max_clicks,
                      "previous mask fed back" if feed
                      else "clicks alone, no mask fed back")
        return

    rows = run(predictor, lesions, args.mask_size, args.threshold,
               args.max_clicks, not args.no_feed_mask, args.box_first,
               keep_masks_for=3 if args.render else 0)
    summarise(rows, args.threshold, args.max_clicks, model_key)
    if rows and not args.no_save:
        save_rows(OUT_DIR, model_key, rows)

    if args.render and rows:
        for r in rows[:3]:
            _, (height, width) = predictor.load(r["stem"])
            truth = _gt().load_mask(r["stem"], r["ann_id"],
                                    frame=args.mask_size,
                                    size=(height, width))
            out = render(r["stem"], r["history"], truth,
                         OUT_DIR / ("%s_clicks.jpg" % r["stem"]))
            print("Wrote %s" % out)
        print("\n  blue = prediction,  green outline = ground truth")
        print("  green dot = positive click,  red dot = negative click")


if __name__ == "__main__":
    main()
