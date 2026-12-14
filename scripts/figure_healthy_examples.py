"""
What does the model actually draw on a healthy mouth? (Project A, Role 2)

Why this exists
---------------
`healthy_run.py` answers the quantitative question - the models return a
mask on every healthy photograph, and their confidence barely drops. But
a number cannot say WHAT they drew, and that turns out to change the
conclusion.

Take the healthy prompts where SAM is most confident and look at them:
every one is the tongue, outlined cleanly. That is not a hallucination.
It is the model doing its job - segmenting the most salient object in the
box - on a question nobody asked it. SAM has no notion of "lesion"; it
separates objects. The failure is ours for reading "a confident mask" as
"a lesion is present".

This script renders those cases so the point can be made with a picture
instead of a claim.

Colours follow the rest of the deck: blue is the model's mask, and a grey
dashed rectangle is the prompt box, as in the box-jitter schematic. No
green outline appears because there is no expert outline to draw - these
images carry no lesion annotation at all.

Usage
-----
    python scripts/figure_healthy_examples.py [--n 3] [--model sam]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from embeddings import CachedPredictor, MODEL_IDS, preprocess_shape  # noqa: E402

PROMPTS = PROJECT / "outputs" / "healthy" / "per_prompt.csv"
IMAGES = PROJECT / "data" / "processed" / "images"
OUT = PROJECT / "outputs" / "figures" / "healthy_examples.png"

MASK_BLUE = np.array([37, 99, 235], dtype=float)   # accent1, = SAM everywhere
BOX_GREY = "#374151"


def top_healthy(model, n):
    """The n most confident healthy_random prompts, one per image."""
    rows = []
    with open(PROMPTS, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == model and r["group"] == "healthy_random":
                rows.append(r)
    rows.sort(key=lambda r: -float(r["score"]))
    seen, picked = set(), []
    for r in rows:
        if r["stem"] in seen:
            continue
        seen.add(r["stem"])
        picked.append(r)
        if len(picked) == n:
            break
    return picked


def square_crop(photo, box_work, margin=0.45):
    """A square window centred on the prompt box, clipped to the image."""
    x, y, w, h = box_work
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * (1.0 + 2 * margin)
    side = min(side, min(photo.size))
    x0 = int(round(min(max(0.0, cx - side / 2.0), photo.size[0] - side)))
    y0 = int(round(min(max(0.0, cy - side / 2.0), photo.size[1] - side)))
    side = int(round(side))
    return (x0, y0, side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--model", default="sam", choices=sorted(MODEL_IDS))
    args = ap.parse_args()

    picks = top_healthy(args.model, args.n)
    if not picks:
        sys.exit("No healthy_random rows for model %r in %s"
                 % (args.model, PROMPTS))

    predictor = CachedPredictor(MODEL_IDS[args.model])

    fig, axes = plt.subplots(1, len(picks), figsize=(4.0 * len(picks), 4.25))
    axes = np.atleast_1d(axes)

    for ax, r in zip(axes, picks):
        stem = r["stem"]
        box = [float(r["box_x"]), float(r["box_y"]),
               float(r["box_w"]), float(r["box_h"])]

        masks, scores = predictor.predict(stem, boxes_xywh=[box],
                                          mask_size="work")
        mask = masks[0].astype(bool)

        _, (height, width) = predictor.load(stem)
        sh, sw = preprocess_shape(height, width)
        sx, sy = sw / float(width), sh / float(height)
        box_work = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]

        photo = Image.open(IMAGES / (stem + ".jpg")).convert("RGB")
        if photo.size != (sw, sh):
            sys.exit("%s is %s but the work frame is %s - the processed "
                     "image is not at working size."
                     % (stem, photo.size, (sw, sh)))

        arr = np.asarray(photo, dtype=float)
        arr[mask] = arr[mask] * 0.50 + MASK_BLUE * 0.50

        x0, y0, side = square_crop(photo, box_work)
        ax.imshow(arr[y0:y0 + side, x0:x0 + side].astype(np.uint8))
        ax.add_patch(Rectangle((box_work[0] - x0, box_work[1] - y0),
                               box_work[2], box_work[3],
                               fill=False, edgecolor=BOX_GREY,
                               linewidth=1.8, linestyle=(0, (5, 4))))
        ax.set_title("%s confidence %.2f" % (args.model.upper(),
                                             float(r["score"])),
                     fontsize=12.5, color="#1F2937", pad=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    fig.text(0.5, 0.045,
             "Grey dashed rectangle: the box we gave the model.    "
             "Blue: the mask %s returned." % args.model.upper(),
             ha="center", fontsize=12, color="#6B7280")
    fig.tight_layout(rect=(0, 0.10, 1, 0.945), w_pad=1.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print("wrote", OUT)
    for r in picks:
        print("  %-12s score %.3f  fill %.3f"
              % (r["stem"], float(r["score"]), float(r["fill_of_box"])))


if __name__ == "__main__":
    main()
