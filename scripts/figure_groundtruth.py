"""
The ground-truth figure the defence deck needs (Project A, Role 1's work).

Why this exists
---------------
Every number in this project is measured against a binary mask, and the
deck never showed where that mask comes from. Three panels:

    1. the photograph, as the phone recorded it
    2. the expert's polygon, drawn on it
    3. the binary mask the models are scored against

Panel 2 draws the contour of the rasterised mask rather than the raw
vertex list from the annotation JSON. The two are the same curve up to
rasterisation, and this way the figure needs no frame conversion: the
mask on disk and the processed photograph are both at the working size,
whereas the JSON polygon is in the EXIF-transposed original frame. The
vertex count in the panel title does come from the annotation file.

Deliberately uses the same lesion as deck_task.png, so the audience sees
that the green outline on the problem slide is this polygon.

Usage
-----
    python scripts/figure_groundtruth.py [--iid S-123-01__2196]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import groundtruth as gt                                    # noqa: E402

IMAGES = PROJECT / "data" / "processed" / "images"
FIGS = PROJECT / "outputs" / "figures"
KEEP = PROJECT / "data" / "processed" / "instances_flagged.csv"

GREEN = "#16A34A"
INK = "#111827"
MUTED = "#6B7280"
DEFAULT_IID = "S-123-01__2196"


def bbox_of(mask):
    rs = np.where(mask.any(axis=1))[0]
    cs = np.where(mask.any(axis=0))[0]
    return (cs[0], rs[0], cs[-1] - cs[0] + 1, rs[-1] - rs[0] + 1)


def window(mask, img_size, margin=0.55):
    x, y, w, h = bbox_of(mask)
    pad = max(w, h) * margin
    W, H = img_size
    return (max(0, int(x - pad)), max(0, int(y - pad)),
            min(W, int(x + w + pad)), min(H, int(y + h + pad)))


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iid", default=DEFAULT_IID)
    args = ap.parse_args()

    stem, ann_id = args.iid.rsplit("__", 1)
    photo = Image.open(IMAGES / (stem + ".jpg")).convert("RGB")
    truth = gt.load_mask(stem, ann_id, frame="work").astype(bool)
    win = window(truth, photo.size)
    x0, y0, x1, y1 = win
    arr = np.asarray(photo)[y0:y1, x0:x1]
    sub = truth[y0:y1, x0:x1]

    rows = pd.read_csv(KEEP)
    row = rows[rows.instance_id == args.iid]
    nvert = int(row.n_vertices.iloc[0]) if len(row) else None
    area = int(row.area_px.iloc[0]) if len(row) else int(truth.sum())

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))

    axes[0].imshow(arr)
    axes[0].set_title("1.  The photograph", fontsize=12.5, color=INK, pad=8)

    axes[1].imshow(arr)
    axes[1].contour(sub.astype(float), levels=[0.5], colors=[GREEN],
                    linewidths=2.2)
    t = "2.  The expert's polygon"
    if nvert:
        t += "  — %d vertices" % nvert
    axes[1].set_title(t, fontsize=12.5, color=INK, pad=8)

    axes[2].imshow(np.zeros_like(arr))
    axes[2].imshow(np.ma.masked_where(~sub, sub.astype(float)),
                   cmap="Greens_r", vmin=0, vmax=1.4, interpolation="nearest")
    axes[2].set_title("3.  The binary mask  — %s px" % format(area, ","),
                      fontsize=12.5, color=INK, pad=8)

    for ax in axes:
        bare(ax)

    fig.text(0.5, 0.035,
             "Rasterised at the working size, long side 1024.    "
             "Every Dice, IoU and click in this project is measured "
             "against panel 3.",
             ha="center", fontsize=11.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.095, 1, 0.97), w_pad=1.6)

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "deck_groundtruth.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    im = Image.open(out)
    print("wrote", out, im.size, "ratio %.3f" % (im.size[0] / im.size[1]),
          "|", args.iid)


if __name__ == "__main__":
    main()
