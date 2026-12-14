"""
The three picture figures the defence deck needs (Project A, Role 2).

Why this exists
---------------
Eight slides of charts go by before the audience ever sees a mask. These
three figures put the actual task on screen, in the deck's own colour
language:

    green   the expert's outline          (the reference, always)
    blue    SAM's mask
    amber   MedSAM's mask
    grey    a prompt box, dashed

    task    photo + expert outline, then each model's mask, with Dice.
            What the whole project is about, in one row.
    bands   one good mask, one partly right, one wrong - the three Dice
            bands of the accuracy slide, made concrete.
    jitter  ten real masks from ten shaken boxes, for a lesion the model
            is sure about and one it is not. This replaces a hand-drawn
            schematic: these are the actual predictions the uncertainty
            score is computed from, not an illustration of them.

Every case is chosen from outputs/jitter/per_prediction.csv, so the Dice
printed on each panel is the number the tables already report.

Usage
-----
    python scripts/figure_deck_examples.py [--which task,bands,jitter]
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
from matplotlib.patches import Rectangle

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import groundtruth as gt                                    # noqa: E402
from embeddings import CachedPredictor, MODEL_IDS           # noqa: E402
from oralseg.metrics import dice                            # noqa: E402
from jitter_run import build_prompts                        # noqa: E402

IMAGES = PROJECT / "data" / "processed" / "images"
FIGS = PROJECT / "outputs" / "figures"
PRED = PROJECT / "outputs" / "jitter" / "per_prediction.csv"
UNC = PROJECT / "outputs" / "uncertainty" / "per_lesion_uncertainty.csv"
KEEP = PROJECT / "data" / "processed" / "instances_flagged.csv"

GREEN = "#16A34A"
SAM_BLUE = np.array([37, 99, 235], float)
MED_AMBER = np.array([217, 119, 6], float)
GREY = "#374151"
INK = "#111827"
MUTED = "#6B7280"


def kept_ids():
    f = pd.read_csv(KEEP)
    return set(f.loc[~f.exclude, "instance_id"])


def typical_ids(lo=0.015, hi=0.12):
    """
    Lesions of a size a reader can actually see, and that are actually
    lesions. Picking the LARGEST lesion in a group looks tempting - the
    panel is readable - but it selects the near-whole-cavity annotations
    at the top of the area distribution every time, which is exactly the
    thing this dataset gets wrong. area_frac runs 0.0002 to 0.76 with a
    median of 0.026, so the band below keeps the middle of the range.
    """
    f = pd.read_csv(KEEP)
    f = f[~f.exclude & f.area_frac.between(lo, hi)]
    return set(f.instance_id)


def baseline():
    p = pd.read_csv(PRED)
    p["iid"] = p.stem + "__" + p.ann_id.astype(str)
    p = p[p.iid.isin(kept_ids())]
    return p[p.level == 0.0]


def lesion_index():
    return {"%s__%s" % (l["stem"], l["ann_id"]): l for l in gt.load_lesions()}


def crop_box(shapes, img_size, margin=0.35):
    """A window around everything in `shapes` (x, y, w, h), clipped."""
    x0 = min(s[0] for s in shapes)
    y0 = min(s[1] for s in shapes)
    x1 = max(s[0] + s[2] for s in shapes)
    y1 = max(s[1] + s[3] for s in shapes)
    mw, mh = (x1 - x0) * margin, (y1 - y0) * margin
    pad = max(mw, mh, 24.0)
    W, H = img_size
    return (max(0, int(x0 - pad)), max(0, int(y0 - pad)),
            min(W, int(x1 + pad)), min(H, int(y1 + pad)))


def bbox_of(mask):
    if not mask.any():
        return (0, 0, 1, 1)
    rs = np.where(mask.any(axis=1))[0]
    cs = np.where(mask.any(axis=0))[0]
    return (cs[0], rs[0], cs[-1] - cs[0] + 1, rs[-1] - rs[0] + 1)


def show(ax, photo, win, mask=None, colour=None, outline=None,
         alpha=0.45):
    x0, y0, x1, y1 = win
    arr = np.asarray(photo, float).copy()
    if mask is not None:
        arr[mask] = arr[mask] * (1 - alpha) + colour * alpha
    ax.imshow(arr[y0:y1, x0:x1].astype(np.uint8))
    if outline is not None:
        ax.contour(outline[y0:y1, x0:x1].astype(float), levels=[0.5],
                   colors=[GREEN], linewidths=2.0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def blank(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------- figure A
def fig_task(preds, les):
    b = baseline()
    w = b.pivot_table(index="iid", columns="model", values="dice").dropna()
    cand = w[(w.sam > 0.92) & (w.medsam > 0.92)]
    iid = cand.index[int(np.argmax(cand.min(axis=1).values))]
    l = les[iid]
    stem = l["stem"]
    photo = Image.open(IMAGES / (stem + ".jpg")).convert("RGB")
    truth = gt.load_mask(stem, l["ann_id"], frame="work").astype(bool)
    win = crop_box([bbox_of(truth)], photo.size)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    show(axes[0], photo, win, outline=truth)
    axes[0].set_title("The photograph, with the expert's outline",
                      fontsize=12.5, color=INK, pad=8)
    for ax, model, col in ((axes[1], "sam", SAM_BLUE),
                           (axes[2], "medsam", MED_AMBER)):
        mk, _ = preds[model].predict(stem, boxes_xywh=[l["bbox"]],
                                     mask_size="work")
        d = dice(mk[0], truth)
        show(ax, photo, win, mask=mk[0].astype(bool), colour=col,
             outline=truth)
        ax.set_title("%s   Dice %.2f" % (model.upper(), d),
                     fontsize=12.5, color=INK, pad=8)
    fig.text(0.5, 0.035, "Green: the expert's outline.    Blue: SAM's mask.    "
             "Amber: MedSAM's mask.    Dice is the overlap between the two.",
             ha="center", fontsize=11.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.095, 1, 0.97), w_pad=1.6)
    out = FIGS / "deck_task.png"
    fig.savefig(out, dpi=200, facecolor="white"); plt.close(fig)
    print("wrote", out, "|", iid)


# --------------------------------------------------------------- figure B
def fig_bands(preds, les):
    b = baseline()
    m = b[b.model == "medsam"].set_index("iid")
    ok = typical_ids()
    m = m[m.index.isin(ok) & m.index.isin(les)]
    picks = []
    for label, target in (("Good — Dice 0.8 or more", 0.92),
                          ("Partly right — 0.5 to 0.8", 0.66),
                          ("Wrong — below 0.5", 0.06)):
        iid = (m.dice - target).abs().idxmin()
        picks.append((label, iid, float(m.loc[iid, "dice"])))
        m = m.drop(index=iid)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3))
    for ax, (label, iid, d) in zip(axes, picks):
        l = les[iid]
        photo = Image.open(IMAGES / (l["stem"] + ".jpg")).convert("RGB")
        truth = gt.load_mask(l["stem"], l["ann_id"], frame="work").astype(bool)
        mk, _ = preds["medsam"].predict(l["stem"], boxes_xywh=[l["bbox"]],
                                        mask_size="work")
        pred = mk[0].astype(bool)
        win = crop_box([bbox_of(truth), bbox_of(pred)], photo.size)
        show(ax, photo, win, mask=pred, colour=MED_AMBER, outline=truth)
        ax.set_title(label, fontsize=12.5, color=INK, pad=8)
        ax.set_xlabel("Dice %.2f" % d, fontsize=12, color=MUTED, labelpad=7)
    fig.text(0.5, 0.035, "MedSAM, prompted with the expert's box.    "
             "Green: the expert's outline.    Amber: MedSAM's mask.",
             ha="center", fontsize=11.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.095, 1, 0.97), w_pad=1.6)
    out = FIGS / "deck_bands.png"
    fig.savefig(out, dpi=200, facecolor="white"); plt.close(fig)
    print("wrote", out, "|", [p[1] for p in picks])


# --------------------------------------------------------------- figure C
def fig_jitter(preds, les):
    u = pd.read_csv(UNC)
    u["iid"] = u.stem + "__" + u.ann_id.astype(str)
    u = u[(u.model == "sam") & (u.level == 0.1)]
    u = u[u.iid.isin(typical_ids()) & u.iid.isin(les)]
    sure = u.nsmallest(1, "unc_iou").iloc[0]
    # NOT the maximum: the single most uncertain lesion has unc_iou 1.000,
    # ten mutually disjoint masks, which is a pathology rather than an
    # illustration of hesitation. The upper decile is what the triage
    # slide is actually about.
    unsure = u.iloc[[int(np.argmin(np.abs(u.unc_iou.values
                                          - u.unc_iou.quantile(0.90))))]].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0))
    for ax, row, label in ((axes[0], sure, "The model is sure"),
                           (axes[1], unsure, "The model hesitates")):
        l = les[row["iid"]]
        photo = Image.open(IMAGES / (l["stem"] + ".jpg")).convert("RGB")
        # build_prompts works in the ORIGINAL frame, like jitter_run; the
        # photograph on disk is already at working size, so every box has
        # to be scaled before it is drawn.
        _, (height, width) = preds["sam"].load(l["stem"])
        sw, sh = photo.size
        sx, sy = sw / float(width), sh / float(height)
        boxes = [p[2] for p in build_prompts(l["bbox"], [0.1], 10,
                                             (width, height), l["ann_id"])]
        masks, _ = preds["sam"].predict(l["stem"], boxes_xywh=boxes,
                                        mask_size="work")
        drawn = [(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in boxes]
        shapes = [bbox_of(np.asarray(m).astype(bool)) for m in masks] + drawn
        x0, y0, x1, y1 = crop_box(shapes, photo.size, margin=0.12)
        ax.imshow(np.asarray(photo)[y0:y1, x0:x1])
        for bx in drawn:
            ax.add_patch(Rectangle((bx[0] - x0, bx[1] - y0), bx[2], bx[3],
                                   fill=False, edgecolor=GREY, linewidth=0.8,
                                   linestyle=(0, (4, 3)), alpha=0.5))
        for mk in masks:
            ax.contour(np.asarray(mk).astype(float)[y0:y1, x0:x1],
                       levels=[0.5], colors=["#2563EB"], linewidths=1.6,
                       alpha=0.7)
        # stray patches must not be allowed to rescale the axes
        ax.set_xlim(0, x1 - x0)
        ax.set_ylim(y1 - y0, 0)
        blank(ax)
        ax.set_title("%s\nthe ten masks overlap at IoU %.2f"
                     % (label, 1.0 - float(row["unc_iou"])),
                     fontsize=12.5, color=INK, pad=8)
    fig.text(0.5, 0.035, "The same lesion, prompted ten times with the box "
             "shaken by 10%.    Grey dashed: the ten boxes.    "
             "Blue: the ten masks SAM returned.",
             ha="center", fontsize=11.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.085, 1, 0.97), w_pad=1.4)
    out = FIGS / "deck_jitter.png"
    fig.savefig(out, dpi=200, facecolor="white"); plt.close(fig)
    print("wrote", out, "| sure %s unc %.3f | unsure %s unc %.3f"
          % (sure["iid"], sure["unc_iou"], unsure["iid"], unsure["unc_iou"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="task,bands,jitter")
    args = ap.parse_args()
    want = {w.strip() for w in args.which.split(",")}

    FIGS.mkdir(parents=True, exist_ok=True)
    preds = {m: CachedPredictor(MODEL_IDS[m]) for m in ("sam", "medsam")}
    les = lesion_index()
    if "task" in want:
        fig_task(preds, les)
    if "bands" in want:
        fig_bands(preds, les)
    if "jitter" in want:
        fig_jitter(preds, les)


if __name__ == "__main__":
    main()
