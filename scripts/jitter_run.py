#!/usr/bin/env python
"""
The box-jitter experiment (Project A, Role 2).

What this answers
-----------------
The JSON `bbox` is an oracle: it was derived from the expert's polygon, so
it fits the lesion perfectly. No clinician draws a box like that. The
question this script answers is:

    how much does segmentation quality fall when the box gets sloppy?

For every lesion it builds the true box plus `--draws` randomly perturbed
versions at each jitter level, runs them all through the decoder against
ONE cached embedding, scores every resulting mask against the SAME ground
truth, and writes one CSV row per prediction.

Two different signals come out of that table
--------------------------------------------
    degradation   mean Dice at 0% minus mean Dice at 20%, paired per
                  lesion. "Does the model get worse on average?"
    instability   the spread of Dice across the draws WITHIN one lesion.
                  "Does the model sometimes collapse?" A model can hold a
                  respectable mean and still fail one draw in ten, and the
                  mean hides exactly that. This column is also what
                  Student 3's uncertainty score consumes.

The model's own `scores` output (its predicted IoU, needing no ground
truth) is recorded too. If it falls as jitter rises, the model knows it is
degrading; if it stays confident while Dice drops, it does not. That
contrast is a finding in its own right.

STAND-INS - replace when Student 1 delivers
-------------------------------------------
Two things here are temporary. Both are marked `STAND-IN` in the code:

  1. ground truth comes from `rasterise()`, which redraws the polygon
     locally. Student 1 owns polygon -> mask; swap in a file read.
  2. Dice and IoU come from `clicks.py`, where they exist as the click
     loop's stopping rule. Reported numbers must come from Student 1's
     `metrics.py` so the project has ONE implementation of Dice.

Until both land, treat every number this script prints as provisional.

Usage
-----
    python scripts/jitter_run.py --model sam --n 20
    python scripts/jitter_run.py --model both --n 200 --draws 10
    python scripts/jitter_run.py --model sam --mask-size model   # 4x faster
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from clicks import dice, iou, load_lesions, rasterise      # noqa: E402  STAND-IN
from embeddings import MODEL_IDS, CachedPredictor          # noqa: E402
from prompts import jitter_box, jitter_series, to_xyxy     # noqa: E402

OUT_DIR = PROJECT / "outputs" / "jitter"
LEVELS = (0.0, 0.10, 0.20)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def patient_of(stem):
    """
    Patient id from an image name.

    Takes the FIRST TWO dash-segments, never the last one off the end:
    254 of the 3,000 names have four segments (C-10-12-5) and stripping
    the final segment invents 178 patients that do not exist. Verified
    against Patientwise_Data.csv: this rule reproduces all 714 exactly.
    """
    return "-".join(stem.split("-")[:2])


def box_iou(a, b):
    """Overlap of two boxes, to record how perturbed each draw really was."""
    ax0, ay0, ax1, ay1 = to_xyxy(a)
    bx0, by0, bx1, by1 = to_xyxy(b)
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def build_prompts(box, levels, draws, image_size, ann_id):
    """
    Every box to run for one lesion, tagged with where it came from.

    Level 0.0 gets exactly ONE entry, not `draws` of them: jitter_box with
    fraction 0 returns the box untouched, so ten copies would be ten
    identical rows. That single row is the baseline every delta is
    measured against.

    The seed is derived from (ann_id, level) so the same lesion always
    receives the same perturbations, whatever order the script runs in or
    how many lesions are selected. Reproducibility is not optional - the
    report quotes these numbers.
    """
    out = []
    for level in levels:
        if level == 0.0:
            out.append((level, 0, jitter_box(box, 0.0, image_size)))
            continue
        seed = int(ann_id) * 1000 + int(round(level * 100))
        for k, jb in enumerate(jitter_series(box, level, image_size,
                                             draws, seed)):
            out.append((level, k, jb))
    return out


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------
def run_model(model_key, lesions, levels, draws, mask_size, batch,
              verbose=True):
    predictor = CachedPredictor(MODEL_IDS[model_key])
    rows = []
    skipped = 0

    for i, lesion in enumerate(lesions, 1):
        stem = lesion["stem"]
        if not predictor.has(stem):
            skipped += 1
            if verbose:
                print("  %-14s SKIP - not in the embedding cache" % stem)
            continue

        # The cache stores (H, W) alongside the embedding, so no image file
        # is opened anywhere in this script.
        _, (height, width) = predictor.load(stem)

        # STAND-IN: Student 1's masks replace this call.
        truth = rasterise(lesion["segmentation"], height, width,
                          frame="original" if mask_size == "original"
                          else "model")
        if not truth.any():
            skipped += 1
            if verbose:
                print("  %-14s SKIP - polygon rasterises to nothing" % stem)
            continue

        # jitter_box wants (width, height); predictor.load gives (H, W).
        prompts = build_prompts(lesion["bbox"], levels, draws,
                               (width, height), lesion["ann_id"])

        # Chunked rather than one call for all 21: at full resolution each
        # returned mask is ~16 MB, so 21 at once is ~330 MB of bool arrays.
        # Chunking caps that. The embedding still loads once - the
        # predictor holds the current image in its single-slot cache - so
        # almost none of the batching win is lost.
        for start in range(0, len(prompts), batch):
            chunk = prompts[start:start + batch]
            masks, scores = predictor.predict(
                stem, boxes_xywh=[p[2] for p in chunk],
                mask_size=mask_size)
            for (level, draw, jb), mask, score in zip(chunk, masks, scores):
                rows.append({
                    "model": model_key,
                    "stem": stem,
                    "ann_id": lesion["ann_id"],
                    "patient": patient_of(stem),
                    "category": lesion["category"],
                    "diagnosis": lesion["diagnosis"],
                    "level": level,
                    "draw": draw,
                    "box_iou": box_iou(jb, lesion["bbox"]),
                    # STAND-IN: metrics.py replaces these two.
                    "dice": dice(mask, truth),
                    "iou": iou(mask, truth),
                    "score": float(score),
                })

        if verbose:
            at = {lv: [r["dice"] for r in rows[-len(prompts):]
                       if r["level"] == lv] for lv in levels}
            print("  [%4d/%4d] %-14s %-8s " % (i, len(lesions), stem,
                                               lesion["category"])
                  + "  ".join("%3.0f%% %.3f" % (lv * 100, np.mean(at[lv]))
                              for lv in levels if at[lv]))

    if verbose and skipped:
        print("  skipped %d lesions" % skipped)
    return rows


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def summarise(rows, levels, label=""):
    """
    Degradation and instability, per jitter level.

    The degradation column is PAIRED: for each lesion, its mean Dice at
    this level minus its own Dice at 0%. Dice varies far more between
    lesions than the effect being measured, so comparing two group means
    would drown the signal in that variation. The 95% CI is over the
    per-lesion differences; if it excludes zero the drop is real.
    """
    if not rows:
        print("No lesions ran.")
        return

    # lesion -> level -> list of dice
    per = {}
    for r in rows:
        per.setdefault((r["stem"], r["ann_id"]), {}).setdefault(
            r["level"], []).append(r["dice"])
    lesions = [d for d in per.values() if 0.0 in d]

    print("\n%s%d lesions, %d predictions"
          % (label + ": " if label else "", len(lesions), len(rows)))
    print("  %6s %9s %9s %9s %11s %18s %7s"
          % ("level", "box IoU", "mean Dice", "spread", "paired d",
             "95% CI", "real?"))

    for lv in levels:
        got = [d for d in lesions if lv in d]
        if not got:
            continue
        mean_dice = np.mean([np.mean(d[lv]) for d in got])
        biou = np.mean([r["box_iou"] for r in rows if r["level"] == lv])
        # Spread WITHIN a lesion, averaged over lesions. Zero at level 0,
        # where there is only one draw.
        spread = np.mean([np.std(d[lv], ddof=1) for d in got
                          if len(d[lv]) > 1]) if lv != 0.0 else 0.0

        if lv == 0.0:
            print("  %5.0f%% %9.3f %9.3f %9.3f %11s %18s %7s"
                  % (lv * 100, biou, mean_dice, spread, "-", "baseline", "-"))
            continue

        delta = np.array([np.mean(d[lv]) - np.mean(d[0.0]) for d in got])
        se = delta.std(ddof=1) / np.sqrt(len(delta))
        lo, hi = delta.mean() - 1.96 * se, delta.mean() + 1.96 * se
        verdict = "worse" if hi < 0 else ("better" if lo > 0 else "no")
        print("  %5.0f%% %9.3f %9.3f %9.3f %+11.4f   [%+.4f, %+.4f] %7s"
              % (lv * 100, biou, mean_dice, spread, delta.mean(), lo, hi,
                 verdict))

    # Does the model's self-reported confidence track the real drop?
    print("\n  the model's own predicted IoU (no ground truth involved)")
    for lv in levels:
        sc = [r["score"] for r in rows if r["level"] == lv]
        if sc:
            print("    %5.0f%%  %.3f" % (lv * 100, np.mean(sc)))


def save_rows(path, rows):
    """One row per prediction, so the analysis can be redone without a GPU."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["model", "stem", "ann_id", "patient", "category", "diagnosis",
            "level", "draw", "box_iou", "dice", "iou", "score"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nwrote %s  (%d rows)" % (path, len(rows)))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["sam", "medsam", "both"],
                    default="sam")
    ap.add_argument("--n", type=int, default=20,
                    help="lesions to run; omit for all 3,358")
    ap.add_argument("--draws", type=int, default=10,
                    help="perturbations per non-zero level")
    ap.add_argument("--levels", type=float, nargs="+", default=list(LEVELS),
                    help="jitter fractions; the agreed set is 0 0.10 0.20")
    ap.add_argument("--mask-size", choices=["original", "model"],
                    default="original",
                    help="'model' is the 256x256 decoder output: ~4x faster, "
                         "but ground truth must be scored at the same scale, "
                         "so agree it with Student 1 first")
    ap.add_argument("--batch", type=int, default=8,
                    help="boxes per decoder call; caps peak memory")
    ap.add_argument("--seed", type=int, default=0,
                    help="lesion selection seed (not the jitter seed, which "
                         "is derived per lesion)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    lesions = load_lesions(limit=args.n, seed=args.seed)
    levels = [round(l, 4) for l in args.levels]
    keys = ["sam", "medsam"] if args.model == "both" else [args.model]

    print("jitter experiment  -  PROVISIONAL (stand-in masks and metrics)")
    print("  lesions %d   levels %s   draws %d   frame %s"
          % (len(lesions), levels, args.draws, args.mask_size))

    all_rows = []
    for key in keys:
        print("\n%s" % MODEL_IDS[key])
        rows = run_model(key, lesions, levels, args.draws, args.mask_size,
                         args.batch)
        summarise(rows, levels, label=key)
        all_rows.extend(rows)

    out = Path(args.out) if args.out else OUT_DIR / "per_prediction.csv"
    save_rows(out, all_rows)


if __name__ == "__main__":
    main()
