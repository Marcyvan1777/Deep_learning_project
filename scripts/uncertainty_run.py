"""
Prompt-perturbation uncertainty, for Role 3 (Project A, Role 2).

Why this exists
---------------
jitter_run.py scored every predicted mask against the ground truth and
then discarded the mask. That is all Role 2 needed, but it is not what
Role 3 needs.

Role 3's question is: WITHOUT the expert's polygon, can we tell which
masks to send a clinician? Every column in per_prediction.csv is scored
against the ground truth, so none of them can answer it - you would need
the answer in order to decide whether you need the answer.

The way out is to compare the model's own predictions to each other.
Wiggle the prompt box, and a model that has really located the lesion
returns the same mask every time; a model that is guessing does not. The
disagreement needs no ground truth, so it is computable at deployment.

What it writes
--------------
Three numbers per (model, lesion, jitter level):

    unc_iou         1 - mean IoU of each perturbed mask against the
                    UNPERTURBED prediction. Student 1's _uncertainty,
                    imported rather than reimplemented so the numbers
                    are the ones his function defines.
    unc_entropy     mean binary entropy of the per-pixel vote, over
                    pixels any mask calls lesion. Where it moves, not
                    how much.
    mask_agreement  mean IoU over all 45 PAIRS of the ten perturbed
                    masks. Role 3 asked for this one; it differs from
                    unc_iou by using no reference mask at all.

dice_base is carried along so the file validates on its own: Role 3 can
ask "does high uncertainty predict low Dice" without a join.

The boxes come from jitter_run.build_prompts, so they are the same boxes
the committed results used, and the rows line up with
outputs/jitter/per_prediction.csv on (model, stem, ann_id, level).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import groundtruth as gt                                   # noqa: E402
from embeddings import CachedPredictor, MODEL_IDS          # noqa: E402
from oralseg.metrics import dice, iou                      # noqa: E402
from oralseg.experiments import _uncertainty               # noqa: E402
from jitter_run import build_prompts                       # noqa: E402

OUT_DIR = PROJECT / "outputs" / "uncertainty"
FIELDS = ["model", "stem", "ann_id", "patient", "split", "class4",
          "diagnosis", "level", "draws", "unc_iou", "unc_entropy",
          "mask_agreement", "dice_base", "score_base"]


def crop_to_union(masks):
    """Crop a stack of masks to the bounding box of everything they cover.

    Mean pairwise IoU over ten masks is 45 comparisons, and a lesion
    covers a few percent of a 768x1024 frame, so comparing full frames
    spends almost all of its time on pixels that are False in every mask.
    Cropping first is exact - pixels outside the union are False
    everywhere and contribute to neither intersection nor union.
    """
    any_ = np.any(masks, axis=0)
    if not any_.any():
        return masks[:, :1, :1]
    rows = np.where(any_.any(axis=1))[0]
    cols = np.where(any_.any(axis=0))[0]
    return masks[:, rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def mask_agreement(masks):
    """Mean IoU over every pair of the perturbed masks.

    No reference mask: this asks only whether the perturbed predictions
    agree among themselves. 1.0 means the prompt made no difference.
    """
    c = crop_to_union(np.asarray(masks))
    n = len(c)
    vals = [iou(c[i], c[j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals)) if vals else 1.0


def run(models, lesions, levels, draws, mask_size, out_path):
    preds = {m: CachedPredictor(MODEL_IDS[m]) for m in models}
    rows = []
    started = time.perf_counter()
    skipped = 0

    for i, les in enumerate(lesions, 1):
        stem, ann = les["stem"], les["ann_id"]
        if not all(p.has(stem) for p in preds.values()):
            skipped += 1
            continue

        truth = None
        for mk in models:
            p = preds[mk]
            _, (height, width) = p.load(stem)
            if truth is None:
                truth = gt.load_mask(stem, ann, frame=mask_size,
                                     size=(height, width))
            prompts = build_prompts(les["bbox"], levels, draws,
                                    (width, height), ann)
            masks, scores = p.predict(stem,
                                      boxes_xywh=[b for _, _, b in prompts],
                                      mask_size=mask_size)
            masks = np.asarray(masks)

            base_idx = [j for j, (lv, _, _) in enumerate(prompts) if lv == 0.0]
            base = masks[base_idx[0]]
            base_dice = dice(base, truth)
            base_score = float(scores[base_idx[0]])

            for level in levels:
                if level == 0.0:
                    continue
                sel = [j for j, (lv, _, _) in enumerate(prompts) if lv == level]
                pert = masks[sel]
                u = _uncertainty(base, pert)
                rows.append({
                    "model": mk, "stem": stem, "ann_id": ann,
                    "patient": les.get("patient", ""),
                    "split": les.get("split", ""),
                    "class4": les.get("class4", ""),
                    "diagnosis": les.get("diagnosis_group", ""),
                    "level": level, "draws": len(sel),
                    "unc_iou": "%.6f" % u["unc_iou"],
                    "unc_entropy": "%.6f" % u["unc_entropy"],
                    "mask_agreement": "%.6f" % mask_agreement(pert),
                    "dice_base": "%.6f" % base_dice,
                    "score_base": "%.6f" % base_score,
                })

        if i % 100 == 0 or i == len(lesions):
            el = time.perf_counter() - started
            print("  [%4d/%4d] %s  %.0f s elapsed, %.0f s left"
                  % (i, len(lesions), stem, el, el / i * (len(lesions) - i)),
                  flush=True)

    if skipped:
        print("\n  skipped %d lesions whose image is not cached" % skipped)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("\nwrote %s  (%d rows)" % (out_path, len(rows)))
    return rows


def summarise(rows):
    print("\n%-8s %-6s %8s %8s %8s   %s"
          % ("model", "level", "unc_iou", "entropy", "agree", "corr with dice"))
    from scipy.stats import spearmanr
    for mk in sorted({r["model"] for r in rows}):
        for lv in sorted({r["level"] for r in rows}):
            sub = [r for r in rows if r["model"] == mk and r["level"] == lv]
            if not sub:
                continue
            u = [float(r["unc_iou"]) for r in sub]
            e = [float(r["unc_entropy"]) for r in sub]
            a = [float(r["mask_agreement"]) for r in sub]
            d = [float(r["dice_base"]) for r in sub]
            rho = spearmanr(u, d).correlation
            print("%-8s %-6s %8.4f %8.4f %8.4f   rho(unc_iou, dice) = %+.3f"
                  % (mk, lv, np.mean(u), np.mean(e), np.mean(a), rho))
    print("\nA negative rho is the result Role 3 wants: more disagreement"
          "\nunder perturbation goes with a worse mask.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["sam", "medsam", "both"], default="both")
    ap.add_argument("--n", type=int, default=None, help="omit for every lesion")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    ap.add_argument("--mask-size", choices=["work", "original", "model"],
                    default="work")
    ap.add_argument("--split", choices=["train", "test"], default=None)
    ap.add_argument("--include-excluded", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    models = ["sam", "medsam"] if args.model == "both" else [args.model]
    lesions = gt.load_lesions(limit=args.n, split=args.split,
                              include_excluded=args.include_excluded)
    print("models  : %s" % ", ".join(models))
    print("lesions : %d" % len(lesions))
    print("levels  : %s   draws: %d\n" % (args.levels, args.draws))

    out = Path(args.out) if args.out else OUT_DIR / "per_lesion_uncertainty.csv"
    rows = run(models, lesions, args.levels, args.draws, args.mask_size, out)
    if rows:
        summarise(rows)


if __name__ == "__main__":
    main()
