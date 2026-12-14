"""
Boundary metrics for the zero-shot box prompt (HD95 and NSD).

Why this exists
---------------
The project abstract promises "Dice and boundary-based metrics".
`src/oralseg/metrics.py` implements HD95 and Normalised Surface Dice with
a tolerance of 1% of the image diagonal, but no results file carried
those columns: the overlap runs only recorded Dice and IoU. This script
fills that gap for the primary condition - the annotation file's own box,
no jitter - so the headline table can report a boundary metric next to
Dice.

Dice is blind to the thing an annotator actually corrects. Two masks can
share a Dice of 0.80 while one tracks the lesion edge and the other
bulges a centimetre past it; HD95 separates them, and NSD says what
fraction of the predicted boundary sits within a tolerance an expert
would accept.

Everything is scored in the work frame (longest side 1024), the same
frame as every other number, using the group's own metrics module.

    python scripts/boundary_run.py --split test
    python scripts/boundary_run.py --split all
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import groundtruth as gt                                      # noqa: E402
from embeddings import CachedPredictor, MODEL_IDS, preprocess_shape  # noqa: E402
from oralseg import metrics as M                              # noqa: E402

OUT = PROJECT / "outputs" / "boundary"


@torch.no_grad()
def predict_work(predictor, model, row, device):
    emb, (h, w) = predictor.load(row["stem"])
    nh, nw = preprocess_shape(h, w)
    sx, sy = nw / w, nh / h
    x, y, bw, bh = row["bbox"]
    box = torch.tensor([[[x * sx, y * sy, (x + bw) * sx, (y + bh) * sy]]],
                       dtype=torch.float32, device=device)
    out = model(image_embeddings=emb, input_boxes=box, multimask_output=False)
    logits = out.pred_masks[:, 0, 0]
    up = F.interpolate(logits[:, None], (1024, 1024), mode="bilinear",
                       align_corners=False)[..., :nh, :nw]
    return (up[0, 0] > 0).cpu().numpy(), float(out.iou_scores[0, 0, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from transformers import SamModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    rows = gt.load_lesions(split=None if args.split == "all" else args.split)
    if args.limit:
        rows = rows[:args.limit]

    path = OUT / ("per_lesion_boundary_%s.csv" % args.split)
    fields = ["model", "instance_id", "stem", "ann_id", "patient", "split",
              "class4", "dice", "iou", "hd95", "hd95_norm", "nsd", "score"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()

        for key in ("sam", "medsam"):
            predictor = CachedPredictor(MODEL_IDS[key], device=device)
            model = SamModel.from_pretrained(MODEL_IDS[key]).to(device).eval()
            print("\n%s: %d lesions, work frame, NSD tolerance = 1%% of the diagonal"
                  % (key, len(rows)), flush=True)
            t0 = time.perf_counter()
            for i, r in enumerate(rows, 1):
                pred, score = predict_work(predictor, model, r, device)
                truth = gt.load_mask(r["stem"], r["ann_id"], frame="work")
                m = M.all_metrics(pred, truth)
                wr.writerow({"model": key, "instance_id": r["instance_id"],
                             "stem": r["stem"], "ann_id": r["ann_id"],
                             "patient": r["patient"], "split": r["split"],
                             "class4": r["class4"], "score": score, **m})
                if i % 100 == 0 or i == len(rows):
                    el = time.perf_counter() - t0
                    print("  %5d/%d  %.3f s/lesion  elapsed %.1f min  remaining ~%.1f min"
                          % (i, len(rows), el / i, el / 60,
                             el / i * (len(rows) - i) / 60), flush=True)
            del model
            torch.cuda.empty_cache()

    print("\n-> %s" % path)
    import pandas as pd
    df = pd.read_csv(path)
    print(df.groupby("model")[["dice", "iou", "hd95", "hd95_norm", "nsd"]]
            .agg(["mean", "median"]).round(4).to_string())


if __name__ == "__main__":
    main()
