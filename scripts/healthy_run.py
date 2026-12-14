"""
Does the model invent a lesion where there is none? (Project A, Role 2)

Why this exists
---------------
729 of the 3,000 photographs carry no lesion polygon at all - the
"Healthy" class. Every other experiment ignores them, so nothing else in
this project measures a false positive. For an annotation tool that
matters: a model that outlines something confidently in a healthy mouth
wastes the clinician's time on every such image.

The difficulty, and why area alone cannot answer it
---------------------------------------------------
SAM and MedSAM are promptable segmenters. They have no "nothing here"
output: given a box they always return a mask. So "it produced a mask"
is not evidence of anything, and neither is the mask's raw area - a big
box yields a big mask whatever is inside it.

Two things are therefore needed, and both are the point of this script.

1. A MATCHED prompt. Healthy images have no lesion box, so one has to be
   invented. Each box is drawn with the same area RELATIVE TO THE ORAL
   CAVITY as a real lesion box, and the same aspect ratio, then placed at
   random inside that image's own cavity outline.

   Cavity-relative, not image-relative. The first version of this script
   matched on image fraction and the control failed: the healthy
   photographs are framed differently (1800x4000 against 4608x3456), so
   the mouth fills a different share of the frame, and the sampled boxes
   came out at 0.22 of the cavity against 0.31 for the real lesion boxes.
   Any difference between groups would then have been partly a difference
   in box size. The QA table this script prints exists to catch exactly
   that - check it before reading the result.

2. A CONTROL. Three groups are run:

       healthy_random  a matched box in a mouth with no lesion
       lesion_random   a matched box on a lesion image, placed AWAY from
                       the lesion (box IoU < 0.1 with the true one)
       lesion_true     the real lesion box

   lesion_true is the ceiling: what the model does when correctly aimed.
   lesion_random separates "prompted at an arbitrary spot" from "healthy
   patient" - without it, any difference could be either.

What it writes
--------------
One row per prediction: the box, the mask's area as a FRACTION of the
box, its area as a fraction of the cavity, and the model's self-reported
IoU. The result is the gap between the groups, never a number from one
group alone.

A caveat for whoever writes this up: "healthy" means no lesion was
annotated, not that the mucosa is blank. Teeth, tongue and gums are still
there, and a coherent mask of the tongue when prompted on the tongue is
the model working, not hallucinating.
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import groundtruth as gt                                    # noqa: E402
from embeddings import (CachedPredictor, MODEL_IDS, build,   # noqa: E402
                        preprocess_shape)
from prompts import to_xyxy                                  # noqa: E402

ANN = PROJECT / "Annotation(2).json"
LABELS = PROJECT / "Imagewise_Data(2).csv"
OUT_DIR = PROJECT / "outputs" / "healthy"
FIELDS = ["model", "group", "stem", "draw", "box_x", "box_y", "box_w",
          "box_h", "box_frac_cavity", "mask_px", "fill_of_box",
          "frac_of_cavity", "score"]


def load_index():
    """Healthy stems, and every image's oral-cavity box, from the COCO file."""
    ann = json.load(open(ANN, encoding="utf-8"))
    id2stem = {im["id"]: im["file_name"][:-4] for im in ann["images"]}
    cavity, lesion_boxes = {}, {}
    for a in ann["annotations"]:
        stem = id2stem[a["image_id"]]
        if a["category_id"] == 2:
            cavity[stem] = a["bbox"]
        elif a["category_id"] == 1:
            lesion_boxes.setdefault(stem, []).append(a["bbox"])
    labels = {r["Image Name"]: r["Category"]
              for r in csv.DictReader(open(LABELS, encoding="utf-8-sig"))}
    healthy = sorted(s for s, c in labels.items()
                     if c == "Healthy" and s not in lesion_boxes)
    return healthy, cavity, lesion_boxes


def box_shape_pool(lesions, cavity):
    """Every real lesion box as (area relative to its CAVITY, aspect ratio).

    Sampling the quantity the groups are compared on makes them match by
    construction. See the module docstring for why image-relative failed.
    """
    pool = []
    for l in lesions:
        cav = cavity.get(l["stem"])
        if not cav or cav[2] <= 0 or cav[3] <= 0:
            continue
        w, h = float(l["bbox"][2]), float(l["bbox"][3])
        if w <= 0 or h <= 0:
            continue
        pool.append((w * h / (cav[2] * cav[3]), w / h))
    return pool


def draw_box(pool, cavity, rng, avoid=None, tries=30):
    """A box with a real lesion's cavity-relative area, placed in the cavity.

    `avoid` is the true lesion box: a draw overlapping it by more than
    IoU 0.1 is rejected, so the lesion_random group really is aimed away
    from the lesion.
    """
    cx, cy, cw, ch = cavity
    cav_area = max(1.0, cw * ch)
    box = [cx, cy, max(8.0, cw / 4), max(8.0, ch / 4)]
    for _ in range(tries):
        area_frac, aspect = rng.choice(pool)
        target = max(64.0, min(area_frac, 1.0) * cav_area)
        aspect = aspect if aspect > 0 else 1.0
        bw = (target * aspect) ** 0.5
        bh = bw / aspect
        bw, bh = min(max(8.0, bw), cw), min(max(8.0, bh), ch)
        x = rng.uniform(cx, max(cx, cx + cw - bw))
        y = rng.uniform(cy, max(cy, cy + ch - bh))
        box = [x, y, bw, bh]
        if avoid is None:
            return box
        ax0, ay0, ax1, ay1 = to_xyxy(avoid)
        bx0, by0, bx1, by1 = to_xyxy(box)
        ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        iy = max(0.0, min(ay1, by1) - max(ay0, by0))
        inter = ix * iy
        union = avoid[2] * avoid[3] + bw * bh - inter
        if union <= 0 or inter / union < 0.1:
            return box
    return box


def measure(predictor, stem, boxes, cavity, group, model_key, rows):
    masks, scores = predictor.predict(stem, boxes_xywh=boxes, mask_size="work")
    _, (height, width) = predictor.load(stem)
    sh, sw = preprocess_shape(height, width)
    scale_x, scale_y = sw / float(width), sh / float(height)
    cav_px = max(1.0, cavity[2] * scale_x * cavity[3] * scale_y)
    for d, (box, mask, sc) in enumerate(zip(boxes, masks, scores)):
        box_px = max(1.0, box[2] * scale_x * box[3] * scale_y)
        px = int(np.count_nonzero(mask))
        rows.append({
            "model": model_key, "group": group, "stem": stem, "draw": d,
            "box_x": "%.1f" % box[0], "box_y": "%.1f" % box[1],
            "box_w": "%.1f" % box[2], "box_h": "%.1f" % box[3],
            "box_frac_cavity": "%.5f" % (box_px / cav_px),
            "mask_px": px,
            "fill_of_box": "%.5f" % (px / box_px),
            "frac_of_cavity": "%.5f" % (px / cav_px),
            "score": "%.5f" % float(sc),
        })


def qa_and_summary(rows, models):
    groups = ("lesion_true", "lesion_random", "healthy_random")
    print("\nQA - are the boxes comparable across groups?")
    print("  %-16s %14s" % ("group", "box / cavity"))
    for g in groups:
        sub = [r for r in rows if r["model"] == models[0] and r["group"] == g]
        if sub:
            print("  %-16s %14.4f"
                  % (g, np.mean([float(r["box_frac_cavity"]) for r in sub])))
    print("  These must be close, or any difference below is partly a"
          "\n  difference in box size rather than in what was prompted.")

    print("\n%-8s %-16s %6s %12s %12s %8s"
          % ("model", "group", "n", "fill_of_box", "frac_cavity", "score"))
    for mk in models:
        for g in groups:
            sub = [r for r in rows if r["model"] == mk and r["group"] == g]
            if not sub:
                continue
            print("%-8s %-16s %6d %12.4f %12.4f %8.4f"
                  % (mk, g, len(sub),
                     np.mean([float(r["fill_of_box"]) for r in sub]),
                     np.mean([float(r["frac_of_cavity"]) for r in sub]),
                     np.mean([float(r["score"]) for r in sub])))
    print("\nThe result is the GAP between lesion_true and the other two,"
          "\nnot any single number. A model that cannot tell them apart"
          "\nwill outline something confidently wherever it is pointed.")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["sam", "medsam", "both"], default="both")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n", type=int, default=None,
                    help="healthy images; omit for all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-encode", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    models = ["sam", "medsam"] if args.model == "both" else [args.model]
    healthy, cavity, lesion_boxes = load_index()
    if args.n:
        healthy = healthy[:args.n]
    lesions = gt.load_lesions()
    pool = box_shape_pool(lesions, cavity)
    if not pool:
        sys.exit("No box shapes available - no cavity outlines found.")

    rng = random.Random(args.seed)
    by_stem = {}
    for l in lesions:
        by_stem.setdefault(l["stem"], l)
    control_stems = sorted(by_stem)
    rng.shuffle(control_stems)
    control_stems = control_stems[:len(healthy)]

    print("healthy images : %d" % len(healthy), flush=True)
    print("control images : %d (lesion-bearing)" % len(control_stems))
    print("box shapes drawn from %d real lesion boxes" % len(pool))
    print("draws per image: %d\n" % args.draws, flush=True)

    if not args.skip_encode:
        for mk in models:
            print("--- encoding healthy images for %s" % mk, flush=True)
            build(mk, stems=healthy)

    rows = []
    for mk in models:
        p = CachedPredictor(MODEL_IDS[mk])
        started = time.perf_counter()
        for i, stem in enumerate(healthy, 1):
            if not p.has(stem) or stem not in cavity:
                continue
            boxes = [draw_box(pool, cavity[stem], rng)
                     for _ in range(args.draws)]
            measure(p, stem, boxes, cavity[stem], "healthy_random", mk, rows)
            if i % 200 == 0:
                print("  %s healthy [%4d/%4d] %.0f s"
                      % (mk, i, len(healthy), time.perf_counter() - started),
                      flush=True)
        for i, stem in enumerate(control_stems, 1):
            if not p.has(stem) or stem not in cavity:
                continue
            les = by_stem[stem]
            measure(p, stem, [les["bbox"]], cavity[stem], "lesion_true", mk, rows)
            boxes = [draw_box(pool, cavity[stem], rng, avoid=les["bbox"])
                     for _ in range(args.draws)]
            measure(p, stem, boxes, cavity[stem], "lesion_random", mk, rows)
            if i % 200 == 0:
                print("  %s control [%4d/%4d] %.0f s"
                      % (mk, i, len(control_stems),
                         time.perf_counter() - started), flush=True)

    out = Path(args.out) if args.out else OUT_DIR / "per_prompt.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("\nwrote %s  (%d rows)" % (out, len(rows)))
    qa_and_summary(rows, models)


if __name__ == "__main__":
    main()
