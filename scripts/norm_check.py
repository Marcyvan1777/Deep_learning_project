#!/usr/bin/env python3
"""
Does MedSAM need its own preprocessing? (Project A, Role 2)

The problem
-----------
A model's input normalisation is fixed at training time and baked into
its weights. Feed it a different one and nothing errors - the numbers are
simply misread.

`wanglab/medsam-vit-base` ships a preprocessor_config.json byte-identical
to `facebook/sam-vit-base`, so through transformers MedSAM receives SAM's
ImageNet normalisation. But MedSAM's own inference code
(bowang-lab/MedSAM, MedSAM_Inference.py) does something else: it squashes
the image to exactly 1024x1024 and min-max scales it to [0, 1], with no
mean subtraction.

If the weights expect min-max and we hand them ImageNet values, MedSAM is
handicapped for a reason that has nothing to do with medical knowledge,
and the report's central comparison is void.

The test
--------
Run MedSAM against itself under three input pipelines, changing one thing
at a time:

                      pad (aspect kept)   squash to 1024x1024
    ImageNet mean/std   imagenet_pad        imagenet_squash
    min-max to [0,1]    minmax_pad          minmax_squash

`imagenet_pad` is what we do now. `minmax_squash` is MedSAM's actual
native pipeline. The other two cells exist so that a difference between
those can be attributed: MedSAM's pipeline changes both the geometry and
the normalisation at once, and without the off-diagonal cells there is no
way to say which one mattered.

SAM under imagenet_pad is included as a reference line.

Every configuration is scored against the same masks with the same box
prompts, so ground-truth quality cancels out. This is a within-model
comparison and does not depend on Student 1's work.

Usage
-----
    python scripts/norm_check.py
    python scripts/norm_check.py --n 300 --verify
"""

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from clicks import dice, iou, load_lesions, rasterise  # noqa: E402
from embeddings import MODEL_IDS, preprocess_shape  # noqa: E402

TARGET = 1024

# ImageNet statistics, in 0-255 units. These are the values in SAM's
# preprocessor_config.json, scaled up from the 0-1 form it stores.
IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

CONFIGS = ["imagenet_pad", "minmax_pad", "imagenet_squash",
           "minmax_squash"]


# --------------------------------------------------------------------------
def read_image(zf, stem):
    raw = zf.read("Images/" + stem + ".jpg")
    return ImageOps.exif_transpose(
        Image.open(io.BytesIO(raw))).convert("RGB")


def preprocess(image, config):
    """
    Turn a PIL image into a (1, 3, 1024, 1024) tensor under one pipeline.

    Returns (tensor, (resized_h, resized_w)). The resized shape is needed
    afterwards to crop the padding back off the predicted mask; for the
    squash pipeline there is no padding and it is (1024, 1024).
    """
    width, height = image.size

    if config.endswith("squash"):
        resized = image.resize((TARGET, TARGET), Image.BILINEAR)
        new_h = new_w = TARGET
    else:
        new_h, new_w = preprocess_shape(height, width, TARGET)
        resized = image.resize((new_w, new_h), Image.BILINEAR)

    arr = np.asarray(resized, dtype=np.float32)

    if config.startswith("imagenet"):
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    else:
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / max(hi - lo, 1e-8)

    # Pad bottom and right to a square, as SAM does. Padding happens after
    # normalisation, so the pad value is 0 in normalised units either way.
    if (new_h, new_w) != (TARGET, TARGET):
        arr = np.pad(arr, ((0, TARGET - new_h), (0, TARGET - new_w), (0, 0)))

    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor, (new_h, new_w)


def scale_box(box_xywh, height, width, resized):
    """Map one [x, y, w, h] into the resized frame as [x0, y0, x1, y1]."""
    new_h, new_w = resized
    sx, sy = new_w / width, new_h / height
    x, y, w, h = box_xywh
    return [x * sx, y * sy, (x + w) * sx, (y + h) * sy]


def upsample(low_res, resized, height, width):
    """
    Take the decoder's 256x256 output back to full image resolution.

    The 256 grid covers the whole padded 1024 square, so: scale it up to
    1024, crop away the padding, then resize to the photograph's size.
    Done by hand because the squash pipeline has no padding to crop and
    the processor's own post-processing assumes there is.
    """
    new_h, new_w = resized
    big = F.interpolate(low_res[None, None], (TARGET, TARGET),
                        mode="bilinear", align_corners=False)
    big = big[..., :new_h, :new_w]
    big = F.interpolate(big, (height, width),
                        mode="bilinear", align_corners=False)
    return (big[0, 0] > 0.0).numpy()


# --------------------------------------------------------------------------
def verify_against_processor(model_id, image):
    """
    Check the hand-built imagenet_pad pipeline matches SamProcessor.

    If it does not, a difference between configurations might just be my
    resize, not the normalisation. Worth 2 seconds to rule out.
    """
    from transformers import SamProcessor

    processor = SamProcessor.from_pretrained(model_id)
    reference = processor(image, return_tensors="pt")["pixel_values"]
    mine, _ = preprocess(image, "imagenet_pad")
    delta = (reference - mine).abs().max().item()
    print("hand-built vs SamProcessor : max abs difference %.5f" % delta)
    return delta


def run(model_id, lesions, configs, device):
    from transformers import SamModel

    model = SamModel.from_pretrained(model_id).to(device).eval()
    results = {c: {"dice": [], "iou": [], "score": []} for c in configs}

    with zipfile.ZipFile(PROJECT / "Images.zip") as zf:
        for i, lesion in enumerate(lesions, 1):
            image = read_image(zf, lesion["stem"])
            width, height = image.size
            truth = rasterise(lesion["segmentation"], height, width,
                              frame="original")
            if not truth.any():
                continue

            for config in configs:
                pixels, resized = preprocess(image, config)
                box = scale_box(lesion["bbox"], height, width, resized)
                boxes = torch.tensor([[box]], dtype=torch.float32).to(device)

                with torch.no_grad():
                    emb = model.get_image_embeddings(pixels.to(device))
                    out = model(input_boxes=boxes, image_embeddings=emb,
                                multimask_output=False)

                pred = upsample(out.pred_masks[0, 0, 0].cpu(),
                                resized, height, width)
                results[config]["dice"].append(dice(pred, truth))
                results[config]["iou"].append(iou(pred, truth))
                results[config]["score"].append(float(out.iou_scores[0, 0, 0]))

            if i % 25 == 0:
                print("  %3d/%d" % (i, len(lesions)), flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def paired_report(results, baseline="imagenet_pad"):
    """
    Compare each pipeline to the baseline, lesion by lesion.

    The same lesions go through every pipeline, so the measurements are
    paired and the comparison should use the per-lesion difference, not
    the gap between two averages. Dice varies far more from lesion to
    lesion than the effect being looked for, and comparing means throws
    away the pairing that cancels that variation out.
    """
    base = np.asarray(results[baseline]["dice"])
    n = len(base)
    print("\n  paired against %s, n = %d" % (baseline, n))
    print("  %-16s %8s %18s %8s" % ("pipeline", "mean d", "95% CI", "real?"))
    for config, r in results.items():
        if config == baseline:
            continue
        d = np.asarray(r["dice"]) - base
        se = d.std(ddof=1) / np.sqrt(n)
        lo, hi = d.mean() - 1.96 * se, d.mean() + 1.96 * se
        verdict = "better" if lo > 0 else ("worse" if hi < 0 else "no")
        print("  %-16s %+8.3f   [%+.3f, %+.3f] %8s"
              % (config, d.mean(), lo, hi, verdict))


def save_rows(path, model_name, lesions, results):
    """Per-lesion Dice for every pipeline, so the test can be redone."""
    import csv as _csv
    configs = list(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["model", "stem", "ann_id", "category"] + configs)
        for i in range(len(results[configs[0]]["dice"])):
            w.writerow([model_name, lesions[i]["stem"], lesions[i]["ann_id"],
                        lesions[i]["category"]]
                       + ["%.6f" % results[c]["dice"][i] for c in configs])


def report(name, results):
    print("\n%s" % name)
    print("  %-16s %7s %7s %7s" % ("pipeline", "Dice", "IoU", "selfIoU"))
    for config, r in results.items():
        if not r["dice"]:
            continue
        print("  %-16s %7.3f %7.3f %7.3f"
              % (config, np.mean(r["dice"]), np.mean(r["iou"]),
                 np.mean(r["score"])))


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verify", action="store_true",
                   help="check the hand-built pipeline matches SamProcessor")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    lesions = load_lesions(limit=args.n, seed=args.seed)
    print("lesions   : %d" % len(lesions))
    print("device    : %s" % args.device)
    print("ground truth is the stand-in polygon fill, but every pipeline")
    print("is scored against it identically, so it cancels out.\n")

    if args.verify:
        with zipfile.ZipFile(PROJECT / "Images.zip") as zf:
            image = read_image(zf, lesions[0]["stem"])
        verify_against_processor(MODEL_IDS["sam"], image)
        print()

    print("MedSAM, three input pipelines...")
    med = run(MODEL_IDS["medsam"], lesions, CONFIGS, args.device)

    print("SAM, reference line...")
    sam = run(MODEL_IDS["sam"], lesions, ["imagenet_pad"], args.device)

    report("MedSAM  (%s)" % MODEL_IDS["medsam"], med)
    paired_report(med)
    report("SAM     (%s)" % MODEL_IDS["sam"], sam)

    out = PROJECT / "outputs" / "norm_check" / "per_lesion_dice.csv"
    save_rows(out, "medsam", lesions, med)
    print("\nWrote %s" % out)

    best = max(med, key=lambda c: np.mean(med[c]["dice"]))
    d = (np.asarray(med[best]["dice"])
         - np.asarray(med["imagenet_pad"]["dice"]))
    se = d.std(ddof=1) / np.sqrt(len(d))
    lo, hi = d.mean() - 1.96 * se, d.mean() + 1.96 * se
    print("\nBest MedSAM pipeline: %s" % best)
    print("Dice gain over what we currently use: %+.3f  (95%% CI %+.3f..%+.3f)"
          % (d.mean(), lo, hi))
    # An effect whose confidence interval includes zero is not an effect.
    gap = d.mean() if lo > 0 else 0.0
    if gap < 0.01:
        print("-> the shipped config is fine; say so in one sentence and")
        print("   keep the single code path.")
    else:
        print("-> the shipped config costs MedSAM real accuracy. Use %s"
              % best)
        print("   and document it, or the comparison is unfair to MedSAM.")


if __name__ == "__main__":
    main()
