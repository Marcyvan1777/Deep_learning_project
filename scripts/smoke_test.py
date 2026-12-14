#!/usr/bin/env python3
"""
Smoke test for the oral lesion annotation pipeline (Project A, Role 2).

Purpose
-------
Prove that the annotation coordinates and the image pixels live in the same
coordinate frame, BEFORE any model is run. This is the cheapest possible
check and it catches the one error that silently corrupts ~5% of the dataset.

The EXIF trap
-------------
Phones often store photos in the sensor's orientation plus an EXIF tag saying
"rotate before displaying". Viewers obey the tag; PIL's Image.open() does not.
The experts traced these lesions on the *displayed* (rotated) image, so the
polygon coordinates describe the corrected view.

145 of the 3,000 images carry a rotation tag. For 139 of them the lesion
coordinates fall outside the raw, un-rotated picture. Nothing crashes - the
masks are simply in the wrong place.

Fix: ImageOps.exif_transpose(Image.open(path))

Usage
-----
    python scripts/smoke_test.py                      # default two images
    python scripts/smoke_test.py R-01-03 K-023-03     # specific images
"""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT / "Images.zip"
ANN_PATH = PROJECT / "Annotation(2).json"
CSV_PATH = PROJECT / "Imagewise_Data(2).csv"
OUT_DIR = PROJECT / "outputs" / "smoke_test"

# COCO category ids in this dataset
CAT_LESION = 1
CAT_ORAL_CAVITY = 2

# Default: one ordinary image, one image that carries an EXIF rotation tag.
DEFAULT_IMAGES = ["R-01-03", "K-023-03"]

# Colours
COL_BOX = (255, 80, 80)      # red   - the bbox, i.e. your box prompt
COL_POLY = (80, 255, 120)    # green - the expert's traced outline
COL_CAVITY = (90, 160, 255)  # blue  - oral cavity outline (NOT your target)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_annotations(path):
    """Return {file_name: [annotation, ...]} from the COCO-style JSON."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    id_to_name = {img["id"]: img["file_name"] for img in data["images"]}

    by_name = {}
    for ann in data["annotations"]:
        by_name.setdefault(id_to_name[ann["image_id"]], []).append(ann)
    return by_name


def load_labels(path):
    """Return {image_stem: (category, clinical_diagnosis)} from the CSV."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {
            row["Image Name"]: (row["Category"], row["Clinical Diagnosis"])
            for row in csv.DictReader(f)
        }


def read_image(zf, file_name, apply_exif):
    """
    Read one JPEG straight out of the zip, without extracting 5.9 GB.

    apply_exif=True  -> the corrected, displayed orientation (CORRECT)
    apply_exif=False -> the raw stored pixels (WRONG, shown for comparison)
    """
    raw = zf.read("Images/" + file_name)
    img = Image.open(io.BytesIO(raw))
    # Tag 274 = Orientation. Some files store 0, which is not a valid value;
    # treat it, and a missing tag, as 1 (upright).
    orientation = img.getexif().get(274) or 1
    if apply_exif:
        img = ImageOps.exif_transpose(img)
    return img.convert("RGB"), orientation


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw_overlay(img, annotations):
    """Draw bounding boxes and traced outlines onto a copy of the image."""
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)

    # Scale line thickness to the image: these photos are ~4000 px wide.
    width = max(3, img.width // 350)

    for ann in annotations:
        is_lesion = ann["category_id"] == CAT_LESION

        # The traced polygon. Stored FLAT as [x, y, x, y, ...] - this is not
        # standard COCO, which nests it as [[x, y, x, y, ...]].
        seg = ann["segmentation"]
        points = list(zip(seg[0::2], seg[1::2]))
        if len(points) >= 2:
            draw.line(
                points + [points[0]],  # close the loop
                fill=COL_POLY if is_lesion else COL_CAVITY,
                width=width,
            )

        # Only lesions get a box prompt. The oral cavity outline is not your
        # target and must be filtered out of every experiment.
        if is_lesion:
            x, y, w, h = ann["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline=COL_BOX, width=width)

    return canvas


def save(img, path, max_side=1400):
    """Downscale for easy viewing and write to disk."""
    out = img.copy()
    out.thumbnail((max_side, max_side))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, quality=90)
    return path


# --------------------------------------------------------------------------
# Report on one image
# --------------------------------------------------------------------------
def check_image(zf, stem, annotations_by_name, labels):
    file_name = stem + ".jpg"
    annotations = annotations_by_name.get(file_name)

    if annotations is None:
        print("  !! " + file_name + " is not in the annotation file")
        return

    lesions = [a for a in annotations if a["category_id"] == CAT_LESION]
    cavities = [a for a in annotations if a["category_id"] == CAT_ORAL_CAVITY]

    category, diagnosis = labels.get(stem, ("?", "?"))
    print("\n" + "=" * 68)
    print(file_name + "  -  " + category + " / " + diagnosis)
    print("=" * 68)
    print("  annotations : %d lesion(s), %d oral cavity" % (len(lesions), len(cavities)))

    if not lesions:
        print("  note        : no lesion here. Healthy images carry only the")
        print("                cavity outline, so they are your false-positive")
        print("                test set, not a segmentation target.")

    img, orientation = read_image(zf, file_name, apply_exif=True)
    raw_img, _ = read_image(zf, file_name, apply_exif=False)

    tag = "  (rotated)" if orientation != 1 else "  (upright)"
    print("  EXIF tag    : %d%s" % (orientation, tag))
    print("  raw size    : %d x %d" % (raw_img.width, raw_img.height))
    print("  corrected   : %d x %d" % (img.width, img.height))

    # Do the traced coordinates actually fit inside the picture?
    xs, ys = [], []
    for ann in annotations:
        seg = ann["segmentation"]
        xs += seg[0::2]
        ys += seg[1::2]

    fits_corrected = max(xs) <= img.width + 1 and max(ys) <= img.height + 1
    fits_raw = max(xs) <= raw_img.width + 1 and max(ys) <= raw_img.height + 1

    print("  coords max  : x=%d, y=%d" % (max(xs), max(ys)))
    print("  fits CORRECTED frame : %s" % ("YES" if fits_corrected else "NO"))
    print("  fits RAW frame       : %s" % ("YES" if fits_raw else "NO  <-- the bug"))

    out = save(draw_overlay(img, annotations), OUT_DIR / (stem + "_correct.jpg"))
    print("  wrote       : %s" % out)

    # The wrong way, rendered side by side - only when the frames differ.
    if orientation != 1:
        out_bad = save(draw_overlay(raw_img, annotations),
                       OUT_DIR / (stem + "_WRONG_no_exif.jpg"))
        print("  wrote       : %s" % out_bad)
        print("                ^ open this one too: same annotations, raw pixels.")
        print("                  This is what you get without exif_transpose.")


# --------------------------------------------------------------------------
def main():
    stems = sys.argv[1:] or DEFAULT_IMAGES

    for path in (ZIP_PATH, ANN_PATH, CSV_PATH):
        if not path.exists():
            sys.exit("Missing required file: %s" % path)

    annotations_by_name = load_annotations(ANN_PATH)
    labels = load_labels(CSV_PATH)

    print("Loaded annotations for %d images." % len(annotations_by_name))

    with zipfile.ZipFile(ZIP_PATH) as zf:
        for stem in stems:
            check_image(zf, stem, annotations_by_name, labels)

    print("\n" + "=" * 68)
    print("Now OPEN the images in %s" % OUT_DIR)
    print("""
  PASS  the red box sits on the lesion, the green outline traces it
  FAIL  the box is in a corner, off the image, or on the wrong thing

  Green = the expert's trace (your ground truth)
  Red   = the bbox (your box prompt, free in the JSON)
  Blue  = the oral cavity outline (category 2 - filter this out)
""")


if __name__ == "__main__":
    main()
