#!/usr/bin/env python3
"""
Contact sheet of box prompts (Project A, Role 2).

Why this exists
---------------
The smoke test proved the coordinate frame is right on two images. This
looks at thirty at a time, because the question now is different:

    not "is the box in the right place?"  (proven: bbox matches the
        polygon extents exactly on all 3,358 lesions)
    but "is the box a GOOD PROMPT for this lesion?"

A box can be geometrically exact and still be a weak prompt. If the lesion
is a diagonal sliver or a crescent, the rectangle around it is mostly
healthy tissue, and SAM is being told "it is in here" while you point
largely at the wrong thing. 164 lesions fill less than 30% of their own
box. Those are your predicted failure cases - find them before you run
20,000 inferences, not after.

Division of labour: Student 1 verifies the mask (the answer key).
Role 2 verifies the prompt (the box). This script is the second one.

Usage
-----
    python scripts/contact_sheet.py                   # 30 random lesions
    python scripts/contact_sheet.py --mode slivers    # worst box/polygon fit
    python scripts/contact_sheet.py --mode tiny       # smallest lesions
    python scripts/contact_sheet.py --mode fewpoints  # crudest tracings
    python scripts/contact_sheet.py --mode huge       # lesions over half the photo
    python scripts/contact_sheet.py --mode random --n 48 --category OCA
"""

import argparse
import csv
import io
import json
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT / "Images.zip"
ANN_PATH = PROJECT / "Annotation(2).json"
CSV_PATH = PROJECT / "Imagewise_Data(2).csv"
OUT_DIR = PROJECT / "outputs" / "contact_sheets"

CAT_LESION = 1

CELL = 420          # pixel size of each thumbnail
COLS = 6            # cells per row
LABEL_H = 34        # label strip under each cell

COL_BOX = (255, 80, 80)     # red   - the box prompt
COL_POLY = (80, 255, 120)   # green - the expert's trace
COL_BG = (18, 18, 20)
COL_TEXT = (235, 235, 235)
COL_WARN = (255, 190, 70)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def polygon_area(seg):
    """Shoelace area of a flat [x, y, x, y, ...] polygon."""
    xs, ys = seg[0::2], seg[1::2]
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i]
                   for i in range(n))) / 2.0


def box_fill(ann):
    """
    Fraction of the bounding box actually covered by the lesion.

    1.00 = the lesion is a perfect rectangle (box is an ideal prompt)
    0.50 = half the box is healthy tissue
    0.15 = a thin diagonal sliver (box is a poor prompt)
    """
    _, _, w, h = ann["bbox"]
    if w * h <= 0:
        return 0.0
    return polygon_area(ann["segmentation"]) / (w * h)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_data():
    with open(ANN_PATH, encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {img["id"]: img["file_name"] for img in data["images"]}

    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        labels = {r["Image Name"]: (r["Category"], r["Clinical Diagnosis"])
                  for r in csv.DictReader(f)}

    lesions = []
    for ann in data["annotations"]:
        if ann["category_id"] != CAT_LESION:
            continue
        name = id_to_name[ann["image_id"]]
        category, diagnosis = labels.get(name[:-4], ("?", "?"))
        lesions.append({
            "ann": ann,
            "file_name": name,
            "stem": name[:-4],
            "category": category,
            "diagnosis": diagnosis,
            "fill": box_fill(ann),
            "points": len(ann["segmentation"]) // 2,
            "area": polygon_area(ann["segmentation"]),
        })
    return lesions


def read_image(zf, file_name):
    """EXIF-corrected image, read straight from the zip."""
    raw = zf.read("Images/" + file_name)
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------
def select(lesions, mode, n, category, seed):
    pool = lesions
    if category:
        pool = [l for l in pool if l["category"].upper() == category.upper()]
    if not pool:
        sys.exit("No lesions matched category=%s" % category)

    if mode == "random":
        random.Random(seed).shuffle(pool)
        return pool[:n]
    if mode == "slivers":      # worst box-to-lesion fit
        return sorted(pool, key=lambda l: l["fill"])[:n]
    if mode == "tiny":         # smallest lesions by true area
        return sorted(pool, key=lambda l: l["area"])[:n]
    if mode == "fewpoints":    # crudest tracings
        return sorted(pool, key=lambda l: l["points"])[:n]
    if mode == "huge":         # lesions dominating the photo
        return sorted(pool, key=lambda l: -l["area"])[:n]
    sys.exit("Unknown mode: %s" % mode)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_cell(img, lesion, font):
    """Crop around the lesion, draw its box and trace, add a caption."""
    ann = lesion["ann"]
    _, _, w, h = ann["bbox"]

    # Crop with 60% context around the box so you can judge the surroundings.
    pad = max(w, h) * 0.6
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(img.width, x + w + pad), min(img.height, y + h + pad)

    crop = img.crop((int(left), int(top), int(right), int(bottom)))
    scale = min(CELL / crop.width, CELL / crop.height)

    draw = ImageDraw.Draw(crop)
    line_w = max(2, int(3 / scale))

    seg = ann["segmentation"]
    pts = [(px - left, py - top) for px, py in zip(seg[0::2], seg[1::2])]
    if len(pts) >= 2:
        draw.line(pts + [pts[0]], fill=COL_POLY, width=line_w)
    draw.rectangle([x - left, y - top, x + w - left, y + h - top],
                   outline=COL_BOX, width=line_w)

    crop = crop.resize((max(1, int(crop.width * scale)),
                        max(1, int(crop.height * scale))), Image.LANCZOS)

    # Mount onto a fixed-size cell with a caption strip underneath.
    cell = Image.new("RGB", (CELL, CELL + LABEL_H), COL_BG)
    cell.paste(crop, ((CELL - crop.width) // 2, (CELL - crop.height) // 2))

    d = ImageDraw.Draw(cell)
    fill_pct = lesion["fill"] * 100
    d.text((6, CELL + 2),
           "%s  %s" % (lesion["stem"], lesion["category"]),
           fill=COL_TEXT, font=font)
    d.text((6, CELL + 17),
           "fill %.0f%%   %d pts   %s" % (fill_pct, lesion["points"],
                                          lesion["diagnosis"][:26]),
           fill=COL_WARN if fill_pct < 30 else COL_TEXT, font=font)
    return cell


def build_sheet(lesions, title):
    font = get_font(13)
    rows = (len(lesions) + COLS - 1) // COLS
    header = 46

    sheet = Image.new("RGB", (COLS * CELL, header + rows * (CELL + LABEL_H)), COL_BG)
    ImageDraw.Draw(sheet).text((10, 14), title, fill=COL_TEXT, font=get_font(20))

    with zipfile.ZipFile(ZIP_PATH) as zf:
        cache = {}
        for i, lesion in enumerate(lesions):
            name = lesion["file_name"]
            if name not in cache:
                cache = {name: read_image(zf, name)}  # one image at a time
            cell = render_cell(cache[name], lesion, font)
            sheet.paste(cell, ((i % COLS) * CELL,
                               header + (i // COLS) * (CELL + LABEL_H)))
            print("  [%2d/%2d] %s  fill=%.0f%%  %d pts"
                  % (i + 1, len(lesions), lesion["stem"],
                     lesion["fill"] * 100, lesion["points"]))
    return sheet


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="random",
                   choices=["random", "slivers", "tiny", "fewpoints", "huge"])
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--category", default=None,
                   help="Healthy | Benign | OPMD | OCA")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    for path in (ZIP_PATH, ANN_PATH, CSV_PATH):
        if not path.exists():
            sys.exit("Missing required file: %s" % path)

    lesions = load_data()
    print("%d lesion annotations loaded." % len(lesions))

    chosen = select(lesions, args.mode, args.n, args.category, args.seed)
    title = "mode=%s  n=%d%s   red = box prompt,  green = expert trace" % (
        args.mode, len(chosen),
        ("  category=" + args.category) if args.category else "")

    print("Rendering %d cells (%s)..." % (len(chosen), args.mode))
    sheet = build_sheet(chosen, title)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = ("_" + args.category.lower()) if args.category else ""
    out = OUT_DIR / ("sheet_%s%s.jpg" % (args.mode, suffix))
    sheet.save(out, quality=88)

    median_fill = sorted(l["fill"] for l in chosen)[len(chosen) // 2] * 100
    print("\nWrote %s" % out)
    print("Median box fill in this sheet: %.0f%%" % median_fill)
    print("""
  Read the 'fill' number under each cell: how much of the red box is
  actually lesion. Low fill (shown in amber) means the box is a weak
  prompt - SAM is told 'it is in here' while most of 'here' is healthy
  tissue. Expect those to be your worst box-prompt scores.
""")


if __name__ == "__main__":
    main()
