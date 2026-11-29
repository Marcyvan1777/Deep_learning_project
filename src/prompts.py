"""
Box prompt construction and perturbation (Project A, Role 2).

This is a shared module, not a script. Role 2 owns it; Student 3 imports
`jitter_box` to build the prompt-perturbation uncertainty score.

Box conventions
---------------
Two notations for the same rectangle, and they are easy to confuse:

    xywh   [x, y, width, height]    <- what Annotation(2).json stores
    xyxy   [x0, y0, x1, y1]         <- what transformers expects

Everything in this module takes and returns **xywh**, matching the JSON.
Convert at the last moment with `to_xyxy`.

Run it directly to see what the jitter levels look like:

    python src/prompts.py
"""

import random

__all__ = ["to_xyxy", "to_xywh", "clip_box", "jitter_box", "jitter_series"]


# --------------------------------------------------------------------------
# Conversions
# --------------------------------------------------------------------------
def to_xyxy(box):
    """[x, y, w, h]  ->  [x0, y0, x1, y1]"""
    x, y, w, h = box
    return [x, y, x + w, y + h]


def to_xywh(box):
    """[x0, y0, x1, y1]  ->  [x, y, w, h]"""
    x0, y0, x1, y1 = box
    return [x0, y0, x1 - x0, y1 - y0]


def clip_box(box, image_size, min_side=2.0):
    """
    Keep a box inside the image.

    A jittered box can wander off the edge of the photograph. SAM would
    still accept it, but the prompt would describe a region that is partly
    outside the picture, so clamp it back.

    `min_side` guarantees a non-degenerate rectangle: a zero-width box
    makes the model's behaviour undefined.
    """
    W, H = image_size
    x0, y0, x1, y1 = to_xyxy(box)

    x0 = min(max(x0, 0.0), W - min_side)
    y0 = min(max(y0, 0.0), H - min_side)
    x1 = max(min(x1, float(W)), x0 + min_side)
    y1 = max(min(y1, float(H)), y0 + min_side)

    return to_xywh([x0, y0, x1, y1])


# --------------------------------------------------------------------------
# Jitter
# --------------------------------------------------------------------------
def jitter_box(box, fraction, image_size, rng=None):
    """
    Randomly perturb a box to imitate a human-drawn rectangle.

    Each of the four edges moves independently by a random amount drawn
    uniformly from +/- `fraction` of the box's own size. Independent edges
    matter: moving the whole box as a block would only ever translate it,
    never make it too large or too small, and both of those are mistakes
    real people make.

    Scaling by the box's own size, rather than by a fixed pixel count,
    keeps the difficulty comparable across a 200 px lesion and a 3000 px
    one. A fixed 50 px wobble is catastrophic for the first and invisible
    for the second.

    Parameters
    ----------
    box         [x, y, w, h] in original image pixels
    fraction    0.0 = untouched, 0.10 = +/-10% per edge, 0.20 = +/-20%
    image_size  (width, height) of the EXIF-corrected image
    rng         a random.Random instance. Pass a seeded one for
                reproducible results - the report depends on it.

    Returns
    -------
    [x, y, w, h], clipped to the image.
    """
    if fraction < 0:
        raise ValueError("fraction must be >= 0, got %r" % fraction)

    x, y, w, h = box
    if fraction == 0:
        return clip_box([x, y, w, h], image_size)

    rng = rng or random
    x0, y0, x1, y1 = to_xyxy([x, y, w, h])

    # Each edge moves on its own, scaled by the dimension it belongs to.
    x0 += rng.uniform(-fraction, fraction) * w
    x1 += rng.uniform(-fraction, fraction) * w
    y0 += rng.uniform(-fraction, fraction) * h
    y1 += rng.uniform(-fraction, fraction) * h

    # An edge can cross over its opposite number; sorting repairs that.
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    return clip_box(to_xywh([x0, y0, x1, y1]), image_size)


def jitter_series(box, fraction, image_size, n, seed):
    """
    `n` independent perturbations of one box, reproducibly.

    The seed is derived per call, so the same (lesion, fraction, seed)
    always yields the same boxes - rerunning the experiment reproduces the
    numbers exactly.

    This is what Student 3's uncertainty score consumes: run all `n`
    through the decoder, then measure how much the resulting masks
    disagree with each other.
    """
    rng = random.Random(seed)
    return [jitter_box(box, fraction, image_size, rng) for _ in range(n)]


# --------------------------------------------------------------------------
# Visual check
# --------------------------------------------------------------------------
def _demo():
    """Draw the jitter levels on a real lesion so they can be eyeballed."""
    import csv
    import io
    import json
    import zipfile
    from pathlib import Path

    from PIL import Image, ImageDraw, ImageFont, ImageOps

    project = Path(__file__).resolve().parent.parent
    out_dir = project / "outputs" / "prompts"
    stem = "R-01-03"

    with open(project / "Annotation(2).json", encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {im["id"]: im["file_name"] for im in data["images"]}
    lesion = next(a for a in data["annotations"]
                  if a["category_id"] == 1
                  and id_to_name[a["image_id"]] == stem + ".jpg")

    with open(project / "Imagewise_Data(2).csv", encoding="utf-8-sig",
              newline="") as f:
        labels = {r["Image Name"]: (r["Category"], r["Clinical Diagnosis"])
                  for r in csv.DictReader(f)}

    with zipfile.ZipFile(project / "Images.zip") as zf:
        raw = zf.read("Images/" + stem + ".jpg")
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    size = img.size

    box = lesion["bbox"]
    seg = lesion["segmentation"]
    outline = list(zip(seg[0::2], seg[1::2]))

    print("%s  -  %s / %s" % (stem, *labels[stem]))
    print("image    : %d x %d" % size)
    print("true box : [%d, %d, %d, %d]\n" % tuple(box))

    panel_px = 700
    levels = [0.0, 0.10, 0.20]
    n_draws = 8

    # Crop generously: 20% jitter pushes boxes well outside the true one.
    pad = max(box[2], box[3]) * 0.45
    win = (int(max(0, box[0] - pad)), int(max(0, box[1] - pad)),
           int(min(size[0], box[0] + box[2] + pad)),
           int(min(size[1], box[1] + box[3] + pad)))

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    cells = []
    for fraction in levels:
        crop = img.crop(win)
        draw = ImageDraw.Draw(crop)
        scale = min(panel_px / crop.width, panel_px / crop.height)
        lw = max(2, int(3 / scale))

        # the expert's trace, for reference
        draw.line([(px - win[0], py - win[1]) for px, py in outline]
                  + [(outline[0][0] - win[0], outline[0][1] - win[1])],
                  fill=(80, 255, 120), width=lw)

        boxes = jitter_series(box, fraction, size, n_draws, seed=0)
        ious = []
        for b in boxes:
            bx0, by0, bx1, by1 = to_xyxy(b)
            draw.rectangle([bx0 - win[0], by0 - win[1],
                            bx1 - win[0], by1 - win[1]],
                           outline=(255, 170, 60), width=lw)
            ious.append(_box_iou(box, b))

        # the true box on top, in red
        tx0, ty0, tx1, ty1 = to_xyxy(box)
        draw.rectangle([tx0 - win[0], ty0 - win[1], tx1 - win[0], ty1 - win[1]],
                       outline=(255, 80, 80), width=lw + 1)

        crop = crop.resize((max(1, int(crop.width * scale)),
                            max(1, int(crop.height * scale))), Image.LANCZOS)
        cell = Image.new("RGB", (panel_px, panel_px + 30), (18, 18, 20))
        cell.paste(crop, ((panel_px - crop.width) // 2,
                          (panel_px - crop.height) // 2))
        mean_iou = sum(ious) / len(ious)
        ImageDraw.Draw(cell).text(
            (8, panel_px + 6),
            "jitter %3.0f%%   mean IoU vs true box %.2f" % (fraction * 100, mean_iou),
            fill=(235, 235, 235), font=font)
        cells.append(cell)

        print("jitter %3.0f%%  mean IoU %.3f  min %.3f" % (
            fraction * 100, mean_iou, min(ious)))
        for b in boxes[:3]:
            print("            [%6.0f, %6.0f, %6.0f, %6.0f]" % tuple(b))

    strip = Image.new("RGB", (panel_px * len(cells), panel_px + 30), (18, 18, 20))
    for i, c in enumerate(cells):
        strip.paste(c, (i * panel_px, 0))

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "jitter_levels.jpg"
    strip.save(path, quality=90)
    print("\nWrote %s" % path)
    print("  red = the true box,  orange = 8 jittered versions,"
          "  green = expert trace")


def _box_iou(a, b):
    """Overlap between two xywh boxes. Only used by the demo."""
    ax0, ay0, ax1, ay1 = to_xyxy(a)
    bx0, by0, bx1, by1 = to_xyxy(b)
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


if __name__ == "__main__":
    _demo()
