"""
Reading Student 1's ground truth (Project A, Role 2).

This module is the seam between Role 1 and Role 2. Everything Role 2 runs
is scored against masks Role 1 produced, and this is the only place that
knows where they live or what shape they arrive in.

What Role 1 delivers
--------------------
`scripts/prepare_data.py` (his) writes, under data/processed/:

    masks/<stem>__<ann_id>.png   one lesion, uint8, 0 or 255
    instances.csv                one row per kept lesion
    instances_flagged.csv        the same rows plus an `exclude` column,
                                 written later by his notebook's QA pass

The mask key is `<stem>__<ann_id>`, which is exactly the pair Role 2
already carries in every results row, so no translation table is needed.

The frame
---------
His masks are at SAM's working resolution: longest side 1024, aspect
ratio kept, no padding. For a 4608x3456 photograph that is 768x1024.

That is the same grid `embeddings.preprocess_shape` produces, which is
why `predict(mask_size="work")` and these files compare directly with no
resampling on either side. Scoring in any other frame means stretching
one of them, so "work" is the default here and everywhere else.

Why this replaced rasterise()
-----------------------------
`clicks.rasterise` filled the polygon locally so Role 2 could be
developed before Role 1 finished.

The two agree exactly. Measured over 40 lesions in the work frame: Dice
1.0000 on every one, identical pixel counts, and SAM scores the same
against either to within 0.0000. His rasteriser passes `outline=1,
fill=1` and the stand-in passed `fill=1` alone, but PIL already draws the
outline when filling, so that argument changes nothing. Both also draw
directly at 1024 rather than shrinking a full-resolution mask, which is
what keeps the edges smooth enough for HD95 and NSD.

So nothing developed against the stand-in needs revisiting. His files are
still the ones that go in the report: they are the group's single source
of ground truth, they carry his QA flags, and they cost nothing to read.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings import preprocess_shape, TARGET  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT / "data" / "processed"
MASK_DIR = PROCESSED / "masks"

FLAGGED_CSV = PROCESSED / "instances_flagged.csv"
INSTANCES_CSV = PROCESSED / "instances.csv"


def mask_path(stem, ann_id):
    return MASK_DIR / ("%s__%s.png" % (stem, ann_id))


def load_mask(stem, ann_id, frame="work", size=None):
    """
    One lesion's ground truth as a boolean array.

    frame="work"
        exactly the file, (new_h, new_w) with longest side 1024. Nothing
        is resampled. This is what `predict(mask_size="work")` returns.

    frame="model"
        the 256x256 padded square the decoder emits. The photograph
        occupies the top-left (new_h/4, new_w/4) of it, so the mask is
        shrunk by 4 and the rest left as background - the inverse of what
        the model does on the way out. Cheap enough for the click loop,
        which runs a distance transform on every step.

    frame="original"
        full photograph size, which requires `size=(height, width)`
        because the file no longer carries it. Interpolates his mask back
        up by as much as 4.5x per axis, so it is for figures, not scores.
    """
    from PIL import Image

    path = mask_path(stem, ann_id)
    if not path.exists():
        raise FileNotFoundError(
            "No mask for %s__%s. Generate them with:\n"
            "    python scripts/prepare_data.py --coco \"Annotation(2).json\" "
            "--imagewise \"Imagewise_Data(2).csv\" "
            "--patientwise \"Patientwise_Data.csv\" --images Images/Images"
            % (stem, ann_id))

    img = Image.open(path)
    if frame == "work":
        return np.array(img) > 127

    if frame == "model":
        work_w, work_h = img.size
        small = img.resize((max(1, round(work_w / 4)), max(1, round(work_h / 4))),
                           Image.BILINEAR)
        out = np.zeros((TARGET // 4, TARGET // 4), dtype=bool)
        arr = np.array(small) > 127
        out[:arr.shape[0], :arr.shape[1]] = arr
        return out

    if frame == "original":
        if size is None:
            raise ValueError(
                "frame='original' needs size=(height, width): the mask file "
                "is stored at working resolution and does not carry the "
                "photograph's size")
        height, width = size
        return np.array(img.resize((width, height), Image.BILINEAR)) > 127

    raise ValueError("frame must be 'work', 'model' or 'original', got %r"
                     % frame)


def load_instances(limit=None, split=None, include_excluded=False, seed=0):
    """
    Student 1's lesion list, as dicts with stem, ann_id, patient and labels.

    Prefers instances_flagged.csv, which his QA pass writes with an
    `exclude` column marking label conflicts and polygons that trace the
    whole mouth rather than a lesion. He confirmed that filtered file is
    the set the group reports on, so excluded rows are dropped unless
    `include_excluded` is set. Falls back to instances.csv, which is the
    same list before QA, and says so.

    `split` filters to "train" or "test". Role 2 trains nothing, so the
    column is carried through rather than applied by default - but the
    reported numbers must come from the same subset everyone else uses.

    Shuffled before truncating, so a small `limit` is not all one clinic.
    """
    path = FLAGGED_CSV if FLAGGED_CSV.exists() else INSTANCES_CSV
    if not path.exists():
        raise FileNotFoundError(
            "Neither %s nor %s exists. Run scripts/prepare_data.py first."
            % (FLAGGED_CSV.name, INSTANCES_CSV.name))
    if path is INSTANCES_CSV:
        print("note: using %s; %s does not exist yet, so the QA exclusions "
              "have not been applied." % (INSTANCES_CSV.name, FLAGGED_CSV.name))

    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    out = []
    for r in rows:
        if (not include_excluded
                and str(r.get("exclude", "")).strip().lower() in ("true", "1")):
            continue
        if split is not None and r.get("split") != split:
            continue
        stem, ann_id = r["instance_id"].split("__")
        out.append({
            "stem": stem,
            "ann_id": ann_id,
            "instance_id": r["instance_id"],
            "patient": r.get("patient_id", ""),
            "split": r.get("split", ""),
            "class4": r.get("class4", ""),
            "diagnosis": r.get("diagnosis", ""),
            "diagnosis_group": r.get("diagnosis_group", ""),
        })

    np.random.RandomState(seed).shuffle(out)
    return out[:limit] if limit is not None else out


def load_lesions(limit=None, split=None, include_excluded=False, seed=0):
    """
    Student 1's lesion list with the box prompt attached.

    His instances file says WHICH lesions to score and carries the
    patient, split and class. It does not carry a box, because a box is
    not his deliverable: Role 2's prompt is the `bbox` field from the
    annotation JSON, in the photograph's own pixels, which is the frame
    `predict` rescales from. So the two are joined on the annotation id.

    Lesions whose annotation id is missing from the JSON are dropped and
    counted, rather than silently skipped.
    """
    import json

    with open(PROJECT / "Annotation(2).json", encoding="utf-8") as f:
        data = json.load(f)
    boxes = {str(a["id"]): a["bbox"] for a in data["annotations"]}

    rows = load_instances(split=split, include_excluded=include_excluded,
                          seed=seed)
    out, missing = [], 0
    for r in rows:
        box = boxes.get(str(r["ann_id"]))
        if box is None:
            missing += 1
            continue
        out.append(dict(r, bbox=box))
    if missing:
        print("warning: %d lesions had no bbox in the annotation file"
              % missing)
    return out[:limit] if limit is not None else out


def _check():
    """Confirm the masks on disk line up with the frames predict returns."""
    from embeddings import CachedPredictor, MODEL_IDS

    paths = sorted(MASK_DIR.glob("*.png"))
    if not paths:
        print("No masks yet. Run scripts/prepare_data.py first.")
        return False

    p = CachedPredictor(MODEL_IDS["sam"])
    checked = ok = 0
    print("%-16s %-12s %-12s %-12s" % ("instance", "file", "predict(work)",
                                       "agree"))
    for path in paths:
        stem, ann_id = path.stem.split("__")
        if not p.has(stem):
            continue
        _, (height, width) = p.load(stem)
        truth = load_mask(stem, ann_id, frame="work")
        want = preprocess_shape(height, width)
        model = load_mask(stem, ann_id, frame="model")
        good = truth.shape == want and model.shape == (256, 256)
        checked += 1
        ok += good
        if checked <= 5:
            print("%-16s %-12s %-12s %-12s"
                  % (path.stem, "%dx%d" % truth.shape, "%dx%d" % want,
                     "yes" if good else "NO"))
        if checked >= 300:
            break
    print("\n%d of %d masks match the frame predict returns" % (ok, checked))
    return ok == checked and checked > 0


if __name__ == "__main__":
    sys.exit(0 if _check() else 1)
