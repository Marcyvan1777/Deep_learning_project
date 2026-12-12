"""Data preparation: COCO polygons -> binary lesion masks, class mapping, patient-level split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFile, ImageOps

from . import config as C


# ----------------------------------------------------------------------------- COCO
def load_coco(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            raise ValueError(f"{path} is not a COCO file: missing '{key}'")
    return coco


def lesion_category_ids(coco: dict) -> dict[int, str]:
    """Categories that are lesions (everything except the oral-cavity outline)."""
    out = {}
    for cat in coco["categories"]:
        name = cat["name"].lower()
        if not any(k in name for k in C.NON_LESION_CATEGORY_KEYWORDS):
            out[cat["id"]] = cat["name"]
    return out


def polygons(segmentation) -> list[list[float]]:
    """COCO polygons as a list of flat [x0, y0, x1, y1, ...] lists.

    Standard COCO stores a list of polygons; the Sri Lankan export stores ONE flat list of numbers per
    annotation. Both are accepted.
    """
    if not segmentation:
        return []
    if isinstance(segmentation[0], (int, float)):
        return [list(segmentation)]
    return [list(p) for p in segmentation]


def polygon_extent(anns: list[dict]) -> tuple[float, float]:
    """Largest x and y over all polygons of an image (used to infer the annotated orientation)."""
    mx = my = 0.0
    for a in anns:
        for p in polygons(a["segmentation"]):
            mx, my = max(mx, max(p[0::2])), max(my, max(p[1::2]))
    return mx, my


def annotated_size(path: Path, anns: list[dict], tol: float = 1.01) -> tuple[int, int]:
    """(width, height) of the image as the annotator saw it, for COCO files without width/height.

    The annotation tool displayed photos EXIF-rotated: in all 138 images where it can be decided
    (EXIF 90-degree rotation and polygons that fit only one orientation), the polygons fit the rotated
    image. So use the EXIF-rotated size, unless the polygons only fit the raw size.
    """
    im = Image.open(path)
    raw = im.size
    rot = ImageOps.exif_transpose(im).size if im.getexif().get(0x0112, 1) in (5, 6, 7, 8) else raw
    mx, my = polygon_extent(anns)
    fits = lambda wh: mx <= wh[0] * tol and my <= wh[1] * tol  # noqa: E731
    if fits(rot) or not fits(raw):
        return rot
    return raw


def rasterize(segmentation, height: int, width: int, out_hw: tuple[int, int] | None = None) -> np.ndarray:
    """COCO polygon list (or RLE) -> bool mask.

    out_hw=(h, w): draw the polygon directly at that resolution by scaling its vertices. This gives
    smooth edges, unlike drawing at full resolution (up to 4608 px) and then shrinking the mask with
    nearest-neighbour, which leaves staircase edges that distort boundary metrics (HD95, NSD).
    """
    oh, ow = out_hw if out_hw else (height, width)
    if isinstance(segmentation, list):
        sx, sy = ow / width, oh / height
        img = Image.new("L", (ow, oh), 0)
        draw = ImageDraw.Draw(img)
        for poly in polygons(segmentation):
            if len(poly) >= 6:
                draw.polygon([(poly[i] * sx, poly[i + 1] * sy) for i in range(0, len(poly), 2)], outline=1, fill=1)
        return np.array(img, dtype=bool)
    # RLE
    from pycocotools import mask as mask_utils  # only needed if the file uses RLE

    rle = segmentation
    if isinstance(rle.get("counts"), list):
        rle = mask_utils.frPyObjects(rle, height, width)
    m = mask_utils.decode(rle).astype(bool)
    if out_hw:
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((ow, oh), Image.BILINEAR)) > 127
    return m


def polygon_qa(segmentation) -> dict:
    """Annotation quality check for one COCO polygon annotation.

    n_parts    : number of separate polygons in the annotation
    n_vertices : total vertex count (very low = coarse annotation)
    shoelace_px: geometric area from the vertices, used with the rasterised pixel count to flag
                 self-intersecting polygons (a figure-8 polygon has a much smaller signed area).
    """
    if not isinstance(segmentation, list):
        return {"n_parts": np.nan, "n_vertices": np.nan, "shoelace_px": np.nan}
    area, nv = 0.0, 0
    segmentation = polygons(segmentation)
    for poly in segmentation:
        if len(poly) < 6:
            continue
        x, y = np.asarray(poly[0::2], float), np.asarray(poly[1::2], float)
        area += abs(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        nv += len(x)
    return {"n_parts": len(segmentation), "n_vertices": nv, "shoelace_px": area}


def open_image_safe(path: Path) -> tuple[Image.Image, bool]:
    """Open and decode a JPEG. A truncated file (e.g. N-260-01.jpg) is decoded as far as possible
    instead of crashing; the second return value says whether that happened."""
    im = Image.open(path)
    try:
        im.load()
        return im, False
    except OSError:
        prev = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            im = Image.open(path)
            im.load()
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = prev
        return im, True


def open_image_matching(path: Path, coco_w: int, coco_h: int) -> tuple[Image.Image, str]:
    """Open a phone JPEG and pick the orientation (EXIF-rotated or raw) matching the annotated width/height.

    Returns (RGB image, how it was matched). The match mode is kept for annotation QA:
      raw / exif     : exact size match without / with applying the EXIF rotation
      exif_180?      : EXIF says 180 degrees; both orientations have the same size, so the size cannot
                       confirm it. EXIF is applied because the annotation tool honoured EXIF elsewhere.
                       Check these overlays by eye.
      resized_*      : same aspect ratio but different resolution (annotation tool downsampled)
    """
    raw, _ = open_image_safe(path)
    ori = raw.getexif().get(0x0112, 1)
    rot = ImageOps.exif_transpose(raw) if ori not in (0, 1) else raw
    if rot is not raw and rot.size == (coco_w, coco_h):
        return rot.convert("RGB"), ("exif_180?" if ori in (3, 4) else "exif")
    if raw.size == (coco_w, coco_h):
        return raw.convert("RGB"), "raw"
    # Different resolution but same aspect: resize (annotation tool may have downsampled).
    for name, cand in (("resized_exif", rot), ("resized_raw", raw)):
        if abs(cand.size[0] / cand.size[1] - coco_w / coco_h) < 0.01:
            return cand.convert("RGB").resize((coco_w, coco_h), Image.BILINEAR), name
    raise ValueError(f"{path.name}: image size {raw.size} does not match annotated size {(coco_w, coco_h)}")


def resize_long_side(w: int, h: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(w, h)
    return max(1, round(w * s)), max(1, round(h * s))


# ----------------------------------------------------------------------------- metadata
def _find_col(df: pd.DataFrame, *keywords: str) -> str:
    for kw in keywords:
        for col in df.columns:
            if kw in col.lower().replace(" ", "").replace("_", ""):
                return col
    raise KeyError(f"No column matching {keywords} in {list(df.columns)}")


def load_image_labels(imagewise_csv: Path) -> pd.DataFrame:
    """Return DataFrame[file_name, raw_label, class4] from Imagewise_data.csv."""
    df = pd.read_csv(imagewise_csv)
    id_col = _find_col(df, "imagename", "filename", "imageid", "image")
    lab_col = _find_col(df, "category", "class", "label")
    out = pd.DataFrame({"file_name": df[id_col].astype(str).str.strip(), "raw_label": df[lab_col].astype(str)})
    out["file_name"] = out["file_name"].map(lambda s: s if s.lower().endswith(".jpg") else f"{s}.jpg")
    out["class4"] = out["raw_label"].map(C.map_class)
    try:
        out["diagnosis"] = df[_find_col(df, "clinicaldiagnosis", "diagnosis")].map(C.normalise_diagnosis).values
    except KeyError:
        out["diagnosis"] = "unknown"
    out["diagnosis_group"] = out["diagnosis"].map(C.diagnosis_group)
    try:
        out["declared_lesions"] = df[_find_col(df, "lesionannotationcount", "annotationcount")].values
    except KeyError:
        pass
    return out


def load_patient_table(patientwise_csv: Path) -> pd.DataFrame:
    """Patientwise_Data.csv -> patient_id, age, gender, smoking, betel_quid, alcohol (risk factors)."""
    df = pd.read_csv(patientwise_csv)
    df.columns = [c.strip() for c in df.columns]
    ren = {}
    for col in df.columns:
        k = col.lower().replace(" ", "").replace("_", "")
        if k in ("patientid", "patient"):
            ren[col] = "patient_id"
        elif k == "age":
            ren[col] = "age"
        elif k in ("gender", "sex"):
            ren[col] = "gender"
        elif "smok" in k:
            ren[col] = "smoking"
        elif "betel" in k or "chew" in k:
            ren[col] = "betel_quid"
        elif "alcohol" in k:
            ren[col] = "alcohol"
    df = df.rename(columns=ren)
    keep = [c for c in ["patient_id", "age", "gender", "smoking", "betel_quid", "alcohol"] if c in df]
    df = df[keep].copy()
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    return df


# ----------------------------------------------------------------------------- split
def patient_split(images: pd.DataFrame, test_size: float = 0.3, seed: int = 42) -> pd.DataFrame:
    """Patient-level split, stratified on each patient's most severe class. Adds column 'split'."""
    severity = {c: i for i, c in enumerate(C.CLASSES)}
    pat = (
        images.assign(sev=images["class4"].map(severity))
        .groupby("patient_id")["sev"].max().rename("sev").reset_index()
    )
    rng = np.random.default_rng(seed)
    test_patients = set()
    for _, grp in pat.groupby("sev"):
        ids = grp["patient_id"].to_numpy().copy()
        rng.shuffle(ids)
        n_test = int(round(len(ids) * test_size))
        test_patients.update(ids[:n_test])
    images = images.copy()
    images["split"] = np.where(images["patient_id"].isin(test_patients), "test", "train")
    assert images.groupby("patient_id")["split"].nunique().max() == 1, "patient leak across splits"
    return images
