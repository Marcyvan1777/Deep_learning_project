"""Step 1 - COCO polygons -> lesion masks at working resolution, class mapping, patient-level split.

Usage:
    python scripts/prepare_data.py                      # uses default paths from src/oralseg/config.py
    python scripts/prepare_data.py --inspect            # only print COCO categories & metadata columns

Default inputs (found automatically, see config.py):
    Images/Annotation/Annotation*.json, Images/Tabular/Imagewise*.csv, Images/Tabular/Patientwise*.csv
    (or the same files in data/raw/)

Outputs (data/processed/):
    images/<stem>.jpg              image resized to LONG_SIDE (EXIF-corrected to match the annotations)
    masks/<stem>__<ann_id>.png     one binary mask per lesion instance
    images.csv                     file_name, patient_id, raw_label, class4, diagnosis, diagnosis_group, split,
                                   declared_lesions,
                                   n_lesion_polygons, n_lesions, n_dropped, width, height, coco_w, coco_h,
                                   match_mode, truncated, has_cavity, age, gender, smoking, betel_quid, alcohol
    instances.csv                  one row per kept lesion: instance_id, file_name, patient_id, class4, diagnosis,
                                   diagnosis_group,
                                   split, lesion_category, area_px, area_frac, mask_file,
                                   + annotation QA  (n_parts, n_vertices, shoelace_ratio, in_cavity)
                                   + geometry       (box_fill, solidity, n_components, elongation, compactness,
                                                     touches_border, cx_rel, cy_rel, box_w, box_h)
                                   + contrast       (delta_e, delta_L, edge_grad)
    dropped_instances.csv          lesions removed by --min-area, with their class and area (to check the
                                   filter does not remove one class more than the others)
    categories.csv                 COCO categories and how many annotations each has
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg import config as C  # noqa: E402
from oralseg.data import (  # noqa: E402
    annotated_size, lesion_category_ids, load_coco, load_image_labels, load_patient_table,
    open_image_matching, open_image_safe, patient_split, polygon_qa, rasterize, resize_long_side,
)
from oralseg.quality import lesion_contrast, lesion_geometry  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", type=Path, default=C.ANNOTATION_JSON)
    ap.add_argument("--imagewise", type=Path, default=C.IMAGEWISE_CSV)
    ap.add_argument("--patientwise", type=Path, default=C.PATIENTWISE_CSV)
    ap.add_argument("--images", type=Path, default=C.IMAGES_DIR)
    ap.add_argument("--out", type=Path, default=C.PROCESSED_DIR)
    ap.add_argument("--long-side", type=int, default=C.LONG_SIDE)
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-area", type=int, default=64, help="drop lesion instances smaller than this (px at working res)")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    print(f"Annotations: {args.coco}\nImagewise:   {args.imagewise}\nPatientwise: {args.patientwise}")
    coco = load_coco(args.coco)
    print("COCO categories:", [(c["id"], c["name"]) for c in coco["categories"]])
    les_cats = lesion_category_ids(coco)
    print("-> treated as LESION:", les_cats)
    n_per_cat = Counter(a["category_id"] for a in coco["annotations"])
    print("Annotations per category:", dict(n_per_cat))
    print("Imagewise columns:", list(pd.read_csv(args.imagewise, nrows=2).columns))
    labels = load_image_labels(args.imagewise)
    print("Raw label -> class4:\n", labels.groupby(["raw_label", "class4"]).size().to_string())
    print(f"{labels['diagnosis'].nunique()} distinct diagnosis spellings -> groups per class:")
    print(pd.crosstab(labels["diagnosis_group"], labels["class4"]).to_string())
    if args.inspect:
        return

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"category_id": c["id"], "name": c["name"], "is_lesion": c["id"] in les_cats,
                   "n_annotations": n_per_cat.get(c["id"], 0)} for c in coco["categories"]]
                 ).to_csv(args.out / "categories.csv", index=False)

    anns_by_img, cavity_by_img = {}, {}
    for a in coco["annotations"]:
        target = anns_by_img if a["category_id"] in les_cats else cavity_by_img
        target.setdefault(a["image_id"], []).append(a)

    lab = labels.set_index("file_name")
    img_rows, inst_rows, drop_rows, missing = [], [], [], []
    for im in tqdm(coco["images"], desc="images"):
        fname = Path(im["file_name"]).name
        src = args.images / fname
        if not src.exists() or fname not in lab.index:
            missing.append(fname)
            continue
        cls, diag, dgrp = lab.at[fname, "class4"], lab.at[fname, "diagnosis"], lab.at[fname, "diagnosis_group"]
        lesions, cavities = anns_by_img.get(im["id"], []), cavity_by_img.get(im["id"], [])
        # The Sri Lankan export has no width/height: infer the orientation the annotator saw.
        if im.get("width") and im.get("height"):
            W, H = im["width"], im["height"]
        else:
            W, H = annotated_size(src, lesions + cavities)
        nw, nh = resize_long_side(W, H, args.long_side)
        stem = Path(fname).stem

        # Image first: the contrast features need the pixels. Orientation is chosen to match the annotation.
        dst = args.out / "images" / f"{stem}.jpg"
        full, match_mode = open_image_matching(src, W, H)
        truncated = open_image_safe(src)[1]
        if not dst.exists():
            full.resize((nw, nh), Image.BICUBIC).save(dst, quality=95)
        img = np.array(Image.open(dst).convert("RGB"))

        # Oral-cavity outline (non-lesion category), used to check lesions lie inside the mouth.
        cav = None
        for a in cavities:
            cm = rasterize(a["segmentation"], H, W, out_hw=(nh, nw))
            cav = cm if cav is None else (cav | cm)

        n_kept = n_drop = 0
        scale2 = (nw / W) * (nh / H)
        for a in lesions:
            # Polygon drawn directly at working resolution (smooth edges, no nearest-neighbour staircase).
            m = rasterize(a["segmentation"], H, W, out_hw=(nh, nw))
            if m.sum() < args.min_area:
                drop_rows.append({"file_name": fname, "ann_id": a["id"], "class4": cls, "diagnosis": diag, "diagnosis_group": dgrp,
                                  "lesion_category": les_cats[a["category_id"]], "area_px": int(m.sum())})
                n_drop += 1
                continue
            qa = polygon_qa(a["segmentation"])
            mask_file = f"{stem}__{a['id']}.png"
            Image.fromarray(m.astype(np.uint8) * 255).save(args.out / "masks" / mask_file)
            inst_rows.append({
                "instance_id": f"{stem}__{a['id']}", "file_name": fname,
                "patient_id": C.patient_id_from_filename(fname), "class4": cls, "diagnosis": diag, "diagnosis_group": dgrp,
                "lesion_category": les_cats[a["category_id"]], "area_px": int(m.sum()),
                "area_frac": float(m.mean()), "mask_file": mask_file,
                "n_parts": qa["n_parts"], "n_vertices": qa["n_vertices"],
                # ~1 for a clean polygon; far from 1 for self-intersecting or overlapping parts
                "shoelace_ratio": qa["shoelace_px"] * scale2 / m.sum() if not np.isnan(qa["shoelace_px"]) else np.nan,
                "in_cavity": float((m & cav).sum() / m.sum()) if cav is not None else np.nan,
                **lesion_geometry(m), **lesion_contrast(img, m),
            })
            n_kept += 1
        img_rows.append({
            "file_name": fname, "patient_id": C.patient_id_from_filename(fname),
            "raw_label": lab.at[fname, "raw_label"], "class4": cls, "diagnosis": diag, "diagnosis_group": dgrp,
            "declared_lesions": lab.at[fname, "declared_lesions"] if "declared_lesions" in lab else np.nan,
            "n_lesion_polygons": len(lesions), "n_lesions": n_kept, "n_dropped": n_drop,
            "width": nw, "height": nh, "coco_w": W, "coco_h": H, "match_mode": match_mode,
            "truncated": truncated, "has_cavity": cav is not None,
        })

    images = patient_split(pd.DataFrame(img_rows), args.test_size, args.seed)
    if args.patientwise.exists():
        images = images.merge(load_patient_table(args.patientwise), on="patient_id", how="left")
    inst = pd.DataFrame(inst_rows).merge(images[["file_name", "split"]], on="file_name")
    drops = pd.DataFrame(drop_rows, columns=["file_name", "ann_id", "class4", "diagnosis", "diagnosis_group", "lesion_category", "area_px"])
    images.to_csv(args.out / "images.csv", index=False)
    inst.to_csv(args.out / "instances.csv", index=False)
    drops.to_csv(args.out / "dropped_instances.csv", index=False)

    if missing:
        print(f"WARNING: {len(missing)} COCO images missing on disk or in the Imagewise CSV, e.g. {missing[:5]}")
    print("\nImages per split/class:\n", images.pivot_table(index="class4", columns="split", values="file_name", aggfunc="count", fill_value=0))
    print("\nLesion instances per split/class:\n", inst.pivot_table(index="class4", columns="split", values="instance_id", aggfunc="count", fill_value=0))
    print("\nDropped (< min-area) per class:", drops["class4"].value_counts().to_dict())
    print("Orientation match:", images["match_mode"].value_counts().to_dict())
    mism = images[images["declared_lesions"].notna() & (images["declared_lesions"] != images["n_lesion_polygons"])]
    if len(mism):
        print(f"Lesion count in CSV differs from polygons in JSON for {len(mism)} image(s):",
              mism[["file_name", "declared_lesions", "n_lesion_polygons"]].to_dict("records"))
    print("Patients:", images.groupby("split")["patient_id"].nunique().to_dict())


if __name__ == "__main__":
    main()
