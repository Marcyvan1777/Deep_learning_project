#!/usr/bin/env python
"""
Reproduce Student 1's QA exclusions without his notebook (Project A).

`scripts/prepare_data.py` writes instances.csv, the list of every lesion
that survived the minimum-area filter. His SAM.ipynb then adds an
`exclude` column and writes instances_flagged.csv, and that filtered file
is the set the group reports on.

Waiting for him to run a 45-cell notebook blocks the write-up, and the
rule itself is two lines of his code:

    ins["exclude"] = ins.label_conflict | ins.likely_cavity

Neither flag needs anything his notebook computes from the pixels. His
image-quality pass feeds `check`, which marks lesions for human review
and excludes nothing. So both can be rebuilt from the two CSVs that
prepare_data.py already wrote. The definitions below are transcribed from
his notebook, not invented here:

label_conflict (per image)
    The clinical diagnosis contradicts the 4-class label - 'normal'
    diagnosed with OLP, or 'benign' diagnosed with leukoplakia. Either
    the class or the diagnosis is wrong and there is no way to tell
    which, so the image goes.

likely_cavity (per lesion)
    The image has no oral-cavity polygon AND one polygon more than the
    CSV declares. The extra polygon is the mouth outline saved as a
    lesion, so the largest polygon on that image is dropped. These
    matter out of proportion to their number: a whole-mouth region is
    large and high-contrast, so both models segment it easily and
    leaving it in inflates Dice for a reason unrelated to lesions.

Writes instances_flagged.csv in the same place and with the same column
name his notebook uses, so `report_tables.py` and `groundtruth.py` pick
it up with no change. If he later publishes his own version it simply
overwrites this one; compare the two before trusting either.

    python scripts/qa_flags.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT / "data" / "processed"

# Transcribed from his notebook. Which diagnosis groups are consistent
# with which of the four classes.
EXPECTED = {
    "normal": {"normal"},
    "cancer": {"oral cancer"},
    "opmd": {"OSF", "OLP / lichenoid", "leukoplakia", "erythroplakia",
             "verrucous lesion", "tongue condition"},
}
# normal_variation ("benign") has no positive list - benign covers a lot -
# so it is flagged only for diagnoses that are definitely not benign.
NOT_BENIGN = ["OSF", "leukoplakia", "oral cancer", "erythroplakia"]


def main():
    images_csv = PROCESSED / "images.csv"
    inst_csv = PROCESSED / "instances.csv"
    for p in (images_csv, inst_csv):
        if not p.exists():
            sys.exit("Missing %s. Run scripts/prepare_data.py first." % p)

    images = pd.read_csv(images_csv)
    inst = pd.read_csv(inst_csv)

    # -- label_conflict, per image ----------------------------------------
    def conflicts(r):
        return (r.class4 in EXPECTED
                and r.diagnosis_group not in EXPECTED[r.class4])

    label_conflict = images[
        images.apply(conflicts, axis=1)
        | (images.class4.eq("normal_variation")
           & images.diagnosis_group.isin(NOT_BENIGN))
    ]
    print("label_conflict : %d images" % len(label_conflict))
    if len(label_conflict):
        print(label_conflict[["file_name", "class4", "diagnosis"]]
              .head(15).to_string(index=False))

    # -- likely_cavity, per lesion ----------------------------------------
    # No cavity outline on the image, and one polygon more than declared.
    no_cavity = ~images.has_cavity.astype(bool)
    extra = images[no_cavity
                   & images.declared_lesions.notna()
                   & (images.n_lesion_polygons > images.declared_lesions)]
    print("\nimages with an unexplained extra polygon and no cavity: %d"
          % len(extra))
    if len(extra):
        print(extra[["file_name", "declared_lesions",
                     "n_lesion_polygons"]].to_string(index=False))

    # On each of those, the largest-area polygon is the mouth.
    cavity_ids = (inst[inst.file_name.isin(extra.file_name)]
                  .sort_values("area_frac")
                  .groupby("file_name")
                  .tail(1)
                  .instance_id)

    inst["label_conflict"] = inst.file_name.isin(label_conflict.file_name)
    inst["likely_cavity"] = inst.instance_id.isin(cavity_ids)
    inst["exclude"] = inst.label_conflict | inst.likely_cavity

    print("\nlesions flagged")
    print("  label_conflict : %d" % int(inst.label_conflict.sum()))
    print("  likely_cavity  : %d" % int(inst.likely_cavity.sum()))
    print("  exclude (union): %d of %d  (%.1f%%)"
          % (inst.exclude.sum(), len(inst),
             100 * inst.exclude.mean()))
    if inst.likely_cavity.any():
        print("\n  the likely_cavity lesions, as a share of their photo:")
        print(inst.loc[inst.likely_cavity,
                       ["instance_id", "class4", "area_frac"]]
              .to_string(index=False))
    print("\nexcluded per class:")
    print(inst[inst.exclude].class4.value_counts().to_string())

    out = PROCESSED / "instances_flagged.csv"
    inst.to_csv(out, index=False)
    print("\nwrote %s  (%d rows, %d kept after exclusions)"
          % (out, len(inst), int((~inst.exclude).sum())))


if __name__ == "__main__":
    main()
