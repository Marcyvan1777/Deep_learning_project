# What is in this repository, and what is not

Project A — *Promptable Segmentation for Expert-in-the-Loop Annotation of
Oral Lesions: Evaluating SAM and MedSAM on Smartphone Images*.

**Read this first if you have just cloned the repo.** What is here is the
code and the results of two of the three roles. It is not the finished
project, it will not run until you generate the data, and the headline
numbers come from files that are deliberately small summaries of much
larger ones. This document says exactly which is which.

---

## 1. The short version

| | |
|---|---|
| **Is here** | all the code; the experimental results; Role 2's report sections |
| **Is not here** | the images (5.6 GB); the model embeddings (19 GB); Role 3's analysis; the final report |
| **Runs out of the box?** | No. See §6 — you must generate the dataset first. |
| **Can you check the numbers without a GPU?** | Yes. `python scripts/report_tables.py` — that is why the results are committed. |

---

## 2. Who did what

Three people, three roles, agreed at the start of the project.

| Role | Owns | GitHub |
|---|---|---|
| **Role 1 — Data** | dataset preparation, ground-truth masks, metrics, quality control | `Andy12-14` |
| **Role 2 — Models & prompts** | SAM/MedSAM, embedding cache, box-prompt and click experiments | `Marcyvan1777` |
| **Role 3 — Uncertainty & report** | uncertainty scoring, false-positive analysis, final report | *nothing committed yet* |

Both authors' work is merged into one branch. The two roles overlap in
places — see §5.

---

## 3. File by file

### Role 1 — data preparation (`Andy12-14`)

| File | What it does |
|---|---|
| `scripts/prepare_data.py` | **The entry point.** Reads the COCO annotations, rasterises every lesion polygon into a PNG mask, resizes images to long side 1024, and writes `instances.csv` / `images.csv`. Nothing else runs until this has. |
| `src/oralseg/config.py` | Paths, the 4-class map, the 13 diagnosis families, the patient-ID rule. |
| `src/oralseg/data.py` | Polygon rasterisation, EXIF-safe image loading, resizing. Handles the orientation trap described in §4. |
| `src/oralseg/metrics.py` | `dice`, `iou`, `hd95`, `nsd`. **Used by both roles** — one definition of each metric in the whole project. |
| `src/oralseg/quality.py` | Image-quality and lesion-geometry features, for the failure analysis. |
| `src/oralseg/models.py` | A promptable-segmenter wrapper. Superseded for the experiments — see §5. |
| `src/oralseg/prompts.py` | Box/click prompt construction. Superseded for the experiments — see §5. |
| `src/oralseg/experiments.py` | Per-image experiment logic, and `_uncertainty` (`unc_iou`, `unc_entropy`) — **Role 3's scoring function already exists here.** |
| `SAM.ipynb` | Dataset exploration and the quality-control pass. |

### Role 2 — models and prompts (`Marcyvan1777`)

**Library** (`src/`, imported by the scripts):

| File | What it does |
|---|---|
| `src/embeddings.py` | The core. Loads SAM or MedSAM, **caches each image's encoder output to disk**, and decodes masks from box prompts. Applies each checkpoint's own normalisation (§4). Everything else depends on this. |
| `src/prompts.py` | Box conventions (xywh ↔ xyxy) and `jitter_box` / `jitter_series`, which perturb a box by a percentage of its own size. Role 3 imports `jitter_box`. |
| `src/clicks.py` | The simulated annotator: places a click at the deepest point of the largest error region, feeds the previous mask back, repeats until IoU 0.80 or 20 clicks. |
| `src/groundtruth.py` | The seam between Role 1 and Role 2. Loads Role 1's mask PNGs into whichever coordinate frame a caller needs. |

**Experiments** (`scripts/`):

| File | What it does |
|---|---|
| `scripts/jitter_run.py` | Runs the box-perturbation experiment → `outputs/jitter/per_prediction.csv`. |
| `scripts/report_tables.py` | **Regenerates every number in the report** from the results files. Nothing in the report is typed by hand. |
| `scripts/qa_flags.py` | Reproduces Role 1's quality-control exclusions → `instances_flagged.csv`. |

**Checks** — small scripts that each settled one question, kept because they
are the evidence for a decision in the report:

| File | The question it answered |
|---|---|
| `scripts/smoke_test.py` | Are the annotations and the pixels in the same coordinate frame? (the EXIF trap) |
| `scripts/predict_one.py` | Does the whole path, image → box → mask, work at all? |
| `scripts/contact_sheet.py` | What do box prompts look like across 30 lesions at once? |
| `scripts/norm_check.py` | Does MedSAM need its own normalisation? (yes — §4) |

### Results (`outputs/`)

| File | One row is | Rows |
|---|---|---|
| `outputs/jitter/per_prediction.csv.gz` | one prediction: model × lesion × perturbed box | 140,742 |
| `outputs/clicks/per_click.csv.gz` | one click: model × lesion × click number | 95,906 |
| `outputs/clicks/per_lesion.csv.gz` | one lesion's click summary: clicks needed, final score | 6,698 |
| `outputs/report_tables.md` | — the rendered tables, derived from the three above | — |
| `outputs/figures/`, `outputs/clicks/*.jpg` | — figures | — |

These are **gzipped** (7 MB instead of 25). `pandas.read_csv()` opens them
directly; no decompression step is needed.

> **Why the raw per-prediction rows and not just the summary?**
> Because a summary only answers the question you thought to ask. With
> every individual prediction kept, any new question — break it down by
> class, by patient, by split, recompute the confidence intervals a
> different way — is answered in seconds, with no GPU.

### Report

`docs/role2_methods_results.md` — Role 2's Methods and Results sections,
drafted for Role 3 to edit into the final document. **It is one half of
one section of the report, not the report.**

---

## 4. Four decisions that are not obvious from the code

Each is documented where it was decided; they are collected here because
each one silently changes the results if you get it wrong.

1. **There are two different MedSAM checkpoints on Hugging Face.**
   `wanglab/medsam-vit-base` is MedSAM v1: its image encoder is 177/177
   tensors identical to SAM's, so its embeddings *are* SAM's embeddings.
   This project uses `flaviagiammarino/medsam-vit-base`, the published
   checkpoint. Cite the Nature Communications paper, not the preprint.

2. **The two models need different input normalisation.** SAM uses
   ImageNet statistics, MedSAM per-image min-max scaling. Using one for
   both raises no error and costs MedSAM 0.044 Dice. Measured in
   `scripts/norm_check.py`.

3. **The annotation polygons are in the EXIF-transposed frame.** Load an
   image without applying its EXIF orientation and roughly 5% of the
   dataset is silently misaligned. Handled in `oralseg/data.py`;
   `scripts/smoke_test.py` exists to prove it.

4. **Everything is scored at long side 1024,** the resolution the image
   encoder actually sees, so neither prediction nor ground truth is
   resampled to meet the other.

---

## 5. Where the two roles overlap

Role 1 and Role 2 both implemented promptable segmentation. For the
experiments reported here, Role 2's version is used:

- `src/embeddings.py` is used, **not** `oralseg/models.py` — it caches
  encoder outputs to disk, which the 140,742-prediction run needed.
- `src/prompts.py` and `src/clicks.py` are used, **not**
  `oralseg/prompts.py` / `oralseg/experiments.py` — the click loop feeds
  the previous mask back to the model, and runs to 20 clicks.

Role 1's `oralseg/metrics.py` is used throughout, unmodified. Both
implementations were checked against each other and agree exactly
(maximum difference 0.00e+00 over 300 random mask pairs).

`oralseg/models.py` and `oralseg/prompts.py` remain in the repository
because the notebook uses them.

---

## 6. What is not here, and how to get it

Nothing below is in git. All of it is regenerable.

| Missing | Size | How to get it |
|---|---|---|
| `Images/` — the photographs | 5.6 GB | from the dataset source; not redistributable |
| `data/processed/` — masks, resized images, CSVs | 5.6 GB | `python scripts/prepare_data.py` |
| `cache/embeddings/` — encoder outputs, both models | 19 GB | built automatically on first run |
| plain `.csv` results | 25 GB → see §3 | the `.csv.gz` copies are committed instead |

**To check the reported numbers (no GPU, no dataset):**

```bash
python scripts/report_tables.py
```

This reads the committed `.csv.gz` files and prints every table in the
report.

**To reproduce the experiments from scratch:** place the images, run
`prepare_data.py`, then `jitter_run.py` and `clicks.py`. Expect roughly
eight hours on a laptop GPU, most of it building the embedding cache.

---

## 7. What is still to do

- **Role 3's analysis**, none of which is started: the uncertainty score
  (the function already exists — `oralseg/experiments.py::_uncertainty`),
  its validation, the false-positive test on the 729 lesion-free
  "Healthy" images, and the failure taxonomy.
- **The report.** Only Role 2's Methods and Results are drafted.
- `README.md` is a single line.

Two caveats that belong with any number taken from this repository:

- The simulated annotator in `clicks.py` knows the ground truth and
  always clicks in the best available place. Real annotation effort will
  be higher, so NoC@80 as reported is a **lower bound**.
- All results come from one dataset, one annotator and one clinical
  setting. The confidence intervals describe sampling variation within
  that dataset and say nothing about other clinics or cameras.
