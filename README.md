# Promptable segmentation for expert-in-the-loop annotation of oral lesions

Evaluating **SAM** and **MedSAM** on smartphone photographs of the oral cavity.

Project A, *Deep learning method applications*, PGE4 — aivancity, December 2026.
Dataset: the University of Peradeniya oral cavity dataset (Sri Lanka).

Drawing a lesion boundary by hand is the most expensive annotation an oral
cancer dataset needs. This repository asks whether a promptable foundation
model can turn a rough box into a usable mask, so the expert corrects instead
of draws — and measures how far that actually gets.

---

## What we found

Every number below is measured against the expert polygons, in the same frame
(longest side 1024), by `src/oralseg/metrics.py`.

| Question | Answer |
|---|---|
| Is the mask good enough? | Zero-shot, MedSAM 0.79 mean Dice, SAM 0.71. With a trained decoder, **0.85 either way**, and 77% of lesions clear Dice 0.8. |
| Does it survive a rough box? | Both degrade. At 20% jitter SAM loses 0.12, MedSAM 0.10. |
| Is correcting it cheap? | **With SAM only.** Median 7 clicks to IoU 0.80, 85% of lesions converge. MedSAM: 4%. |
| Does it flag its own mistakes? | Partly. The most uncertain fifth holds about 6 bad masks in 10, against 2 at random — with no ground truth needed. |
| Does it invent lesions? | **Yes.** Both return a confident mask on healthy mouths. This is why the expert stays. |
| Is the boundary where the lesion is? | HD95 median 28 px for MedSAM, 36 for SAM, at longest side 1024. Among masks sharing a Dice near 0.80, HD95 spans 4 px to 217 px — overlap alone does not tell you how much redrawing is left. |

**The result that frames the rest.** MedSAM leads SAM by 0.082 Dice zero-shot.
Train only the mask decoder — 4,058,340 parameters, about twelve minutes on one
8 GB laptop GPU — and MedSAM *trails* by 0.007. Its medical pre-training buys
what a short decoder training buys, and no more. Both land at 0.84–0.85, which
suggests the ceiling is set by the task and the ground truth, not the model.

Verdict: **a drafting assistant, not an autonomous detector.**

---

## Who did what

The project brief splits the work three ways. Each part is a section of the
defence and an owner in this repository.

| Part | Owner | Deliverables |
|---|---|---|
| **1 — Data and ground truth** | Andy Silue | `scripts/prepare_data.py`, `scripts/qa_flags.py`, `src/oralseg/`, patient-level split, `src/oralseg/metrics.py` |
| **2 — Models and prompts** | Marc Metodakou | `src/embeddings.py`, `src/prompts.py`, `src/clicks.py`, `scripts/jitter_run.py`, `scripts/finetune_decoder.py`, `scripts/demo_app.py` |
| **3 — Uncertainty and validation** | Osée Ado | `scripts/uncertainty_run.py`, `notebooks/part3_uncertainty.ipynb`, `docs/part3_explanation.docx`, failure taxonomy, report figures |

Part 3's notebook and write-up were moved out of a top-level `part3_uncertainty/`
folder into `notebooks/` and `docs/` when the branches were merged. Only their
location changed; the files are untouched.

---

## Layout

```
src/
  oralseg/          metrics, data loading, config, prompt and quality helpers
  embeddings.py     the image-embedding cache — the reason everything else is cheap
  groundtruth.py    reads Part 1's masks; the seam between Part 1 and Part 2
  prompts.py        box jitter, click sampling
  clicks.py         the corrective-click loop and NoC@80 (runnable)
scripts/            one script per experiment, each documented in its docstring
notebooks/          SAM.ipynb (dataset assessment), part3_uncertainty.ipynb
docs/               methods and results write-ups
outputs/            committed results: CSVs, figures, tables
SAM_vs_MedSAM_defence_15min.pptx    the defence deck
```

Photographs, annotations, masks and the embedding cache are **not** in this
repository — see `.gitignore`. Results are, so the numbers can be checked
without a GPU.

---

## Reproducing

### 1. Install

```bash
pip install -r requirements.txt
```

For a GPU, install the CUDA build of torch first, from pytorch.org.

> **Do not run a bare `pip install gradio`.** gradio 6 requires
> `huggingface-hub>=1.16`, which `transformers` 4.x rejects *at import time* —
> installing it breaks every script here. `requirements.txt` pins `gradio<6`.

### 2. Get the data

Download the Peradeniya oral cavity dataset (Zenodo record 10664056) and place
at the repository root:

```
Images.zip                 Annotation(2).json
Imagewise_Data(2).csv      Patientwise_Data.csv
```

### 3. Run, in this order

```bash
python scripts/prepare_data.py --coco "Annotation(2).json" \
    --imagewise "Imagewise_Data(2).csv" --patientwise "Patientwise_Data.csv" \
    --images Images/Images          # polygons -> masks, patient-level split
python scripts/qa_flags.py          # the QA pass -> instances_flagged.csv

python src/embeddings.py --model sam        # ~28 min, 9.5 GB
python src/embeddings.py --model medsam     # ~28 min, 9.5 GB

python scripts/jitter_run.py                # conditions 1 and 2
python src/clicks.py --model sam            # condition 3
python src/clicks.py --model medsam
python scripts/uncertainty_run.py           # condition 4
python scripts/healthy_run.py               # condition 5

python scripts/finetune_decoder.py --model sam      # stretch goal 1
python scripts/finetune_decoder.py --model medsam
python scripts/boundary_run.py --split test         # HD95 and NSD

python scripts/report_tables.py             # every table in the report
```

The embedding cache is what makes the rest affordable: a prompt costs 0.011 s
instead of 0.741 s, and fine-tuning never runs the image encoder at all.

### 4. The demo (stretch goal 2)

```bash
python -u scripts/demo_app.py                # http://127.0.0.1:7860
python -u scripts/demo_app.py --port 7871    # if that port is busy
```

Draw over the lesion and the rectangle around your strokes becomes the box
prompt; a second tab takes corrective clicks. Pick any of four models — SAM or
MedSAM, zero-shot or with the trained decoder, the last two appearing once
`finetune_decoder.py` has written their checkpoints under `cache/finetune/`.

Beside the mask it reports the model's own predicted IoU, the prompt-perturbation
uncertainty computed live over ten redrawn boxes, and — when the photograph is
one of the dataset's — the Dice against the expert outline, drawn in green.

It serves on `127.0.0.1` and never calls `launch(share=True)`: no public tunnel
is created, and no clinical photograph leaves the machine.

### Rebuilding the deck

```bash
NODE_PATH=<dir containing pptxgenjs> node scripts/build_deck.js
```

Figures are read from `outputs/figures/`. Theme colours are injected afterwards
by `apply_theme.js`; without it the deck still builds, with Office's stock
palette, and says so.

---

## What is not here, and what to distrust

- **The class mapping is not written down.** The dataset's own categories are
  *healthy, benign, OPMD, oral cancer*; the brief asks for *normal, normal
  variation, OPMD, oral cancer*. `benign` was mapped to `normal_variation`,
  which is misleading: that class holds pemphigus, candidiasis, aphthous ulcers
  and erythema multiforme — real pathology, simply benign. The brief asks for
  this mapping to be documented, and it still is not.
- **The box comes from the expert's own outline**, so every accuracy figure is
  optimistic relative to a box a clinician draws unaided.
- **The trained decoder has learned one annotator's style**, on one dataset, and
  has not been tested anywhere else.
- **The simulated clicker knows the right answer** when it chooses where to click.
- **We measured masks, clicks and review share — not minutes saved.** Timing real
  annotators is the next step, and we did not take it.
- **Model weights are not committed.** `cache/finetune/decoder_{sam,medsam}.pt`
  are regenerated by `finetune_decoder.py` in about twelve minutes each.
