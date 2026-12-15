# Promptable Segmentation for Expert-in-the-Loop Annotation of Oral Lesions

## Evaluating SAM and MedSAM on Smartphone Images

**Project A — Foundation Models**  
Andy Silue · Marc Metodakou · Osée Ado  
*Deep Learning Method Applications, PGE4 — aivancity*  
December 2026

Code and results: `https://github.com/Marcyvan1777/Deep_learning_project`

---

## Abstract

Pixel-level lesion masks are the most expensive annotation an oral cancer
dataset needs. We tested whether a promptable foundation model can turn a
rough expert input into a usable mask on 3,349 expert-outlined lesions from
3,000 smartphone photographs of the oral cavity (University of Peradeniya,
Sri Lanka).

Zero-shot with a box prompt, MedSAM reaches 0.792 mean Dice against SAM's
0.713 (paired difference +0.079, 95% CI [+0.072, +0.086]). The ordering
reverses entirely under corrective clicks: SAM reaches IoU 0.80 in a median
of 7 clicks on 85% of lesions, MedSAM on 4%. A prompt-perturbation
uncertainty score, computed without any ground truth, puts about 6 bad masks
in 10 inside the most uncertain fifth of the data against 2 in 10 at random.
Both models return a confident mask on healthy mouths.

Training only the mask decoder — 4,058,340 parameters, twelve minutes on one
8 GB laptop GPU — raises SAM to 0.849 and MedSAM to 0.842 on a held-out
patient-disjoint test split, erasing MedSAM's advantage. We show that the
advantage was a size convention rather than better medical features: SAM
returns a mask under 0.7× the true area on 28.0% of lesions against MedSAM's
11.3%, with identical over-segmentation, and training reduces SAM's figure to
1.3% while leaving over-segmentation untouched.

Our conclusion is that these models are usable as a **drafting assistant**
under expert review, and not as an autonomous detector.

---

## 1. Introduction

Early detection of oral cancer from clinical photographs needs large,
consistently annotated datasets, and the bottleneck is the pixel-level mask:
an expert must trace a lesion boundary by hand, lesion by lesion. An
expert-in-the-loop system proposes the mask and asks the expert to accept,
correct or reject it, so expert time goes to the uncertain cases rather than
to repetitive drawing.

Promptable foundation models are the obvious candidate for the proposing
step. The Segment Anything Model (SAM) segments whatever a box or a click
points at, without task-specific training; MedSAM is its medical adaptation,
fine-tuned on roughly one million medical image–mask pairs.

Whether either is good enough here is not obvious. Oral photographs are
RGB smartphone close-ups of a wet, specular, low-contrast cavity — far from
both SAM's web-image training distribution and MedSAM's largely radiological
one. The lesion boundary is often genuinely ambiguous, which is the reason
the annotation is expensive in the first place.

We therefore ask five questions, and treat each as a separate experimental
condition:

1. **Is the mask good enough?** Dice and IoU from an exact box prompt.
2. **Does it survive a rough box?** The same, with the box perturbed.
3. **Is correcting it cheap?** Clicks needed to reach an acceptable mask.
4. **Does it flag its own mistakes?** A prompt-perturbation uncertainty score.
5. **Does it invent lesions?** Behaviour on photographs with no lesion.

We then add the brief's two stretch goals: fine-tuning the mask decoder, and
an interactive demo.

---

## 2. Methods

### 2.1 Dataset and class mapping

The University of Peradeniya oral cavity dataset (Zenodo record 10664056)
holds 3,000 smartphone photographs from 714 patients, with lesion polygons in
a COCO-like format and per-patient metadata.

The brief requires a four-class schema — *normal, normal variation, OPMD,
oral cancer* — and requires the mapping to be written down. The dataset's own
categories differ, and we map them as follows:

| Dataset category | Project schema | Lesions |
|---|---|---|
| Healthy | normal | 0 (no lesion polygon; 729 photographs) |
| Benign | normal variation | 1,186 |
| OPMD | OPMD | 2,032 |
| Oral cancer | oral cancer | 131 |

**This mapping is lossy and the label is misleading.** The dataset's *benign*
class is not anatomical variation: it contains vesiculobullous disease (279
lesions), candidiasis (164), erythema multiforme (79), recurrent aphthous
ulceration (61), pemphigus (15) and similar entities. These are real
pathologies that happen to be benign. Reading "normal variation" as "a normal
mouth" would be wrong, and any per-class result for that class should be read
as *benign pathology*, not as normal tissue. We report it under the brief's
name for comparability and flag the discrepancy here.

The only true "normal" images are the 729 photographs labelled Healthy, which
carry no polygon. They are not used for segmentation accuracy; they are the
basis of condition 5.

### 2.2 Ground truth, quality control and splits

The annotation file holds 3,358 lesion polygons. Polygons are rasterised to
binary masks after applying the EXIF orientation: phones record rotation in
metadata, and about 5% of photographs silently stop matching their annotation
if it is ignored. Patients are matched to photographs by longest common
prefix of the file name — trimming the final component merges distinct
patients.

Quality control removes 9 lesions: 7 smaller than 64 px at working size and 2
flagged by the automated checks. **3,349 lesions remain**, from 622 patients.

Splits are at the **patient** level, over all 714 patients: 500 train, 214
test. Of the 622 patients carrying a retained lesion, 435 fall in the training
half (2,330 lesions) and 187 in the test half (1,019 lesions). No patient
appears on both sides.

### 2.3 Models

Both models are a ViT-B SAM: 315 parameter tensors across an image encoder
(89,670,912 parameters), a prompt encoder (6,220) and a mask decoder
(4,058,340). We compared them tensor by tensor against `facebook/sam-vit-base`:

| Block | Tensors shared with SAM |
|---|---|
| Image encoder | 0 of 177 — fully retrained by MedSAM |
| Prompt encoder | **17 of 17 — byte-identical**, frozen in both |
| Mask decoder | 6 of 120 — retrained by MedSAM |

The architecture is therefore identical and any difference we measure is
training, not design. The identical prompt encoder matters for interpreting
condition 3: whatever happens to MedSAM on clicks cannot be caused by how a
click is encoded.

We use `facebook/sam-vit-base` and `flaviagiammarino/medsam-vit-base`. Each
model receives the input normalisation it was trained with. We note that
`wanglab/medsam-vit-base` is MedSAM v1, whose vision encoder is identical to
SAM's; results reported elsewhere against that checkpoint describe SAM.

Image embeddings are computed once per image per model and cached (2,271
images × 2 models, 19 GB). A prompt then costs 0.011 s instead of 0.741 s,
which is what makes 140,658 box predictions and 6,698 click loops affordable
on one laptop GPU.

### 2.4 Prompts and conditions

**Box prompts.** The exact bounding box of the expert polygon (condition 1),
then each edge displaced by up to 10% or 20% of its size, ten draws per level
(condition 2). 21 predictions per lesion per model.

**Click prompts** (condition 3). A simulated annotator places a click at the
centre of the largest error region of the current mask — positive if the
region is missed lesion, negative if it is spilled background — and the model
re-predicts. Capped at 20 clicks. This annotator sees the ground truth, so
the resulting effort is a **lower bound** on real effort.

**Uncertainty** (condition 4). The box is perturbed by 10% and the model asked
ten times; the score is the mean pairwise disagreement among the ten masks
(`unc_iou`). No ground truth enters this computation, which is the point:
at deployment there is none.

**Healthy mouths** (condition 5). Random boxes on the 729 Healthy
photographs, sized to match real lesion boxes relative to the oral cavity.

### 2.5 Metrics

Everything is scored in a common "work frame" — longest side 1024, aspect
preserved — by a single shared metrics module, so all numbers are comparable.
We report Dice and IoU, plus two boundary metrics: HD95 (95th percentile of
the distance between the two boundaries) and Normalised Surface Dice at a
tolerance of 1% of the image diagonal. Paired differences are reported with a
bootstrap 95% confidence interval over lesions.

Following the brief, **Dice ≥ 0.8 is the acceptability threshold**. We also
report the band below 0.5 as "wrong", since masks in that band are not
corrections but restarts.

### 2.6 Decoder fine-tuning

Only the mask decoder is trained; the image encoder and prompt encoder stay
frozen. Because embeddings are cached, the encoder never runs during
training — a step is a 4 MB disk read plus a forward and backward pass over
4,058,340 parameters, which is why this fits on an 8 GB laptop GPU in about
twelve minutes per model.

Training uses the training half only: 2,140 lesions from 391 patients, with
44 further patients (190 lesions) held out to choose the epoch. AdamW,
learning rate 1e-4 with cosine decay, batch 4, 12 epochs, Dice + binary
cross-entropy on the decoder's native 256×256 logits. The box prompt and the
scoring path are identical to the zero-shot runs, so the only thing that
changes is the weights. **The 1,019 test lesions are read once**, after the
epoch has been chosen.

As a correctness check, our evaluation path reproduces the already recorded
zero-shot Dice to within 2.1e-4 over 120 lesions, confirming that the
before-and-after figures are the same measurement.

---

## 3. Results

### 3.1 Condition 1 — accuracy from an exact box

| Class | n | SAM Dice | MedSAM Dice |
|---|---|---|---|
| Oral cancer | 131 | 0.803 | **0.860** |
| Normal variation (benign) | 1,186 | 0.717 | **0.792** |
| OPMD | 2,032 | 0.705 | **0.788** |
| **All lesions** | **3,349** | **0.713** | **0.792** |

Mean IoU is 0.595 for SAM and 0.674 for MedSAM. The paired difference is
**+0.0789 [+0.0722, +0.0856]** in MedSAM's favour, and MedSAM is the better of
the two on 65% of lesions.

Distribution matters more than the mean:

| Model and class | wrong (<0.5) | partly right (0.5–0.8) | good (≥0.8) |
|---|---|---|---|
| SAM, all lesions | 13.8% | 41.8% | 44.4% |
| MedSAM, all lesions | **3.3%** | 41.2% | **55.5%** |
| SAM, cancers | 8.4% | 25.2% | 66.4% |
| MedSAM, cancers | **0.8%** | 20.6% | **78.6%** |

The most clinically serious class is the best segmented, which is the right
way round; cancers in this dataset are larger and more sharply bounded. The
difference that matters operationally is the "wrong" column: a mask at 0.66 is
corrected, a mask at 0.05 is discarded and redrawn, and SAM produces the
latter four times more often overall and ten times more often on cancers.

### 3.2 Condition 2 — robustness to a rough box

| Prompt | SAM Dice | MedSAM Dice | gap |
|---|---|---|---|
| Exact box | 0.713 | 0.792 | +0.079 |
| Box moved by 10% | 0.678 | 0.759 | +0.081 |
| Box moved by 20% | 0.589 | 0.691 | **+0.102** |

Both degrade, but SAM degrades faster, so the gap widens. Within-lesion
spread — the standard deviation of Dice across the ten draws of a single
lesion — is 0.169 for SAM and 0.105 for MedSAM at the 20% level, a paired
difference of +0.063 [+0.059, +0.067]. **SAM's output moves about 60% more
under the same perturbation.**

This is a distinct failure from a falling mean: a model can hold its average
and still collapse on one draw in ten. Stability also makes condition 4
possible.

### 3.3 Condition 3 — cost of correction

| Measure | SAM | MedSAM |
|---|---|---|
| Median clicks to IoU 0.80 | **7** | 20 (cap) |
| Share reaching IoU 0.80 | **85%** | 4% |
| Dice after 1 click | 0.461 | 0.105 |
| Dice after 20 clicks | 0.898 | 0.428 |

By class, SAM needs a mean of 5.4 clicks on cancers (95% converge), 9.0 on
normal variation (86%) and 9.1 on OPMD (84%). MedSAM converges on 3–7%
regardless of class.

**MedSAM fails from the first click rather than degrading over the loop**, and
its mean Dice actually declines after click 14. Its prompt encoder is
byte-identical to SAM's and frozen, so the click is still encoded correctly;
MedSAM's published training script passes `points=None`, so the rest of the
model was never trained to interpret one. We state the causal step as an
inference from the training setup, not as something we measured by ablation.

The practical consequence is that **the two models are complementary, not
competing**: MedSAM gives the better first mask from a box, SAM takes the
corrections.

### 3.4 Condition 4 — does the model know when it is wrong?

The prompt-perturbation score correlates with true Dice at Spearman **−0.44**
for SAM, and separates masks below Dice 0.5 with AUROC 0.76 for MedSAM. Sorting
masks from most to least uncertain and reviewing the top fifth retrieves about
**6 bad masks in 10, against 2 in 10 at random**.

The honest comparison is against the model's own predicted IoU, which costs
nothing:

| Model | own confidence (AUROC) | perturbation score (AUROC) |
|---|---|---|
| SAM | **0.83** | does not beat it |
| MedSAM | 0.62 | **0.76** |

So the method earns its place on MedSAM — which is the model we want for the
first mask anyway — and is redundant on SAM. We note also that the two models'
self-reported confidence is **inverted** with respect to true Dice across
models (SAM reports 0.877 mean confidence at 0.713 Dice; MedSAM 0.632 at
0.792), so it can rank lesions within a model but must never be used to
compare models.

### 3.5 Condition 5 — behaviour with no lesion

On the 729 Healthy photographs (16,026 predictions), the models have no
"nothing here" answer: given a box they return a mask. SAM returned an empty
mask 5 times out of 3,645. Confidence is no help — 0.80 on a healthy mouth
against 0.79 on a lesion image prompted at random.

Inspecting the most confident healthy predictions shows the models are **not
hallucinating tissue**: they are cleanly outlining the tongue. SAM has no
notion of "lesion"; it separates salient objects. A confident mask is
therefore not evidence of a lesion, which is the single strongest argument for
keeping a human in the loop.

### 3.6 Failure modes

Two failures recur. **Tiny lesions**, a few pixels across. And **thin,
elongated lesions along the gum**, where both models return a compact blob —
in the worst example, Dice 0.00 for SAM and 0.01 for MedSAM.

Of SAM's thirty worst masks, 13 fall inside the most uncertain fifth, so the
triage score does find them. The other 17 are **confident mistakes**: the
model is sure, the ten perturbed boxes agree with each other, and the mask is
still wrong. No uncertainty score built from prompt perturbation can see
those.

### 3.7 Stretch goal 1 — fine-tuning the mask decoder

On the 1,019 held-out test lesions:

| Model | zero-shot | trained decoder | paired gain | 95% CI | better on |
|---|---|---|---|---|---|
| SAM | 0.7090 | **0.8485** | +0.1395 | [+0.128, +0.152] | 86.5% |
| MedSAM | 0.7906 | **0.8416** | +0.0510 | [+0.046, +0.056] | 78.9% |

By class (n in the test split):

| Class | n | SAM zero-shot → trained | MedSAM zero-shot → trained |
|---|---|---|---|
| Oral cancer | 51 | 0.846 → 0.890 | 0.860 → 0.886 |
| Normal variation | 365 | 0.715 → 0.847 | 0.794 → 0.842 |
| OPMD | 603 | 0.694 → 0.846 | 0.783 → 0.838 |

Against the brief's threshold, the share of lesions at Dice ≥ 0.8 rises from
43.9% to **77.0%** for SAM and from 54.0% to 74.7% for MedSAM, from a single
box with no corrective clicks.

**This changes the project's conclusion.** Zero-shot, MedSAM leads by 0.082 on
this split. After training, SAM leads by 0.0068 [+0.0032, +0.0104]. The
interval excludes zero, so the reversal is measurable, but seven thousandths
of Dice is not a visible difference: the correct statement is that the gap
disappears rather than reverses, and both models converge to 0.84–0.85.

### 3.8 Stretch goal 2 — the demo

`scripts/demo_app.py` is a Gradio application in which the user draws over a
lesion — the bounding rectangle of the strokes becomes the box prompt — or
places corrective clicks, with any of four models (SAM or MedSAM, zero-shot or
trained). Beside the mask it reports the model's predicted IoU, the
prompt-perturbation uncertainty computed live over ten redrawn boxes, and the
Dice against the expert outline when the photograph is one of the dataset's.
First prompt on a photograph costs 0.75 s because the encoder must run; every
prompt after that costs 0.29 s. It serves on localhost only and never opens a
public tunnel, so no clinical photograph leaves the machine.

### 3.9 Boundary metrics

Zero-shot box prompt, 1,019 test lesions:

| Model | Dice | HD95 mean | HD95 median | NSD |
|---|---|---|---|---|
| SAM | 0.7090 | 49.0 px | 36.1 px | 0.6848 |
| MedSAM | **0.7906** | **41.3 px** | **28.3 px** | **0.7172** |

MedSAM leads on both boundary measures as well as on overlap, so the zero-shot
ordering is not an artefact of choosing overlap as the measure. The metrics
also show what Dice hides: among masks scoring between 0.78 and 0.82 — by
overlap, the same mask — **HD95 ranges from 4 px to 217 px**. Two of SAM's
1,019 masks are empty (both OPMD); HD95 is undefined there and those rows are
excluded from its mean rather than filled.

---

## 4. Discussion

### 4.1 What MedSAM's zero-shot advantage actually is

The intuitive explanation is that medical pre-training gives MedSAM better
features. **Our fine-tuning experiment rules that out.** The image encoder is
frozen during training, so SAM's features never change; if the advantage lived
in the encoder, training SAM's decoder alone could not have closed the gap. It
closed it completely, and the two models' per-lesion predictions converged
(mean absolute difference 0.130 → 0.039; correlation 0.474 → 0.838) despite
encoders that share zero tensors.

We propose instead that **MedSAM is a model that has given up ambiguity**. SAM
is trained to be promptable at several valid granularities — a box may mean an
object, a part of it, or its neighbour. MedSAM was fine-tuned on medical images
with box prompts only, where the box almost always means the single structure
filling it, and its decoder collapsed that ambiguity into one convention: *the
content of the box is the target*. In our protocol the box is derived from the
expert's own outline, so MedSAM's assumption is correct by construction.

This single mechanism predicts five independent observations, each confirmed:

| Prediction | Observation |
|---|---|
| SAM should return sub-parts | 28.0% of masks under 0.7× true area, vs MedSAM's 11.3% |
| …but should not over-shoot more | over-segmentation identical: 6.7% vs 6.0% |
| SAM should be less consistent | inter-quartile range of area ratio 0.380 vs 0.274 |
| MedSAM should be more stable under box jitter | SAM moves ~60% more |
| MedSAM should fail on clicks | 4% converge vs 85% |

(Area statistics from a random 300-lesion sample of the test split, seed 0;
the expert fills 0.590 of the box, MedSAM 0.529, SAM 0.494.)

### 4.2 Why fine-tuning closes the gap

If the gap is a size convention, training should correct size errors and
little else. Measured on the same 300 lesions:

| Model and state | median area ratio | too small (<0.7×) | too large (>1.4×) | IQR |
|---|---|---|---|---|
| SAM zero-shot | 0.894 | **28.0%** | 6.7% | 0.380 |
| SAM trained | 1.032 | **1.3%** | **6.7%** | 0.193 |
| MedSAM zero-shot | 0.955 | 11.3% | 6.0% | 0.274 |
| MedSAM trained | 1.075 | 0.0% | **12.7%** | 0.296 |

SAM's under-segmentation falls by a factor of twenty-one while its
over-segmentation does not move at all. The fine-tune is not a general
improvement; it is a surgical correction of the one error that separated the
two models. SAM gains 2.7× more because it had 2.7× more of that error to lose.

The small residual advantage for SAM has the same explanation read backwards.
MedSAM's decoder was already committed to filling the box; pushed further in
the same direction it overshoots, and its over-segmentation doubles. **MedSAM's
prior is an asset when there is no training data and a liability once there
is.**

We state this as a well-supported interpretation, not a proof: a mask can have
the correct area and the wrong location, so showing that size calibration
improves alongside Dice does not establish that the former causes the latter.

### 4.3 What this means for an expert-in-the-loop tool

The measurements support a specific design rather than a general endorsement.

**Use both models.** MedSAM drafts the first mask from the box, where it is
better and more stable; SAM takes the corrective clicks, where MedSAM is
unusable. Nothing in our results supports choosing one.

**Train the decoder on your own annotator.** Twelve minutes on a laptop GPU
takes 77% of lesions past the acceptability threshold from a single box, and
makes the choice of checkpoint nearly irrelevant. For a team already producing
masks, this is the highest-return step available.

**Route review by uncertainty, not by confidence.** The perturbation score
finds 6 bad masks in 10 inside the first fifth reviewed, with no ground truth.
On SAM, the model's own predicted IoU already does this and the extra
computation is unnecessary.

**Keep the expert responsible for every mask.** The models outline healthy
mouths with full confidence and no uncertainty signal, and 17 of SAM's 30
worst masks are confident mistakes that the triage score cannot see. These
systems have no notion of "lesion" and no way to answer "nothing here"; they
are drafting tools, and the final judgement is not theirs.

---

## 5. Limitations

**The box comes from the expert's outline.** Every accuracy figure is
optimistic relative to a box a clinician draws unaided, and favours MedSAM
specifically, since a tight box around the target is its training
distribution. Condition 2 bounds the effect but does not remove it.

**One dataset, one annotation protocol, one annotator convention.** All
results are from Peradeniya. The trained decoder in particular has learned
that convention and has not been tested anywhere else; we would expect it to
transfer worse than the zero-shot models do.

**131 cancers.** Every statement about the most clinically important class
rests on 131 lesions (51 in the test split). The confidence intervals reflect
sampling, not the narrowness of this evidence.

**The class mapping is lossy**, as set out in §2.1: "normal variation" here
denotes benign pathology, not normal tissue.

**The simulated annotator knows the answer** when choosing where to click, so
click counts are a lower bound on real effort. We did not run a human study.

**We measured masks, clicks and review share — not minutes.** The claim that
this saves expert time is an inference from those proxies. Timing real
annotators is the obvious next step and we did not take it.

**Causal claims are inferences.** That MedSAM fails on clicks because it was
trained on boxes alone is read from its training script, not proven by
ablation. The account in §4.1–4.2 is consistent with five independent
observations but is not a controlled experiment.

**Fine-tuning was not evaluated on healthy mouths.** The training set
contained no lesion-free images, so there was nothing in it to teach the
decoder to return an empty mask; we would expect no improvement on condition 5,
but we did not measure it.

**Boundary metrics cover the zero-shot condition only.** HD95 and NSD were not
recomputed after fine-tuning.

---

## 6. Reproducibility

All code, results and figures are in the repository, with a README giving the
exact order of commands. Photographs, annotations, derived masks and the 19 GB
embedding cache are excluded by `.gitignore`; the per-lesion result files are
committed, so every number in this report can be checked without a GPU or
dataset access.

Measured on one RTX 4060 Laptop (8 GB): embedding cache ≈28 min per model;
box-prompt experiments ≈35 min; click loops ≈2 h; decoder training ≈12 min per
model.

**Division of work.** Part 1, data preparation, ground truth, patient-level
splits and the shared metrics module — Andy Silue. Part 2, models, prompt
simulation, click loops, decoder fine-tuning and the demo — Marc Metodakou.
Part 3, uncertainty score and its validation, failure analysis and report
figures — Osée Ado.

## 7. References

1. Kirillov A. et al. *Segment Anything.* ICCV 2023.
2. Ma J. et al. *Segment Anything in Medical Images.* Nature Communications 15, 654 (2024).
3. University of Peradeniya oral cavity dataset. Zenodo record 10664056.
