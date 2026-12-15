<div class="titleblock">
<h1>Promptable Segmentation for Expert-in-the-Loop Annotation of Oral Lesions</h1>
<p class="sub">Evaluating SAM and MedSAM on Smartphone Images</p>
<p class="authors">Andy Silue &nbsp;&nbsp; Marc Metodakou &nbsp;&nbsp; Osée Ado</p>
<p class="affil">aivancity School for Technology, Business &amp; Society, Paris-Cachan</p>
<p class="affil">Deep Learning Method Applications, PGE4. Project A: Foundation Models</p>
<p class="meta">December 2026 &nbsp;·&nbsp; Code and data: <a href="https://github.com/Marcyvan1777/Deep_learning_project"><code>github.com/Marcyvan1777/Deep_learning_project</code></a></p>
</div>

<div class="abstract">
<h3>Abstract</h3>

Pixel-level lesion masks are the most expensive annotation an oral cancer dataset
needs. We ask whether a promptable foundation model can turn a rough expert input
into a usable mask, and evaluate SAM and MedSAM on 3,349 expert-outlined lesions
from 3,000 smartphone photographs of the oral cavity (University of Peradeniya,
Sri Lanka) under five conditions chosen to mirror annotation practice.

Zero-shot with a box prompt, MedSAM reaches 0.792 mean Dice against SAM's 0.713
(paired difference +0.079, 95% CI [+0.072, +0.086]). The ordering reverses under
corrective clicks: SAM reaches IoU 0.80 in a median of 7 clicks on 85% of lesions,
MedSAM on 4%. An uncertainty score derived from perturbed prompts, computed
without ground truth, places roughly 6 bad masks in 10 within the most uncertain
fifth of the data against 2 in 10 at random. Both models return a confident mask
on healthy mouths.

Training only the mask decoder, 4,058,340 parameters in twelve minutes on one 8 GB
laptop GPU, raises SAM to 0.849 and MedSAM to 0.842 on a held-out, patient-disjoint
test split, which removes MedSAM's advantage. We then identify the cause. It is not
better medical features, since the image encoder stays frozen throughout training
and the gap still closes; it is a size convention. SAM returns a mask under 0.7
times the expert's area on 28.0% of lesions against MedSAM's 11.3%, with identical
over-segmentation, and training reduces SAM's figure to 1.3% while leaving
over-segmentation unchanged.

We conclude that these models are usable as a drafting assistant under expert
review, and not as an autonomous detector.

</div>

## 1 Introduction

### 1.1 The problem

Oral cancer has a five-year survival above 80% when caught early and below 40% when
caught late, and the gap is largely a detection problem. Training a model to assist
that detection requires annotated photographs, and the most useful annotation, a
pixel-level lesion mask, is also the most expensive. An oral pathologist must trace
a boundary by hand, lesion by lesion. For a dataset of a few thousand images this
amounts to weeks of specialist time, which is precisely the resource that screening
programmes in low-resource settings lack.

An expert-in-the-loop workflow attacks the cost rather than the task. The system
proposes a mask together with a confidence estimate, and the expert accepts,
corrects or rejects it. No annotation becomes final without that confirmation, so
correctness is preserved while the expert's time shifts from drawing to judging.

The proposing step is where a promptable foundation model might fit. The Segment
Anything Model (SAM) segments whatever a box or a click indicates, with no
task-specific training, and MedSAM is its medical adaptation, fine-tuned on roughly
one million medical image-mask pairs.

### 1.2 Why the answer is not obvious

Neither model was built for this. SAM's training distribution is web photographs of
everyday objects. MedSAM's is dominated by radiology: CT, MRI and X-ray, largely
greyscale and anatomically stereotyped. Oral photographs are RGB smartphone
close-ups of a wet, specular, deformable cavity, with variable lighting, saliva
highlights, teeth and shadow, and with lesion boundaries that are frequently
ambiguous even to the expert. That ambiguity is not incidental. It is the reason
the annotation is expensive in the first place.

A second difficulty is that "does it work?" is not a single question. A mask good
enough to accept is a different property from a mask cheap to correct, and both
differ from whether the model can indicate which of its masks to distrust. A tool
can be excellent at one and useless at another, and only the combination determines
whether an annotator saves time.

### 1.3 Approach

We therefore treat the question as five separate experimental conditions, each with
its own measurement:

1. Is the mask good enough? Dice and IoU from an exact box prompt, per class.
2. Does it survive a rough box? The same, with the box perturbed by 10% and 20%.
3. Is correcting it cheap? Clicks needed to reach an acceptable mask.
4. Does it flag its own mistakes? An uncertainty score from perturbed prompts.
5. Does it invent lesions? Behaviour on photographs containing no lesion.

We then complete the two stretch goals set by the project brief, fine-tuning the
mask decoder and building an interactive demo. We use the first as an experiment
rather than merely a result, because freezing the encoder during training turns out
to discriminate between two competing explanations of the zero-shot ordering.

### 1.4 Contributions

1. A five-condition benchmark of SAM and MedSAM on 3,349 oral lesions, with paired
   confidence intervals throughout and results reported per class.
2. Evidence that the choice of MedSAM checkpoint determines the comparison. The
   widely used `wanglab` weights carry SAM's image encoder unchanged, so a benchmark
   built on them compares SAM with itself (Section 3.1).
3. A decoder fine-tune that lifts both models to 0.84–0.85 Dice in twelve minutes on
   consumer hardware and removes the difference between them.
4. A mechanistic account of why, supported by five independent predictions and a
   direct measurement of predicted against true mask area (Sections 5.1 and 5.2).
5. An open-source implementation and a working demo.

## 2 Data and ground truth

### 2.1 Dataset

The University of Peradeniya oral cavity dataset (Zenodo record 10664056) holds
3,000 smartphone photographs from 714 patients, with lesion polygons in a
COCO-like format and per-patient metadata. It is open, de-identified, and the only
recommended dataset carrying lesion polygons, which is why it is the benchmark
here.

### 2.2 Class mapping

The brief requires the four-class schema *normal, normal variation, OPMD, oral
cancer*, and requires the mapping to be documented. The dataset's own categories
differ. Table 1 gives the mapping we use.

<p class="tabcap"><strong>Table 1:</strong> Mapping from the dataset's categories to the project schema.</p>

| Dataset category | Project schema | Lesions |
|---|---|---|
| Healthy | normal | 0 (no polygon; 729 photographs) |
| Benign | normal variation | 1,186 |
| OPMD | OPMD | 2,032 |
| Oral cancer | oral cancer | 131 |

This mapping is lossy, and the resulting label is misleading. The dataset's
*benign* class is not anatomical variation. It contains vesiculobullous disease
(279 lesions), candidiasis (164), erythema multiforme (79), recurrent aphthous
ulceration (61), allergy (37), orofacial granulomatosis (36) and pemphigus (15),
among others. These are real pathologies that happen to be benign. Reading "normal
variation" as "a normal mouth" would be wrong, and every per-class result for that
class should be read as benign pathology. We report it under the brief's name for
comparability across groups and record the discrepancy here, because it would
otherwise propagate silently into any model trained on these labels.

The only genuinely normal images are the 729 photographs labelled Healthy, which
carry no polygon. They are excluded from segmentation accuracy and form the basis
of condition 5.

### 2.3 From polygons to masks

<figure>
<img src="../outputs/figures/deck_groundtruth.png">
<figcaption><strong>Figure 1:</strong> The ground truth, left to right: the photograph as the phone recorded it, the expert polygon (34 vertices in this example), and the binary mask it becomes. Every Dice, IoU and click in this report is measured against the third panel. This lesion is unusually large, covering 35% of the image where the median is 2.6%, and should not be read as typical.</figcaption>
</figure>

Three details in this conversion are easy to get wrong, and silent when they are.

**EXIF orientation.** Phones record rotation in metadata rather than in the pixel
array. Roughly 5% of photographs stop matching their annotation if the rotation is
ignored, and nothing raises an error. The mask simply lands in the wrong place and
the Dice is quietly wrong.

**Patient matching.** Patients are matched to photographs by longest common prefix
of the file name. Trimming the final component instead merges distinct patients,
which would corrupt the patient-level split.

**The annotation format is not standard COCO.** The polygon field is flat rather
than nested, and the `area` field does not agree with the polygon, so areas are
recomputed from the geometry.

### 2.4 Quality control and splits

Automated checks flag lesions whose geometry is implausible: degenerate polygons,
lesions outside the oral cavity, masks too small to score. Nine lesions are
removed, seven of them smaller than 64 px at working size and two flagged by the
checks. This leaves 3,349 lesions from 622 patients.

Splits are at the patient level over all 714 patients, 500 train against 214 test.
Of the 622 patients carrying a retained lesion, 435 fall in the training half
(2,330 lesions) and 187 in the test half (1,019 lesions). No patient appears on
both sides, so no mouth is seen in both training and evaluation.

The class distribution is heavily imbalanced: 2,032 OPMD, 1,186 normal variation,
and 131 cancers. Every statement about the most clinically serious class rests on
those 131 lesions.

## 3 Methods

### 3.1 Models, and which MedSAM

Both models are a ViT-B SAM: 315 parameter tensors across an image encoder
(89,670,912 parameters), a prompt encoder (6,220) and a mask decoder (4,058,340).
The architecture is identical, so any difference we measure is training rather than
design.

Which MedSAM checkpoint is used is not a detail. It decides the experiment. Two are
in circulation under the same name, and we compared all 315 tensors of each against
`facebook/sam-vit-base`.

<p class="tabcap"><strong>Table 2:</strong> Tensor-by-tensor comparison of two MedSAM checkpoints against SAM.</p>

| Checkpoint | Block | Identical to SAM | Max abs. difference |
|---|---|---|---|
| `wanglab/medsam-vit-base` | image encoder | **177 / 177** | 0.000 |
| | mask decoder | 24 / 120 | 0.196 |
| `flaviagiammarino/medsam-vit-base` (ours) | image encoder | **0 / 177** | 5.432 |
| | mask decoder | 6 / 120 | 5.161 |

The `wanglab` checkpoint carries SAM's image encoder unchanged. It corresponds to
the April 2023 preprint, which freezes the encoders and fine-tunes only the
decoder. Had we used it, MedSAM's image embeddings would have been bit-identical to
SAM's, and our headline comparison would have been SAM against SAM with a slightly
different decoder. The 0.079 gap would largely not exist.

We use `flaviagiammarino/medsam-vit-base`, which has a retrained image encoder and
corresponds to the published paper, whose training script optimises encoder and
decoder together. This is the right choice, but it has a consequence for reading
our results and anyone else's. A reported MedSAM result is uninterpretable unless
the checkpoint is stated, and part of the spread between published MedSAM
evaluations is likely to be this rather than the data.

The prompt encoder is byte-identical across all three checkpoints (17 of 17),
consistent with both MedSAM versions freezing it. This matters for interpreting
condition 3, because whatever happens to MedSAM under clicks cannot be caused by
how a click is encoded.

Each model receives the input normalisation it was trained with. We note that
`wanglab` ships a preprocessor configuration byte-identical to SAM's while the
model in fact expects ImageNet statistics, which is another way to produce
plausible-looking but wrong numbers.

### 3.2 The embedding cache

The image encoder consumes almost the whole cost of a forward pass and does not
depend on the prompt. We therefore compute each image's embedding once per model
and cache it, for 2,271 images across 2 models, occupying 19 GB on disk.

A prompt then costs 0.011 s instead of 0.741 s. This is what makes the scale of the
study possible on one laptop GPU, at 140,658 box predictions and 6,698 click loops,
and it is also what makes the fine-tune cheap, since the encoder never runs during
training at all.

### 3.3 Prompt simulation

**Box prompts.** The exact bounding box of the expert polygon (condition 1), then
each edge displaced independently by up to 10% or 20% of its size, with ten draws
per level (condition 2). This gives 21 predictions per lesion per model.

**Click prompts** (condition 3). A simulated annotator inspects the current mask,
finds the largest connected error region, and clicks at its centre: positive if the
region is missed lesion, negative if it is spilled background. The model re-predicts
with all clicks so far, capped at 20. This annotator knows the ground truth, so the
effort it measures is a lower bound on real effort.

### 3.4 Metrics

Everything is scored in a common work frame, with the longest side at 1024, aspect
preserved and no padding, by a single shared metrics module. Every number in this
report is therefore comparable with every other.

We report Dice and IoU, together with two boundary metrics: HD95, the 95th
percentile of the distance between predicted and true boundaries, and Normalised
Surface Dice (NSD) at a tolerance of 1% of the image diagonal. Paired differences
carry a bootstrap 95% confidence interval over lesions.

Following the brief, Dice ≥ 0.8 is the acceptability threshold. We also report the
band below 0.5 separately as *wrong*, because masks there are not corrections but
restarts.

### 3.5 The uncertainty score

The score perturbs the box by 10%, asks the model ten times, and measures the mean
pairwise disagreement among the ten masks. No ground truth enters this computation,
which is the entire point, since at deployment there is none. We validate it
afterwards against ground truth in three ways: rank correlation with true Dice,
AUROC for separating masks below Dice 0.5, and the triage curve an annotator would
actually experience.

### 3.6 Decoder fine-tuning

Only the mask decoder is trained. The image encoder and prompt encoder stay frozen,
and because embeddings are cached the encoder never runs. A training step is a 4 MB
disk read plus a forward and backward pass over 4,058,340 parameters, which is why
the whole procedure fits on an 8 GB laptop GPU in about twelve minutes per model.

Training uses the training half only, 2,140 lesions from 391 patients, with 44
further patients (190 lesions) carved out of that half to choose the epoch. We use
AdamW at learning rate 1e-4 with cosine decay, batch size 4, 12 epochs, and Dice
plus binary cross-entropy on the decoder's native 256×256 logits. The box prompt and
the scoring path are identical to the zero-shot runs, so the only thing that changes
is the weights. The 1,019 test lesions are read exactly once, after the epoch has
been chosen.

Training loss falls from 0.24 to 0.12 over twelve epochs while held-out Dice stops
improving after the first, so the models overfit early. SAM's best epoch is 10 and
MedSAM's is 2. As a correctness check, our evaluation path reproduces the
already-recorded zero-shot Dice to within 2.1e-4 over 120 lesions, which confirms
that the before-and-after figures are the same measurement rather than two different
ones.

## 4 Results

### 4.1 Condition 1: accuracy from an exact box

<p class="tabcap"><strong>Table 3:</strong> Mean Dice from the exact box prompt, by class. All 3,349 lesions.</p>

| Class | n | SAM Dice | MedSAM Dice |
|---|---|---|---|
| Oral cancer | 131 | 0.803 | **0.860** |
| Normal variation (benign) | 1,186 | 0.717 | **0.792** |
| OPMD | 2,032 | 0.705 | **0.788** |
| All lesions | 3,349 | 0.713 | **0.792** |

Mean IoU is 0.595 for SAM and 0.674 for MedSAM. The paired difference is +0.0789
[+0.0722, +0.0856] in MedSAM's favour, and MedSAM is the better of the two on 65%
of lesions.

<figure>
<img src="../outputs/figures/deck_bands.png">
<figcaption><strong>Figure 2:</strong> What the three quality bands look like on real lesions. Left, a good mask (Dice 0.92) that an expert would accept after a nudge. Centre, partly right (0.66), where the model found part of the lesion and missed the rest. Right, wrong (0.05), where the model latched onto a different structure entirely. The distinction matters operationally, because the first two are corrections and the third is a restart.</figcaption>
</figure>

<p class="tabcap"><strong>Table 4:</strong> Distribution of mask quality. The mean understates the difference between the models.</p>

| Model and class | wrong (<0.5) | partly right (0.5–0.8) | good (≥0.8) |
|---|---|---|---|
| SAM, all lesions | 13.8% | 41.8% | 44.4% |
| MedSAM, all lesions | **3.3%** | 41.2% | **55.5%** |
| SAM, cancers | 8.4% | 25.2% | 66.4% |
| MedSAM, cancers | **0.8%** | 20.6% | **78.6%** |

What separates the two models is the *wrong* column. SAM produces a restart-grade
mask four times more often overall and ten times more often on cancers.

The most clinically serious class is also the best segmented, which is the right way
round for this application. Cancers in this dataset are larger, with a median of
3.4% of the image against 1.4% for normal variation, and more sharply bounded.

### 4.2 Condition 2: robustness to a rough box

The box in the annotation file fits the lesion perfectly, which no clinician draws.
Condition 2 asks what happens when it does not.

<figure>
<img src="../outputs/figures/report_jitter.png">
<figcaption><strong>Figure 3:</strong> Left: mean Dice as each box edge is displaced by up to 10% and 20% of its size, with ten draws per lesion. Both models degrade, but SAM degrades faster, so the gap widens from +0.079 to +0.102. Right: the standard deviation of Dice across the ten draws of a single lesion, averaged over lesions. This is a distinct failure from a falling mean, since a model can hold its average while collapsing on one draw in ten.</figcaption>
</figure>

<p class="tabcap"><strong>Table 5:</strong> Mean Dice under box perturbation, 3,349 lesions, paired per lesion.</p>

| Prompt | SAM Dice | MedSAM Dice | gap |
|---|---|---|---|
| Exact box | 0.713 | 0.792 | +0.079 |
| Box moved by 10% | 0.678 | 0.759 | +0.081 |
| Box moved by 20% | 0.589 | 0.691 | **+0.102** |

Within-lesion spread at the 20% level is 0.169 for SAM and 0.105 for MedSAM, a
paired difference of +0.063 [+0.059, +0.067]. SAM's output moves about 60% more
under the same perturbation.

Stability is not cosmetic. A tool that returns a visibly different mask when the
user redraws what they consider the same box is a tool people stop trusting. It is
also the property condition 4 exploits.

### 4.3 Condition 3: the cost of correction

<figure>
<img src="../outputs/figures/report_clicks.png">
<figcaption><strong>Figure 4:</strong> Mean Dice after N corrective clicks from the simulated annotator. SAM more than doubles its Dice in three clicks and passes the acceptability threshold at five. MedSAM fails from the first click, and its mean declines after click 14, so additional clicks make it worse rather than better.</figcaption>
</figure>

<p class="tabcap"><strong>Table 6:</strong> Corrective-click effort. The cap is 20 clicks, so MedSAM's median is censored.</p>

| Measure | SAM | MedSAM |
|---|---|---|
| Median clicks to IoU 0.80 | **7** | 20 (cap) |
| Share reaching IoU 0.80 | **85%** | 4% |
| Dice after 1 click | 0.461 | 0.105 |
| Dice after 20 clicks | 0.898 | 0.428 |

By class, SAM needs a mean of 5.4 clicks on cancers (95% converge), 9.0 on normal
variation (86%) and 9.1 on OPMD (84%). MedSAM converges on 3 to 7% regardless of
class.

MedSAM fails from the first click rather than degrading over the loop. Its prompt
encoder is byte-identical to SAM's and frozen (Section 3.1), so the click is still
encoded correctly. MedSAM's published training script passes `points=None`, so the
rest of the model was never trained to interpret one. We state this causal step as
an inference from the training setup, not as something we established by ablation.

The practical consequence shapes the tool. The two models are complementary rather
than competing: MedSAM gives the better first mask from a box, and SAM takes the
corrections. Nothing in our results supports choosing one.

### 4.4 Condition 4: does the model know when it is wrong?

<figure>
<img src="../outputs/figures/triage_curves.png">
<figcaption><strong>Figure 5:</strong> The triage curve an annotator would experience, with masks sorted from most to least uncertain against the share of bad masks (Dice below 0.5) found. Reviewing the most uncertain fifth retrieves about 6 bad masks in 10, against 2 in 10 when reviewing in arbitrary order. The score uses no expert outline anywhere in its computation.</figcaption>
</figure>

The score correlates with true Dice at Spearman −0.44 for SAM, and separates masks
below Dice 0.5 with AUROC 0.76 for MedSAM.

The honest comparison is not against chance, however, but against the model's own
predicted IoU, which costs nothing to obtain.

<p class="tabcap"><strong>Table 7:</strong> AUROC for identifying masks below Dice 0.5, free signal against computed signal.</p>

| Model | own confidence (AUROC) | perturbation score (AUROC) |
|---|---|---|
| SAM | **0.83** | does not beat it |
| MedSAM | 0.62 | **0.76** |

The method therefore earns its place on MedSAM, which is the model we want for the
first mask anyway, and is redundant on SAM. We note in addition that the two models'
self-reported confidence is inverted with respect to true Dice across models. SAM
reports mean confidence 0.877 at 0.713 Dice, MedSAM 0.632 at 0.792. It can rank
lesions within one model and must never be used to compare models.

Only 109 masks fall below Dice 0.5 for MedSAM, so its AUROC and triage figures rest
on a small sample and are correspondingly less stable.

### 4.5 Condition 5: behaviour with no lesion

<figure>
<img src="../outputs/figures/healthy_examples.png">
<figcaption><strong>Figure 6:</strong> The three healthy photographs on which SAM was most confident. In each case it has cleanly outlined the tongue, with a predicted IoU above 1.0. The model is not inventing tissue. It is separating the most salient object inside the box, on a question nobody asked it.</figcaption>
</figure>

On the 729 Healthy photographs (16,026 predictions), the models have no "nothing
here" answer. Given a box they return a mask, and SAM returned an empty one only 5
times out of 3,645. Confidence offers no help at all, at 0.80 on a healthy mouth
against 0.79 on a lesion image prompted at random.

The failure is therefore not hallucination in the usual sense. SAM has no notion of
a lesion. It separates objects, and it is right to be confident about the object it
found. That is why a confident mask cannot be read as a detection, and why an expert
must remain responsible for every mask.

The random boxes are not perfectly size-matched across groups, at 9%, 3% and 15% of
the oral cavity, so the group comparison here is approximate.

### 4.6 Failure modes

<figure>
<img src="../outputs/figures/failure_thin.jpg">
<figcaption><strong>Figure 7:</strong> The second recurring failure. The expert outline (green) traces a thin strip of tissue along the gum, and both models return a compact blob. SAM scores Dice 0.00 and MedSAM 0.01. The box is satisfied and the shape is wrong.</figcaption>
</figure>

Two failures recur across both models. The first is tiny lesions, a few pixels
across, where a small absolute error is a large relative one. The second is thin,
elongated lesions along the gum line, where both models return a compact region
because a compact region is what fills a box.

Of SAM's thirty worst masks, 13 fall inside the most uncertain fifth, so the triage
score does find them. The other 17 are confident mistakes: the model is sure, the
ten perturbed boxes agree with each other, and the mask is still wrong. No
uncertainty score built from prompt perturbation can see those, and this is the
structural limit of the approach in condition 4.

### 4.7 Stretch goal 1: fine-tuning the mask decoder

<figure>
<img src="../outputs/figures/report_finetune.png">
<figcaption><strong>Figure 8:</strong> Mean Dice before and after training the mask decoder, by class, on the 1,019 held-out test lesions. Both models improve on every class, but SAM improves far more, and the two converge to the same place. Cancers gain least because they were already well segmented.</figcaption>
</figure>

<p class="tabcap"><strong>Table 8:</strong> Effect of decoder fine-tuning on the held-out test split, paired per lesion.</p>

| Model | zero-shot | trained decoder | paired gain | 95% CI | better on |
|---|---|---|---|---|---|
| SAM | 0.7090 | **0.8485** | +0.1395 | [+0.128, +0.152] | 86.5% |
| MedSAM | 0.7906 | **0.8416** | +0.0510 | [+0.046, +0.056] | 78.9% |

Mean IoU rises from 0.574 to 0.749 for SAM and to 0.737 for MedSAM. Against the
brief's threshold, the share of lesions at Dice ≥ 0.8 rises from 43.9% to 77.0% for
SAM and from 54.0% to 74.7% for MedSAM, from a single box with no corrective clicks.
The share below 0.5 falls to 1.0% for both.

This changes the project's conclusion. Zero-shot, MedSAM leads by 0.082 on this
split. After training, SAM leads by 0.0068 [+0.0032, +0.0104]. The interval excludes
zero, so the reversal is measurable, but seven thousandths of Dice is not a visible
difference. The correct statement is that the gap disappears rather than reverses,
and that both models converge to 0.84–0.85, which suggests the ceiling here is set
by the task and the ground truth rather than by the model.

### 4.8 Boundary metrics

<p class="tabcap"><strong>Table 9:</strong> Boundary accuracy, zero-shot box prompt, 1,019 test lesions, work frame.</p>

| Model | Dice | HD95 mean | HD95 median | NSD |
|---|---|---|---|---|
| SAM | 0.7090 | 49.0 px | 36.1 px | 0.6848 |
| MedSAM | **0.7906** | **41.3 px** | **28.3 px** | **0.7172** |

MedSAM leads on both boundary measures as well as on overlap, so the zero-shot
ordering is not an artefact of choosing overlap as the measure.

The boundary metrics also reveal what Dice hides. Among masks scoring between 0.78
and 0.82, which by overlap are effectively the same mask, HD95 ranges from 4 px to
217 px. A boundary that tracks the lesion edge and one that bulges a centimetre past
it are indistinguishable in Dice and entirely different amounts of work to repair.
Two of SAM's 1,019 masks are empty, both OPMD. HD95 is undefined with no predicted
boundary, so those rows are excluded from its mean rather than filled with a number.

## 5 Discussion

### 5.1 What MedSAM's zero-shot advantage actually is

The intuitive explanation is that medical pre-training gives MedSAM better features.
Our fine-tuning experiment rules that out. The image encoder is frozen throughout
training, so SAM's features never change by a single parameter. If the advantage
lived in the encoder, training SAM's decoder alone could not have closed the gap. It
closed it completely, and the two models' per-lesion predictions converged, with
mean absolute difference falling from 0.130 to 0.039 and correlation rising from
0.474 to 0.838, despite encoders that share zero tensors.

We propose instead that MedSAM is a model that has given up ambiguity. SAM is
trained to be promptable at several valid granularities, since a box may mean an
object, a part of it, or its neighbour, and SAM's decoder is built to hold that
open. MedSAM was fine-tuned on medical images with box prompts only, where the box
almost always means the single structure filling it, and its decoder collapsed that
ambiguity into one convention: the content of the box is the target. In our protocol
the box is derived from the expert's own outline, so MedSAM's assumption is correct
by construction.

A single mechanism yields five independent predictions, each of which holds.

<p class="tabcap"><strong>Table 10:</strong> Five predictions of the ambiguity account, against measurement.</p>

| Prediction | Observation |
|---|---|
| SAM should return sub-parts of the lesion | 28.0% of masks under 0.7× true area, against MedSAM's 11.3% |
| but should not overshoot more | over-segmentation identical: 6.7% against 6.0% |
| SAM should be less consistent | inter-quartile range of area ratio 0.380 against 0.274 |
| MedSAM should be more stable under box jitter | SAM's output moves about 60% more (Section 4.2) |
| MedSAM should fail on clicks | 4% converge against 85% (Section 4.3) |

Area statistics come from a random 300-lesion sample of the test split, seed 0. For
scale, the expert's own mask fills 0.590 of the box, MedSAM fills 0.529 and SAM
0.494.

The second row is the one that discriminates. If MedSAM were merely more aggressive,
biased toward larger masks, it would overshoot more often. It does not. It is not
bigger, but better calibrated to what the box means.

### 5.2 Why fine-tuning closes the gap

If the gap is a size convention, then training should correct size errors and little
else. That is testable, and it holds.

<figure>
<img src="../outputs/figures/report_area.png">
<figcaption><strong>Figure 9:</strong> Predicted mask area divided by the expert's area, on the same 300 test lesions. Left, zero-shot: SAM (blue) has a long tail into the "too small" region that MedSAM (amber) largely lacks. Right, after training only the decoder: that tail is gone for both, and the two distributions sit on top of each other around 1.0. MedSAM's trained distribution is slightly the wider of the two.</figcaption>
</figure>

<p class="tabcap"><strong>Table 11:</strong> Predicted area against expert area, before and after decoder training, 300 test lesions.</p>

| Model and state | median area ratio | too small (<0.7×) | too large (>1.4×) | IQR |
|---|---|---|---|---|
| SAM zero-shot | 0.894 | **28.0%** | 6.7% | 0.380 |
| SAM trained | 1.032 | **1.3%** | **6.7%** | 0.193 |
| MedSAM zero-shot | 0.955 | 11.3% | 6.0% | 0.274 |
| MedSAM trained | 1.075 | 0.0% | **12.7%** | 0.296 |

SAM's under-segmentation falls by a factor of twenty-one, while its
over-segmentation does not move at all, at 6.7% before and 6.7% after. The fine-tune
is not a general improvement but a surgical correction of the one error that
separated the two models. SAM gains 2.7 times more because it had 2.7 times more of
that error to lose.

The small residual advantage for SAM has the same explanation read backwards.
MedSAM's decoder was already committed to filling the box. Pushed further in the
same direction, it overshoots, and its over-segmentation doubles while its spread
widens. After training, SAM is the better-calibrated of the two, with median ratio
1.032 against 1.075 and IQR 0.193 against 0.296. MedSAM's prior is an asset when
there is no training data and a liability once there is.

We state this as a well-supported interpretation rather than a proof. A mask can
have the correct area and the wrong location, so showing that size calibration
improves alongside Dice does not establish that the former causes the latter. A
controlled test, for instance training SAM with a loss that penalises only area
error, would settle it, and we did not run one.

### 5.3 What this means for an expert-in-the-loop tool

The measurements support a specific design rather than a general endorsement.

**Use both models.** MedSAM drafts the first mask from the box, where it is more
accurate and markedly more stable, and SAM takes the corrective clicks, where MedSAM
is unusable. The two failures are complementary and the combination costs nothing
but memory.

**Train the decoder on your own annotator.** Twelve minutes on a laptop GPU takes
77% of lesions past the acceptability threshold from a single box, and makes the
choice of checkpoint nearly irrelevant. For any team already producing masks this is
the highest-return step available, and it should be repeated whenever the annotation
convention changes, because what it learns is that convention.

**Route review by uncertainty, not by confidence.** The perturbation score finds 6
bad masks in 10 within the first fifth reviewed, using no ground truth. On SAM the
model's own predicted IoU already does this and the extra tenfold computation is
unnecessary. On MedSAM it is worth its cost.

**Keep the expert responsible for every mask.** The models outline healthy mouths
with full confidence and no uncertainty signal, and 17 of SAM's 30 worst masks are
confident mistakes the triage score cannot see. These systems have no notion of a
lesion and no way to answer "nothing here". They are drafting tools, and the final
judgement is not theirs.

## 6 Limitations

**The box comes from the expert's outline.** Every accuracy figure is optimistic
relative to a box a clinician draws unaided, and the optimism is not symmetric,
because a tight box around the target is exactly MedSAM's training distribution.
Condition 2 bounds the effect but does not remove it.

**The checkpoint question cuts both ways.** Our results describe
`flaviagiammarino/medsam-vit-base` and are not comparable with evaluations using
`wanglab/medsam-vit-base`, which carries SAM's encoder (Section 3.1). Readers
comparing our numbers with published MedSAM results should check which checkpoint
those used.

**One dataset, one annotation protocol, one annotator convention.** All results come
from Peradeniya. The trained decoder in particular has learned that convention, and
we would expect it to transfer worse than the zero-shot models do. The Cairo dataset
was available as a second test set and we did not reach it.

**131 cancers.** Every statement about the most clinically important class rests on
131 lesions, 51 of them in the test split. The confidence intervals describe
sampling noise, not the narrowness of this evidence base.

**The class mapping is lossy**, as set out in Section 2.2, where "normal variation"
denotes benign pathology rather than normal tissue.

**The simulated annotator knows the answer** when choosing where to click, so click
counts are a lower bound on real effort, and an optimistic one. We ran no human
study.

**We measured masks, clicks and review share, not minutes.** The claim that this
saves expert time is an inference from proxies. Timing real annotators is the
obvious next step and we did not take it.

**Causal claims are inferences.** That MedSAM fails on clicks because it was trained
on boxes alone is read from its training script, not proven by ablation. The account
in Sections 5.1 and 5.2 is consistent with five independent observations but is not
a controlled experiment.

**Fine-tuning was not evaluated on healthy mouths.** The training set contained no
lesion-free images, so there was nothing in it to teach the decoder to return an
empty mask. We would expect no improvement on condition 5, but we did not measure
it, and if a trained decoder outlines healthy tissue more confidently that would
matter.

**Boundary metrics cover the zero-shot condition only.** HD95 and NSD were not
recomputed after fine-tuning.

## 7 Stretch goal 2: the demo

<figure>
<img src="../outputs/figures/demo_final_frame.png">
<figcaption><strong>Figure 10:</strong> The demo on a cancer lesion from the test split. The user has drawn two rough strokes over the lesion (left), and the rectangle bounding them becomes the box prompt. On the right, the model's mask in amber over the expert outline in green. Here the strokes were drawn carelessly and the Dice is only 0.350, while the uncertainty score reports 0.274 and flags the mask as worth a look. The tool is behaving correctly: it produced a poor mask and said so.</figcaption>
</figure>

`scripts/demo_app.py` is a Gradio application. The user draws over a lesion, and the
bounding rectangle of the strokes becomes the box prompt, or switches to a second tab
and places corrective clicks. Any of four models can be selected: SAM or MedSAM,
zero-shot or with the trained decoder. Any of the 3,349 dataset lesions can be
loaded, or a new photograph uploaded.

Beside the mask it reports three quantities: the model's own predicted IoU, the
prompt-perturbation uncertainty computed live over ten redrawn boxes, and, when the
photograph is one of the dataset's, the Dice against the expert outline. The first
prompt on a photograph costs 0.75 s because the encoder must run, and every prompt
after that costs 0.29 s from the cache.

It serves on `127.0.0.1` and never calls `launch(share=True)`, so no public tunnel
is created and no clinical photograph leaves the machine.

Figure 11 is a complete session, so a reader with no Python installed can follow
what the tool does without running anything. The same session is committed as an
animated recording at `outputs/demo/demo_sam_medsam.gif`, which plays in any browser.
The repository is public, so no account and no installation are needed to watch it:

<p class="url"><a href="https://github.com/Marcyvan1777/Deep_learning_project/blob/main/outputs/demo/demo_sam_medsam.gif">github.com/Marcyvan1777/Deep_learning_project/blob/main/outputs/demo/demo_sam_medsam.gif</a></p>

<figure>
<img src="../outputs/figures/demo_storyboard.png">
<figcaption><strong>Figure 11:</strong> One full session, from an empty application to a scored mask. The user selects a model, filters the 3,349 dataset lesions, loads a cancer from the test split, draws two rough strokes, and presses Segment. The last panel shows the result together with the three numbers the tool reports: the model's own predicted IoU (0.597), the prompt-perturbation uncertainty (0.274, flagged as worth a look), and the Dice against the expert outline (0.350). The strokes here were deliberately careless, which is why the Dice is poor and the uncertainty is high.</figcaption>
</figure>

To run it:

```
python -u scripts/demo_app.py          # http://127.0.0.1:7860
```

## 8 Reproducibility

All code, results and figures are in the repository, with a README giving the exact
order of commands. Photographs, annotations, derived masks and the 19 GB embedding
cache are excluded by `.gitignore`, while the per-lesion result files are committed,
so every number in this report can be checked without a GPU or dataset access. This
document is generated from `docs/report.md` by `python scripts/build_report.py`.

Measured on one RTX 4060 Laptop (8 GB): embedding cache about 28 min per model,
box-prompt experiments about 35 min, click loops about 2 h, decoder training about
12 min per model, boundary metrics about 5 min.

**Division of work.** Part 1, covering data preparation, polygon-to-mask conversion,
patient-level splits, quality control and the shared metrics module: Andy Silue.
Part 2, covering models, prompt simulation, click loops, decoder fine-tuning and the
demo: Marc Metodakou. Part 3, covering the uncertainty score and its three
validations, failure analysis and report figures: Osée Ado.

## 9 Future work

Three steps would follow, in order of value per unit of effort.

**Time a real annotator.** Everything here is a proxy. A half-day study with one
pathologist, drawing from scratch against correcting a draft, would convert the whole
report into a number anyone can act on.

**Test transfer.** Run the trained decoder on the Cairo dataset. If it holds, the
fine-tune is a general recipe. If it collapses, it is a per-dataset step, and that is
just as useful to know.

**Give the model a way to say nothing.** Condition 5 is the one failure with no
mitigation in our results. Training with healthy images and empty targets is the
obvious experiment, and our training set deliberately contained none.

## References

<div class="refs">

[1] Kirillov, A., Mintun, E., Ravi, N., et al. Segment Anything. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023.

[2] Ma, J., He, Y., Li, F., Han, L., You, C., Wang, B. Segment Anything in Medical Images. *Nature Communications*, 15, 654, 2024.

[3] Jayasinghe, R. D., et al. A dataset of oral cavity photographs with lesion annotations. Zenodo, record 10664056.

</div>
