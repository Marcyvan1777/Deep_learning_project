# Promptable segmentation of oral lesions: models and prompts

Role 2 contribution. Draft sections for the group report, to be edited
into the final document by Role 3. Every number here comes from
`outputs/report_tables.md`, which `scripts/report_tables.py` regenerates
from the two results files; nothing is transcribed by hand.

---

## Methods

### Models

We compare two promptable segmentation models of identical architecture,
so that any difference is attributable to the weights rather than to
model capacity:

| | checkpoint | parameters |
|---|---|---|
| SAM | `facebook/sam-vit-base` | ViT-B |
| MedSAM | `flaviagiammarino/medsam-vit-base` | ViT-B |

**Checkpoint identity.** Two MedSAM uploads circulate on Hugging Face and
they are not the same model. We compared all 315 parameter tensors of
each against SAM's:

| | identical to SAM | max abs. difference |
|---|---|---|
| `wanglab/medsam-vit-base` — vision encoder | 177 / 177 | 0.000 |
| `wanglab/medsam-vit-base` — mask decoder | 24 / 120 | 0.196 |
| `flaviagiammarino/medsam-vit-base` — vision encoder | 0 / 177 | 5.432 |
| `flaviagiammarino/medsam-vit-base` — mask decoder | 6 / 120 | 5.161 |

The `wanglab` checkpoint carries SAM's image encoder unchanged, matching
the April 2023 preprint, which freezes the image and prompt encoders and
fine-tunes only the mask decoder. The `flaviagiammarino` checkpoint has a
retrained image encoder, matching the published version, whose training
script optimises the image encoder and mask decoder together. We use the
latter and cite the published paper. Had we used the former, MedSAM's
image embeddings would have been bit-identical to SAM's, and the central
comparison of this report would have been SAM against itself.

The prompt encoder is byte-identical across all three checkpoints
(17 / 17 tensors), consistent with both MedSAM versions freezing it. This
matters for the click results below.

### Preprocessing

Both models accept a 1024x1024 input. We resize the longest side to 1024
preserving aspect ratio and zero-pad the short side, and we apply the
normalisation each checkpoint was trained with: ImageNet mean/std for
SAM, per-image min-max scaling to [0, 1] for MedSAM.

Using one normalisation for both would be simpler, and with the `wanglab`
checkpoint it would have been nearly harmless, because that image encoder
is SAM's. With the published checkpoint it is not. We measured the effect
on 60 lesions in a 2x2 of normalisation against geometry, comparing
MedSAM against itself so that no difference can be attributed to the
model:

| factor | paired effect on Dice | 95% CI |
|---|---|---|
| min-max instead of ImageNet | **+0.044** | [+0.019, +0.070] |
| letterbox instead of squash | +0.008 | [-0.006, +0.021] |

The normalisation matters and the geometry does not. We therefore use
min-max for MedSAM and keep the letterbox geometry, which is also what
the rest of the pipeline uses. MedSAM's own inference code squashes the
image to a square instead; our measurement found no advantage to that,
and the letterbox avoids distorting the 2.2:1 photographs in the dataset.

Feeding MedSAM ImageNet statistics would have cost it 0.044 Dice for a
reason unrelated to medical knowledge, in the comparison this report
exists to make.

### Embedding cache

SAM's cost is dominated by the image encoder, which depends only on the
image, while the mask decoder depends on the prompt and is light. Since
every experiment here applies many prompts to each image — 21 boxes per
lesion for the jitter study, up to 20 sequential clicks for the
interactive study — we encode each image once and cache the result.

The cache holds 2,271 images per model (every image carrying at least one
lesion), 4 MB each, 19 GB in total. Correctness is verified by a
self-test that runs the same lesion through the cached and uncached paths
and compares the masks pixel by pixel: 1 differing pixel in 15,925,248
for SAM and 0 for MedSAM, the former attributable to cuDNN selecting
different algorithms between runs for logits sitting on the threshold.

Without the cache the 140,658 box-prompt predictions reported below would
have required 140,658 image-encoder passes instead of 4,542.

### Ground truth and evaluation frame

Ground-truth masks come from Role 1, rasterised directly at the working
resolution (longest side 1024) rather than at full resolution and
downsampled, which keeps boundaries smooth enough for boundary metrics.

We score predictions in that same frame. The decoder emits a 256x256 mask
covering the padded square; we crop the padding and upsample once to the
working resolution, so neither the prediction nor the ground truth is
resampled to meet the other. Scoring at the photograph's full resolution
(up to 4608x3456) would require interpolating the ground truth by up to
20x in area, and 1024 is in any case the finest resolution at which the
image encoder holds any information.

Dice, IoU, HD95 and NSD are Role 1's implementations, used unmodified so
that one definition of each metric appears in this report.

### Evaluation set

3,358 lesion polygons are annotated. Role 1's preparation drops 7 whose
mask falls below 64 pixels at the working resolution, and 2 more are
excluded by quality control (one image whose clinical diagnosis
contradicts its class label, and one polygon that traces the whole oral
cavity rather than a lesion). **3,349 lesions remain**, and the unit of
analysis throughout is the lesion, not the image.

The 714 patients are split 500 train / 214 test at the patient level,
verified to place no patient on both sides. Since Role 2 trains nothing,
all results below are reported over the full set; the split is recorded
per row so that any subset can be reported without repeating the
computation.

### Experiment 1: prompt sensitivity

The `bbox` field in the annotation file is an oracle: it was derived from
the expert's polygon and therefore fits the lesion perfectly. No
clinician draws a box like that. We perturb it to measure what happens
when the prompt is realistic.

Each of the four box edges is moved independently by an amount drawn
uniformly from +/- f of that box's own side length, at f = 0, 10 and 20%.
Edges move independently so that a box can become too large or too small
rather than merely translated, and the displacement scales with the box
so that a 200-pixel lesion and a 3,000-pixel lesion are perturbed
comparably. Ten draws per lesion per non-zero level, with the random seed
derived from the annotation id so the perturbations reproduce exactly.

This yields 21 predictions per lesion per model: 1 unperturbed, 10 at
10%, 10 at 20%. 140,658 predictions in total.

### Experiment 2: interactive annotation effort

The box study asks how good a model is given a perfect rectangle. The
clinically relevant question is different: **how much work does the
expert have to do?** We simulate an annotator correcting the model by
clicking, following the protocol standard in the interactive
segmentation literature:

1. place the first positive click at the point deepest inside the lesion
2. compare the prediction to the ground truth
3. find the largest connected region where they disagree
4. click at the point deepest inside it, labelled positive if the model
   missed lesion there and negative if it spilled outside
5. repeat

The deepest point is used rather than the centroid because the centroid
of a crescent-shaped error region can fall outside it. All accumulated
clicks are re-sent at every step, since the model holds no state, and the
previous step's raw logits are fed back as a mask prompt, which is how
SAM is designed to be used interactively.

The metric is **NoC@80**, the number of clicks required to reach IoU
0.80, capped at 20.

**This simulated annotator is deliberately optimistic.** It knows the
ground truth and always clicks in the best available place; a real
clinician does neither. NoC as reported here is therefore a lower bound
on real annotation effort.

---

## Results

### Box prompts

With the annotation's own box, over 3,349 lesions:

| model | Dice | IoU | sd |
|---|---|---|---|
| SAM | 0.713 | 0.595 | 0.228 |
| MedSAM | **0.792** | **0.674** | 0.136 |

Paired per lesion, MedSAM exceeds SAM by **+0.079 Dice**
(95% CI +0.072 to +0.086) and is the better of the two on 65% of
lesions. All comparisons in this report are paired on the lesion: Dice
varies far more between lesions (0.00 to 1.00) than any effect measured
here (0.03 to 0.10), and a difference of group means would bury the
effect in that variation.

Note that MedSAM's standard deviation is also lower, 0.136 against 0.228.
It is both more accurate and more consistent across lesions.

### Prompt sensitivity

| model | jitter | box IoU | Dice | within-lesion spread | paired change |
|---|---|---|---|---|---|
| SAM | 0% | 1.000 | 0.713 | — | baseline |
| SAM | 10% | 0.826 | 0.678 | 0.087 | −0.036 [−0.039, −0.032] |
| SAM | 20% | 0.689 | 0.589 | 0.169 | −0.125 [−0.130, −0.119] |
| MedSAM | 0% | 1.000 | 0.792 | — | baseline |
| MedSAM | 10% | 0.826 | 0.759 | 0.055 | −0.034 [−0.035, −0.032] |
| MedSAM | 20% | 0.689 | 0.691 | 0.105 | −0.102 [−0.105, −0.099] |

Both models degrade, unambiguously at this sample size. Two observations.

**MedSAM's advantage widens as the prompt worsens.** Paired per lesion,
MedSAM minus SAM is +0.079 at 0%, +0.081 at 10% and **+0.102 at 20%**
(CI +0.096 to +0.108).

**MedSAM is also more stable.** The within-lesion spread is the standard
deviation of Dice across the ten draws, averaged over lesions. It is a
different failure from a falling mean: a model can hold its average and
still collapse on one draw in ten, and only the spread reveals that. At
20% jitter SAM's spread exceeds MedSAM's by **+0.063** (CI +0.059 to
+0.067) — SAM's output moves roughly 60% more under the same
perturbation.

For an expert-in-the-loop tool this is the more consequential property.
A model whose output changes substantially when the user redraws the same
box slightly differently is one the user stops trusting.

### Interactive clicks

| model | n | mean NoC | median | converged | IoU after 1 click | final Dice |
|---|---|---|---|---|---|---|
| SAM | 3,349 | 8.90 | **7** | **85%** | 0.357 | **0.898** |
| MedSAM | 3,349 | 19.71 | 20 | **4%** | 0.059 | 0.428 |

The mean NoC is censored, because a lesion that never converges is
recorded as the 20-click cap; it therefore understates true effort and
must be read with the convergence rate. Over converged lesions alone, SAM
needs 6.97 clicks on average (median 6) and MedSAM 12.34 (median 12).

Dice against click count, with each converged lesion's final score
carried forward:

| clicks | SAM | MedSAM |
|---|---|---|
| 1 | 0.461 | 0.105 |
| 3 | 0.708 | 0.267 |
| 5 | 0.811 | 0.355 |
| 7 | 0.855 | 0.401 |
| 10 | 0.882 | 0.433 |
| 14 | 0.893 | **0.441** |
| 20 | 0.898 | 0.428 |

**SAM's curve is the usable result.** Dice more than doubles within three
clicks, crosses 0.80 at five, and is effectively flat after seven:
clicks 10 through 20 add 0.016 in total. An annotation tool should
therefore stop soliciting clicks at around seven, because beyond that the
model has given what it has.

**MedSAM's curve declines after click 14.** Since converged lesions hold
their score by construction, that decline comes from lesions genuinely
getting worse as more clicks arrive. MedSAM is not merely insensitive to
point prompts; additional point prompts actively harm it.

By diagnostic class:

| class | SAM: NoC / converged | MedSAM: NoC / converged |
|---|---|---|
| cancer (n=131) | **5.36 / 95%** | 19.37 / 7% |
| normal variation (n=1,186) | 8.99 / 86% | 19.67 / 4% |
| OPMD (n=2,032) | 9.08 / 84% | 19.76 / 3% |

Cancer lesions are the easiest for both models, contrary to the intuition
that the most clinically serious class is the hardest. Oral cancers in
this dataset are larger and more sharply demarcated than OPMD lesions,
which is what promptable segmentation handles well.

### Why MedSAM fails on clicks

MedSAM fails from the first click (IoU 0.059 against SAM's 0.357) rather
than degrading across the loop, which points to the prompt type being
outside its training distribution rather than to weak refinement.

The published MedSAM was trained on box prompts exclusively: its training
script passes `points=None` to the prompt encoder on every step. The
prompt encoder itself is frozen and, as reported above, byte-identical to
SAM's. A click is therefore still encoded exactly as SAM would encode it,
while the image encoder and mask decoder — both retrained, on box prompts
alone — no longer interpret that encoding.

We did not isolate this experimentally. Running MedSAM's decoder on SAM's
image embeddings with a point prompt would separate the two
possibilities, and we note it as the obvious follow-up.

### Model self-assessment

Both models output a predicted IoU alongside each mask, requiring no
ground truth. It is the only quality signal available at deployment.

| model | mean predicted IoU | mean true Dice | Spearman | pairwise agreement |
|---|---|---|---|---|
| SAM | 0.877 | 0.713 | **0.688** | 75% |
| MedSAM | 0.632 | 0.792 | 0.362 | 62% |

The two are **inverted**: MedSAM is the more accurate model while
reporting the lower confidence. Predicted IoU is therefore meaningless
for comparing models and should never be reported as a quality measure.

Within a single model it does rank lesions usefully, and here the better
model is the worse-calibrated one: SAM's confidence predicts its own
Dice roughly twice as well as MedSAM's does. A triage tool that routes
low-confidence cases to a human would work better on the less accurate
model — a result worth stating plainly, because the natural assumption is
the reverse.

### Summary

| | box prompts | click prompts |
|---|---|---|
| **MedSAM** | +0.079 Dice, ~60% more stable, advantage grows with jitter | collapses: 4% converge, degrades past click 14 |
| **SAM** | lower and less stable | works: median 7 clicks, 85% converge, 0.898 final Dice |

Neither model dominates, and each result traces to how the model was
trained. MedSAM's medical fine-tuning buys accuracy and robustness on the
prompt type it was trained with, at the cost of the interactive
refinement SAM retains. For an expert-in-the-loop annotation tool on this
dataset, the two are complementary rather than competing: MedSAM for the
initial box-prompted mask, SAM for corrective clicking.

---

## Limitations

1. **The simulated annotator is optimistic.** It knows the ground truth
   and always clicks at the best available point. Real NoC will be
   higher, so the figures here are a lower bound on annotation effort.
2. **NoC is censored at 20 clicks.** The mean understates true effort and
   is only interpretable with the convergence rate beside it.
3. **MedSAM's click failure is explained, not isolated.** The mechanism
   is inferred from its published training procedure and from the weight
   comparison, not demonstrated by ablation.
4. **Ground truth is a single annotator's polygon.** No inter-annotator
   agreement is available, so Dice near the upper end may be at the level
   of annotation noise rather than model error.
5. **Box prompts come from the annotation.** Even unjittered, they are
   derived from the same polygon used to score the prediction, which is
   more favourable than a box drawn independently.
6. **Two failure modes recur** and are not captured by mean Dice: lesions
   only a few pixels across, and thin elongated annotations along the
   gingival margin, where both models return a compact region instead.
