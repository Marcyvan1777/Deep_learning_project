# Project A, Role 2 - results

  QA   : dropping 2 lesions flagged by Student 1
  split: all patients
  box-prompt predictions: 140658
  click-loop lesions    : 6698

## Box prompt, unperturbed (the oracle box)

  model         n     Dice      IoU       sd
  sam        3349   0.7132   0.5949   0.2277
  medsam     3349   0.7920   0.6739   0.1361

  MedSAM minus SAM, paired on 3349 lesions: +0.0789  [+0.0722, +0.0856]  higher
  MedSAM is the better of the two on 65% of lesions.

## Box jitter

  model     level  box IoU      Dice    spread    paired d               95% CI verdict
  sam          0%    1.000    0.7132    0.0000           -             baseline -
  sam         10%    0.826    0.6776    0.0870     -0.0356   [-0.0388, -0.0323] lower
  sam         20%    0.689    0.5885    0.1686     -0.1246   [-0.1303, -0.1189] lower
  medsam       0%    1.000    0.7920    0.0000           -             baseline -
  medsam      10%    0.826    0.7585    0.0552     -0.0335   [-0.0353, -0.0318] lower
  medsam      20%    0.689    0.6905    0.1053     -0.1015   [-0.1045, -0.0986] lower

  'spread' is the standard deviation of Dice across the draws WITHIN
  one lesion, averaged over lesions. It is a different failure from a
  falling mean: a model can hold its average and still collapse on one
  draw in ten, and only the spread shows that.

  MedSAM minus SAM at each level, paired per lesion:
        0%  n=3349  +0.0789  [+0.0722, +0.0856]  higher
       10%  n=3349  +0.0809  [+0.0750, +0.0869]  higher
       20%  n=3349  +0.1020  [+0.0961, +0.1078]  higher

  Spread, SAM minus MedSAM at 20%: +0.0633  [+0.0594, +0.0672]  higher
  A positive value means SAM's output moves more under the same
  perturbation, i.e. MedSAM is the more stable of the two.

## The model's own predicted IoU

  This needs no ground truth, so it is the only quality signal
  available at deployment. It is NOT comparable between models: the
  two report on different scales, and below they are inverted with
  respect to actual Dice. Use it only to rank lesions within one model.

  model    mean score mean Dice   Spearman agrees with Dice on
  sam          0.877     0.713      0.688   75% of random lesion pairs
  medsam       0.632     0.792      0.362   62% of random lesion pairs

## Clicks: NoC@80

  A lesion that never reaches 0.80 is recorded as the click cap, so
  the mean is censored and understates the true effort. The share
  that converged has to be read with it, and the median is the more
  robust summary.

  model         n   mean NoC   median    converged IoU 1 click Dice final
  sam        3349       8.90        7          85%      0.357      0.898
  medsam     3349      19.71       20           4%      0.059      0.428

  Converged lesions only (the censoring removed):
  model         n   mean NoC   median
  sam        2851       6.97        6
  medsam      125      12.34       12

  By class, mean NoC / share converged:
  class                sam               medsam          
  cancer                5.36 /  95% (131)  19.37 /   7% (131)
  normal_variation      8.99 /  86% (1186)  19.67 /   4% (1186)
  opmd                  9.08 /  84% (2032)  19.76 /   3% (2032)

## Clicks: Dice against click count

  A lesion that converges stops being clicked, so its last score is
  carried forward. Without that the mean at high click counts would
  be taken over the hard lesions alone and would fall as k rises,
  which is survivorship, not degradation.

  clicks  sam       medsam  
  1         0.4608    0.1052
  2         0.6096    0.2042
  3         0.7083    0.2670
  4         0.7716    0.3165
  5         0.8105    0.3551
  6         0.8366    0.3818
  7         0.8546    0.4005
  8         0.8673    0.4154
  9         0.8766    0.4259
  10        0.8816    0.4325
  11        0.8858    0.4373
  12        0.8887    0.4405
  13        0.8916    0.4407
  14        0.8934    0.4408
  15        0.8947    0.4398
  16        0.8957    0.4386
  17        0.8968    0.4365
  18        0.8971    0.4338
  19        0.8978    0.4311
  20        0.8982    0.4277

## MedSAM on click prompts

  model     IoU 1 click    IoU final    converged
  sam             0.357        0.817          85%
  medsam          0.059        0.308           4%

  MedSAM fails from the first click rather than degrading over the
  loop. Its prompt encoder is frozen and byte-identical to SAM's
  (17/17 tensors), while its image encoder and mask decoder were
  retrained on box prompts alone - its training script passes
  points=None. So a click is still encoded correctly and the rest of
  the model no longer interprets it. The causal step is inference
  from the training setup, not something measured here.
