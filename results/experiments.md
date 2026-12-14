## Learning curves (kept epoch = best validation mean ROC-AUC)

| Run | Kept epoch | Train-subset mean AUC | Val mean AUC | Gap | Train-subset loss | Val loss |
|---|---|---|---|---|---|---|
| resnet18 | 4 of 8 | 0.865 | 0.818 | +0.047 | 0.0695 | 0.0749 |
| densenet121 | 4 of 8 | 0.878 | 0.823 | +0.055 | 0.0695 | 0.0739 |
| r18_scratch | 8 of 8 | 0.834 | 0.786 | +0.048 | 0.0759 | 0.0788 |

## Training-set size (ResNet18, validation ROC-AUC at kept epoch)

| Training patients | Images | Pneumonia | Pneumothorax | Cardiomegaly | Mean | Train-subset mean AUC |
|---|---|---|---|---|---|---|
| 10% | 7634 | 0.602 | 0.759 | 0.853 | 0.738 | 0.895 |
| 25% | 19074 | 0.662 | 0.758 | 0.885 | 0.768 | 0.816 |
| 50% | 38177 | 0.673 | 0.814 | 0.910 | 0.799 | 0.861 |
| 100% | 75658 | 0.712 | 0.824 | 0.918 | 0.818 | 0.865 |

## ImageNet initialisation vs random initialisation (ResNet18, same recipe)

| Initialisation | Pneumonia | Pneumothorax | Cardiomegaly | Mean (val) | Mean (test) |
|---|---|---|---|---|---|
| ImageNet | 0.712 | 0.824 | 0.918 | 0.818 | 0.787 |
| Random | 0.691 | 0.758 | 0.908 | 0.786 | 0.757 |

## Leakage: what the validation split promises vs. the patient-disjoint test list (ResNet18)

| Train/val split | Val mean ROC-AUC (estimate) | Test mean ROC-AUC (unseen patients) | Overestimate |
|---|---|---|---|
| by patient (ours) | 0.818 | 0.787 | +0.030 |
| by image (leaky) | 0.806 | 0.798 | +0.008 |

Note: the two validation splits hold different images, and the test list is more positive-rich than train/val; the leakage effect is the DIFFERENCE between the two rows' overestimates.

## Seed variance (ResNet18, 3 seeds: initialisation of the head, data order, augmentation)

| Finding | Val ROC-AUC mean ± sd | Test ROC-AUC mean ± sd |
|---|---|---|
| Pneumonia | 0.705 ± 0.015 | 0.652 ± 0.012 |
| Pneumothorax | 0.832 ± 0.008 | 0.830 ± 0.017 |
| Cardiomegaly | 0.920 ± 0.007 | 0.885 ± 0.006 |

## DenseNet121 minus ResNet18, test ROC-AUC (paired patient bootstrap, 1000 resamples)

| Finding | Difference | 95% CI | Share of resamples with DenseNet121 better |
|---|---|---|---|
| Pneumonia | +0.028 | [+0.009, +0.048] | 0.999 |
| Pneumothorax | +0.003 | [-0.008, +0.013] | 0.706 |
| Cardiomegaly | +0.002 | [-0.005, +0.009] | 0.689 |
