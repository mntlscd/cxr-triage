Threshold per finding chosen on validation for sensitivity >= 0.8; test list scored once.

| Model | Finding | ROC-AUC [95% CI] | PR-AUC [95% CI] | Prevalence | Sensitivity | False-alarm rate | Precision |
|---|---|---|---|---|---|---|---|
| logreg | Pneumonia | 0.595 [0.568, 0.621] | 0.028 [0.024, 0.034] | 0.022 | 0.856 | 0.749 | 0.025 |
| logreg | Pneumothorax | 0.610 [0.584, 0.634] | 0.163 [0.139, 0.188] | 0.104 | 0.860 | 0.781 | 0.113 |
| logreg | Cardiomegaly | 0.736 [0.711, 0.759] | 0.121 [0.093, 0.152] | 0.042 | 0.820 | 0.508 | 0.066 |
| resnet18 | Pneumonia | 0.638 [0.612, 0.663] | 0.035 [0.030, 0.041] | 0.022 | 0.868 | 0.739 | 0.025 |
| resnet18 | Pneumothorax | 0.835 [0.817, 0.853] | 0.382 [0.346, 0.419] | 0.104 | 0.895 | 0.419 | 0.199 |
| resnet18 | Cardiomegaly | 0.889 [0.872, 0.903] | 0.331 [0.282, 0.379] | 0.042 | 0.769 | 0.170 | 0.165 |
| densenet121 | Pneumonia | 0.667 [0.642, 0.694] | 0.041 [0.034, 0.050] | 0.022 | 0.865 | 0.698 | 0.027 |
| densenet121 | Pneumothorax | 0.838 [0.817, 0.856] | 0.392 [0.357, 0.431] | 0.104 | 0.916 | 0.491 | 0.178 |
| densenet121 | Cardiomegaly | 0.890 [0.873, 0.905] | 0.341 [0.293, 0.390] | 0.042 | 0.746 | 0.138 | 0.191 |
