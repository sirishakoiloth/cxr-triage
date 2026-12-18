# Results

Model: `densenet121` (epoch 12). Temperature 1.04. Threshold 0.955, chosen on validation for ≥95% sensitivity.

| Metric (test) | Value | 95% CI |
|---|---|---|
| AUROC | 0.992 | 0.983 to 0.998 |
| AUPRC | 0.993 | |
| Sensitivity | 0.977 | 0.961 to 0.990 |
| Specificity | 0.966 | 0.943 to 0.987 |
| PPV / NPV | 0.979 / 0.962 | |
| ECE before → after calibration | 0.040 → 0.041 | |
| Missed pneumonia (FN) / false alarms (FP) | 9 / 8 of 624 | |

**Worklist simulation** (500 queues of 100 studies at 15% prevalence): pneumonia cases read in the first quarter of the queue went from 26% (arrival order) to 99% (sorted by model score).
