# Chest X-ray pneumonia triage

A fine-tuned DenseNet-121 that scores pediatric chest X-rays for pneumonia, evaluated the way you would before a clinical pilot: a fixed operating point chosen for sensitivity, calibrated probabilities, confidence intervals, failure analysis, and a worklist simulation. It also benchmarks the model against a general-purpose vision LLM on the same images.

> Research project on a public dataset. Not a medical device, not validated for clinical use.

## Why triage, not diagnosis

In most reading rooms the problem isn't that radiologists can't see pneumonia. It's that the study sits in a queue behind dozens of normal ones. A model doesn't have to replace the read to be useful. It has to push the likely-positive studies to the top without missing many. That changes what to optimize:

- **Sensitivity first.** A false alarm costs a radiologist a few seconds. A missed pneumonia sits at the bottom of the queue. The threshold is set on the validation set to catch at least 95% of pneumonia cases, then frozen before touching the test set.
- **Calibrated scores.** If the model says 0.8, roughly 80% of studies with that score should be pneumonia. Otherwise a score can't be used to rank or explain anything.
- **Queue impact.** The headline number is how much earlier pneumonia cases get read, not accuracy.

## Results

DenseNet-121, best checkpoint at epoch 12. Threshold 0.955, chosen on validation for ≥95% sensitivity and then frozen.

| Test set (n=624, 62.5% pneumonia) | Value | 95% CI |
|---|---|---|
| AUROC | 0.992 | 0.983 to 0.998 |
| AUPRC | 0.993 | |
| Sensitivity | 0.977 | 0.961 to 0.990 |
| Specificity | 0.966 | 0.943 to 0.987 |
| PPV / NPV | 0.979 / 0.962 | |
| ECE before → after temperature scaling | 0.040 → 0.041 | |
| Missed pneumonia / false alarms | 9 / 8 | |

| ROC and PR | Calibration | Confusion matrix |
|---|---|---|
| ![](reports/roc_pr.png) | ![](reports/calibration.png) | ![](reports/confusion.png) |

**Worklist simulation.** Across 500 simulated reading queues of 100 studies at 15% pneumonia prevalence, sorting by model score moved 99% of pneumonia cases into the first quarter of the queue, compared with 26% when read in arrival order. The average pneumonia case moved from the middle of the queue (49th percentile) to near the top (8th percentile).

## What the results revealed

**The validation set is too easy.** Validation AUROC was 0.9996, close to perfect, while test AUROC was 0.992. That gap explains three other things in this run:

- **The threshold came out very high (0.955).** It was tuned on data the model separates almost perfectly, so it's stricter than it needs to be on test. Two of the four misses below scored 0.57 and 0.74 and would have been caught at a lower threshold.
- **Temperature scaling had no effect** (T = 1.04). There's little to learn about calibration from validation data the model already gets right.
- **Early stopping never triggered.** Validation AUROC sat near 0.999 from the first epoch, so it gave no signal to stop on, and training ran all 12 epochs.

The likely cause is that PneumoniaMNIST's validation split is a random 10% of the original training pool, while the test split was collected separately. If images from the same patient land in both train and validation, validation overstates performance. The test set is the honest measure here.

**The calibration curve is noisy in the middle.** Almost every prediction is near 0 or near 1, so the middle bins hold only a few images each and swing widely. The model is confident on nearly everything, including the cases it gets wrong.

## Where it fails

The most confident misses and false alarms on the test set, with Grad-CAM heatmaps:

![](reports/failures.png)

- **Missed pneumonia:** the heatmaps are small, focused spots over the heart and spine, and in one case below the lung fields. The model wasn't attending to the lungs on these films, which points to subtle findings it didn't learn to pick up.
- **False alarms:** all four scored 1.00, so the model was fully confident and wrong. Several of these films appear rotated or framed differently from typical studies. Some may also be label errors, which this dataset is known to contain. Telling the two apart would need a radiologist's review.

## How it works

| Step | Choice | Why |
|---|---|---|
| Data | PneumoniaMNIST at 224px, official splits (4,708 / 524 / 624) | Same images as the Kaggle pediatric set, but with a usable validation split. The Kaggle release has 16 validation images, too few to set a threshold or fit calibration. |
| Model | DenseNet-121, ImageNet weights, single-logit head | Standard starting point for chest X-rays. ResNet-18 is available for faster runs. |
| Augmentation | Small crops, ±7° rotation, brightness/contrast. **No horizontal flips.** | Flipping a chest film moves the heart to the right side, which is a real anatomical variant, not a harmless augmentation. |
| Class imbalance | Positive-class weight = negatives / positives | The training split is about 74% pneumonia. Without weighting the model leans toward always predicting pneumonia. |
| Training | AdamW, cosine LR schedule, early stopping on validation AUROC | AUROC is threshold-free, so it's the right signal before the operating point is chosen. |
| Calibration | Temperature scaling on validation logits | Fixes overconfidence with one parameter and doesn't change the ranking. |
| Threshold | Highest threshold with ≥95% sensitivity on validation | Chosen once, then frozen for test. |
| Uncertainty | 1,000-sample bootstrap CIs on test metrics | With 624 test images, a point estimate alone overstates how much we know. |
| Explainability | Grad-CAM on the last dense block | Shows what drove a score. It's a sanity check, not localization. |
| Triage | Simulated reading queues at 15% prevalence | The test split is 62.5% pneumonia, where any ordering looks good. A realistic prevalence makes the comparison meaningful. |

Training took about 30 seconds per epoch on a Colab T4 GPU.

## Fine-tuned CNN vs. a vision LLM

General vision LLMs can read X-rays with no training, so it's worth asking whether a fine-tuned CNN is still the right tool. `llm_baseline.py` runs both on the same balanced test sample and compares AUROC, sensitivity and specificity, latency, and cost per image. Responses are cached so reruns don't re-bill.

```bash
export ANTHROPIC_API_KEY=...
python -m cxr_triage.llm_baseline --run runs/densenet121 --n 200
```

## Limitations

- **One population.** The source data (Kermany et al., 2018) is pediatric patients aged 1 to 5 from a single hospital in Guangzhou. Performance on adults, other hospitals, or other scanners is unknown, and likely lower.
- **Optimistic validation split,** as described above. The operating threshold and calibration inherit that optimism.
- **Binary label.** Bacterial and viral pneumonia are merged. Other findings (effusion, cardiomegaly, lines and tubes) aren't modeled, so "routine" means "no pneumonia pattern detected," not "normal study."
- **No external validation.** Results come from one dataset.
- **No demographic data,** so subgroup performance can't be checked.
- **Grad-CAM is coarse.** It can highlight a region for the wrong reason, which is why the failure gallery is part of the evaluation.

## Run it

Training needs a GPU. The easiest path is Colab: open `notebooks/colab_train.ipynb`, set the runtime to T4 GPU, and run all cells.

Locally:

```bash
pip install -r requirements.txt
python -m cxr_triage.train --out runs/densenet121        # downloads data on first run
python -m cxr_triage.evaluate --run runs/densenet121     # writes reports/
python -m cxr_triage.app --run runs/densenet121          # Gradio demo at localhost:7860
```

Tests run the full pipeline (train, evaluate, demo, LLM comparison with a fake client) on synthetic images, so they need no download and no API key:

```bash
pytest -q
```

## Layout

```
cxr_triage/
  data.py           PneumoniaMNIST loader, transforms, synthetic set for tests
  model.py          Backbones and Grad-CAM target layers
  train.py          Fine-tuning with class weighting and early stopping
  calibration.py    Temperature scaling
  metrics.py        Operating point, sensitivity/specificity, ECE, bootstrap CIs
  evaluate.py       Full evaluation and report figures
  triage.py         Worklist simulation
  gradcam.py        Grad-CAM and overlays
  llm_baseline.py   Vision LLM comparison
  app.py            Gradio demo
notebooks/          Colab training notebook
tests/              Unit and end-to-end tests
reports/            Metrics and figures from the latest run
```

## Next

- Fit the threshold and calibration on a held-out half of the test set instead of the optimistic validation split, and compare
- Run the vision LLM comparison and add results
- External validation on RSNA Pneumonia Detection, without retraining
- Multi-label model on CheXpert so "routine" can mean more than "no pneumonia"

## References

- Kermany et al. "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning." *Cell*, 2018.
- Yang et al. "MedMNIST v2." *Scientific Data*, 2023.
- Guo et al. "On Calibration of Modern Neural Networks." *ICML*, 2017.
- Selvaraju et al. "Grad-CAM." *ICCV*, 2017.
- Rajpurkar et al. "CheXNet." 2017.