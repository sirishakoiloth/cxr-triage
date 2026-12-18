# Chest X-ray pneumonia triage

A fine-tuned DenseNet-121 that scores pediatric chest X-rays for pneumonia, evaluated the way you would before a clinical pilot: a fixed operating point chosen for sensitivity, calibrated probabilities, confidence intervals, failure analysis, and a worklist simulation. It also benchmarks the model against a general-purpose vision LLM on the same images.

> Research project on a public dataset. Not a medical device, not validated for clinical use.

## Why triage, not diagnosis

In most reading rooms the problem isn't that radiologists can't see pneumonia. It's that the study sits in a queue behind dozens of normal ones. A model doesn't have to replace the read to be useful. It has to push the likely-positive studies to the top without missing many. That changes what to optimize:

- **Sensitivity first.** A false alarm costs a radiologist a few seconds. A missed pneumonia sits at the bottom of the queue. The threshold is set on the validation set to catch at least 95% of pneumonia cases, then frozen before touching the test set.
- **Calibrated scores.** If the model says 0.8, roughly 80% of studies with that score should be pneumonia. Otherwise a score can't be used to rank or explain anything.
- **Queue impact.** The headline number is how much earlier pneumonia cases get read, not accuracy.

## Results

<!-- Paste from reports/results.md after running the Colab notebook. Don't fill this in by hand. -->

| Test set (n=624) | Value | 95% CI |
|---|---|---|
| AUROC | | |
| Sensitivity at frozen threshold | | |
| Specificity | | |
| ECE before → after calibration | | |

| ROC and PR | Calibration |
|---|---|
| ![](reports/roc_pr.png) | ![](reports/calibration.png) |

**Worklist simulation.** <!-- e.g. "At 15% prevalence, X% of pneumonia cases are read in the first quarter of the queue, vs. 25% in arrival order." -->

**Where it fails.** The most confident misses and false alarms, with Grad-CAM:

![](reports/failures.png)

<!-- Write 2-3 sentences on what you see in these images. This is the part reviewers read most closely. -->

## Fine-tuned CNN vs. a vision LLM

<!-- Paste reports/llm_comparison.md here, then one or two sentences on what it means. -->

General vision LLMs can read X-rays with no training at all, so it's worth asking whether a fine-tuned CNN is still the right tool. `llm_baseline.py` runs both on the same balanced test sample and compares AUROC, sensitivity and specificity, latency, and cost per image.

## How it works

| Step | Choice | Why |
|---|---|---|
| Data | PneumoniaMNIST at 224px, official splits (4,708 / 524 / 624) | Same images as the Kaggle pediatric set, but with a usable validation split. The Kaggle release has 16 validation images, too few to set a threshold or fit calibration. |
| Model | DenseNet-121, ImageNet weights, single-logit head | Standard starting point for chest X-rays. ResNet-18 is available for faster runs. |
| Augmentation | Small crops, ±7° rotation, brightness/contrast. **No horizontal flips.** | Flipping a chest film moves the heart to the right side, which is a real anatomical variant, not a harmless augmentation. |
| Class imbalance | Positive-class weight = negatives / positives | The training split is about 74% pneumonia. Without weighting the model leans toward always predicting pneumonia. |
| Training | AdamW, cosine LR schedule, early stopping on validation AUROC | AUROC is threshold-free, so it's the right signal before the operating point is chosen. |
| Calibration | Temperature scaling on validation logits | Fixes overconfidence with one parameter and doesn't change the ranking (AUROC stays the same). |
| Threshold | Highest threshold with ≥95% sensitivity on validation | Chosen once, then frozen for test. |
| Uncertainty | 1,000-sample bootstrap CIs on test metrics | With 624 test images, a point estimate alone overstates how much we know. |
| Explainability | Grad-CAM on the last dense block | Shows what drove a score. It's a sanity check, not localization. |
| Triage | Simulated reading queues at 15% prevalence | The test split is 62% pneumonia, where any ordering looks good. A realistic prevalence makes the comparison meaningful. |

## Limitations

- **One population.** The source data (Kermany et al., 2018) is pediatric patients aged 1 to 5 from a single hospital in Guangzhou. Performance on adults, other hospitals, or other scanners is unknown, and likely lower.
- **Binary label.** Bacterial and viral pneumonia are merged. Other findings (effusion, cardiomegaly, lines and tubes) aren't modeled, so "routine" means "no pneumonia pattern detected," not "normal study."
- **No external validation.** The obvious next step is testing on a different dataset (RSNA Pneumonia Detection or CheXpert) without retraining.
- **No demographic data,** so subgroup performance can't be checked.
- **Grad-CAM is coarse.** It can highlight the right lung field for the wrong reason (text markers, positioning). The failure gallery is there to catch exactly that.

## Run it

Training needs a GPU. The easiest path is Colab: open `notebooks/colab_train.ipynb`, set the runtime to T4 GPU, and run all cells. Training takes about 10 to 20 minutes.

Locally:

```bash
pip install -r requirements.txt
python -m cxr_triage.train --out runs/densenet121        # downloads data on first run
python -m cxr_triage.evaluate --run runs/densenet121     # writes reports/
python -m cxr_triage.app --run runs/densenet121          # Gradio demo at localhost:7860

export ANTHROPIC_API_KEY=...
python -m cxr_triage.llm_baseline --run runs/densenet121 --n 200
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

- External validation on RSNA Pneumonia Detection, without retraining
- Multi-label model on CheXpert so "routine" can mean more than "no pneumonia"
- DICOM input and a worklist integration (HL7/FHIR) instead of PNG uploads

## References

- Kermany et al. "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning." *Cell*, 2018.
- Yang et al. "MedMNIST v2." *Scientific Data*, 2023.
- Guo et al. "On Calibration of Modern Neural Networks." *ICML*, 2017.
- Selvaraju et al. "Grad-CAM." *ICCV*, 2017.
- Rajpurkar et al. "CheXNet." 2017.
