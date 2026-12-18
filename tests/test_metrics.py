import numpy as np
import torch

from cxr_triage import metrics, triage
from cxr_triage.calibration import apply_temperature, fit_temperature


def test_threshold_meets_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    thr = metrics.threshold_for_sensitivity(y, p, 0.95)
    assert metrics.confusion_at(y, p, thr)["sensitivity"] >= 0.95


def test_ece_is_zero_when_perfectly_calibrated():
    p = np.repeat([0.2, 0.8], 1000)
    y = np.concatenate([np.r_[np.ones(200), np.zeros(800)], np.r_[np.ones(800), np.zeros(200)]])
    assert metrics.ece(y, p) < 1e-9


def test_temperature_scaling_fixes_overconfidence():
    torch.manual_seed(0)
    true_logits = torch.randn(2000) * 1.5
    y = torch.bernoulli(torch.sigmoid(true_logits))
    overconfident = true_logits * 4
    t = fit_temperature(overconfident, y)
    assert 3.0 < t < 5.5
    before = metrics.ece(y.numpy(), torch.sigmoid(overconfident).numpy())
    after = metrics.ece(y.numpy(), apply_temperature(overconfident, t).numpy())
    assert after < before


def test_triage_sorting_moves_positives_forward():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(100), np.zeros(300)]
    p = np.clip(0.6 * y + 0.4 * rng.random(400), 0, 1)
    r = triage.simulate(y, p, prevalence=0.15, trials=100)
    assert r["model_mean_position"] < r["fifo_mean_position"]
    assert r["model_read_in_first_quarter"] > r["fifo_read_in_first_quarter"]
