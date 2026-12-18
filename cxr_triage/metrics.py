"""Metrics chosen for a screening use case.

AUROC alone hides the question a clinician actually asks: at the threshold you'd
deploy, how many pneumonias do you miss? So the threshold is picked on the
validation set to hit a target sensitivity, then frozen and reported on test.
"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity is at least `target`."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    ok = np.where(tpr >= target)[0]
    return float(min(thr[ok[0]], 1.0))


def confusion_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    div = lambda a, b: a / b if b else float("nan")
    return {"threshold": threshold, "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn)}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    conf, acc, count = [], [], []
    for b in range(bins):
        m = idx == b
        conf.append(float(p[m].mean()) if m.any() else None)
        acc.append(float(y[m].mean()) if m.any() else None)
        count.append(int(m.sum()))
    return {"confidence": conf, "observed": acc, "count": count}


def bootstrap_ci(fn, y: np.ndarray, p: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for metric fn(y, p), resampling cases."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():  # need both classes
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summary(y: np.ndarray, p: np.ndarray, threshold: float, n_boot: int = 1000) -> dict:
    at = confusion_at(y, p, threshold)
    sens = lambda yy, pp: confusion_at(yy, pp, threshold)["sensitivity"]
    spec = lambda yy, pp: confusion_at(yy, pp, threshold)["specificity"]
    return {
        "n": int(len(y)), "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)), "auroc_ci": bootstrap_ci(roc_auc_score, y, p, n_boot),
        "auprc": float(average_precision_score(y, p)),
        "ece": ece(y, p),
        **at,
        "sensitivity_ci": bootstrap_ci(sens, y, p, n_boot),
        "specificity_ci": bootstrap_ci(spec, y, p, n_boot),
    }
