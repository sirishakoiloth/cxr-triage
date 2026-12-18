"""Evaluate a trained checkpoint the way you'd evaluate it before a clinical pilot.

    python -m cxr_triage.evaluate --run runs/densenet121

1. Fit a temperature on validation logits (calibration).
2. Pick the operating threshold on validation to hit the target sensitivity.
3. Freeze both and report on the untouched test split, with bootstrap CIs.
4. Plot ROC/PR, reliability before/after calibration, and the confusion matrix.
5. Show the most confident misses and false alarms with Grad-CAM overlays.
6. Simulate a reading worklist at realistic prevalence.

Writes <run>/deploy.json (temperature + threshold, used by the demo app) and
reports/ (metrics.json, results.md, figures).
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from cxr_triage import metrics, triage  # noqa: E402
from cxr_triage.calibration import apply_temperature, fit_temperature  # noqa: E402
from cxr_triage.data import load_splits  # noqa: E402
from cxr_triage.gradcam import GradCAM, overlay  # noqa: E402
from cxr_triage.model import build_model, cam_layer, predict_logits  # noqa: E402


def load_checkpoint(run: Path, device: str):
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def plot_curves(y, p, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, lw=2)
    ax[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax[0].set(xlabel="False positive rate (1 - specificity)", ylabel="Sensitivity", title="ROC, test")
    prec, rec, _ = precision_recall_curve(y, p)
    ax[1].plot(rec, prec, lw=2)
    ax[1].axhline(y.mean(), ls="--", color="gray", lw=1, label=f"prevalence {y.mean():.2f}")
    ax[1].set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", title="Precision-recall, test")
    ax[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_reliability(y, p_raw, p_cal, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    for p, label in ((p_raw, "before"), (p_cal, "after temperature scaling")):
        r = metrics.reliability(y, p)
        pts = [(c, o) for c, o in zip(r["confidence"], r["observed"]) if c is not None]
        ax.plot(*zip(*pts), "o-", label=f"{label} (ECE {metrics.ece(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set(xlabel="Predicted probability", ylabel="Observed pneumonia rate", title="Calibration, test")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(c: dict, out: Path) -> None:
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                color="white" if v > m.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Normal", "Pneumonia"])
    ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Test, threshold {c['threshold']:.2f}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_failures(ds, model, arch, y, p, thr, size, device, out: Path, k: int = 4) -> None:
    fn = [i for i in np.argsort(p) if y[i] == 1 and p[i] < thr][:k]          # most confident misses
    fp = [i for i in np.argsort(-p) if y[i] == 0 and p[i] >= thr][:k]        # most confident false alarms
    rows = [("Missed pneumonia", fn), ("False alarm", fp)]
    if not fn and not fp:
        return
    cam = GradCAM(model, cam_layer(model, arch))
    fig, axes = plt.subplots(2, k, figsize=(2.6 * k, 5.6), squeeze=False)
    for r, (title, idxs) in enumerate(rows):
        for c in range(k):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(idxs):
                continue
            i = idxs[c]
            x, _ = ds[i]
            heat, _ = cam(x.unsqueeze(0).to(device))
            gray = np.asarray(ds.raw_image(i).convert("L").resize((size, size)), dtype=np.float32) / 255
            ax.imshow(overlay(gray, heat))
            ax.set_title(f"{title}\np={p[i]:.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fmt_ci(ci) -> str:
    return f"{ci[0]:.3f} to {ci[1]:.3f}"


def write_markdown(s: dict, out: Path) -> None:
    t, tr = s["test"], s["triage"]
    lines = [
        "# Results", "",
        f"Model: `{s['arch']}` (epoch {s['epoch']}). Temperature {s['temperature']:.2f}. "
        f"Threshold {s['threshold']:.3f}, chosen on validation for ≥{s['target_sensitivity']:.0%} sensitivity.", "",
        "| Metric (test) | Value | 95% CI |", "|---|---|---|",
        f"| AUROC | {t['auroc']:.3f} | {fmt_ci(t['auroc_ci'])} |",
        f"| AUPRC | {t['auprc']:.3f} | |",
        f"| Sensitivity | {t['sensitivity']:.3f} | {fmt_ci(t['sensitivity_ci'])} |",
        f"| Specificity | {t['specificity']:.3f} | {fmt_ci(t['specificity_ci'])} |",
        f"| PPV / NPV | {t['ppv']:.3f} / {t['npv']:.3f} | |",
        f"| ECE before → after calibration | {s['ece_raw_test']:.3f} → {t['ece']:.3f} | |",
        f"| Missed pneumonia (FN) / false alarms (FP) | {t['fn']} / {t['fp']} of {t['n']} | |",
        "",
        f"**Worklist simulation** ({tr['trials']} queues of {tr['queue_size']} studies at "
        f"{tr['prevalence']:.0%} prevalence): pneumonia cases read in the first quarter of the queue went from "
        f"{tr['fifo_read_in_first_quarter']:.0%} (arrival order) to {tr['model_read_in_first_quarter']:.0%} "
        f"(sorted by model score).",
    ]
    out.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/densenet121")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    ap.add_argument("--triage-prevalence", type=float, default=0.15)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run, rep = Path(args.run), Path(args.reports)
    rep.mkdir(parents=True, exist_ok=True)
    model, ckpt = load_checkpoint(run, device)
    splits = load_splits(args.data_root, ckpt["size"], args.synthetic)

    lv, yv = predict_logits(model, DataLoader(splits["val"], 64), device)
    lt, yt = predict_logits(model, DataLoader(splits["test"], 64), device)
    temp = fit_temperature(lv, yv)
    pv = apply_temperature(lv, temp).numpy()
    pt = apply_temperature(lt, temp).numpy()
    pt_raw = torch.sigmoid(lt).numpy()
    yv, yt = yv.numpy(), yt.numpy()

    thr = metrics.threshold_for_sensitivity(yv, pv, args.target_sensitivity)
    test = metrics.summary(yt, pt, thr, args.bootstrap)
    summary = {
        "arch": ckpt["arch"], "epoch": ckpt["epoch"], "temperature": temp, "threshold": thr,
        "target_sensitivity": args.target_sensitivity, "synthetic_data": args.synthetic,
        "val": {"auroc": metrics.summary(yv, pv, thr, 200)["auroc"], "n": int(len(yv))},
        "test": test, "ece_raw_test": metrics.ece(yt, pt_raw),
        "triage": triage.simulate(yt, pt, prevalence=args.triage_prevalence),
    }

    (run / "deploy.json").write_text(json.dumps({"temperature": temp, "threshold": thr,
                                                 "arch": ckpt["arch"], "size": ckpt["size"]}, indent=2))
    (rep / "metrics.json").write_text(json.dumps(summary, indent=2))
    plot_curves(yt, pt, rep / "roc_pr.png")
    plot_reliability(yt, pt_raw, pt, rep / "calibration.png")
    plot_confusion(test, rep / "confusion.png")
    plot_failures(splits["test"], model, ckpt["arch"], yt, pt, thr, ckpt["size"], device, rep / "failures.png")
    write_markdown(summary, rep / "results.md")
    print((rep / "results.md").read_text())
    return summary


if __name__ == "__main__":
    main()
