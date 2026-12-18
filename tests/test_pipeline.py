"""End-to-end smoke test on synthetic images: train, evaluate, demo inference, LLM comparison (mocked)."""

import json
from types import SimpleNamespace

import numpy as np

from cxr_triage import evaluate, llm_baseline, train
from cxr_triage.app import Triage
from cxr_triage.data import load_splits


def test_train_evaluate_app(tmp_path):
    run = tmp_path / "run"
    train.main(["--synthetic", "--arch", "resnet18", "--no-pretrained", "--size", "64",
                "--epochs", "2", "--workers", "0", "--out", str(run)])
    assert (run / "best.pt").exists()

    s = evaluate.main(["--run", str(run), "--synthetic", "--reports", str(tmp_path / "rep"), "--bootstrap", "50"])
    assert 0 <= s["test"]["auroc"] <= 1
    assert (run / "deploy.json").exists()
    for f in ("metrics.json", "results.md", "roc_pr.png", "calibration.png", "confusion.png"):
        assert (tmp_path / "rep" / f).exists()

    img = load_splits("", 64, synthetic=True)["test"].raw_image(0)
    heat, tier, note = Triage(run)(img)
    assert heat.shape == (64, 64, 3) and ("PRIORITIZE" in tier or "ROUTINE" in tier)
    assert "Radiologist review required" in note


def test_parse_probability():
    assert llm_baseline.parse_probability('{"pneumonia_probability": 0.8, "findings": "x"}') == 0.8
    assert llm_baseline.parse_probability('Sure! {"pneumonia_probability": 1.4}') == 1.0
    assert llm_baseline.parse_probability("I can't tell") is None


def test_llm_comparison_with_fake_client(tmp_path, monkeypatch):
    run = tmp_path / "run"
    train.main(["--synthetic", "--arch", "resnet18", "--no-pretrained", "--size", "64",
                "--epochs", "1", "--workers", "0", "--out", str(run)])
    evaluate.main(["--run", str(run), "--synthetic", "--reports", str(tmp_path / "rep"), "--bootstrap", "20"])

    class FakeClient:
        def __init__(self):
            self.messages = self
            self.calls = 0

        def create(self, **kw):
            self.calls += 1
            return SimpleNamespace(content=[SimpleNamespace(type="text", text='{"pneumonia_probability": 0.6}')],
                                   usage=SimpleNamespace(input_tokens=1500, output_tokens=30))

    fake = FakeClient()
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake)
    monkeypatch.setattr(llm_baseline, "load_splits", lambda root, size: load_splits(root, size, synthetic=True))

    args = ["--run", str(run), "--n", "20", "--reports", str(tmp_path / "rep"), "--price-in", "1", "--price-out", "5"]
    r = llm_baseline.main(args)
    assert r["n"] == 20 and fake.calls == 20
    assert np.isclose(r["llm"]["cost_usd_per_image"], (1500 * 1 + 30 * 5) / 1e6)
    llm_baseline.main(args)  # second run hits the cache
    assert fake.calls == 20
    assert json.loads((tmp_path / "rep" / "llm_comparison.json").read_text())["llm"]["parse_rate"] == 1.0
