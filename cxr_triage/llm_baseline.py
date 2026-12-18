"""Compare the fine-tuned CNN against a general-purpose vision LLM on the same test images.

    export ANTHROPIC_API_KEY=...
    python -m cxr_triage.llm_baseline --run runs/densenet121 --n 200

The question this answers: for a narrow, high-volume imaging task, is a small
specialized model or a frontier vision model the better tool? It compares
discrimination (AUROC), sensitivity/specificity, latency, and cost per study on a
balanced sample of the test split.

Responses are cached to <run>/llm_cache.jsonl, so rerunning doesn't re-bill.
"""

import argparse
import base64
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from cxr_triage import metrics
from cxr_triage.calibration import apply_temperature
from cxr_triage.data import load_splits
from cxr_triage.evaluate import load_checkpoint

PROMPT = """You are assisting with a research benchmark on pediatric chest X-rays.
Look at this frontal chest radiograph and estimate the probability that it shows pneumonia
(any pattern: lobar consolidation, bronchopneumonia, or interstitial opacities) versus a normal study.

Reply with JSON only, no other text:
{"pneumonia_probability": <number from 0 to 1>, "findings": "<one short sentence>"}"""


def encode_png(img) -> str:
    buf = io.BytesIO()
    img.convert("L").save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def parse_probability(text: str) -> float | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            v = float(json.loads(m.group(0))["pneumonia_probability"])
            return min(max(v, 0.0), 1.0)
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    return None


def ask_llm(client, model: str, img) -> dict:
    t0 = time.perf_counter()
    msg = client.messages.create(
        model=model, max_tokens=200, temperature=0,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encode_png(img)}},
            {"type": "text", "text": PROMPT},
        ]}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    return {"text": text, "probability": parse_probability(text), "latency_s": time.perf_counter() - t0,
            "input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}


def balanced_sample(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k = min(n // 2, len(pos), len(neg))
    return np.sort(np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)]))


@torch.no_grad()
def cnn_probs(model, ds, idx, temperature: float, device: str) -> tuple[np.ndarray, float]:
    xs = torch.stack([ds[i][0] for i in idx]).to(device)
    t0 = time.perf_counter()
    logits = torch.cat([model(b).squeeze(1) for b in xs.split(64)]).cpu()
    per_image = (time.perf_counter() - t0) / len(idx)
    return apply_temperature(logits, temperature).numpy(), per_image


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/densenet121")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--n", type=int, default=200, help="balanced sample size from the test split")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "claude-sonnet-5-5"))
    ap.add_argument("--price-in", type=float, default=float(os.getenv("PRICE_INPUT_PER_MTOK", "0")),
                    help="USD per million input tokens, from your provider's pricing page")
    ap.add_argument("--price-out", type=float, default=float(os.getenv("PRICE_OUTPUT_PER_MTOK", "0")))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args(argv)

    import anthropic

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run, rep = Path(args.run), Path(args.reports)
    rep.mkdir(parents=True, exist_ok=True)
    deploy = json.loads((run / "deploy.json").read_text())
    model, ckpt = load_checkpoint(run, device)
    test = load_splits(args.data_root, ckpt["size"])["test"]
    idx = balanced_sample(test.labels, args.n, args.seed)
    y = test.labels[idx]

    p_cnn, cnn_latency = cnn_probs(model, test, idx, deploy["temperature"], device)

    cache_path = run / "llm_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            r = json.loads(line)
            cache[(r["model"], r["index"])] = r
    client = anthropic.Anthropic()
    with cache_path.open("a") as f:
        for n, i in enumerate(idx, 1):
            if (args.model, int(i)) in cache:
                continue
            r = {"model": args.model, "index": int(i), **ask_llm(client, args.model, test.raw_image(int(i)))}
            cache[(args.model, int(i))] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{n}/{len(idx)}  p={r['probability']}  {r['latency_s']:.1f}s")

    rows = [cache[(args.model, int(i))] for i in idx]
    parsed = np.array([r["probability"] is not None for r in rows])
    # Unparseable replies count as 0.5: an honest "no answer", not dropped from the denominator.
    p_llm = np.array([r["probability"] if r["probability"] is not None else 0.5 for r in rows])
    tok_in = np.mean([r["input_tokens"] for r in rows])
    tok_out = np.mean([r["output_tokens"] for r in rows])
    cost = (tok_in * args.price_in + tok_out * args.price_out) / 1e6 if args.price_in else None

    cnn_at = metrics.confusion_at(y, p_cnn, deploy["threshold"])
    llm_at = metrics.confusion_at(y, p_llm, 0.5)
    result = {
        "n": int(len(idx)), "llm_model": args.model, "cnn_arch": ckpt["arch"],
        "cnn": {"auroc": float(roc_auc_score(y, p_cnn)), "auroc_ci": metrics.bootstrap_ci(roc_auc_score, y, p_cnn),
                "threshold": deploy["threshold"], "sensitivity": cnn_at["sensitivity"],
                "specificity": cnn_at["specificity"], "latency_s_per_image": cnn_latency, "device": device},
        "llm": {"auroc": float(roc_auc_score(y, p_llm)), "auroc_ci": metrics.bootstrap_ci(roc_auc_score, y, p_llm),
                "threshold": 0.5, "sensitivity": llm_at["sensitivity"], "specificity": llm_at["specificity"],
                "latency_s_per_image": float(np.mean([r["latency_s"] for r in rows])),
                "parse_rate": float(parsed.mean()), "avg_input_tokens": float(tok_in),
                "avg_output_tokens": float(tok_out), "cost_usd_per_image": cost},
    }
    (rep / "llm_comparison.json").write_text(json.dumps(result, indent=2))

    c, l = result["cnn"], result["llm"]
    cost_txt = f"${l['cost_usd_per_image']:.4f}" if cost is not None else "set --price-in/--price-out"
    md = [
        f"# Fine-tuned CNN vs. vision LLM ({result['n']} test images, balanced)", "",
        f"| | {ckpt['arch']} (fine-tuned) | {args.model} (zero-shot) |", "|---|---|---|",
        f"| AUROC (95% CI) | {c['auroc']:.3f} ({c['auroc_ci'][0]:.3f} to {c['auroc_ci'][1]:.3f}) "
        f"| {l['auroc']:.3f} ({l['auroc_ci'][0]:.3f} to {l['auroc_ci'][1]:.3f}) |",
        f"| Sensitivity | {c['sensitivity']:.3f} (threshold {c['threshold']:.2f}) | {l['sensitivity']:.3f} (threshold 0.50) |",
        f"| Specificity | {c['specificity']:.3f} | {l['specificity']:.3f} |",
        f"| Latency per image | {c['latency_s_per_image'] * 1000:.1f} ms ({c['device']}) | {l['latency_s_per_image']:.2f} s |",
        f"| Cost per image | ~0 (self-hosted) | {cost_txt} |",
        f"| Parseable answers | n/a | {l['parse_rate']:.0%} |",
    ]
    (rep / "llm_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return result


if __name__ == "__main__":
    main()
