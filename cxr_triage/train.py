"""Fine-tune a pretrained backbone for pneumonia vs. normal.

    python -m cxr_triage.train --out runs/densenet121
    python -m cxr_triage.train --arch resnet18 --epochs 5 --out runs/resnet18
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from cxr_triage.data import load_splits
from cxr_triage.model import build_model, predict_logits


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--arch", default="densenet121", choices=["densenet121", "resnet18"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3, help="epochs without val AUROC gain before stopping")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic", action="store_true", help="tiny fake dataset, for tests")
    ap.add_argument("--out", default="runs/densenet121")
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    splits = load_splits(args.data_root, args.size, args.synthetic)
    train_dl = DataLoader(splits["train"], args.batch_size, shuffle=True, num_workers=args.workers,
                          pin_memory=device == "cuda", drop_last=True)
    val_dl = DataLoader(splits["val"], args.batch_size, num_workers=args.workers)

    # PneumoniaMNIST's training split is about 74% pneumonia. Weighting the positive
    # class by neg/pos keeps the loss from rewarding "always say pneumonia".
    y_train = splits["train"].labels
    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)], device=device)

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    history, best_auc, stale = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running, n = running + loss.item() * len(y), n + len(y)
        sched.step()

        logits, labels = predict_logits(model, val_dl, device)
        val_auc = roc_auc_score(labels.numpy(), logits.numpy())
        history.append({"epoch": epoch, "train_loss": running / n, "val_auroc": val_auc,
                        "seconds": round(time.time() - t0, 1)})
        print(f"epoch {epoch:2d}  loss {running / n:.4f}  val AUROC {val_auc:.4f}  ({history[-1]['seconds']}s)")

        if val_auc > best_auc:
            best_auc, stale = val_auc, 0
            torch.save({"state_dict": model.state_dict(), "arch": args.arch, "size": args.size,
                        "epoch": epoch, "val_auroc": val_auc}, out / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"stopping early: no val AUROC gain in {args.patience} epochs")
                break

    (out / "history.json").write_text(json.dumps({"args": vars(args), "history": history,
                                                  "best_val_auroc": best_auc}, indent=2))
    print(f"best val AUROC {best_auc:.4f}, checkpoint at {out / 'best.pt'}")
    return out


if __name__ == "__main__":
    main()
