"""Train the five-class expression classifier on FER-2013.

Usage: python scripts/train.py --config configs/default.yaml [--finetune head_only|last_blocks|full|scratch_cnn]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.config import load_config  # noqa: E402
from fer.data import FiveClassImageFolder  # noqa: E402
from fer.model import build_model  # noqa: E402
from fer.preprocess import build_transform  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--finetune", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.finetune:
        cfg["model"]["finetune"] = args.finetune

    torch.manual_seed(cfg["train"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    size, aug = cfg["preprocess"]["input_size"], cfg["preprocess"]["augment"]
    root = Path(cfg["data"]["fer2013_dir"])

    train_full = FiveClassImageFolder(root / "train", build_transform(size, train=True, augment=aug))
    val_full = FiveClassImageFolder(root / "train", build_transform(size))
    idx = np.random.default_rng(cfg["train"]["seed"]).permutation(len(train_full))
    n_val = int(len(idx) * cfg["data"]["val_fraction"])
    train_ds, val_ds = Subset(train_full, idx[n_val:]), Subset(val_full, idx[:n_val])

    bs, nw = cfg["train"]["batch_size"], cfg["data"]["num_workers"]
    train_dl = DataLoader(train_ds, bs, shuffle=True, num_workers=nw)
    val_dl = DataLoader(val_ds, bs, num_workers=nw)

    m = cfg["model"]
    model = build_model(m["finetune"], m["num_trainable_blocks"], m["dropout"], m["pretrained"]).to(device)

    weight = None
    if cfg["train"]["class_weighted_loss"]:
        counts = np.bincount([train_full.targets[i] for i in idx[n_val:]], minlength=len(CLASSES))
        weight = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    out = Path(cfg["train"]["out_dir"])
    out.mkdir(exist_ok=True)
    best = 0.0
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += (pred == y).sum().item()
                total += len(y)
        acc = correct / total
        print(f"epoch {epoch + 1}: val acc {acc:.3f}")
        if acc > best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "config": cfg},
                       out / f"{m['finetune']}_{size}.pt")
    print(f"best val acc {best:.3f}")


if __name__ == "__main__":
    main()
