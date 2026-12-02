"""Experiment 4 (second half): leave-one-person-out fine-tuning on our webcam crops.

For each team member P: start from the FER-2013 checkpoint, fine-tune on everyone except P,
then test on P. The model never sees the test person, so this measures how well a little
in-domain data helps on a new user. The layers that train are the same ones the checkpoint
trained (its finetune mode). Predictions from all folds are pooled for Experiment 7.

Writes <out>/lopo_<checkpoint>_eval.json and <out>/lopo_<checkpoint>_preds.csv.
Usage: python scripts/finetune_lopo.py --checkpoint models/last_blocks_128.pt [--epochs 5 --lr 1e-4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.metrics import breakdown, classification_report, predict, predictions_frame  # noqa: E402
from fer.model import load_checkpoint, pick_device  # noqa: E402
from fer.preprocess import build_transform  # noqa: E402
from fer.webcam import WebcamFrames, load_index  # noqa: E402


def finetune(model, loader, epochs: int, lr: float, device: str):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        total = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        print(f"    epoch {epoch + 1}: train loss {total / n:.3f}")
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--index", default="data/processed/webcam/index.csv")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="results/webcam")
    ap.add_argument("--save-models", default=None, help="folder to save each fold's fine-tuned weights")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    meta = load_index(args.index)
    people = sorted(meta["person"].unique())
    if len(people) < 2:
        sys.exit(f"need at least two people for leave-one-person-out, found {people}")

    folds, per_person = [], {}
    for person in people:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model, cfg = load_checkpoint(args.checkpoint, device)
        size, aug = cfg["preprocess"]["input_size"], cfg["preprocess"]["augment"]
        train_meta, test_meta = meta[meta["person"] != person], meta[meta["person"] == person]
        print(f"fold: test on {person} ({len(test_meta)} crops), train on {len(train_meta)} crops")

        train_dl = DataLoader(WebcamFrames(train_meta, build_transform(size, train=True, augment=aug)),
                              args.batch_size, shuffle=True)
        model = finetune(model, train_dl, args.epochs, args.lr, device)
        test_ds = WebcamFrames(test_meta, build_transform(size))
        ys, preds, probs = predict(model, DataLoader(test_ds, 128), device)
        per_person[person] = classification_report(ys, preds)
        print(f"  {person}: accuracy {per_person[person]['accuracy']:.3f}")
        folds.append(predictions_frame(test_meta, ys, preds, probs))
        if args.save_models:
            Path(args.save_models).mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": cfg},
                       Path(args.save_models) / f"lopo_{person}_{Path(args.checkpoint).stem}.pt")

    df = pd.concat(folds, ignore_index=True)
    pooled = classification_report(df["label"].map(CLASSES.index).to_numpy(),
                                   df["pred"].map(CLASSES.index).to_numpy())
    report = {"checkpoint": str(args.checkpoint), "mode": "leave-one-person-out",
              "epochs": args.epochs, "lr": args.lr, **pooled, **breakdown(df),
              "per_fold": {p: {k: r[k] for k in ("n", "accuracy", "macro_f1")} for p, r in per_person.items()},
              "mean_fold_accuracy": float(np.mean([r["accuracy"] for r in per_person.values()]))}
    name = f"lopo_{Path(args.checkpoint).stem}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_eval.json").write_text(json.dumps(report, indent=2))
    df.to_csv(out / f"{name}_preds.csv", index=False)
    print(f"\npooled LOPO accuracy {report['accuracy']:.3f}, mean per-person {report['mean_fold_accuracy']:.3f}")


if __name__ == "__main__":
    main()
