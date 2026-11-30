"""Evaluate a checkpoint: accuracy, macro F1, per-class recall, confusion matrix, and baselines.

Usage: python scripts/evaluate.py --checkpoint models/last_blocks_128.pt [--data data/raw/fer2013/test]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.data import FiveClassImageFolder  # noqa: E402
from fer.model import build_model  # noqa: E402
from fer.preprocess import build_transform  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    m = cfg["model"]
    model = build_model(m["finetune"], m["num_trainable_blocks"], m["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    data = args.data or str(Path(cfg["data"]["fer2013_dir"]) / "test")
    ds = FiveClassImageFolder(data, build_transform(cfg["preprocess"]["input_size"]))
    ys, preds = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, 256):
            preds += model(x).argmax(1).tolist()
            ys += y.tolist()
    ys, preds = np.array(ys), np.array(preds)

    majority = np.bincount(ys).argmax()
    report = {
        "accuracy": accuracy_score(ys, preds),
        "macro_f1": f1_score(ys, preds, average="macro"),
        "per_class_recall": dict(zip(CLASSES, recall_score(ys, preds, average=None).tolist())),
        "confusion_matrix": confusion_matrix(ys, preds).tolist(),
        "baseline_random": 1 / len(CLASSES),
        "baseline_majority": float((ys == majority).mean()),
    }
    print(json.dumps(report, indent=2))
    Path(args.out).mkdir(exist_ok=True)
    (Path(args.out) / (Path(args.checkpoint).stem + "_eval.json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
