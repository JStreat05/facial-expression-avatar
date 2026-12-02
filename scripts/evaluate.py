"""Experiment 1: evaluate a checkpoint on FER-2013 test (or any folder of class subfolders).

Writes <out>/<checkpoint>_eval.json (accuracy, macro F1, per-class recall, confusion matrix,
baselines) and <out>/<checkpoint>_preds.csv (one row per image, for qualitative figures).
Usage: python scripts/evaluate.py --checkpoint models/last_blocks_128.pt [--data data/raw/fer2013/test]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.data import FiveClassImageFolder  # noqa: E402
from fer.metrics import classification_report, predict, predictions_frame  # noqa: E402
from fer.model import load_checkpoint, pick_device  # noqa: E402
from fer.preprocess import build_transform  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    model, cfg = load_checkpoint(args.checkpoint, device)
    data = args.data or str(Path(cfg["data"]["fer2013_dir"]) / "test")
    ds = FiveClassImageFolder(data, build_transform(cfg["preprocess"]["input_size"]))
    ys, preds, probs = predict(model, DataLoader(ds, 256, num_workers=cfg["data"]["num_workers"]), device)

    report = classification_report(ys, preds)
    report["checkpoint"] = str(args.checkpoint)
    report["data"] = data
    print(json.dumps({k: v for k, v in report.items() if k != "confusion_matrix"}, indent=2))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.checkpoint).stem
    (out / f"{stem}_eval.json").write_text(json.dumps(report, indent=2))
    meta = pd.DataFrame({"path": [str(Path(p).resolve()) for p, _ in ds.samples]})
    predictions_frame(meta, ys, preds, probs).to_csv(out / f"{stem}_preds.csv", index=False)


if __name__ == "__main__":
    main()
