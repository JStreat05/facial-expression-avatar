"""Experiment 4 (zero-shot) and Experiment 7 (robustness): test a FER-2013 model on our webcam crops.

No fine-tuning: the checkpoint is applied as-is to every crop in index.csv. Reports overall
metrics plus accuracy by person, lighting, head pose, and the lighting x pose grid.
Writes <out>/<name>_eval.json and <out>/<name>_preds.csv.

Usage: python scripts/eval_webcam.py --checkpoint models/last_blocks_128.pt
"""
import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.metrics import breakdown, classification_report, predict, predictions_frame  # noqa: E402
from fer.model import load_checkpoint, pick_device  # noqa: E402
from fer.preprocess import build_transform  # noqa: E402
from fer.webcam import WebcamFrames, load_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--index", default="data/processed/webcam/index.csv")
    ap.add_argument("--persons", nargs="*", help="only these people (default: everyone)")
    ap.add_argument("--out", default="results/webcam")
    ap.add_argument("--name", default=None, help="output name (default: zeroshot_<checkpoint>)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    model, cfg = load_checkpoint(args.checkpoint, device)
    meta = load_index(args.index, persons=args.persons)
    ds = WebcamFrames(meta, build_transform(cfg["preprocess"]["input_size"]))
    ys, preds, probs = predict(model, DataLoader(ds, 128), device)

    df = predictions_frame(meta, ys, preds, probs)
    report = {"checkpoint": str(args.checkpoint), "mode": "zero-shot",
              **classification_report(ys, preds), **breakdown(df)}
    name = args.name or f"zeroshot_{Path(args.checkpoint).stem}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_eval.json").write_text(json.dumps(report, indent=2))
    df.to_csv(out / f"{name}_preds.csv", index=False)

    print(f"zero-shot webcam accuracy {report['accuracy']:.3f} (macro F1 {report['macro_f1']:.3f}, "
          f"n={report['n']}, majority baseline {report['baseline_majority']:.3f})")
    for key in ("by_person", "by_lighting", "by_pose"):
        print(f"  {key}: {report.get(key)}")


if __name__ == "__main__":
    main()
