"""Experiments 5 and 6: sweep the smoothing window and confidence threshold on transition videos.

Step 1 (slow, done once per video and cached): run detection + classification on every frame
of each data/webcam/<person>/<person>_transitions_*.mp4 that has a matching _marks.csv.
Step 2 (fast): replay the smoother for every (window, threshold) pair and score it with
fer.transitions (reaction delay, missed changes, wrong switches per 10 s while holding, agreement).

--stride k uses every k-th frame, which emulates a slower live demo (e.g. 30 FPS recording,
--stride 2 -> 15 FPS demo). Window sizes are in processed frames, so delays depend on it.

Writes <out>/sweep_by_video.csv and <out>/sweep_summary.csv.
Usage: python scripts/analyze_transitions.py --checkpoint models/last_blocks_128.pt
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.pipeline import Pipeline  # noqa: E402
from fer.transitions import load_marks, simulate, summarize, transition_metrics  # noqa: E402


def video_fps(video: Path) -> float:
    meta = video.with_name(video.stem + "_meta.json")
    if meta.exists() and json.loads(meta.read_text()).get("effective_fps"):
        return float(json.loads(meta.read_text())["effective_fps"])
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps or 30.0


def classify_video(pipe: Pipeline, video: Path, stride: int) -> np.ndarray:
    """(n_processed_frames, 5) softmax probabilities; NaN rows where no face was found."""
    cap = cv2.VideoCapture(str(video))
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            _, probs = pipe.classify(frame)
            rows.append(probs if probs is not None else np.full(len(CLASSES), np.nan))
        idx += 1
    cap.release()
    return np.array(rows).reshape(-1, len(CLASSES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--webcam", default="data/webcam")
    ap.add_argument("--out", default="results/transitions")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--windows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.0, 0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--settle", type=float, default=1.0, help="seconds after a mark not counted as holding")
    ap.add_argument("--recompute", action="store_true", help="ignore cached per-frame predictions")
    args = ap.parse_args()

    videos = sorted(v for v in Path(args.webcam).rglob("*_transitions_*.mp4")
                    if v.with_name(v.stem + "_marks.csv").exists())
    if not videos:
        sys.exit(f"no transition videos with _marks.csv under {args.webcam}")
    out = Path(args.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    pipe, data = None, []
    for v in videos:
        f = cache / f"{v.stem}_{Path(args.checkpoint).stem}_s{args.stride}.npz"
        if f.exists() and not args.recompute:
            probs = np.load(f)["probs"]
        else:
            pipe = pipe or Pipeline(args.checkpoint, class_bias=None)  # cache raw predictions
            print(f"classifying {v.name} ...")
            probs = classify_video(pipe, v, args.stride)
            np.savez_compressed(f, probs=probs)
        fps = video_fps(v) / args.stride
        # a mark at original frame m takes effect at the first processed frame at or after it
        marks = [(-(-m // args.stride), e) for m, e in load_marks(v.with_name(v.stem + "_marks.csv"))]
        found = ~np.isnan(probs).any(1)
        labels = [CLASSES[int(np.argmax(p))] if ok else None for p, ok in zip(probs, found)]
        confs = np.where(found, np.nan_to_num(probs).max(1), 0.0)
        data.append({"video": v.stem, "person": v.stem.split("_transitions_")[0], "fps": fps,
                     "labels": labels, "confs": confs, "marks": marks, "face_rate": float(found.mean())})
        print(f"{v.stem}: {len(labels)} frames at {fps:.1f} fps, face found in {found.mean():.0%}, "
              f"{len(marks)} marks")
    if pipe:
        pipe.close()

    by_video, summary = [], []
    for w, th in itertools.product(args.windows, args.thresholds):
        raw = []
        for d in data:
            m = transition_metrics(simulate(d["labels"], d["confs"], w, th), d["marks"], d["fps"], args.settle)
            raw.append(m)
            by_video.append({"video": d["video"], "person": d["person"], "window": w, "threshold": th,
                             **summarize([m])})
        summary.append({"window": w, "threshold": th, **summarize(raw)})

    pd.DataFrame(by_video).to_csv(out / "sweep_by_video.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out / "sweep_summary.csv", index=False)
    pd.set_option("display.width", 140)
    print("\n" + s.round(3).to_string(index=False))
    ok = s[(s["mean_delay_s"] < 0.5) & (s["wrong_switches_per_10s"] < 1)]
    print("\nsettings meeting both targets (delay < 0.5 s, < 1 wrong switch per 10 s):")
    print(ok[["window", "threshold", "mean_delay_s", "wrong_switches_per_10s", "missed_rate"]]
          .round(3).to_string(index=False) if len(ok) else "  none")


if __name__ == "__main__":
    main()
