"""Sample frames from the labeled webcam clips, crop the face with MediaPipe, and save the crops.

Input:  data/webcam/<person>/<person>_<expression>_<lighting>_<pose>.mp4   (from record_webcam.py)
Output: data/processed/webcam/<person>/<clip>_<frame>.png  and  data/processed/webcam/index.csv

The first --skip seconds of every clip are dropped (the person is still settling into the
expression), then --per-clip frames are taken evenly from the rest. The crop uses the same
detector and margin as the live demo, so test crops look like what the classifier sees live.

Usage: python scripts/extract_frames.py [--per-clip 20 --skip 1.0 --margin 0.15]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.config import load_config  # noqa: E402
from fer.detect import FaceDetector  # noqa: E402
from fer.preprocess import crop_face  # noqa: E402
from fer.webcam import parse_clip_name  # noqa: E402


def count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:  # some containers do not report a count; fall back to reading through
        n = 0
        while cap.grab():
            n += 1
    cap.release()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--webcam", default=None, help="folder of recordings (default: config data.webcam_dir)")
    ap.add_argument("--out", default="data/processed/webcam")
    ap.add_argument("--per-clip", type=int, default=20)
    ap.add_argument("--skip", type=float, default=1.0, help="seconds to drop at the start of each clip")
    ap.add_argument("--margin", type=float, default=None, help="crop margin (default: config value)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = Path(args.webcam or cfg["data"]["webcam_dir"])
    out = Path(args.out)
    margin = cfg["preprocess"]["crop_margin"] if args.margin is None else args.margin
    detector = FaceDetector(cfg["demo"]["detector_min_confidence"])

    rows, no_face = [], 0
    clips = sorted(p for p in src.rglob("*.mp4") if parse_clip_name(p.stem))
    if not clips:
        sys.exit(f"no labeled clips found under {src}")
    for clip in clips:
        info = parse_clip_name(clip.stem)
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = count_frames(clip)
        start = min(int(args.skip * fps), max(n - 1, 0))
        wanted = set(np.linspace(start, n - 1, min(args.per_clip, n - start)).round().astype(int).tolist())
        (out / info["person"]).mkdir(parents=True, exist_ok=True)

        idx, kept = 0, 0
        while wanted and idx <= max(wanted):
            ok, frame = cap.read()
            if not ok:
                break
            if idx in wanted:
                box = detector.largest_face(frame)
                crop = crop_face(frame, box, margin) if box else None
                if crop is None or crop.size == 0:
                    no_face += 1
                else:
                    rel = Path(info["person"]) / f"{clip.stem}_{idx:05d}.png"
                    cv2.imwrite(str(out / rel), crop)
                    rows.append({"path": rel.as_posix(), **info, "clip": clip.stem, "frame": idx})
                    kept += 1
            idx += 1
        cap.release()
        print(f"{clip.stem}: {kept} crops")

    detector.close()
    df = pd.DataFrame(rows)
    df.to_csv(out / "index.csv", index=False)
    print(f"\n{len(df)} crops from {len(clips)} clips -> {out / 'index.csv'} ({no_face} sampled frames had no face)")
    print(df.groupby(["person", "expression"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
