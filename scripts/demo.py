"""Live webcam demo: detect -> crop -> classify -> smooth -> avatar.

Keys: q quits, s saves a screenshot to results/screenshots/ (for the report and video).
Usage: python scripts/demo.py --checkpoint models/last_blocks_128.pt [--window 5 --min-confidence 0.5]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.avatar import Avatar  # noqa: E402
from fer.pipeline import Pipeline, draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--no-class-bias", action="store_true",
                    help="ignore models/<checkpoint>_class_bias.json (from scripts/calibrate.py)")
    ap.add_argument("--threads", type=int, default=1,
                    help="torch CPU threads (default 1: on our laptops more threads fight MediaPipe's and run "
                         "slower, see Experiment 8; 0 = torch's choice)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    pipe = Pipeline(args.checkpoint, args.window, args.min_confidence,
                    class_bias=None if args.no_class_bias else "auto")
    print(f"window {pipe.smoother.history.maxlen}, min confidence {pipe.smoother.min_confidence}, "
          f"class bias {pipe.class_bias_file or 'off'}")
    avatar = Avatar()
    cam = args.camera if args.camera is not None else pipe.cfg["demo"]["camera_index"]
    cap = cv2.VideoCapture(cam)
    shots = Path("results/screenshots")

    last = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = pipe.process(frame)
        now = time.perf_counter()
        fps, last = 1 / (now - last), now
        view = draw(frame, r, avatar, fps)
        cv2.imshow("Expression -> Avatar", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            shots.mkdir(parents=True, exist_ok=True)
            p = shots / f"demo_{int(time.time())}.png"
            cv2.imwrite(str(p), view)
            print(f"saved {p}")

    cap.release()
    pipe.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
