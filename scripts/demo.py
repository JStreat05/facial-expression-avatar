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
from fer.camera import LatestFrame, open_camera  # noqa: E402
from fer.pipeline import Pipeline, draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"),
                    help="camera resolution to ask for (default 1280 720; 0 0 = camera default)")
    ap.add_argument("--display-width", type=int, default=1280,
                    help="shrink the window to this width (screenshots stay full size)")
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
          f"class bias {pipe.class_bias_file or 'off'}, camera asked for {args.size[0]}x{args.size[1]}")
    avatar = Avatar()
    cam = args.camera if args.camera is not None else pipe.cfg["demo"]["camera_index"]
    cap = LatestFrame(open_camera(cam, *args.size))
    shots = Path("results/screenshots")

    last, fps = time.perf_counter(), None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = pipe.process(frame)
        now = time.perf_counter()
        inst, last = 1 / max(now - last, 1e-6), now
        fps = inst if fps is None else 0.9 * fps + 0.1 * inst   # smoothed so the number is readable
        view = draw(frame, r, avatar, fps)
        shown = view
        if args.display_width and view.shape[1] > args.display_width:
            k = args.display_width / view.shape[1]
            shown = cv2.resize(view, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.imshow("Expression -> Avatar", shown)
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
