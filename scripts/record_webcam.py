"""Record labeled webcam clips for the team dataset (Section 3.3 of the proposal).

Clip mode:   python scripts/record_webcam.py --person nissi --expression happy --lighting bright --pose center
Transition:  python scripts/record_webcam.py --person nissi --transitions
  In transition mode press 1-5 to mark the expression you are switching to
  (1 angry, 2 happy, 3 neutral, 4 sad, 5 surprised); marks are saved to a CSV next to the video.
  Press the key at the moment you start changing expression. Start with a mark for your first expression.
A <name>_meta.json with the real capture frame rate is saved too (used to turn frames into seconds).
Press q to stop. Footage stays in data/webcam/ and is git-ignored. Do not post it publicly.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2

CLASSES = ["angry", "happy", "neutral", "sad", "surprised"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--expression", choices=CLASSES)
    ap.add_argument("--lighting", choices=["bright", "dim", "side"])
    ap.add_argument("--pose", choices=["center", "left", "right"])
    ap.add_argument("--transitions", action="store_true")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="data/webcam")
    args = ap.parse_args()

    if args.transitions:
        name = f"{args.person}_transitions_{int(time.time())}"
    else:
        if not (args.expression and args.lighting and args.pose):
            ap.error("clip mode needs --expression, --lighting and --pose")
        name = f"{args.person}_{args.expression}_{args.lighting}_{args.pose}"
    out = Path(args.out) / args.person
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    marks, frame_idx, start = [], 0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        cv2.imshow("recording (q to stop)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if args.transitions and ord("1") <= key <= ord("5"):
            marks.append((frame_idx, CLASSES[key - ord("1")]))
        frame_idx += 1
        if not args.transitions and time.time() - start >= args.seconds:
            break

    elapsed = time.time() - start
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    meta = {"frames": frame_idx, "seconds": elapsed, "effective_fps": frame_idx / elapsed if elapsed else None,
            "nominal_fps": fps}
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    if marks:
        with open(out / f"{name}_marks.csv", "w", newline="") as f:
            csv.writer(f).writerows([("frame", "expression"), *marks])
    print(f"saved {out / name}.mp4 ({frame_idx} frames)")


if __name__ == "__main__":
    main()
