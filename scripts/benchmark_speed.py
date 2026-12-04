"""Experiment 8: per-stage timing and end-to-end frame rate of the live pipeline on this machine.

Times capture, detect, preprocess, classify, smooth and draw for every frame (after a warm-up),
using the same Pipeline and draw code as the demo. Run it on the laptop CPU the demo will use.
Use --video to time a recorded clip instead of the live camera (capture time is then file decoding).
With the camera, it asks for 1280x720 and reads frames on a background thread, exactly like demo.py,
so "capture" is only the wait for a frame newer than the last one. --show also times the window.

Writes <out>/speed_frames.csv (one row per frame) and <out>/speed_summary.json.
Usage: python scripts/benchmark_speed.py --checkpoint models/last_blocks_128.pt [--frames 300 --show]
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.avatar import Avatar  # noqa: E402
from fer.camera import LatestFrame, open_camera  # noqa: E402
from fer.pipeline import STAGES, Pipeline, draw  # noqa: E402

ALL_STAGES = ["capture", *STAGES, "draw"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--video", default=None, help="recorded clip instead of the live camera")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--show", action="store_true", help="also display the window (counted in draw)")
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"),
                    help="camera resolution to ask for, as in demo.py (0 0 = camera default)")
    ap.add_argument("--display-width", type=int, default=1280, help="window width with --show, as in demo.py")
    ap.add_argument("--threads", type=int, default=1,
                    help="torch CPU threads (default 1, fastest next to MediaPipe's own threads; 0 = torch's choice)")
    ap.add_argument("--out", default="results/speed")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    pipe = Pipeline(args.checkpoint, device="cpu")
    avatar = Avatar()
    cap = cv2.VideoCapture(args.video) if args.video else open_camera(args.camera, *args.size)

    cap_w, cap_h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not args.video:   # read the camera on a background thread, exactly like demo.py
        cap = LatestFrame(cap)
    rows, i = [], 0
    t_start = None
    while len(rows) < args.frames:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        t1 = time.perf_counter()
        r = pipe.process(frame)
        t2 = time.perf_counter()
        view = draw(frame, r, avatar)
        if args.show:
            if args.display_width and view.shape[1] > args.display_width:
                k = args.display_width / view.shape[1]
                view = cv2.resize(view, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            cv2.imshow("benchmark", view)
            cv2.waitKey(1)
        t3 = time.perf_counter()
        i += 1
        if i <= args.warmup:
            continue
        t_start = t_start or t0
        rows.append({"capture": (t1 - t0) * 1e3, **{s: r.timings.get(s, 0.0) for s in STAGES},
                     "draw": (t3 - t2) * 1e3, "face": r.probs is not None, "total": (t3 - t0) * 1e3})
    wall = time.perf_counter() - t_start if t_start else 0
    cap.release()
    pipe.close()
    cv2.destroyAllWindows()
    if not rows:
        sys.exit("no frames timed (camera or video unavailable, or fewer frames than --warmup)")

    df = pd.DataFrame(rows)
    face = df[df["face"]]
    processing = face[STAGES + ["draw"]].sum(axis=1)
    summary = {
        "frames": len(df),
        "frames_with_face": int(len(face)),
        "stage_ms_median": {s: float(face[s].median()) for s in ALL_STAGES},
        "stage_ms_mean": {s: float(face[s].mean()) for s in ALL_STAGES},
        "stage_ms_p95": {s: float(face[s].quantile(0.95)) for s in ALL_STAGES},
        "end_to_end_fps": len(df) / wall,
        "processing_only_fps": float(1e3 / processing.median()) if len(face) else None,
        "source": args.video or f"camera {args.camera}",
        "frame_size": [int(cap_w), int(cap_h)],
        "show": bool(args.show),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "torch": torch.__version__, "torch_threads": torch.get_num_threads()},
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "speed_frames.csv", index=False)
    (out / "speed_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"{len(df)} frames ({len(face)} with a face) on {summary['machine']['platform']}")
    for s in ALL_STAGES:
        print(f"  {s:<11} median {summary['stage_ms_median'][s]:7.2f} ms   p95 {summary['stage_ms_p95'][s]:7.2f} ms")
    print(f"end-to-end {summary['end_to_end_fps']:.1f} FPS (includes waiting for the camera); "
          f"processing only {summary['processing_only_fps'] or 0:.1f} FPS")


if __name__ == "__main__":
    main()
