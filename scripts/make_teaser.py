"""Figure 1 of the report: one demo view per team member, side by side.

Each input is a demo image (webcam frame with face box on the left, avatar on the right), either a
screenshot saved by scripts/demo.py ('s' key) or a frame of a recorded clip run through the same
Pipeline and draw() (--clip). Each panel is cropped to a square around the face box, with the avatar
below it, and the panels are placed in a row.

Usage:
  python scripts/make_teaser.py --out docs/figures/teaser_team.png \
      --shot "Joshua (live)" docs/figures/teaser.png \
      --shot "Nissi (live)" results/screenshots/picks/teaser.png \
      --clip "Emmily (recorded clip)" data/webcam/emmily/emmily_surprised_bright_center.mp4 150
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.avatar import Avatar  # noqa: E402
from fer.pipeline import Pipeline, draw  # noqa: E402

SIDE = 600  # pixels per panel side


def demo_view_from_clip(checkpoint: str, clip: str, frame_no: int) -> np.ndarray:
    """Run the demo pipeline (class bias and smoothing included) up to frame_no and draw that frame."""
    pipe, cap = Pipeline(checkpoint), cv2.VideoCapture(clip)
    r = frame = None
    for _ in range(frame_no + 1):
        ok, frame = cap.read()
        if not ok:
            break
        r = pipe.process(frame)
    cap.release()
    pipe.close()
    if r is None:
        raise SystemExit(f"could not read {clip}")
    return draw(frame, r, Avatar())   # no FPS: a recorded clip has no live frame rate


def panel(view: np.ndarray) -> np.ndarray:
    """Square crop around the green face box (and its label) above the avatar."""
    h, w = view.shape[:2]
    cam, avatar = view[:, : w - h], view[:, w - h:]
    green = (cam[:, :, 0] < 60) & (cam[:, :, 1] > 200) & (cam[:, :, 2] < 60)
    ys, xs = np.nonzero(green)
    if len(xs) == 0:
        raise SystemExit("no face box found in a demo image")
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = int(min(cam.shape[0], cam.shape[1], 1.7 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    x0 = int(np.clip(cx - side / 2, 0, cam.shape[1] - side))
    y0 = int(np.clip(cy - side / 2, 0, cam.shape[0] - side))
    face = cv2.resize(cam[y0:y0 + side, x0:x0 + side], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return np.vstack([face, cv2.resize(avatar, (SIDE, SIDE), interpolation=cv2.INTER_AREA)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", nargs=2, action="append", default=[], metavar=("TITLE", "PNG"))
    ap.add_argument("--clip", nargs=3, action="append", default=[], metavar=("TITLE", "MP4", "FRAME"))
    ap.add_argument("--checkpoint", default="models/full_128.pt")
    ap.add_argument("--out", default="docs/figures/teaser_team.png")
    args = ap.parse_args()

    panels, titles = [], []
    for title, png in args.shot:
        panels.append(panel(cv2.imread(png)))
        titles.append(title)
    for title, mp4, frame_no in args.clip:
        panels.append(panel(demo_view_from_clip(args.checkpoint, mp4, int(frame_no))))
        titles.append(title)
    gap, head = 24, 64
    out = np.full((head + 2 * SIDE, len(panels) * SIDE + (len(panels) - 1) * gap, 3), 255, np.uint8)
    for i, (p, t) in enumerate(zip(panels, titles)):
        x = i * (SIDE + gap)
        out[head:, x:x + SIDE] = p
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
        cv2.putText(out, t, (x + (SIDE - tw) // 2, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 35, 27), 2, cv2.LINE_AA)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, out)
    print(f"wrote {args.out} ({out.shape[1]}x{out.shape[0]})")


if __name__ == "__main__":
    main()
