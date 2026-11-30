"""Live webcam demo: detect -> crop -> classify -> smooth -> avatar. Press q to quit.

Usage: python scripts/demo.py --checkpoint models/last_blocks_128.pt
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.avatar import Avatar  # noqa: E402
from fer.detect import FaceDetector  # noqa: E402
from fer.model import build_model  # noqa: E402
from fer.preprocess import build_transform, crop_face, frame_crop_to_tensor  # noqa: E402
from fer.smoothing import ExpressionSmoother  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--min-confidence", type=float, default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    m = cfg["model"]
    model = build_model(m["finetune"], m["num_trainable_blocks"], m["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = build_transform(cfg["preprocess"]["input_size"])
    margin = cfg["preprocess"]["crop_margin"]
    sm = cfg["smoothing"]
    smoother = ExpressionSmoother(args.window or sm["window"], args.min_confidence or sm["min_confidence"])
    detector = FaceDetector(cfg["demo"]["detector_min_confidence"])
    avatar = Avatar()
    cap = cv2.VideoCapture(cfg["demo"]["camera_index"])

    last = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        box = detector.largest_face(frame)
        shown = smoother.current
        if box is not None:
            crop = crop_face(frame, box, margin)
            if crop.size:
                with torch.no_grad():
                    probs = torch.softmax(model(frame_crop_to_tensor(crop, tf)), 1)[0].numpy()
                k = int(np.argmax(probs))
                shown = smoother.update(CLASSES[k], float(probs[k]))
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{CLASSES[k]} {probs[k]:.2f}", (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        now = time.perf_counter()
        fps, last = 1 / (now - last), now
        cv2.putText(frame, f"{fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        av = avatar.render(shown)
        h = frame.shape[0]
        av = cv2.resize(av, (h, h))
        cv2.imshow("Expression -> Avatar", np.hstack([frame, av]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
