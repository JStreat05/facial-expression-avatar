"""The live pipeline, one frame at a time, with per-stage timing (Experiment 8).

detect -> preprocess (crop, resize, normalize) -> classify -> smooth. Drawing is separate (`draw`)
so the demo, the speed benchmark and the transition analysis all share exactly the same code.
"""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from . import CLASSES
from .avatar import Avatar
from .detect import FaceDetector
from .model import load_checkpoint
from .preprocess import build_transform, crop_face, frame_crop_to_tensor
from .smoothing import ExpressionSmoother

STAGES = ["detect", "preprocess", "classify", "smooth"]


@dataclass
class FrameResult:
    box: tuple[int, int, int, int] | None = None
    probs: np.ndarray | None = None          # softmax over CLASSES, None if no face
    shown: str = "neutral"                  # smoothed expression the avatar shows
    timings: dict = field(default_factory=dict)   # stage -> milliseconds

    @property
    def label(self) -> str | None:
        return None if self.probs is None else CLASSES[int(np.argmax(self.probs))]

    @property
    def confidence(self) -> float:
        return 0.0 if self.probs is None else float(np.max(self.probs))


class Pipeline:
    def __init__(self, checkpoint: str, window: int | None = None, min_confidence: float | None = None,
                 device: str = "cpu"):
        self.model, self.cfg = load_checkpoint(checkpoint, device)
        self.device = device
        self.tf = build_transform(self.cfg["preprocess"]["input_size"])
        self.margin = self.cfg["preprocess"]["crop_margin"]
        sm = self.cfg["smoothing"]
        self.smoother = ExpressionSmoother(
            window if window is not None else sm["window"],
            min_confidence if min_confidence is not None else sm["min_confidence"])
        self.detector = FaceDetector(self.cfg["demo"]["detector_min_confidence"])

    @torch.no_grad()
    def classify(self, frame: np.ndarray, timings: dict | None = None):
        """Detect, crop and classify one frame without smoothing. Returns (box, probs) or (None, None)."""
        timings = {} if timings is None else timings
        t0 = time.perf_counter()
        box = self.detector.largest_face(frame)
        t1 = time.perf_counter()
        timings["detect"] = (t1 - t0) * 1e3
        if box is None:
            return None, None
        crop = crop_face(frame, box, self.margin)
        if crop.size == 0:
            return None, None
        x = frame_crop_to_tensor(crop, self.tf).to(self.device)
        t2 = time.perf_counter()
        timings["preprocess"] = (t2 - t1) * 1e3
        probs = torch.softmax(self.model(x), 1)[0].cpu().numpy()
        timings["classify"] = (time.perf_counter() - t2) * 1e3
        return box, probs

    def process(self, frame: np.ndarray) -> FrameResult:
        r = FrameResult(shown=self.smoother.current)
        r.box, r.probs = self.classify(frame, r.timings)
        t = time.perf_counter()
        if r.probs is not None:
            r.shown = self.smoother.update(r.label, r.confidence)
        r.timings["smooth"] = (time.perf_counter() - t) * 1e3
        return r

    def close(self):
        self.detector.close()


def draw(frame: np.ndarray, r: FrameResult, avatar: Avatar, fps: float | None = None) -> np.ndarray:
    """Webcam frame with face box and raw prediction on the left, avatar on the right."""
    frame = frame.copy()
    if r.box is not None:
        x, y, w, h = r.box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if r.probs is not None:
            cv2.putText(frame, f"{r.label} {r.confidence:.2f}", (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if fps is not None:
        cv2.putText(frame, f"{fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    h = frame.shape[0]
    return np.hstack([frame, cv2.resize(avatar.render(r.shown), (h, h))])
