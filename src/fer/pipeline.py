"""The live pipeline, one frame at a time, with per-stage timing (Experiment 8).

detect -> preprocess (crop, resize, normalize) -> classify -> smooth. Drawing is separate (`draw`)
so the demo, the speed benchmark and the transition analysis all share exactly the same code.

Class bias: if models/<checkpoint>_class_bias.json exists (written by scripts/calibrate.py), its five
offsets are added to the classifier's logits before the softmax. This corrects the FER-2013 model's
lean toward neutral on webcam faces (angry and sad were rarely predicted). Pass class_bias=None to
turn it off (analyze_transitions.py caches raw predictions that way).
Smoothing defaults come from configs/default.yaml (the current file), not from the checkpoint.
"""
import json
import time
from pathlib import Path
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from . import CLASSES
from .avatar import Avatar
from .config import load_config
from .detect import FaceDetector
from .model import load_checkpoint
from .preprocess import build_transform, crop_face, frame_crop_to_tensor
from .smoothing import ExpressionSmoother

STAGES = ["detect", "preprocess", "classify", "smooth"]
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def class_bias_path(checkpoint: str | Path) -> Path:
    p = Path(checkpoint)
    return p.with_name(f"{p.stem}_class_bias.json")


def load_class_bias(path: str | Path) -> np.ndarray:
    d = json.loads(Path(path).read_text())
    assert d["classes"] == CLASSES, f"class order in {path} does not match"
    return np.asarray(d["bias"], np.float32)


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
                 device: str = "cpu", class_bias: str | Path | None = "auto"):
        self.model, self.cfg = load_checkpoint(checkpoint, device)
        self.device = device
        self.tf = build_transform(self.cfg["preprocess"]["input_size"])
        self.margin = self.cfg["preprocess"]["crop_margin"]
        if class_bias == "auto":
            class_bias = class_bias_path(checkpoint) if class_bias_path(checkpoint).exists() else None
        self.class_bias_file = class_bias
        self.bias = None if class_bias is None else torch.tensor(load_class_bias(class_bias)).to(device)
        current = load_config(DEFAULT_CONFIG) if DEFAULT_CONFIG.exists() else self.cfg
        sm = current["smoothing"]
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
        logits = self.model(x)
        if self.bias is not None:
            logits = logits + self.bias
        probs = torch.softmax(logits, 1)[0].cpu().numpy()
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
    k = frame.shape[0] / 480  # sizes below are for 640x480; scale up for HD cameras

    def text(s, org, color):
        scale, t = 0.7 * k, max(2, round(2 * k))
        cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + max(2, round(2 * k)))
        cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, t)

    if r.box is not None:
        x, y, w, h = r.box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), max(2, round(2 * k)))
        if r.probs is not None:
            text(f"{r.label} {r.confidence:.2f}", (x, max(round(25 * k), y - round(10 * k))), (0, 255, 0))
    if fps is not None:
        text(f"{fps:.1f} FPS", (round(10 * k), round(30 * k)), (255, 255, 255))
    h = frame.shape[0]
    return np.hstack([frame, cv2.resize(avatar.render(r.shown), (h, h))])
