"""Facial-landmark features for the stretch-goal classifier (compared with MobileNetV2).

Uses the MediaPipe Tasks FaceLandmarker [1], which returns 478 3D face landmarks and 52 blendshape
scores (for example mouthSmileLeft, browDownRight, jawOpen) for each face. The landmark model and
its blendshape head are borrowed; the normalization and the classifier on top are ours.

Two feature sets:
  geometry     the 478 (x, y) landmarks, centered on the face, rotated so the eyes are level, and
               scaled by the distance between the outer eye corners -> 956 numbers that do not
               depend on where the face is in the frame, how big it is, or head roll
  blendshapes  the 52 blendshape scores in [0, 1]
"""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"
LEFT_EYE_OUTER, RIGHT_EYE_OUTER = 33, 263   # MediaPipe face mesh indices
FEATURE_SETS = ["geometry", "blendshapes", "both"]


def ensure_model(path: str | Path = DEFAULT_MODEL) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading MediaPipe face landmarker model to {path}")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def normalize_geometry(xy: np.ndarray) -> np.ndarray:
    """(478, 2) pixel coordinates -> flat (956,) vector invariant to translation, scale and roll."""
    xy = xy - xy.mean(axis=0)
    d = xy[RIGHT_EYE_OUTER] - xy[LEFT_EYE_OUTER]
    angle = np.arctan2(d[1], d[0])
    c, s = np.cos(-angle), np.sin(-angle)
    xy = xy @ np.array([[c, -s], [s, c]]).T
    return (xy / max(np.linalg.norm(d), 1e-6)).ravel().astype(np.float32)


def select(geometry: np.ndarray, blendshapes: np.ndarray, features: str) -> np.ndarray:
    if features == "geometry":
        return geometry
    if features == "blendshapes":
        return blendshapes
    return np.concatenate([geometry, blendshapes], axis=-1)


class LandmarkExtractor:
    def __init__(self, min_confidence: float = 0.5, model_path: str | Path = DEFAULT_MODEL, pad: float = 0.25):
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=min_confidence, min_face_presence_confidence=min_confidence,
            output_face_blendshapes=True)
        self._lm = vision.FaceLandmarker.create_from_options(options)
        self.pad = pad

    def extract(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Face image (a crop or a full frame) -> (geometry (956,), blendshapes (52,)), or None if no face.
        Crops are padded first: the landmarker's own detector needs some context around the face."""
        if self.pad:
            p = int(self.pad * max(image_bgr.shape[:2]))
            image_bgr = cv2.copyMakeBorder(image_bgr, p, p, p, p, cv2.BORDER_REPLICATE)
        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        res = self._lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        xy = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], np.float32)
        bs = np.array([c.score for c in res.face_blendshapes[0]], np.float32)
        return normalize_geometry(xy), bs

    def close(self):
        self._lm.close()
