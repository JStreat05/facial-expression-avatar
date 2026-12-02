"""MediaPipe face detection wrapper: returns the largest face box in pixel coordinates.

Uses the MediaPipe Tasks FaceDetector (BlazeFace short-range model) [1, 2]. The older
`mp.solutions.face_detection` API was removed in MediaPipe 1.x, so we use the Tasks API,
which works in both 0.10.x and 1.x. The model file is downloaded once into models/.
"""
import urllib.request
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "blaze_face_short_range.tflite"


def ensure_model(path: str | Path = DEFAULT_MODEL) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading MediaPipe face detector model to {path}")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class FaceDetector:
    def __init__(self, min_confidence: float = 0.5, model_path: str | Path = DEFAULT_MODEL):
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence)
        self._det = vision.FaceDetector.create_from_options(options)

    def largest_face(self, frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        res = self._det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.detections:
            return None
        boxes = [(b.origin_x, b.origin_y, b.width, b.height)
                 for b in (d.bounding_box for d in res.detections)]
        return max(boxes, key=lambda b: b[2] * b[3])

    def close(self):
        self._det.close()
