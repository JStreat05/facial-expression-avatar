"""MediaPipe face detection wrapper: returns the largest face box in pixel coordinates."""
import mediapipe as mp
import numpy as np


class FaceDetector:
    def __init__(self, min_confidence: float = 0.5):
        self._det = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=min_confidence)

    def largest_face(self, frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        H, W = frame_bgr.shape[:2]
        res = self._det.process(frame_bgr[:, :, ::-1])
        if not res.detections:
            return None
        boxes = []
        for d in res.detections:
            b = d.location_data.relative_bounding_box
            boxes.append((int(b.xmin * W), int(b.ymin * H), int(b.width * W), int(b.height * H)))
        return max(boxes, key=lambda b: b[2] * b[3])

    def close(self):
        self._det.close()
