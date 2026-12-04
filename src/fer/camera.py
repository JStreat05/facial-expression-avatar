"""Webcam helpers for the live demo.

open_camera asks for 1280x720: plenty for a face box, and detection, cropping and drawing cost much
less than at the 1920x1080 many laptop cameras give by default (Experiment 8).
LatestFrame reads the camera on a background thread and always hands out the newest frame. With a
plain cap.read() loop, any frame that takes longer than the camera's frame interval makes the loop
wait for the *next* frame, so a 30 FPS camera drops straight to 15 FPS.
"""
import threading

import cv2
import numpy as np


def open_camera(index: int = 0, width: int | None = 1280, height: int | None = 720) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if width and height:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class LatestFrame:
    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self._frame, self._seq, self._seen, self._ok = None, 0, 0, True
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._ok:
            ok, frame = self.cap.read()
            with self._cond:
                if not ok:
                    self._ok = False
                else:
                    self._frame, self._seq = frame, self._seq + 1
                self._cond.notify_all()

    def read(self, timeout: float = 2.0) -> tuple[bool, np.ndarray | None]:
        """Newest frame not handed out before (waits for one if needed)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > self._seen or not self._ok, timeout)
            if self._seq <= self._seen:
                return False, None
            self._seen = self._seq
            return True, self._frame

    def release(self):
        self._ok = False
        self._thread.join(timeout=1.0)
        self.cap.release()
