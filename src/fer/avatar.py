"""Avatar reaction mapping. Loads assets/avatar/<expression>.png if present, else draws a placeholder.

The artwork is our own, drawn by scripts/make_avatars.py.
"""
from pathlib import Path

import cv2
import numpy as np

from . import CLASSES

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "avatar"
COLORS = {"happy": (80, 200, 255), "sad": (200, 120, 60), "angry": (60, 60, 220),
          "surprised": (200, 80, 200), "neutral": (180, 180, 180)}


class Avatar:
    def __init__(self, asset_dir: str | Path = ASSET_DIR, size: int = 300):
        self.size = size
        self.images = {}
        for c in CLASSES:
            p = Path(asset_dir) / f"{c}.png"
            img = cv2.imread(str(p)) if p.exists() else None
            self.images[c] = cv2.resize(img, (size, size)) if img is not None else self._placeholder(c)

    def _placeholder(self, label: str) -> np.ndarray:
        s = self.size
        img = np.full((s, s, 3), 255, np.uint8)
        cv2.circle(img, (s // 2, s // 2), s // 3, COLORS[label], -1)
        cv2.putText(img, label, (10, s - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        return img

    def render(self, label: str) -> np.ndarray:
        return self.images[label]
