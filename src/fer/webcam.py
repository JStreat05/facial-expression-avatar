"""Team webcam data: clip-name parsing and a dataset of extracted face crops (Experiments 4 and 7).

scripts/record_webcam.py names clips  <person>_<expression>_<lighting>_<pose>.mp4
scripts/extract_frames.py writes face crops plus an index.csv with columns
    path, person, expression, lighting, pose, clip, frame      (path is relative to the CSV's folder)
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from . import CLASSES

LIGHTING = ["bright", "dim", "side"]
POSES = ["center", "left", "right"]


def parse_clip_name(stem: str) -> dict | None:
    """'joshua_happy_dim_left' -> {person, expression, lighting, pose}; None for transition videos
    or anything that does not match. The person name may itself contain underscores."""
    parts = stem.split("_")
    if len(parts) < 4:
        return None
    person, (expression, lighting, pose) = "_".join(parts[:-3]), parts[-3:]
    if expression not in CLASSES or lighting not in LIGHTING or pose not in POSES:
        return None
    return {"person": person, "expression": expression, "lighting": lighting, "pose": pose}


def load_index(index_csv: str | Path, persons=None, exclude=None) -> pd.DataFrame:
    """Read index.csv, make paths absolute, and optionally keep / drop some people."""
    index_csv = Path(index_csv)
    df = pd.read_csv(index_csv)
    df["path"] = [str((index_csv.parent / p).resolve()) for p in df["path"]]
    if persons:
        df = df[df["person"].isin(persons)]
    if exclude:
        df = df[~df["person"].isin(exclude)]
    return df.reset_index(drop=True)


class WebcamFrames(Dataset):
    """Face crops from the team recordings. Items are (image tensor, class index)."""

    def __init__(self, meta: pd.DataFrame, transform=None):
        self.meta = meta.reset_index(drop=True)
        self.transform = transform
        self.targets = [CLASSES.index(e) for e in self.meta["expression"]]

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        img = Image.open(self.meta.at[i, "path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.targets[i]
