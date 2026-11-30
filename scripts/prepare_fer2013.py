"""Convert the original fer2013.csv (Kaggle) into train/ and test/ folders of PNGs per class.

If you downloaded the folder version of FER-2013 instead, you can skip this script.
Usage: python scripts/prepare_fer2013.py --csv data/raw/fer2013.csv --out data/raw/fer2013
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

FER_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprised", "neutral"]
USAGE_TO_SPLIT = {"Training": "train", "PublicTest": "test", "PrivateTest": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    out = Path(args.out)
    for i, row in df.iterrows():
        split = USAGE_TO_SPLIT[row["Usage"]]
        label = FER_LABELS[int(row["emotion"])]
        d = out / split / label
        d.mkdir(parents=True, exist_ok=True)
        px = np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48)
        Image.fromarray(px).save(d / f"{i:05d}.png")
    print(f"wrote {len(df)} images to {out}")


if __name__ == "__main__":
    main()
