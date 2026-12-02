"""Classification metrics shared by FER-2013 and webcam evaluation (Experiments 1, 4, 7)."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from . import CLASSES

LABELS = list(range(len(CLASSES)))


@torch.no_grad()
def predict(model, loader, device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the model over a loader of (image, label) batches. Returns (labels, predictions, probabilities)."""
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(y)
    p = torch.cat(probs).numpy()
    return torch.cat(ys).numpy(), p.argmax(1), p


def classification_report(ys: np.ndarray, preds: np.ndarray) -> dict:
    """Accuracy, macro F1, per-class recall, confusion matrix, and the two naive baselines."""
    ys, preds = np.asarray(ys), np.asarray(preds)
    majority = np.bincount(ys, minlength=len(CLASSES)).argmax()
    return {
        "n": int(len(ys)),
        "accuracy": float(accuracy_score(ys, preds)),
        "macro_f1": float(f1_score(ys, preds, labels=LABELS, average="macro", zero_division=0)),
        "per_class_recall": dict(zip(CLASSES, recall_score(ys, preds, labels=LABELS, average=None,
                                                           zero_division=0).tolist())),
        "confusion_matrix": confusion_matrix(ys, preds, labels=LABELS).tolist(),
        "baseline_random": 1 / len(CLASSES),
        "baseline_majority": float((ys == majority).mean()),
    }


def predictions_frame(meta: pd.DataFrame, ys, preds, probs) -> pd.DataFrame:
    """Attach true label, prediction and confidence to per-sample metadata (one row per image)."""
    df = meta.reset_index(drop=True).copy()
    df["label"] = [CLASSES[i] for i in ys]
    df["pred"] = [CLASSES[i] for i in preds]
    df["confidence"] = probs.max(1)
    df["correct"] = df["label"] == df["pred"]
    return df


def breakdown(df: pd.DataFrame, by=("person", "lighting", "pose")) -> dict:
    """Accuracy per value of each metadata column, plus a lighting x pose grid (Experiment 7)."""
    out = {}
    for col in by:
        if col in df:
            out[f"by_{col}"] = df.groupby(col)["correct"].mean().round(4).to_dict()
    if {"lighting", "pose"} <= set(df.columns):
        grid = df.pivot_table(index="lighting", columns="pose", values="correct", aggfunc="mean")
        out["lighting_x_pose"] = {k: {c: float(v) for c, v in row.items() if pd.notna(v)}
                                  for k, row in grid.round(4).to_dict(orient="index").items()}
    return out
