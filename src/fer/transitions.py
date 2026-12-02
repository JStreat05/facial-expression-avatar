"""Scoring the smoother on transition videos (Experiments 5 and 6).

A transition video has per-frame classifier outputs plus key-press marks [(frame, expression), ...]
saying when the person started each new expression. We replay ExpressionSmoother over the cached
per-frame predictions for any (window, threshold) and measure:

  reaction delay    seconds from a mark until the avatar first shows the new expression
                    (includes the time the person takes to form the expression after pressing the key)
  missed change     the avatar never shows the new expression before the next mark
  wrong switches    the avatar changes to an expression that is not the current true one, counted
                    only while an expression is being held (more than `settle` s after a mark);
                    reported per 10 s of held time, matching the proposal's flicker target
  agreement         fraction of frames (after the first mark) where the avatar matches the truth

Frames before the first mark have no ground truth and are ignored.
"""
import csv
from pathlib import Path

import numpy as np

from .smoothing import ExpressionSmoother


def load_marks(path: str | Path) -> list[tuple[int, str]]:
    with open(path, newline="") as f:
        return sorted((int(r["frame"]), r["expression"]) for r in csv.DictReader(f))


def ground_truth(n: int, marks: list[tuple[int, str]]) -> list[str | None]:
    gt, current, j = [], None, 0
    for t in range(n):
        while j < len(marks) and marks[j][0] <= t:
            current = marks[j][1]
            j += 1
        gt.append(current)
    return gt


def simulate(labels: list[str | None], confs, window: int, min_confidence: float,
             initial: str = "neutral") -> list[str]:
    """What the avatar shows on each frame. A None label (no face found) leaves the avatar unchanged."""
    sm = ExpressionSmoother(window, min_confidence, initial)
    return [sm.current if lbl is None else sm.update(lbl, float(c)) for lbl, c in zip(labels, confs)]


def transition_metrics(output: list[str], marks: list[tuple[int, str]], fps: float,
                       settle: float = 1.0) -> dict:
    """Raw counts for one video; combine several with `summarize`."""
    n = len(output)
    marks = [(f, e) for f, e in marks if f < n]
    if not marks:
        return {"delays": [], "missed": 0, "wrong_switches": 0, "held_seconds": 0.0,
                "agree_frames": 0, "labeled_frames": 0}
    gt = ground_truth(n, marks)

    delays, missed = [], 0
    for i in range(1, len(marks)):
        f, target = marks[i]
        if target == marks[i - 1][1]:
            continue  # repeated key press, not a change
        end = marks[i + 1][0] if i + 1 < len(marks) else n
        hit = next((t for t in range(f, end) if output[t] == target), None)
        if hit is None:
            missed += 1
        else:
            delays.append((hit - f) / fps)

    mark_frames = [f for f, _ in marks]
    settle_frames = settle * fps
    held = np.zeros(n, bool)
    for i, f in enumerate(mark_frames):
        end = mark_frames[i + 1] if i + 1 < len(mark_frames) else n
        held[int(min(end, f + np.ceil(settle_frames))):end] = True
    wrong = sum(1 for t in range(1, n)
                if held[t] and output[t] != output[t - 1] and output[t] != gt[t])

    start = mark_frames[0]
    agree = sum(output[t] == gt[t] for t in range(start, n))
    return {"delays": delays, "missed": missed, "wrong_switches": wrong,
            "held_seconds": float(held.sum() / fps), "agree_frames": int(agree),
            "labeled_frames": int(n - start)}


def summarize(results: list[dict]) -> dict:
    """Pool raw counts from one or more videos into the reported numbers."""
    delays = [d for r in results for d in r["delays"]]
    missed = sum(r["missed"] for r in results)
    held = sum(r["held_seconds"] for r in results)
    labeled = sum(r["labeled_frames"] for r in results)
    n_changes = len(delays) + missed
    return {
        "changes": n_changes,
        "mean_delay_s": float(np.mean(delays)) if delays else float("nan"),
        "median_delay_s": float(np.median(delays)) if delays else float("nan"),
        "missed_rate": missed / n_changes if n_changes else float("nan"),
        "wrong_switches": sum(r["wrong_switches"] for r in results),
        "wrong_switches_per_10s": 10 * sum(r["wrong_switches"] for r in results) / held if held else float("nan"),
        "agreement": sum(r["agree_frames"] for r in results) / labeled if labeled else float("nan"),
        "held_seconds": held,
    }
