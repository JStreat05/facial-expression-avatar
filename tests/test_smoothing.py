import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.smoothing import ExpressionSmoother  # noqa: E402


def test_single_mislabel_does_not_flicker():
    s = ExpressionSmoother(window=5, min_confidence=0.0)
    out = [s.update(lbl, 0.9) for lbl in ["happy", "happy", "neutral", "happy", "happy"]]
    assert out == ["happy"] * 5


def test_low_confidence_keeps_previous():
    s = ExpressionSmoother(window=5, min_confidence=0.5)
    s.update("happy", 0.9)
    assert s.update("sad", 0.3) == "happy"


def test_changes_after_majority():
    s = ExpressionSmoother(window=3, min_confidence=0.0)
    for _ in range(3):
        s.update("happy", 0.9)
    s.update("sad", 0.9)
    assert s.current == "happy"
    s.update("sad", 0.9)
    assert s.current == "sad"
