import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.metrics import breakdown, classification_report  # noqa: E402
from fer.transitions import ground_truth, simulate, summarize, transition_metrics  # noqa: E402
from fer.webcam import parse_clip_name  # noqa: E402

FPS = 10.0


def test_ground_truth_starts_at_first_mark():
    assert ground_truth(5, [(2, "happy"), (4, "sad")]) == [None, None, "happy", "happy", "sad"]


def test_perfect_output_has_zero_delay_and_no_flicker():
    marks = [(0, "neutral"), (20, "happy"), (40, "sad")]
    out = ["neutral"] * 20 + ["happy"] * 20 + ["sad"] * 20
    m = summarize([transition_metrics(out, marks, FPS)])
    assert m["changes"] == 2 and m["mean_delay_s"] == 0
    assert m["wrong_switches"] == 0 and m["missed_rate"] == 0 and m["agreement"] == 1


def test_delay_missed_and_wrong_switch():
    marks = [(0, "neutral"), (20, "happy"), (40, "sad")]
    out = (["neutral"] * 25 + ["happy"] * 5          # happy shows 5 frames (0.5 s) late
           + ["happy"] * 25 + ["angry"] + ["happy"] * 4)  # never shows sad; flickers to angry at 55
    assert len(out) == 60
    m = summarize([transition_metrics(out, marks, FPS, settle=1.0)])
    assert m["changes"] == 2
    assert np.isclose(m["mean_delay_s"], 0.5)
    assert m["missed_rate"] == 0.5
    # held time: (20-10) + (40-30) + (60-50) frames = 3 s. Truth is sad from frame 40, so both the
    # switch to angry (55) and the switch back to happy (56) are wrong switches.
    assert m["wrong_switches"] == 2 and np.isclose(m["wrong_switches_per_10s"], 20 / 3)


def test_switch_during_settle_is_not_counted():
    marks = [(0, "neutral"), (20, "happy")]
    out = ["neutral"] * 20 + ["sad"] * 3 + ["happy"] * 17   # passes through sad right after the change
    assert transition_metrics(out, marks, FPS, settle=1.0)["wrong_switches"] == 0


def test_simulate_holds_avatar_when_no_face():
    out = simulate(["happy", "happy", "happy", None, None], [0.9] * 5, window=3, min_confidence=0.5)
    assert out == ["happy"] * 5


def test_parse_clip_name():
    assert parse_clip_name("joshua_happy_dim_left") == {
        "person": "joshua", "expression": "happy", "lighting": "dim", "pose": "left"}
    assert parse_clip_name("mary_ann_sad_bright_center")["person"] == "mary_ann"
    assert parse_clip_name("joshua_transitions_1764600000") is None


def test_report_handles_missing_classes_and_breakdown():
    r = classification_report(np.array([1, 1, 2]), np.array([1, 2, 2]))
    assert len(r["confusion_matrix"]) == 5 and np.isclose(r["accuracy"], 2 / 3)
    df = pd.DataFrame({"person": ["a", "a", "b"], "lighting": ["dim", "dim", "side"],
                       "pose": ["left", "left", "center"], "correct": [True, False, True]})
    b = breakdown(df)
    assert b["by_person"] == {"a": 0.5, "b": 1.0}
    assert b["lighting_x_pose"] == {"dim": {"left": 0.5}, "side": {"center": 1.0}}
