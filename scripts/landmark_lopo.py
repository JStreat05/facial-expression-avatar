"""Stretch goal: a facial-landmark classifier, compared with MobileNetV2 on the same webcam crops.

1. Run the MediaPipe FaceLandmarker on the same sampled frames as data/processed/webcam/index.csv (the
   frames eval_webcam.py and finetune_lopo.py use), but on the full webcam frame rather than the crop:
   its own face detector fails on many tight crops. Features are cached.
2. Leave-one-person-out, like finetune_lopo.py: train on everyone except P, test on P.
   Each feature set (geometry, blendshapes, both) x classifier (logistic regression, RBF SVM).
   Settings are fixed in advance, not tuned on the test person. A frame with no landmarks gets no
   prediction and counts as wrong; accuracy_found in the summary scores only frames with landmarks.

Writes <out>/features.npz, <out>/landmark_<features>_<classifier>_eval.json and _preds.csv,
and <out>/landmark_summary.csv (one row per feature set and classifier, with timing).
Usage: python scripts/landmark_lopo.py [--index data/processed/webcam/index.csv --out results/landmarks]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.landmarks import FEATURE_SETS, LandmarkExtractor, select  # noqa: E402
from fer.metrics import breakdown, classification_report  # noqa: E402
from fer.webcam import load_index  # noqa: E402

CLASSIFIERS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000,
                                                                         class_weight="balanced")),
    "svm": lambda: make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", probability=True,  # sklearn 1.9 warns; still works
                                                       class_weight="balanced", random_state=0)),
}


def read_frames(webcam: Path, person: str, clip: str, wanted: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(webcam / person / f"{clip}.mp4"))
    frames, idx = {}, 0
    while wanted and idx <= max(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            frames[idx] = frame
        idx += 1
    cap.release()
    return frames


def extract_all(meta: pd.DataFrame, webcam: Path, cache: Path, recompute: bool):
    """Landmarks for every sampled frame. The landmarker gets the full webcam frame (it has its own
    face detector, which fails on many tight crops), at the same frames the crops came from."""
    if cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == list(meta["path"]):
            print(f"using cached features {cache}")
            return z["geometry"], z["blendshapes"], z["found"], float(z["ms_per_frame"])
    ext = LandmarkExtractor(pad=0)
    n = len(meta)
    geo, bs = np.zeros((n, 956), np.float32), np.zeros((n, 52), np.float32)
    found, times = np.zeros(n, bool), []
    for k, ((person, clip), rows) in enumerate(meta.groupby(["person", "clip"], sort=False)):
        frames = read_frames(webcam, person, clip, set(rows["frame"]))
        for i, f in zip(rows.index, rows["frame"]):
            if f not in frames:
                continue
            t = time.perf_counter()
            r = ext.extract(frames[f])
            times.append(time.perf_counter() - t)
            if r is not None:
                geo[i], bs[i], found[i] = r[0], r[1], True
        if (k + 1) % 45 == 0:
            print(f"  {k + 1} clips")
    ext.close()
    ms = 1000 * float(np.median(times[10:] or times))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, paths=np.array(meta["path"]), geometry=geo, blendshapes=bs, found=found,
                        ms_per_frame=ms)
    return geo, bs, found, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/processed/webcam/index.csv")
    ap.add_argument("--webcam", default="data/webcam", help="the original recordings")
    ap.add_argument("--out", default="results/landmarks")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    meta = load_index(args.index)
    out = Path(args.out)
    geo, bs, found, ms_landmarks = extract_all(meta, Path(args.webcam), out / "features.npz", args.recompute)
    print(f"landmarks found on {found.sum()}/{len(found)} frames; landmarker {ms_landmarks:.1f} ms per frame")
    y = meta["expression"].map(CLASSES.index).to_numpy()
    people = sorted(meta["person"].unique())

    rows = []
    for feats in FEATURE_SETS:
        X = select(geo, bs, feats)
        for clf_name, make in CLASSIFIERS.items():
            folds, per_person, clf_ms, all_y, all_pred = [], {}, [], [], []
            for person in people:
                test = (meta["person"] == person).to_numpy()
                train = ~test & found
                clf = make().fit(X[train], y[train])
                t = time.perf_counter()
                probs = np.zeros((test.sum(), len(CLASSES)), np.float32)
                probs[:, clf.classes_] = clf.predict_proba(X[test])
                clf_ms.append(1000 * (time.perf_counter() - t) / test.sum())
                # no landmarks on a crop: it gets no prediction (-1), which counts as wrong
                preds = np.where(found[test], probs.argmax(1), -1)
                per_person[person] = classification_report(y[test], preds)
                df = meta[test].reset_index(drop=True).copy()
                df["label"] = [CLASSES[i] for i in y[test]]
                df["pred"] = [CLASSES[i] if i >= 0 else "none" for i in preds]
                df["confidence"] = np.where(preds >= 0, probs.max(1), 0.0)
                df["correct"] = df["label"] == df["pred"]
                folds.append(df)
                all_y.append(y[test])
                all_pred.append(preds)
            df = pd.concat(folds, ignore_index=True)
            pooled = classification_report(np.concatenate(all_y), np.concatenate(all_pred))
            name = f"landmark_{feats}_{clf_name}"
            report = {"mode": "leave-one-person-out", "features": feats, "classifier": clf_name,
                      "landmarks_found": int(found.sum()), "n_frames": int(len(found)),
                      "ms_landmarks_per_frame": ms_landmarks, "ms_classifier_per_frame": float(np.mean(clf_ms)),
                      **pooled, **breakdown(df),
                      "per_fold": {p: {k: r[k] for k in ("n", "accuracy", "macro_f1")}
                                   for p, r in per_person.items()},
                      "mean_fold_accuracy": float(np.mean([r["accuracy"] for r in per_person.values()]))}
            (out / f"{name}_eval.json").write_text(json.dumps(report, indent=2))
            df.to_csv(out / f"{name}_preds.csv", index=False)
            rows.append({"features": feats, "classifier": clf_name, "accuracy": report["accuracy"],
                         "macro_f1": report["macro_f1"], **{f"acc_{p}": per_person[p]["accuracy"] for p in people},
                         "found_rate": float(found.mean()),
                         "accuracy_found": float(df.loc[df["pred"] != "none", "correct"].mean()),
                         "ms_landmarks": ms_landmarks, "ms_classifier": report["ms_classifier_per_frame"]})
            print(f"{feats:12s} {clf_name:7s} accuracy {report['accuracy']:.3f} "
                  f"(frames with landmarks {rows[-1]['accuracy_found']:.3f})  "
                  + "  ".join(f"{p} {per_person[p]['accuracy']:.3f}" for p in people))
    pd.DataFrame(rows).to_csv(out / "landmark_summary.csv", index=False)
    print(f"\nwrote {out / 'landmark_summary.csv'}")


if __name__ == "__main__":
    main()
