"""Two fixes that need no new data, tested without peeking at the test person's labels.

1. Neutral calibration: before using the avatar, the person looks at the camera with a neutral face
   for a few seconds. We take the mean log-probabilities on those frames (m_person) and shift every
   later frame by (m_ref - m_person), where m_ref is the same mean over the training people's neutral
   frames. This removes a person's resting-face bias (for example a neutral face that looks sad).
   Calibration frames: the person's neutral / bright / center clip, which is left out of scoring.
2. Class bias: five numbers added to the log-probabilities, fitted with class-balanced cross-entropy
   on predictions for people the model was NOT trained on, from the training side of each fold only:
   - zero-shot model: its predictions on the two training people
   - leave-one-person-out: inner models fine-tuned on one training person and tested on the other

Each fix is scored on the webcam crops (zero-shot and leave-one-person-out), and the zero-shot
versions (the model the demo uses) are replayed on the transition videos for Experiments 5 and 6.

Finally, the bias used by the live demo is fitted on everyone's zero-shot predictions and saved next to
the checkpoint as models/<checkpoint>_class_bias.json, which src/fer/pipeline.py loads automatically.

Writes <out>/webcam_summary.csv, <out>/webcam_<model>_<method>_preds.csv, <out>/transitions_summary.csv,
and the deployed bias file.
Usage: python scripts/calibrate.py --checkpoint models/full_128.pt [--epochs 5 --lr 1e-4]
       python scripts/calibrate.py --checkpoint models/full_128.pt --bias-only   (just refit the demo's bias)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fer import CLASSES  # noqa: E402
from fer.metrics import classification_report  # noqa: E402
from fer.model import load_checkpoint, pick_device  # noqa: E402
from fer.pipeline import class_bias_path  # noqa: E402
from fer.preprocess import build_transform  # noqa: E402
from fer.transitions import load_marks, simulate, summarize, transition_metrics  # noqa: E402
from fer.webcam import WebcamFrames, load_index  # noqa: E402
from analyze_transitions import video_fps  # noqa: E402
from finetune_lopo import finetune  # noqa: E402

CALIB = ("neutral", "bright", "center")
METHODS = ["none", "calibration", "bias", "calibration + bias"]


@torch.no_grad()
def log_probs(model, meta, size, device) -> np.ndarray:
    dl = DataLoader(WebcamFrames(meta, build_transform(size)), 128)
    return np.concatenate([F.log_softmax(model(x.to(device)), 1).cpu().numpy() for x, _ in dl])


def is_calib(meta) -> np.ndarray:
    return ((meta["expression"] == CALIB[0]) & (meta["lighting"] == CALIB[1]) & (meta["pose"] == CALIB[2])).to_numpy()


def fit_bias(z: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Five offsets b minimizing class-balanced cross-entropy of softmax(z + b)."""
    z, y = torch.tensor(z, dtype=torch.float32), torch.tensor(y)
    w = 1.0 / torch.bincount(y, minlength=len(CLASSES)).clamp(min=1).float()
    b = torch.zeros(len(CLASSES), requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z + b, y, weight=w / w.sum() * len(CLASSES)) + l2 * (b ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (b - b.mean()).detach().numpy()


def calibrate(z, person_neutral_mean, ref_neutral_mean):
    return z - person_neutral_mean + ref_neutral_mean


def score(z, y, meta):
    preds = z.argmax(1)
    r = classification_report(y, preds)
    df = meta.reset_index(drop=True).copy()
    df["label"] = [CLASSES[i] for i in y]
    df["pred"] = [CLASSES[i] for i in preds]
    df["correct"] = df["label"] == df["pred"]
    return r, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--index", default="data/processed/webcam/index.csv")
    ap.add_argument("--webcam", default="data/webcam")
    ap.add_argument("--cache", default="results/transitions/cache", help="per-frame probabilities")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--device", default=None)
    ap.add_argument("--bias-only", action="store_true", help="only fit and save the demo's class bias")
    args = ap.parse_args()

    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = load_index(args.index)
    y_all = meta["expression"].map(CLASSES.index).to_numpy()
    calib = is_calib(meta)
    people = sorted(meta["person"].unique())

    def fine_tuned(train_people):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model, cfg = load_checkpoint(args.checkpoint, device)
        size, aug = cfg["preprocess"]["input_size"], cfg["preprocess"]["augment"]
        tr = meta[meta["person"].isin(train_people)]
        dl = DataLoader(WebcamFrames(tr, build_transform(size, train=True, augment=aug)), 32, shuffle=True)
        return finetune(model, dl, args.epochs, args.lr, device), size

    base, cfg = load_checkpoint(args.checkpoint, device)
    size = cfg["preprocess"]["input_size"]
    print("zero-shot log-probabilities on all crops")
    z_zero = log_probs(base, meta, size, device)

    # the bias the live demo uses: fitted on every person's zero-shot predictions
    b_all = fit_bias(z_zero, y_all)
    bias_file = class_bias_path(args.checkpoint)
    bias_file.write_text(json.dumps({"classes": CLASSES, "bias": [round(float(v), 4) for v in b_all],
                                     "fitted_on": people, "n_crops": int(len(y_all)),
                                     "note": "added to the logits before softmax; see scripts/calibrate.py"},
                                    indent=2))
    print(f"demo class bias {dict(zip(CLASSES, b_all.round(3)))} -> {bias_file}")
    if args.bias_only:
        return

    def neutral_mean(z, mask_people):
        m = calib & meta["person"].isin(mask_people).to_numpy()
        return z[m].mean(0)

    rows, results = [], {}
    for model_name in ["zero-shot", "leave-one-person-out"]:
        pooled = {m: ([], [], []) for m in METHODS}
        for p in people:
            others = [q for q in people if q != p]
            test = (meta["person"] == p).to_numpy()
            eval_mask = test & ~calib
            if model_name == "zero-shot":
                z_test = z_zero
                # out-of-person predictions for the training people: the zero-shot model never saw them
                held = {q: z_zero for q in others}
                ref = neutral_mean(z_zero, others)
            else:
                print(f"\nfold {p}: fine-tune on {others}")
                model, _ = fine_tuned(others)
                z_test = log_probs(model, meta, size, device)
                ref = neutral_mean(z_test, others)
                held = {}
                for q in others:      # inner fold: train on the other training person, predict q
                    r_ = [o for o in others if o != q]
                    print(f"  inner: fine-tune on {r_}, predict {q}")
                    m_in, _ = fine_tuned(r_)
                    held[q] = log_probs(m_in, meta, size, device)
            # bias from the training people only, fitted on non-calibration frames
            fit_idx = np.concatenate([np.flatnonzero((meta["person"] == q).to_numpy() & ~calib) for q in others])
            z_held = np.zeros_like(z_test)
            z_held_cal = np.zeros_like(z_test)
            for q in others:
                mq = (meta["person"] == q).to_numpy()
                z_held[mq] = held[q][mq]
                z_held_cal[mq] = calibrate(held[q][mq], neutral_mean(held[q], [q]), neutral_mean(held[q], others))
            b_plain = fit_bias(z_held[fit_idx], y_all[fit_idx])
            b_cal = fit_bias(z_held_cal[fit_idx], y_all[fit_idx])
            z_p = z_test[eval_mask]
            z_p_cal = calibrate(z_p, neutral_mean(z_test, [p]), ref)
            variants = {"none": z_p, "calibration": z_p_cal, "bias": z_p + b_plain,
                        "calibration + bias": z_p_cal + b_cal}
            for m, z in variants.items():
                pooled[m][0].append(z)
                pooled[m][1].append(y_all[eval_mask])
                pooled[m][2].append(meta[eval_mask])
            print(f"  {model_name} {p}: " + "  ".join(
                f"{m} {np.mean(z.argmax(1) == y_all[eval_mask]):.3f}" for m, z in variants.items()))
            if model_name == "zero-shot":
                results.setdefault("zero_shot_fixes", {})[p] = {"ref": ref, "b_plain": b_plain, "b_cal": b_cal,
                                                                "person_neutral": neutral_mean(z_zero, [p])}
        for m in METHODS:
            z, y, mt = np.concatenate(pooled[m][0]), np.concatenate(pooled[m][1]), pd.concat(pooled[m][2])
            r, df = score(z, y, mt)
            df.to_csv(out / f"webcam_{model_name.replace('-', '_').replace(' ', '')}_{m.replace(' + ', '_').replace(' ', '_')}_preds.csv",
                      index=False)
            rows.append({"model": model_name, "method": m, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                         **{f"recall_{k}": v for k, v in r["per_class_recall"].items()},
                         **{f"acc_{p}": df.loc[df["person"] == p, "correct"].mean() for p in people},
                         **{f"acc_{po}": df.loc[df["pose"] == po, "correct"].mean() for po in ["center", "left", "right"]}})
    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(out / "webcam_summary.csv", index=False)
    print("\n" + summary[["model", "method", "accuracy", "macro_f1"] +
                         [c for c in summary if c.startswith("recall_")]].round(3).to_string(index=False))

    # ---- transitions (demo model = zero-shot), Experiments 5 and 6 with each fix ----
    fixes = results["zero_shot_fixes"]
    trows = []
    for v in sorted(Path(args.webcam).glob("*/*_transitions_*.mp4")):
        person = v.stem.split("_transitions_")[0]
        f = Path(args.cache) / f"{v.stem}_{Path(args.checkpoint).stem}_s1.npz"
        if person not in fixes or not f.exists():
            print(f"skip {v.name} (no cache or no calibration clip)")
            continue
        probs = np.load(f)["probs"]
        found = ~np.isnan(probs).any(1)
        z = np.log(np.clip(np.nan_to_num(probs), 1e-8, 1))
        fx = fixes[person]
        z_cal = calibrate(z, fx["person_neutral"], fx["ref"])
        variants = {"none": z, "calibration": z_cal, "bias": z + fx["b_plain"], "calibration + bias": z_cal + fx["b_cal"]}
        marks = load_marks(v.with_name(v.stem + "_marks.csv"))
        fps = video_fps(v)
        for m, zz in variants.items():
            p = np.exp(zz - zz.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            labels = [CLASSES[i] if ok else None for i, ok in zip(p.argmax(1), found)]
            confs = np.where(found, p.max(1), 0.0)
            for w, th in itertools.product([1, 3, 5, 7, 9], [0.0, 0.4, 0.5, 0.6, 0.7, 0.8]):
                out_ = simulate(labels, confs, w, th)
                trows.append({"method": m, "video": v.stem, "window": w, "threshold": th,
                              "raw": transition_metrics(out_, marks, fps)})
    tdf = pd.DataFrame(trows)
    summ = []
    for (m, w, th), g in tdf.groupby(["method", "window", "threshold"], sort=False):
        summ.append({"method": m, "window": w, "threshold": th, **summarize(list(g["raw"]))})
    ts = pd.DataFrame(summ)
    ts.to_csv(out / "transitions_summary.csv", index=False)
    cols = ["method", "window", "threshold", "mean_delay_s", "median_delay_s", "missed_rate", "wrong_switches_per_10s"]
    print("\ntransitions, window 5:")
    print(ts[ts["window"] == 5][cols].round(3).to_string(index=False))
    ok = ts[(ts["mean_delay_s"] < 0.5) & (ts["wrong_switches_per_10s"] < 1)]
    print("\nsettings meeting both targets:")
    print(ok[cols].round(3).sort_values(["method", "missed_rate"]).to_string(index=False))


if __name__ == "__main__":
    main()
