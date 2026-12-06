"""Make every report figure and a results table from whatever results exist so far.

Each figure is skipped (with a note) if its inputs are not there yet, so this can be rerun
as experiments finish. Reads:
  <results>/**/*_eval.json, *_preds.csv        evaluate.py, eval_webcam.py, finetune_lopo.py
  <models>/**/*_history.json                    train.py
  <results>/transitions/sweep_summary.csv       analyze_transitions.py
  <results>/speed/speed_summary.json            benchmark_speed.py
  <results>/landmarks/landmark_summary.csv      landmark_lopo.py
  <results>/calibration/*_summary.csv         calibrate.py
Writes PNGs and results_table.csv to <out>.

Usage: python scripts/make_figures.py [--results results --models models --out results/figures]
Note: the webcam qualitative grids show team members' faces; agree as a team before publishing them.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.config import load_config  # noqa: E402

# Categorical slots in fixed order (validated for color-vision deficiency), a one-hue
# sequential ramp for heatmaps, and neutral ink for text, axes and reference lines.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#f5f9fe", "#cde2fb", "#86b6ef", "#3987e5",
                                                    "#256abf", "#184f95", "#0d366b"])
INK, MUTED, GRID = "#1f2328", "#5a6576", "#e3e6ea"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})

MODE_NAMES = {"head_only": "Head only", "last_blocks": "Last blocks", "full": "Full network",
              "scratch_cnn": "Small CNN\n(from scratch)"}


def note(msg):
    print(f"  skip: {msg}")


def save(fig, out: Path, name: str):
    fig.savefig(out / name)
    plt.close(fig)
    print(f"  wrote {out / name}")


def run_name(path: Path, root: Path, suffix: str) -> str:
    return path.relative_to(root).as_posix().removesuffix(suffix)  # forward slashes on Windows too


def ref_line(ax, y, label):
    """Dashed reference line, labeled just outside the right edge so it never sits on the data."""
    ax.axhline(y, color=MUTED, ls="--", lw=1, zorder=1)
    ax.annotate(label, (1, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8, color=MUTED,
                annotation_clip=False)


def baselines(ax, majority):
    if abs(majority - 0.2) < 0.03:
        ref_line(ax, 0.2, f"random / most common\nclass ≈ {max(0.2, majority):.0%}")
    else:
        ref_line(ax, 0.2, "random 20%")
        ref_line(ax, majority, f"most common class {majority:.0%}")


def legend_below(ax, ncols=2):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=ncols, fontsize=8)


def bar_labels(ax, bars, fmt="{:.0%}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)


# ---------- Experiment 1-3: FER-2013 ----------

def results_table(results: Path, out: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(results.rglob("*_eval.json")):
        r = json.loads(f.read_text())
        rows.append({"run": run_name(f, results, "_eval.json"), "n": r.get("n"),
                     "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     **{f"recall_{k}": v for k, v in r["per_class_recall"].items()},
                     "baseline_majority": r["baseline_majority"], "file": str(f)})
    df = pd.DataFrame(rows)
    if len(df):
        df.round(4).to_csv(out / "results_table.csv", index=False)
        print(f"  wrote {out / 'results_table.csv'} ({len(df)} runs)")
    return df


def training_curves(models: Path, results: Path, out: Path):
    files = sorted({*models.rglob("*_history.json"), *results.rglob("*_history.json")})
    if not files:
        return note("no *_history.json from train.py")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, f in enumerate(files[:len(SERIES)]):
        h = pd.DataFrame(json.loads(f.read_text()))
        root = models if f.is_relative_to(models) else results
        label = f.parent.name if f.parent != root else f.stem.removesuffix("_history")
        a1.plot(h["epoch"], h["train_loss"], color=SERIES[i], label=label)
        a2.plot(h["epoch"], h["val_acc"], color=SERIES[i], label=label)
    if len(files) > len(SERIES):
        print(f"  note: plotted the first {len(SERIES)} of {len(files)} training runs")
    a1.set(title="Training loss", xlabel="epoch", ylabel="cross-entropy loss")
    a2.set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    save(fig, out, "training_curves.png")


def confusion_matrices(table: pd.DataFrame, out: Path):
    for _, row in table.iterrows():
        r = json.loads(Path(row["file"]).read_text())
        cm = np.array(r["confusion_matrix"], float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.55 else INK)
        ax.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xlabel="predicted", ylabel="true",
               title=f"{row['run']}\naccuracy {r['accuracy']:.1%}, n={int(cm.sum())}")
        ax.set_xticklabels(CLASSES, rotation=30, ha="right")
        ax.set_yticklabels(CLASSES)
        save(fig, out, f"confusion_{row['run'].replace('/', '_')}.png")


def exp2_finetune(table: pd.DataFrame, out: Path):
    pat = re.compile(r"^(head_only|last_blocks|full|scratch_cnn)_(\d+)$")
    sel = table[table["run"].str.match(pat)].copy()
    if sel.empty:
        return note("no Experiment 2 runs (<mode>_<size>_eval.json in the results root)")
    sel["mode"] = sel["run"].str.extract(pat)[0]
    sel = sel.set_index("mode").reindex([m for m in MODE_NAMES if m in set(sel["mode"])])
    x = np.arange(len(sel))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for k, (col, lab) in enumerate([("accuracy", "accuracy"), ("macro_f1", "macro F1")]):
        bar_labels(ax, ax.bar(x + (k - 0.5) * 0.36, sel[col], 0.34, color=SERIES[k], label=lab))
    baselines(ax, sel["baseline_majority"].iloc[0])
    ax.set_xticks(x, [MODE_NAMES[m] for m in sel.index])
    ax.set(ylim=(0, 1), ylabel="FER-2013 test", title="Experiment 2: how much of the network to retrain")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    legend_below(ax)
    save(fig, out, "exp2_finetune.png")


def exp3_preprocessing(table: pd.DataFrame, out: Path):
    """Input size x augmentation. Groups are (size, fine-tune mode); missing runs get no bar.

    The Exp 2 run of the same mode at the same size (e.g. full_128, augmentation on) is added
    so a size change can be compared at a fixed mode.
    """
    pat = re.compile(r"exp3_(\d+)_(True|False|aug|noaug)")
    sel = table[table["run"].map(lambda r: bool(pat.search(r)))].copy()
    if sel.empty:
        return note("no Experiment 3 runs (exp3_<size>_<aug> folders)")
    parts = sel["run"].str.extract(pat)
    sel["size"] = parts[0].astype(int)
    sel["aug"] = parts[1].isin(["True", "aug"])
    sel["mode"] = sel["run"].str.extract(r"(head_only|last_blocks|full|scratch_cnn)_\d+$")[0]
    exp2 = table[table["run"].str.match(r"^(full|last_blocks)_\d+$")].copy()
    if len(exp2):
        exp2["mode"] = exp2["run"].str.extract(r"^(full|last_blocks)_")[0]
        exp2["size"] = exp2["run"].str.extract(r"_(\d+)$")[0].astype(int)
        exp2["aug"] = True
        have = set(zip(sel["mode"], sel["size"], sel["aug"]))
        exp2 = exp2[[(m, z, True) not in have and m in set(sel["mode"]) for m, z in zip(exp2["mode"], exp2["size"])]]
        sel = pd.concat([sel, exp2])
    order = {"last_blocks": 0, "full": 1}
    groups = sorted({(z, m) for z, m in zip(sel["size"], sel["mode"])}, key=lambda g: (order.get(g[1], 9), g[0]))
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(1.6 * len(groups) + 1.5, 3.8))
    for k, aug in enumerate([False, True]):
        for i, (z, m) in enumerate(groups):
            acc = sel[(sel["size"] == z) & (sel["mode"] == m) & (sel["aug"] == aug)]["accuracy"].max()
            xi = x[i] + (k - 0.5) * 0.36
            if np.isnan(acc):
                ax.annotate("not run", (xi, 0.01), ha="center", va="bottom", fontsize=7, color=MUTED, rotation=90)
                continue
            bar_labels(ax, ax.bar(xi, acc, 0.34, color=SERIES[k],
                                  label=("with augmentation" if aug else "no augmentation") if i == 0 or k == 1 and i == len(groups) - 1 else None))
    ref_line(ax, 0.65, "target 65%")
    names = {"last_blocks": "last blocks", "full": "whole network"}
    ax.set_xticks(x, [f"{z}×{z}\n{names.get(m, m)}" for z, m in groups])
    ax.set(ylim=(0, 1), xlabel="input size and fine-tuned layers", ylabel="FER-2013 test accuracy",
           title="Experiment 3: input size and augmentation")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend([uniq[k] for k in ["no augmentation", "with augmentation"] if k in uniq],
              [k for k in ["no augmentation", "with augmentation"] if k in uniq],
              loc="upper center", bbox_to_anchor=(0.5, -0.28), ncols=2, fontsize=8)
    save(fig, out, "exp3_preprocessing.png")


# ---------- Experiments 4 and 7: webcam ----------

def latest(paths):
    paths = list(paths)
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def exp4_webcam(results: Path, out: Path):
    zs, lo = latest(results.rglob("zeroshot_*_eval.json")), latest(results.rglob("lopo_*_eval.json"))
    if not (zs or lo):
        return note("no webcam results (eval_webcam.py / finetune_lopo.py)")
    series = []
    if zs:
        r = json.loads(zs.read_text())
        series.append(("zero-shot (FER-2013 model as-is)", {**r["by_person"], "all": r["accuracy"]}))
    if lo:
        r = json.loads(lo.read_text())
        series.append(("leave-one-person-out fine-tuned",
                       {**{p: v["accuracy"] for p, v in r["per_fold"].items()}, "all": r["accuracy"]}))
    people = sorted({p for _, d in series for p in d if p != "all"}) + ["all"]
    x = np.arange(len(people))
    wdt = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for k, (lab, d) in enumerate(series):
        bar_labels(ax, ax.bar(x + (k - (len(series) - 1) / 2) * wdt, [d.get(p, np.nan) for p in people],
                              wdt * 0.92, color=SERIES[k], label=lab))
    ref_line(ax, 0.75, "target 75%")
    ref_line(ax, 0.2, "random 20%")
    ax.set_xticks(x, [p.capitalize() if p != "all" else "All people" for p in people])
    ax.set(ylim=(0, 1.08), ylabel="webcam accuracy", title="Experiment 4: transfer to our webcam data")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    legend_below(ax, ncols=1)
    save(fig, out, "exp4_webcam.png")


def exp7_robustness(results: Path, out: Path):
    found = [(lab, latest(results.rglob(pat))) for lab, pat in
             [("zero-shot", "zeroshot_*_eval.json"), ("leave-one-person-out", "lopo_*_eval.json")]]
    found = [(lab, f) for lab, f in found if f]
    found = [(lab, json.loads(f.read_text())) for lab, f in found]
    found = [(lab, r) for lab, r in found if r.get("lighting_x_pose")]
    if not found:
        return note("no lighting x pose breakdown in webcam results")
    from fer.webcam import LIGHTING, POSES
    fig, axes = plt.subplots(1, len(found), figsize=(4.4 * len(found), 3.6), squeeze=False)
    for ax, (lab, r) in zip(axes[0], found):
        g = r["lighting_x_pose"]
        m = np.array([[g.get(li, {}).get(po, np.nan) for po in POSES] for li in LIGHTING])
        ax.imshow(m, cmap=BLUES, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(len(LIGHTING)):
            for j in range(len(POSES)):
                if not np.isnan(m[i, j]):
                    ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center",
                            color="white" if m[i, j] > 0.55 else INK)
        ax.set(xticks=range(3), yticks=range(3), xlabel="head pose", title=f"{lab} ({r['accuracy']:.0%} overall)")
        ax.set_xticklabels(POSES)
        ax.set_yticklabels(LIGHTING)
    axes[0][0].set_ylabel("lighting")
    fig.suptitle("Experiment 7: webcam accuracy by lighting and head pose", fontweight="bold", y=1.02)
    save(fig, out, "exp7_robustness.png")


# ---------- Stretch goal: landmark classifier vs MobileNetV2 ----------

def landmarks_vs_cnn(results: Path, out: Path):
    """Left: accuracy per held-out person on all frames (no landmarks = wrong).
    Right: frames where the landmarker found a face, by head pose, both models on the same frames."""
    f = results / "landmarks" / "landmark_summary.csv"
    if not f.exists():
        return note("no landmarks/landmark_summary.csv (landmark_lopo.py)")
    lm = pd.read_csv(f)
    best = lm.sort_values("accuracy_found").iloc[-1]
    lm_preds = pd.read_csv(results / "landmarks" / f"landmark_{best['features']}_{best['classifier']}_preds.csv")
    names = {"geometry": "geometry", "blendshapes": "blendshapes", "both": "geometry + blendshapes"}
    lm_label = f"landmarks ({names[best['features']]}, {best['classifier'].replace('logreg', 'logistic reg.').upper() if best['classifier'] == 'svm' else 'logistic reg.'})"
    people = sorted(lm_preds["person"].unique())
    preds = []
    for lab, pat in [("MobileNetV2 zero-shot", "zeroshot_*_preds.csv"),
                     ("MobileNetV2 leave-one-person-out", "lopo_*_preds.csv")]:
        g = latest(results.rglob(pat))
        if g:
            preds.append((lab, pd.read_csv(g)))
    preds.append((lm_label, lm_preds))
    found = set(lm_preds.loc[lm_preds["pred"] != "none", "path"])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [4, 3]})
    for ax, groups, key, title in [
            (a1, people + ["all"], "person", "All frames (no landmarks counts as wrong)"),
            (a2, ["center", "left", "right"], "pose", "Only frames where landmarks were found")]:
        x = np.arange(len(groups))
        wdt = 0.84 / len(preds)
        for k, (lab, d) in enumerate(preds):
            if ax is a2:
                d = d[d["path"].isin(found)]
            acc = [d["correct"].mean() if g == "all" else d.loc[d[key] == g, "correct"].mean() for g in groups]
            bars = ax.bar(x + (k - (len(preds) - 1) / 2) * wdt, acc, wdt * 0.92, color=SERIES[k],
                          label=lab if ax is a1 else None)
            bar_labels(ax, bars)
        for t in ax.texts:
            t.set_fontsize(7)
        ax.set_xticks(x, [g.capitalize() if g != "all" else "All people" for g in groups])
        ax.set(ylim=(0, 1.08), title=title)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a2.set_xticks(range(3), [f"{p}\n({lm_preds.loc[lm_preds['pose'] == p, 'pred'].ne('none').mean():.0%} found)"
                             for p in ["center", "left", "right"]])
    a1.set_ylabel("webcam accuracy")
    ref_line(a2, 0.2, "random 20%")
    a1.axhline(0.2, color=MUTED, ls="--", lw=1, zorder=1)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncols=len(preds), fontsize=8, frameon=False)
    fig.suptitle("Stretch goal: facial-landmark classifier vs MobileNetV2 (held-out person)",
                 fontweight="bold", y=1.02)
    save(fig, out, "landmarks_vs_cnn.png")

# ---------- Experiments 5 and 6: smoothing ----------

def nearest(values, target):
    values = np.asarray(sorted(set(values)))
    return values[np.abs(values - target).argmin()]


def exp5_exp6(results: Path, out: Path, window: int, threshold: float):
    f = results / "transitions" / "sweep_summary.csv"
    if not f.exists():
        return note("no transitions/sweep_summary.csv (analyze_transitions.py)")
    s = pd.read_csv(f)

    th = nearest(s["threshold"], threshold)
    d = s[s["threshold"] == th].sort_values("window")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    fig.subplots_adjust(wspace=0.75)  # room for the target labels
    a1.plot(d["window"], d["mean_delay_s"], "o-", color=SERIES[0])
    ref_line(a1, 0.5, "target < 0.5 s")
    a1.set(title="Reaction delay", xlabel="smoothing window (frames)", ylabel="mean delay (s)", ylim=(0, None))
    a2.plot(d["window"], d["wrong_switches_per_10s"], "o-", color=SERIES[0])
    ref_line(a2, 1.0, "target < 1 per 10 s")
    a2.set(title="Flicker while holding an expression", xlabel="smoothing window (frames)",
           ylabel="wrong switches per 10 s", ylim=(0, None))
    for a in (a1, a2):
        a.set_xticks(d["window"])
    fig.suptitle(f"Experiment 5: smoothing window (confidence threshold {th:g})", fontweight="bold", y=1.03)
    save(fig, out, "exp5_window.png")

    w = int(nearest(s["window"], window))
    d = s[s["window"] == w].sort_values("threshold")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    fig.subplots_adjust(wspace=0.75)  # room for the target labels
    a1.plot(d["threshold"], d["wrong_switches_per_10s"], "o-", color=SERIES[0])
    ref_line(a1, 1.0, "target < 1 per 10 s")
    a1.set(title="Wrong switches", xlabel="minimum confidence", ylabel="wrong switches per 10 s", ylim=(0, None))
    a2.plot(d["threshold"], d["missed_rate"], "o-", color=SERIES[0])
    a2.set(title="Missed expression changes", xlabel="minimum confidence", ylabel="fraction of changes missed",
           ylim=(0, 1))
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.suptitle(f"Experiment 6: confidence threshold (window {w})", fontweight="bold", y=1.03)
    save(fig, out, "exp6_threshold.png")


# ---------- Two fixes without new data (scripts/calibrate.py) ----------

def fixes(results: Path, out: Path, window: int = 3):
    w_f, t_f = results / "calibration" / "webcam_summary.csv", results / "calibration" / "transitions_summary.csv"
    if not (w_f.exists() and t_f.exists()):
        return note("no calibration/ results (calibrate.py)")
    w, t = pd.read_csv(w_f), pd.read_csv(t_f)
    methods = list(dict.fromkeys(w["method"]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    fig.subplots_adjust(wspace=0.5)
    a = axes[0]
    models = list(dict.fromkeys(w["model"]))
    x = np.arange(len(models))
    wd = 0.84 / len(methods)
    for k, m in enumerate(methods):
        vals = [w.loc[(w["model"] == mo) & (w["method"] == m), "accuracy"].iloc[0] for mo in models]
        bars = a.bar(x + (k - (len(methods) - 1) / 2) * wd, vals, wd * 0.92, color=SERIES[k], label=m)
        bar_labels(a, bars)
    for tx in a.texts:
        tx.set_fontsize(7)
    a.set_xticks(x, [mo.replace("leave-one-person-out", "leave-one-\nperson-out") for mo in models])
    a.set(ylim=(0, 0.8), ylabel="webcam accuracy (held-out person)", title="Webcam crops")
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    d = t[t["window"] == window]
    for k, m in enumerate(methods):
        dm = d[d["method"] == m].sort_values("threshold")
        axes[1].plot(dm["threshold"], dm["wrong_switches_per_10s"], "o-", color=SERIES[k])
        axes[2].plot(dm["threshold"], dm["missed_rate"], "o-", color=SERIES[k])
    ref_line(axes[1], 1.0, "target < 1\nper 10 s")
    axes[1].set(title=f"Wrong switches (window {window})", xlabel="minimum confidence",
                ylabel="wrong switches per 10 s", ylim=(0, None))
    axes[2].set(title=f"Missed expression changes (window {window})", xlabel="minimum confidence",
                ylabel="fraction of changes missed", ylim=(0, 0.7))
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.08),
               ncols=len(methods), fontsize=8, frameon=False)
    fig.suptitle("Two fixes without new data: neutral calibration and class bias", fontweight="bold", y=1.03)
    save(fig, out, "fixes.png")


# ---------- Experiment 8: speed ----------

def exp8_speed(results: Path, out: Path):
    f = results / "speed" / "speed_summary.json"
    if not f.exists():
        return note("no speed/speed_summary.json (benchmark_speed.py)")
    r = json.loads(f.read_text())
    stages = list(r["stage_ms_median"])
    med = [r["stage_ms_median"][s] for s in stages]
    live = str(r.get("source", "")).startswith("camera")
    names = [("capture\n(waits for camera)" if s == "capture" and live else s) for s in stages]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.barh(names[::-1], med[::-1], color=SERIES[0], height=0.6)
    for b, v in zip(bars, med[::-1]):
        ax.annotate(f"{v:.1f} ms", (v, b.get_y() + b.get_height() / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.grid(axis="y", visible=False)
    title = (f"Experiment 8: {r['end_to_end_fps']:.0f} FPS live (camera limit), "
             f"{r['processing_only_fps']:.0f} FPS processing only" if live and "processing_only_fps" in r
             else f"Experiment 8: per-stage time, {r['end_to_end_fps']:.1f} FPS end to end (target 15)")
    ax.set(xlabel="median time per frame (ms)", title=title)
    save(fig, out, "exp8_speed.png")


# ---------- Qualitative examples ----------

QUALITATIVE_TITLES = {
    "webcam/zeroshot_full_128": "Webcam crops, FER-2013 model with no webcam training (zero-shot)",
    "webcam/lopo_full_128": "Webcam crops, fine-tuned on the other two people (leave-one-person-out)",
}


def qualitative(results: Path, out: Path, per_row: int = 6, seed: int = 0):
    for f in sorted(results.rglob("*_preds.csv")):
        if f.name.startswith("landmark_"):   # same crops as the MobileNetV2 grids; skip
            continue
        df = pd.read_csv(f)
        if df.empty or not {"path", "confidence"} <= set(df.columns):
            continue
        ok = df[df["correct"]]
        ok = ok.sample(min(per_row, len(ok)), random_state=seed) if len(ok) else ok
        bad = df[~df["correct"]].sort_values("confidence", ascending=False)
        # most confident mistake for each true class first, then fill with the next most confident
        first = bad.groupby("label", sort=False).head(1)
        bad = pd.concat([first, bad.drop(first.index)]).head(per_row)
        rows = [(r, "correct") for r in [ok] if len(r)] + [(r, "mistakes") for r in [bad] if len(r)]
        if not rows:
            continue
        fig, axes = plt.subplots(len(rows), per_row, figsize=(1.7 * per_row, 2.1 * len(rows)), squeeze=False)
        for (sel, kind), axrow in zip(rows, axes):
            for ax, (_, r) in zip(axrow, list(sel.iterrows()) + [(None, None)] * per_row):
                ax.axis("off")
                if r is None or not Path(r["path"]).exists():
                    continue
                ax.imshow(Image.open(r["path"]).convert("RGB"))
                ax.set_title(f"true {r['label']}\npred {r['pred']} {r['confidence']:.2f}", fontsize=8,
                             color=INK if r["correct"] else SERIES[7])
            axrow[0].text(-0.15, 0.5, kind, transform=axrow[0].transAxes, rotation=90, ha="right",
                          va="center", fontsize=9, fontweight="bold")
        name = run_name(f, results, "_preds.csv")
        fig.suptitle(QUALITATIVE_TITLES.get(name, name), fontweight="bold")
        save(fig, out, f"qualitative_{run_name(f, results, '_preds.csv').replace('/', '_')}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--window", type=int, default=None, help="window for Exp 6 (default: config)")
    ap.add_argument("--threshold", type=float, default=None, help="threshold for Exp 5 (default: config)")
    args = ap.parse_args()

    cfg = load_config(args.config)["smoothing"]
    results, models, out = Path(args.results), Path(args.models), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Experiments 1-3 (FER-2013)")
    table = results_table(results, out)
    training_curves(models, results, out)
    if len(table):
        confusion_matrices(table, out)
        exp2_finetune(table, out)
        exp3_preprocessing(table, out)
    else:
        note("no *_eval.json results yet")
    print("Experiments 4 and 7 (webcam)")
    exp4_webcam(results, out)
    exp7_robustness(results, out)
    landmarks_vs_cnn(results, out)
    print("Experiments 5 and 6 (smoothing)")
    exp5_exp6(results, out, args.window or cfg["window"],
              args.threshold if args.threshold is not None else cfg["min_confidence"])
    print("Fixes without new data")
    fixes(results, out)
    print("Experiment 8 (speed)")
    exp8_speed(results, out)
    print("Qualitative examples")
    qualitative(results, out)


if __name__ == "__main__":
    main()
