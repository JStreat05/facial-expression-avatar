# Facial Expression Recognition for Real-Time Avatar Reactions

Team project, Fall 2026
Team: Nissi Otoo, Joshua Streat, Emmily Castaneda

A webcam-based system that finds the user's face, classifies their expression as one of five classes (**happy, sad, angry, surprised, neutral**), smooths the prediction over recent frames, and drives a digital avatar that shows the matching reaction.

## Pipeline

```
webcam frame -> MediaPipe face detection (largest face) -> crop, resize, normalize
             -> MobileNetV2 (5-class softmax, + class bias) -> 3-frame majority vote + confidence 0.6 -> avatar
```

| Stage | Module | Source |
|---|---|---|
| Face detection | `src/fer/detect.py` | Borrowed: MediaPipe Tasks FaceDetector (BlazeFace short-range model) |
| Crop / resize / normalize | `src/fer/preprocess.py` | Ours |
| MobileNetV2 backbone + pretrained weights | `src/fer/model.py` | Borrowed: torchvision |
| Transfer-learning training and evaluation | `scripts/train.py`, `scripts/evaluate.py` | Ours |
| Frame smoothing | `src/fer/smoothing.py` | Ours |
| Avatar mapping and artwork | `src/fer/avatar.py`, `scripts/make_avatars.py`, `assets/avatar/` | Ours |
| Webcam recording and labeling | `scripts/record_webcam.py` | Ours |
| Frame extraction, webcam evaluation, leave-one-person-out | `scripts/extract_frames.py`, `eval_webcam.py`, `finetune_lopo.py` | Ours |
| Transition scoring (delay, flicker), speed benchmark, figures | `src/fer/transitions.py`, `scripts/analyze_transitions.py`, `benchmark_speed.py`, `make_figures.py`, `make_teaser.py` | Ours |
| Facial landmarks + blendshapes (stretch-goal comparison) | `src/fer/landmarks.py` | Borrowed: MediaPipe Tasks FaceLandmarker |
| Landmark classifier, leave-one-person-out | `scripts/landmark_lopo.py` | Ours |
| Neutral calibration and class-bias correction | `scripts/calibrate.py`, `src/fer/pipeline.py` | Ours |

## Repository layout

```
configs/default.yaml     experiment settings (input size, fine-tune mode, smoothing window, ...)
src/fer/                 library code (preprocess, data, webcam, model, detect, pipeline, smoothing,
                         transitions, metrics, avatar)
scripts/                 one script per step; see "Running the experiments" below
tests/                   unit tests (pytest)
assets/avatar/           avatar images: angry.png happy.png neutral.png sad.png surprised.png
data/raw/                FER-2013 (git-ignored)
data/webcam/             team recordings (git-ignored, never posted publicly)
data/processed/webcam/   face crops + index.csv from extract_frames.py (git-ignored)
models/                  checkpoints, training histories, MediaPipe face model (git-ignored)
results/                 metrics, predictions, figures (git-ignored)
notebooks/               train_colab.ipynb (GPU training for Exp 1 to 3), exploration, figures
docs/                    proposal and report
```

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

Use Python 3.11 or 3.12 (3.14 is too new for some of the packages). The first run of anything that
detects faces downloads MediaPipe's `blaze_face_short_range.tflite` (about 230 KB) into `models/`.
MediaPipe 1.x removed the old `mp.solutions` API, so `detect.py` uses the Tasks API instead.

## Data

1. **FER-2013**: download from Kaggle and place it at `data/raw/fer2013/` with `train/` and `test/` folders of class subfolders. If you have the original `fer2013.csv`, run
   `python scripts/prepare_fer2013.py --csv data/raw/fer2013.csv --out data/raw/fer2013`.
   Fear and disgust are dropped automatically; grayscale is copied to 3 channels.
2. **Team webcam recordings**: per person, 5 expressions x 3 lighting (bright, dim, side) x 3 head poses (center, left, right), about 10 s each (45 clips), plus 1 to 2 min of transitions marked by key press:
   ```bash
   python scripts/record_webcam.py --person joshua --expression happy --lighting bright --pose center
   python scripts/record_webcam.py --person joshua --transitions
   ```
   Splits are always by person.

## Running the experiments

Train on a GPU with [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) (handles cloning, FER-2013 download, and saving to Drive), then copy the final checkpoint into `models/` on the laptop. Everything else runs on the laptop. `CKPT=models/last_blocks_128.pt` below stands for the final model.

| Exp | Command | Output |
|---|---|---|
| 1-3 | `python scripts/train.py --finetune last_blocks` (or the notebook) | `models/<mode>_<size>.pt`, `_history.json` |
| 1-3 | `python scripts/evaluate.py --checkpoint $CKPT` | `results/<run>_eval.json`, `_preds.csv` |
| 4, 7 | `python scripts/extract_frames.py` (once, after recording) | `data/processed/webcam/index.csv` + crops |
| 4, 7 | `python scripts/eval_webcam.py --checkpoint $CKPT` (zero-shot) | `results/webcam/zeroshot_*` |
| 4, 7 | `python scripts/finetune_lopo.py --checkpoint $CKPT --epochs 5` | `results/webcam/lopo_*` |
| 5, 6 | `python scripts/analyze_transitions.py --checkpoint $CKPT [--stride 2]` | `results/transitions/sweep_summary.csv` |
| 8 | `python scripts/benchmark_speed.py --checkpoint $CKPT --frames 300` | `results/speed/speed_summary.json` |
| stretch | `python scripts/landmark_lopo.py` (after `extract_frames.py`) | `results/landmarks/landmark_summary.csv` |
| fixes | `python scripts/calibrate.py --checkpoint $CKPT` (after the Exp 5/6 sweep; about 10 min) | `results/calibration/*_summary.csv`, `models/<ckpt>_class_bias.json` |
| all | `python scripts/make_figures.py` (rerun any time; skips what is missing) | `results/figures/*.png`, `results_table.csv` |
| Figure 1 | `python scripts/make_teaser.py --shot TITLE PNG ... --clip TITLE MP4 FRAME` (one demo view per person, cropped to the face) | `docs/figures/teaser_team.png` |
| demo | `python scripts/demo.py --checkpoint $CKPT` (window 3, confidence 0.6, class bias; s = screenshot) | `results/screenshots/` |

| Role | Owner | Experiments | Responsibilities |
|---|---|---|---|
| A. Model and training | Joshua | 1, 2, 3 | Train on Colab, fine-tune comparison, input size and augmentation, final model and test-set metrics |
| B. Webcam data and real-world testing | Emmily | 4, 7 | Collect everyone's recordings, `extract_frames.py`, zero-shot and leave-one-person-out, lighting and pose breakdown |
| C. Live demo and avatar | Nissi | 5, 6, 8 | Avatar artwork, demo, transition sweep, speed benchmark, demo video |

## Success targets

| Measure | Target |
|---|---|
| 5-class accuracy, FER-2013 test | >= 65% (60% minimum) |
| 5-class accuracy, held-out webcam data | >= 75% |
| Live frame rate on laptop CPU | >= 15 FPS |
| Latency from held expression change to avatar reaction | < 0.5 s |
| Unintended avatar switches while holding one expression | < 1 per 10 s |

Baselines: random guessing 20%, always predicting the most common class about 30%.
