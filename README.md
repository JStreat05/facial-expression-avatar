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

Notes on the measurements:
- **Exp 4/7**: `extract_frames.py` drops the first second of each clip, then takes 20 evenly spaced frames, using the same detector and crop margin as the demo. Leave-one-person-out fine-tunes the same layers the checkpoint trained, on everyone except one person, and tests on that person.
- **Exp 5/6**: per-frame predictions are cached, then the smoother is replayed for every window and threshold. *Reaction delay* is the time from a key-press mark until the avatar first shows the new expression; it includes the time the person takes to form the expression. *Wrong switches* count avatar changes to an expression other than the true one, only while an expression is held (more than 1 s after a mark), per 10 s. Use `--stride 2` to emulate a 15 FPS demo from 30 FPS recordings.
- **Exp 8**: run on the laptop CPU the demo uses; it times capture, detect, preprocess, classify, smooth and draw per frame.
  The demo and benchmark use 1 PyTorch thread by default (`--threads`): with PyTorch's default thread count it fights
  MediaPipe's threads and classification is about 6x slower (37 ms vs 6 ms per frame on an M-series Mac).
- **Class bias** (`calibrate.py`): five offsets added to the logits, fitted with class-balanced cross-entropy on
  people the model was not tested on; it corrects the FER-2013 model's lean toward neutral on webcam faces.
  `pipeline.py` (demo, benchmark) loads `models/<checkpoint>_class_bias.json` automatically
  (`demo.py --no-class-bias` turns it off); `analyze_transitions.py` caches raw predictions without it.
  `calibrate.py --bias-only` just refits the demo's offsets. Smoothing defaults come from `configs/default.yaml`.
- **Landmark classifier**: MediaPipe FaceLandmarker runs on the same sampled frames as the crops (full frame), giving
  normalized landmark geometry and 52 blendshape scores; logistic regression and an RBF SVM are trained
  leave-one-person-out. Frames with no landmarks (mostly turned heads) count as wrong.
- The webcam qualitative figures show team members' faces; agree as a team before putting them in the public report.

## Status (Wed 12/2)

**Done:** project scaffold, training notebook, and all code for Experiments 1-8 and every report figure.
Nissi added the Experiment 4-8 scripts, the figure script, and the MediaPipe detector fix (12/2), tested end to end
on synthetic data and with the real MediaPipe detector on a sample portrait (face found in every frame; detection
about 2.6 ms per frame).
Avatar artwork done (Nissi, 12/2): `assets/avatar/`, redraw with `python scripts/make_avatars.py`.
**Not done yet:** trained models, team recordings, real results, final report page, video.

Deadlines: **final report + code ZIP Sun 12/6**, **video Wed 12/9** (1 to 2 min, voice-over), final exam Sat 12/12.
A 24-hour project extension costs one late token from *every* team member.

## Team plan (revised Wed 12/2)

Out of scope to fit the deadline: CK+ test set. Added back on 12/4: 224x224 input (Colab notebook, Exp 3b) and the
landmark-based stretch classifier (`landmark_lopo.py`).

| Role | Owner | Experiments | Responsibilities |
|---|---|---|---|
| A. Model and training | Joshua | 1, 2, 3 | Train on Colab, fine-tune comparison, input size and augmentation, final model and test-set metrics |
| B. Webcam data and real-world testing | Emmily | 4, 7 | Collect everyone's recordings, `extract_frames.py`, zero-shot and leave-one-person-out, lighting and pose breakdown |
| C. Live demo and avatar | Nissi | 5, 6, 8 | Avatar artwork, demo, transition sweep, speed benchmark, demo video |

| Day | A (Joshua) | B (Emmily) | C (Nissi) |
|---|---|---|---|
| Wed 12/2 | First checkpoint on Colab, start Exp 2; share the `.pt` | **Everyone records** 45 clips + transitions | ~~Avatar art~~ (done); demo running with the first checkpoint |
| Thu 12/3 | Exp 3, lock the final model, share it | `extract_frames.py`, Exp 4 (zero-shot, LOPO), Exp 7 | Exp 5/6 sweep, Exp 8 benchmark on the demo laptop |
| Fri 12/4 | `make_figures.py`, write Approach + Exp 1-3 sections | Write Exp 4 and 7 sections | Write Exp 5, 6, 8 sections, demo screenshots |
| Sat 12/5 | Build the report page from the proposal; abstract, intro, conclusion, AI-use statement | same | same |
| Sun 12/6 | **Submit report + code ZIP** (one person) | | |
| Mon 12/7 to Wed 12/9 | Record and edit the 1 to 2 min video; **submit by 12/9** | | |

### Recording your clips (about 20 min)

One command walks you through all 45 clips and then the transitions video, in one window with a mirrored
preview, a green box on your face, on-screen instructions, a 3-2-1 countdown and automatic 10 s recording.
It works the same on Mac and Windows. Use your first name in lowercase:

```bash
python scripts/record_session.py --person nissi
```

Click the window first so it gets your keys: **SPACE** record / continue, **R** redo the clip you just recorded,
**S** skip, **Q** quit. Quitting keeps your progress; run the same command again to pick up where you left off.
It asks you to change the lighting only twice (bright, then dim, then side). In the transitions video, press
1-5 (1 angry, 2 happy, 3 neutral, 4 sad, 5 surprised) the moment you *start* each new expression.
To redo just the transitions video: `python scripts/record_session.py --person nissi --transitions-only`.
(`scripts/record_webcam.py` still records a single clip if you need one.)

Send your `data/webcam/<name>/` folder to the Role B owner privately (shared drive, not GitHub; it is git-ignored).

## Success targets

| Measure | Target |
|---|---|
| 5-class accuracy, FER-2013 test | >= 65% (60% minimum) |
| 5-class accuracy, held-out webcam data | >= 75% |
| Live frame rate on laptop CPU | >= 15 FPS |
| Latency from held expression change to avatar reaction | < 0.5 s |
| Unintended avatar switches while holding one expression | < 1 per 10 s |

Baselines: random guessing 20%, always predicting the most common class about 30%.

## References

1. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," arXiv:1906.08172, 2019.
2. Bazarevsky et al., "BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs," arXiv:1907.05047, 2019.
3. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR 2018.
4. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," CVPR 2009.
5. Goodfellow et al., "Challenges in Representation Learning," ICONIP 2013 (FER-2013).
6. torchvision MobileNetV2, pytorch.org/vision/stable/models/mobilenetv2.html.
