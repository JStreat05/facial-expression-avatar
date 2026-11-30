# Facial Expression Recognition for Real-Time Avatar Reactions

Team project, Fall 2026
Team: Nissi Otoo, Joshua Streat, Emmily Castaneda

A webcam-based system that finds the user's face, classifies their expression as one of five classes (**happy, sad, angry, surprised, neutral**), smooths the prediction over recent frames, and drives a digital avatar that shows the matching reaction.

## Pipeline

```
webcam frame -> MediaPipe face detection (largest face) -> crop, resize, normalize
             -> MobileNetV2 (5-class softmax) -> 5-frame majority vote + confidence check -> avatar
```

| Stage | Module | Source |
|---|---|---|
| Face detection | `src/fer/detect.py` | Borrowed: MediaPipe Face Detection |
| Crop / resize / normalize | `src/fer/preprocess.py` | Ours |
| MobileNetV2 backbone + pretrained weights | `src/fer/model.py` | Borrowed: torchvision |
| Transfer-learning training and evaluation | `scripts/train.py`, `scripts/evaluate.py` | Ours |
| Frame smoothing | `src/fer/smoothing.py` | Ours |
| Avatar mapping and artwork | `src/fer/avatar.py`, `assets/avatar/` | Ours |
| Webcam recording and labeling | `scripts/record_webcam.py` | Ours |

## Repository layout

```
configs/default.yaml     experiment settings (input size, fine-tune mode, smoothing window, ...)
src/fer/                 library code (preprocess, data, model, detect, smoothing, avatar)
scripts/                 prepare_fer2013, train, evaluate, demo, record_webcam
tests/                   unit tests (pytest)
assets/avatar/           avatar images: angry.png happy.png neutral.png sad.png surprised.png
data/raw/                FER-2013, CK+ (git-ignored)
data/webcam/             team recordings (git-ignored, never posted publicly)
models/                  checkpoints (git-ignored)
results/                 metrics, plots (git-ignored)
notebooks/               exploration and figures
docs/                    proposal and report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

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
3. **CK+** (optional): cleaner second test set.

## Usage

```bash
python scripts/train.py --finetune last_blocks          # head_only | last_blocks | full | scratch_cnn
python scripts/evaluate.py --checkpoint models/last_blocks_128.pt
python scripts/demo.py --checkpoint models/last_blocks_128.pt --window 5 --min-confidence 0.5
```

Train on a GPU (Colab or lab machine); run the demo on the laptop CPU.

## Success targets

| Measure | Target |
|---|---|
| 5-class accuracy, FER-2013 test | >= 65% (60% minimum) |
| 5-class accuracy, held-out webcam data | >= 75% |
| Live frame rate on laptop CPU | >= 15 FPS |
| Latency from held expression change to avatar reaction | < 0.5 s |
| Unintended avatar switches while holding one expression | < 1 per 10 s |

Baselines: random guessing 20%, always predicting the most common class about 30%.

## Experiment plan

- [ ] **1. Classifier accuracy**: accuracy, macro F1, per-class recall, confusion matrix vs. baselines
- [ ] **2. How much to retrain**: head only vs. last few blocks vs. full network vs. small CNN from scratch
- [ ] **3. Preprocessing**: input size (96/128/224), tight vs. loose crops, with vs. without augmentation
- [ ] **4. Transfer to webcam data**: zero-shot, then leave-one-person-out fine-tuning
- [ ] **5. Smoothing window**: 1, 3, 5, 7, 9 frames; flicker vs. reaction delay
- [ ] **6. Confidence threshold**: sweep 0.4 to 0.8; wrong switches vs. missed changes
- [ ] **7. Robustness**: webcam accuracy by lighting and head pose
- [ ] **8. Speed**: per-stage timing and end-to-end FPS
- [ ] Stretch: facial-landmark-based classifier vs. MobileNetV2

## References

1. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," arXiv:1906.08172, 2019.
2. Bazarevsky et al., "BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs," arXiv:1907.05047, 2019.
3. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR 2018.
4. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," CVPR 2009.
5. Goodfellow et al., "Challenges in Representation Learning," ICONIP 2013 (FER-2013).
6. Lucey et al., "The Extended Cohn-Kanade Dataset (CK+)," CVPR Workshops 2010.
7. torchvision MobileNetV2, pytorch.org/vision/stable/models/mobilenetv2.html.
