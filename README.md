# Facial Expression Recognition for Real-Time Avatar Reactions

A webcam system that finds your face, classifies your expression as **happy, sad, angry, surprised, or neutral**, and drives a cartoon avatar that mirrors it in real time on a laptop CPU.

Team project with Nissi Otoo and Emmily Castaneda. I owned the model and training work: training on Colab GPUs, the fine-tuning comparison, the input-size and augmentation experiments, and the final model's test metrics.

| Live demo | Surprise | A miss |
|---|---|---|
| ![Neutral](docs/figures/teaser.png) | ![Surprised](docs/figures/demo_success.png) | ![Sad misread](docs/figures/demo_failure.png) |

<!-- A short GIF of the live demo would go here -->

## Results
| Measure | Result | Target |
|---|---|---|
| 5-class accuracy, FER-2013 test set | **74.3%** (macro F1 0.733) | ≥ 65% |
| Accuracy on webcam video of our team (leave-one-person-out fine-tuning) | 64% (48% zero-shot) | ≥ 75% |
| Live frame rate, laptop CPU | 21–31 FPS | ≥ 15 FPS |
| Average reaction delay | 0.40 s | < 0.5 s |

Baselines: random guessing 20%, always predicting the most common class 29.4%.

## Pipeline
```
webcam frame -> MediaPipe face detection -> crop, grayscale, resize, normalize
             -> MobileNetV2 (5-class) -> 3-frame majority vote + 0.6 confidence -> avatar
```

## What I found training the model
- **Fine-tuning the whole network beat partial fine-tuning.** Full fine-tuning reached 74.3%, against 67.9% for the last four stages, 62.7% for a small CNN trained from scratch, and 48.9% for the output layer alone. FER-2013's small grayscale faces are far from ImageNet photos, so even early filters benefit from adapting.
- **ImageNet pretraining matters.** It beat the from-scratch CNN by 11.6 points, and training was much more stable.
- Trained with AdamW, inverse-frequency class weights for the imbalanced data, and flip, rotation and brightness augmentation. The best checkpoint was kept by validation accuracy, which peaked at epoch 15.

## Run it
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/demo.py --checkpoint models/full_128.pt   # trained checkpoint, not stored in the repo
```
Training runs on a GPU with `notebooks/train_colab.ipynb`. FER-2013 comes from Kaggle and is not stored in this repo. Neither is the team's webcam footage.

## Tech
Python, PyTorch, torchvision (MobileNetV2), MediaPipe, OpenCV, scikit-learn, Google Colab

## Team
- [Nissi Otoo](https://github.com/nssim516): live demo, avatar, smoothing and speed experiments
- Emmily Castaneda ([escastaneda](https://github.com/escastaneda)): webcam data collection and real-world testing
- Joshua Streat: model training and evaluation
