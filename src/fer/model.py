"""MobileNetV2 transfer-learning variants (Experiment 2) and a small from-scratch CNN baseline."""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from . import CLASSES


def pick_device(requested: str | None = None) -> str:
    """cuda if available, else Apple-silicon mps, else cpu (or whatever was requested)."""
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model saved by scripts/train.py and return (model in eval mode, its config)."""
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    m = cfg["model"]
    model = build_model(m["finetune"], m["num_trainable_blocks"], m["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


def build_model(finetune: str = "last_blocks", num_trainable_blocks: int = 4,
                dropout: float = 0.2, pretrained: bool = True) -> nn.Module:
    n = len(CLASSES)
    if finetune == "scratch_cnn":
        return SmallCNN(n)

    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.last_channel, n))

    if finetune == "full":
        return net
    for p in net.features.parameters():
        p.requires_grad = False
    if finetune == "last_blocks":
        for block in net.features[-num_trainable_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
    elif finetune != "head_only":
        raise ValueError(f"unknown finetune mode: {finetune}")
    return net


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))
