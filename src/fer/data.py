"""FER-2013 (folder layout) and webcam datasets, restricted to our five classes."""
from pathlib import Path

from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from . import CLASSES

# Folder names used by common FER-2013 downloads (e.g. the Kaggle folder version uses "surprise")
ALIASES = {"surprise": "surprised"}


class FiveClassImageFolder(Dataset):
    """ImageFolder that keeps only CLASSES (drops fear/disgust) and remaps labels to CLASSES order."""

    def __init__(self, root: str | Path, transform=None):
        self.base = ImageFolder(root)
        self.transform = transform
        name_to_idx = {ALIASES.get(name, name): idx for name, idx in self.base.class_to_idx.items()}
        keep = {name_to_idx[c]: i for i, c in enumerate(CLASSES) if c in name_to_idx}
        missing = [c for c in CLASSES if c not in name_to_idx]
        if missing:
            raise ValueError(f"{root} is missing class folders: {missing}")
        self.samples = [(p, keep[y]) for p, y in self.base.samples if y in keep]
        self.targets = [y for _, y in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        img = self.base.loader(path)
        if self.transform:
            img = self.transform(img)
        return img, y
