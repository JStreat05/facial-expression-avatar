"""Shared preprocessing: crop -> resize -> normalize. Used identically at train and test time."""
import numpy as np
import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def crop_face(frame: np.ndarray, box: tuple[int, int, int, int], margin: float = 0.15) -> np.ndarray:
    """Crop (x, y, w, h) from frame, expanded by `margin` on each side and clipped to the image."""
    x, y, w, h = box
    dx, dy = int(w * margin), int(h * margin)
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(W, x + w + dx), min(H, y + h + dy)
    return frame[y0:y1, x0:x1]


def build_transform(input_size: int, train: bool = False, augment: bool = True) -> transforms.Compose:
    """Grayscale is copied to 3 channels because the pretrained network expects color input."""
    steps = [transforms.Grayscale(num_output_channels=3), transforms.Resize((input_size, input_size))]
    if train and augment:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.3),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


def frame_crop_to_tensor(crop_bgr: np.ndarray, tf: transforms.Compose) -> torch.Tensor:
    """Convert an OpenCV BGR crop to a normalized 1xCxHxW tensor."""
    from PIL import Image

    rgb = crop_bgr[:, :, ::-1]
    return tf(Image.fromarray(np.ascontiguousarray(rgb))).unsqueeze(0)
