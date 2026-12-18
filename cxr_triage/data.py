"""Datasets.

The real data is PneumoniaMNIST (MedMNIST v2/v3) at 224x224, which repackages the
pediatric chest X-ray set from Kermany et al. (2018) with fixed train/val/test splits.
Using the official splits matters: the original Kaggle release has a 16-image
validation set, which is too small to pick a threshold or fit calibration on.

`SyntheticCXR` exists only so tests and CI can run the whole pipeline without
downloading anything.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(size: int, train: bool) -> transforms.Compose:
    # No horizontal flips. A flipped chest film puts the heart on the wrong side,
    # which is a real (rare) anatomical finding, not a harmless augmentation.
    aug = [
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomRotation(7),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ] if train else [transforms.Resize(size), transforms.CenterCrop(size)]
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # pretrained backbones expect 3 channels
        *aug,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PneumoniaMNISTDataset(Dataset):
    def __init__(self, root: str, split: str, size: int = 224, train_aug: bool | None = None):
        from pathlib import Path

        from medmnist import PneumoniaMNIST

        Path(root).mkdir(parents=True, exist_ok=True)  # medmnist won't create its root folder
        self.base = PneumoniaMNIST(split=split, download=True, size=size, root=root)
        self.tf = build_transforms(size, train=(split == "train") if train_aug is None else train_aug)
        self.labels = self.base.labels.squeeze().astype(np.float32)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        img, _ = self.base[i]
        return self.tf(img), torch.tensor(self.labels[i])

    def raw_image(self, i: int):
        return self.base[i][0]


class SyntheticCXR(Dataset):
    """Noise images where positives get a bright blob in one lung field. For tests only."""

    def __init__(self, n: int = 200, size: int = 64, pos_rate: float = 0.6, seed: int = 0, train: bool = False):
        rng = np.random.default_rng(seed)
        self.labels = (rng.random(n) < pos_rate).astype(np.float32)
        self.images = []
        yy, xx = np.mgrid[:size, :size]
        for y in self.labels:
            img = rng.normal(0.4, 0.08, (size, size))
            if y:
                cy, cx = rng.integers(size // 3, 2 * size // 3), rng.choice([size // 3, 2 * size // 3])
                img += 0.35 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (size / 10) ** 2))
            self.images.append((np.clip(img, 0, 1) * 255).astype(np.uint8))
        self.tf = build_transforms(size, train=train)

    def __len__(self) -> int:
        return len(self.labels)

    def raw_image(self, i: int):
        from PIL import Image
        return Image.fromarray(self.images[i])

    def __getitem__(self, i: int):
        return self.tf(self.raw_image(i)), torch.tensor(self.labels[i])


def load_splits(root: str, size: int, synthetic: bool = False) -> dict[str, Dataset]:
    if synthetic:
        return {"train": SyntheticCXR(240, size, seed=0, train=True),
                "val": SyntheticCXR(80, size, seed=1),
                "test": SyntheticCXR(120, size, seed=2)}
    return {s: PneumoniaMNISTDataset(root, s, size) for s in ("train", "val", "test")}
