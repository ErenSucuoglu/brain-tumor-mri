"""Preprocessing and augmentation shared by all experiments."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import label, median_filter
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2

from btmri.config import load_config
from btmri.data import DATA, SPLITS

AUGMENTATIONS = ("none", "geometric", "full")


def load_split(name: str, split: str, final: bool = False) -> pd.DataFrame:
    """Rows of splits/<name>.csv. The test set needs final=True, so it is never read by accident."""
    if split == "test" and not final:
        raise PermissionError("The test set is used once, in the final evaluation (final=True)")
    df = pd.read_csv(SPLITS / f"{name}.csv")
    df = df[df["split"] == split].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no {split!r} rows in splits/{name}.csv")
    return df


def remove_speckle(gray: np.ndarray, level: int = 40, largest: int = 6) -> np.ndarray:
    """Replace isolated dots by the median around them; everything else stays untouched.

    A dot is a group of at most `largest` connected pixels that differ from the 5x5 median by
    more than `level`. Larger structures, such as vessels and edges, are not changed.
    """
    median = median_filter(gray, 5)
    diff = gray.astype(int) - median
    out = gray.copy()
    for unusual in (diff > level, diff < -level):
        parts, _ = label(unusual, np.ones((3, 3)))
        small = np.bincount(parts.ravel()) <= largest
        small[0] = False  # part 0 is everything that is not unusual
        dots = small[parts]
        out[dots] = median[dots]
    return out


def head_box(gray: np.ndarray, level: float = 0.1, min_share: float = 0.02) -> tuple:
    """Top, bottom, left, right of the head; the whole image if there is no dark background.

    A row or column counts if at least `min_share` of it is brighter than `level` times the
    bright end of the image, so single noisy pixels and thin marks are ignored.
    """
    smooth = median_filter(gray, 3)
    bright = smooth > level * np.percentile(smooth, 99)
    rows = np.flatnonzero(bright.mean(1) >= min_share)
    cols = np.flatnonzero(bright.mean(0) >= min_share)
    if len(rows) < gray.shape[0] // 4 or len(cols) < gray.shape[1] // 4:
        return 0, gray.shape[0], 0, gray.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def crop_to_square(array: np.ndarray, box: tuple) -> np.ndarray:
    """Cut out the box and pad it with black to a square, so the head keeps its shape."""
    top, bottom, left, right = box
    part = array[top:bottom, left:right]
    size = max(part.shape)
    y, x = (size - part.shape[0]) // 2, (size - part.shape[1]) // 2
    square = np.zeros((size, size), part.dtype)
    square[y : y + part.shape[0], x : x + part.shape[1]] = part
    return square


def read_head(path: str) -> tuple[np.ndarray, tuple]:
    """Despeckled gray image in its original size, and the box around the head."""
    gray = remove_speckle(np.array(Image.open(DATA / path).convert("L")))
    return gray, head_box(gray)


def prepare(path: str, size: int, mask_path: str | None = None):
    """Despeckled, cropped, square, resized gray image and, if asked for, its mask cut alike."""
    gray, box = read_head(path)
    image = Image.fromarray(crop_to_square(gray, box)).resize((size, size), Image.BILINEAR)
    if mask_path is None:
        return np.array(image), None
    mask = np.array(Image.open(DATA / mask_path).convert("L"))
    if mask.shape != gray.shape:
        raise ValueError(f"mask and image sizes differ: {path}")
    mask = Image.fromarray(crop_to_square(mask, box)).resize((size, size), Image.NEAREST)
    return np.array(image), np.array(mask) > 127


def prepare_all(paths: list[str], size: int) -> np.ndarray:
    """All prepared images; kept on disk, because every run needs the same ones.

    The file name depends on the image list, the size and this source file, so a change in the
    preprocessing never picks up old images.
    """
    key = hashlib.sha256(Path(__file__).read_bytes() + repr((size, paths)).encode()).hexdigest()
    file = DATA / f"processed/cache/{key[:16]}.npy"
    if file.exists():
        return np.load(file)
    with ThreadPoolExecutor() as pool:
        images = np.stack(list(pool.map(lambda p: prepare(p, size)[0], paths)))
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(f"{file.stem}_{os.getpid()}.part")
    with open(part, "wb") as f:
        np.save(f, images)
    part.replace(file)
    return images


class RandomGamma(v2.Transform):
    def __init__(self, low: float = 0.7, high: float = 1.4):
        super().__init__()
        self.low, self.high = low, high

    def make_params(self, flat_inputs):
        return {"gamma": float(torch.empty(1).uniform_(self.low, self.high))}

    def transform(self, inpt, params):
        if isinstance(inpt, tv_tensors.Mask):
            return inpt
        return self._call_kernel(v2.functional.adjust_gamma, inpt, gamma=params["gamma"])


def build_transform(augment: str, size: int, mean: list, std: list) -> v2.Compose:
    """Works on an image alone or on image and mask together."""
    if augment not in AUGMENTATIONS:
        raise ValueError(f"augment must be one of {AUGMENTATIONS}")
    steps = []
    if augment == "none":
        steps.append(v2.Resize((size, size), antialias=True))
    else:
        steps += [
            v2.RandomHorizontalFlip(),
            v2.RandomRotation(15, interpolation=InterpolationMode.BILINEAR),
            v2.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
        ]
    if augment == "full":
        steps += [RandomGamma(), v2.ColorJitter(contrast=0.2)]
    steps += [
        v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True),
        v2.Normalize(mean, std),
    ]
    return v2.Compose(steps)


class MRIDataset(Dataset):
    """Holds all images in memory at 8/7 of the input size; the transform makes the final size."""

    def __init__(self, df: pd.DataFrame, augment: str = "none", size: int | None = None):
        cfg = load_config("base")
        size = size or cfg["data"]["image_size"]
        self.df = df.reset_index(drop=True)
        self.labels = torch.tensor([cfg["classes"].index(c) for c in df["label"]])
        self.transform = build_transform(augment, size, cfg["data"]["mean"], cfg["data"]["std"])
        self.images = torch.from_numpy(prepare_all(self.df["path"].tolist(), size * 8 // 7))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        image = tv_tensors.Image(self.images[i].expand(3, -1, -1))
        return self.transform(image).as_subclass(torch.Tensor), self.labels[i], i
