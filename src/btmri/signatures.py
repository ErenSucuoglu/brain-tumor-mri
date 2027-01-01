"""Image signatures for duplicate search: python -m btmri.signatures

For every image in splits/*.csv this saves to data/processed/signatures/<dataset>.npz
  md5     hash of the file bytes            (exact copies)
  phash   64-bit perceptual hash            (near-copies)
  thumb   normalised 64x64 thumbnail        (pixel correlation, used to verify pairs)
  feat    ImageNet ResNet-50 features       (CNN similarity)
The black border is cropped first, so different margins do not hide a copy.
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from scipy.fft import dctn

from btmri.data import DATA, SPLITS
from btmri.utils import get_device

DATASETS = ("bdneuro", "figshare", "nickparvar")
SIG_DIR = DATA / "processed/signatures"


def crop_background(gray: np.ndarray, threshold: float = 0.1, min_frac: float = 0.02) -> np.ndarray:
    """Crop to rows/columns where over `min_frac` of pixels are brighter than the background.

    Using a fraction rather than "any pixel" keeps the crop stable when noise was added.
    """
    # The median of the border is the background level (some images have a grey one).
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    level = np.median(border) + threshold * (np.percentile(gray, 99.5) - np.median(border))
    mask = gray > level
    rows = np.flatnonzero(mask.mean(1) > min_frac)
    cols = np.flatnonzero(mask.mean(0) > min_frac)
    if len(rows) < 16 or len(cols) < 16:
        return gray
    return gray[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def resize(gray: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(gray).resize((size, size), Image.BOX), np.float32)


def phash(gray: np.ndarray) -> np.uint64:
    low = dctn(resize(gray, 32), norm="ortho")[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


def normalise(x: np.ndarray) -> np.ndarray:
    x = x.ravel().astype(np.float32)
    x = x - x.mean()
    return x / max(np.linalg.norm(x), 1e-6)


def signature(path: str) -> tuple:
    raw = (DATA / path).read_bytes()
    with Image.open(DATA / path) as im:
        gray = crop_background(np.asarray(im.convert("L")))
    return (
        hashlib.md5(raw).hexdigest(),
        phash(gray),
        normalise(resize(gray, 64)),
        resize(gray, 224).astype(np.uint8),
    )


@torch.no_grad()
def cnn_features(images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    device = get_device()
    model = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(images[i : i + batch_size]).to(device).float()[:, None] / 255
        out.append(model((x - mean) / std).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    SIG_DIR.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        paths = pd.read_csv(SPLITS / f"{name}.csv", dtype=str)["path"]
        with ProcessPoolExecutor(max_workers=4) as pool:
            md5, ph, thumb, img = zip(*pool.map(signature, paths, chunksize=64))
        np.savez(
            SIG_DIR / f"{name}.npz", path=paths.to_numpy(str), md5=np.array(md5),
            phash=np.array(ph, np.uint64), thumb=np.stack(thumb), feat=cnn_features(np.stack(img)),
        )
        print(f"{name}: {len(paths)} signatures", flush=True)


if __name__ == "__main__":
    main()
