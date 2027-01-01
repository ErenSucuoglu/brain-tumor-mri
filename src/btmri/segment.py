"""Train one tumor segmentation model: python -m btmri.segment --experiment e5 --model unet

Works like btmri.train: a finished run is skipped, an interrupted one continues, and only the
training and validation patients of figshare are read.
"""

import argparse
import hashlib
import inspect
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors

from btmri import images
from btmri.config import load_config
from btmri.data import ROOT
from btmri.engine import close_run, fit, make_loader, open_run
from btmri.images import AUGMENTATIONS, build_transform, crop_to_square, load_split, read_head
from btmri.models import SEGMENTERS, build_segmenter
from btmri.seg_metrics import mean_scores, score_images
from btmri.utils import get_device, set_seed

RUNS = ROOT / "runs"
FIELD_OF_VIEW = 512 * 0.49  # mm; figshare slices are 512 pixels wide with 0.49 mm per pixel


def prepare_pair(path: str, mask_path: str, size: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Image and mask, cut and resized alike, and the pixel size in mm after that."""
    gray, box = read_head(path)
    mask = np.array(Image.open(images.DATA / mask_path).convert("L"))
    if mask.shape != gray.shape:
        raise ValueError(f"mask and image sizes differ: {path}")
    gray, mask = crop_to_square(gray, box), crop_to_square(mask, box)
    # A few slices are only 256 pixels wide; they are taken to show the same field of view.
    width = Image.open(images.DATA / path).width
    mm = FIELD_OF_VIEW / width * gray.shape[0] / size
    gray = Image.fromarray(gray).resize((size, size), Image.BILINEAR)
    mask = Image.fromarray(mask).resize((size, size), Image.NEAREST)
    return np.array(gray), np.array(mask) > 127, mm


def prepare_pairs(df: pd.DataFrame, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All images, masks and pixel sizes; kept on disk like in images.prepare_all."""
    pairs = list(zip(df["path"], df["mask_path"], strict=True))
    code = Path(images.__file__).read_bytes() + inspect.getsource(prepare_pair).encode()
    key = hashlib.sha256(code + repr((size, pairs)).encode()).hexdigest()
    file = images.DATA / f"processed/cache/{key[:16]}.npz"
    if not file.exists():
        with ThreadPoolExecutor() as pool:
            x, y, mm = zip(*pool.map(lambda p: prepare_pair(*p, size), pairs), strict=True)
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_name(f"{file.stem}_{os.getpid()}.part")
        with open(part, "wb") as f:
            np.savez(f, x=np.stack(x), y=np.stack(y), mm=np.array(mm))
        part.replace(file)
    with np.load(file) as z:
        return z["x"], z["y"], z["mm"]


class MaskDataset(Dataset):
    """Image and tumor mask. Without augmentation they are prepared in the final size at once."""

    def __init__(self, df: pd.DataFrame, augment: str = "none", size: int | None = None):
        cfg = load_config("base")["data"]
        size = size or cfg["seg_image_size"]
        self.df = df.reset_index(drop=True)
        self.transform = build_transform(augment, size, cfg["mean"], cfg["std"])
        stored = size if augment == "none" else size * 8 // 7
        x, y, self.mm = prepare_pairs(self.df, stored)
        self.images, self.masks = torch.from_numpy(x), torch.from_numpy(y)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        image = tv_tensors.Image(self.images[i].expand(3, -1, -1))
        image, mask = self.transform(image, tv_tensors.Mask(self.masks[i]))
        return image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor)


def segmentation_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """L_Dice + L_BCE for every image of the batch (B x H x W), so that images can be weighted.

    The multi-task model of E6 uses the same function and sets the weight of images without a
    mask to zero.
    """
    logits, masks = logits.float(), masks.float()
    bce = nn.functional.binary_cross_entropy_with_logits(logits, masks, reduction="none")
    probs, area = logits.sigmoid(), (1, 2)
    both = (probs * masks).sum(area)
    dice = (2 * both + 1) / (probs.sum(area) + masks.sum(area) + 1)
    return 1 - dice + bce.mean(area)


@torch.no_grad()
def predict_masks(model: nn.Module, data: MaskDataset, device, batch_size: int = 32):
    """Tumor yes/no for every pixel (probability above 0.5), and the loss of every image."""
    model.eval()
    preds, losses = [], []
    for x, y in DataLoader(data, batch_size):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x.to(device))[:, 0]
        losses.append(segmentation_loss(logits, y.to(device)).cpu())
        preds.append((logits > 0).cpu())
    return torch.cat(preds).numpy(), torch.cat(losses).numpy()


def score_table(model: nn.Module, data: MaskDataset, device) -> pd.DataFrame:
    """One row per image: patient, tumor type, Dice, IoU and HD95."""
    preds, _ = predict_masks(model, data, device)
    scores = score_images(preds, data.masks.numpy(), data.mm)
    return data.df[["path", "label", "patient_id"]].join(scores)


def make_config(**changes) -> dict:
    base = load_config("base")
    config = {**base["segment"], "size": base["data"]["seg_image_size"], "seed": 0, "fraction": 1.0}
    return config | {k: v for k, v in changes.items() if v is not None}


def some_patients(df: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Whole patients, for trial runs."""
    if fraction >= 1:
        return df
    ids = df["patient_id"].drop_duplicates().sample(frac=fraction, random_state=0)
    return df[df["patient_id"].isin(ids)].reset_index(drop=True)


def train(
    config: dict, out: Path, device: torch.device | None = None, workers: int = 0,
    keep_weights: bool = True, pretrained: bool = True,
) -> dict:
    if done := open_run(out, config):
        return done
    device = device or get_device()
    set_seed(config["seed"])
    splits = {
        s: some_patients(load_split(config["split_file"], s), config["fraction"])
        for s in ("train", "val")
    }
    data = MaskDataset(splits["train"], config["augment"], config["size"])
    val = MaskDataset(splits["val"], "none", config["size"])
    loader = make_loader(data, config, workers, device)
    model = build_segmenter(config["model"], pretrained).to(device)
    true = val.masks.numpy()

    def batch_loss(model, batch):
        x, y = (t.to(device, non_blocking=True) for t in batch)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)[:, 0]
        return segmentation_loss(logits, y).mean()

    def validate(model):
        preds, losses = predict_masks(model, val, device)
        area = (1, 2)  # Dice of all images at once; HD95 is slower and only needed at the end
        dice = 2 * (preds & true).sum(area) / np.maximum(preds.sum(area) + true.sum(area), 1)
        return float(dice.mean()), float(losses.mean()), {"val_dice": float(dice.mean())}

    result = fit(config, out, model, loader, device, batch_loss, validate)
    scores = score_table(model, val, device)
    scores.to_csv(out / "val_scores.csv", index=False)
    result["val"] = mean_scores(scores)
    close_run(out, result, keep_weights)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiment", required=True, help="folder below runs/, e.g. e5")
    p.add_argument("--model", required=True, choices=list(SEGMENTERS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--augment", choices=AUGMENTATIONS)
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--name", help="run folder without the seed; the model name if left out")
    p.add_argument("--drop-weights", action="store_true", help="keep only the results")
    p.add_argument("--fraction", type=float, help="use only this share of the patients (trials)")
    p.add_argument("--workers", type=int, default=2)
    args = vars(p.parse_args())
    experiment, workers = args.pop("experiment"), args.pop("workers")
    name, keep = args.pop("name") or args["model"], not args.pop("drop_weights")
    config = make_config(**args)
    out = RUNS / experiment / f"{name}_s{config['seed']}"
    val = train(config, out, workers=workers, keep_weights=keep)["val"]
    print(f"validation Dice {val['dice']:.4f}, IoU {val['iou']:.4f}, HD95 {val['hd95_mm']:.1f} mm")


if __name__ == "__main__":
    main()
