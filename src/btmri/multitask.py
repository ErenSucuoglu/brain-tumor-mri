"""Train one E6 model: python -m btmri.multitask --experiment e6 --model resnet50 --task multi --lam 1

Both tasks see the same images of splits/combined.csv in the same order with the same
augmentation, and use the recipe of E3 (`train` in configs/base.yaml). The only difference:
  single  L = L_CE
  multi   L = L_CE + lam * m * (L_Dice + L_BCE), m = 1 for images with a tumor mask, else 0
Works like btmri.train: a finished run is skipped, an interrupted one continues.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors

from btmri import train as single
from btmri.config import load_config
from btmri.data import ROOT
from btmri.engine import close_run, fit, make_loader, open_run
from btmri.images import AUGMENTATIONS, build_transform, load_split, prepare_all
from btmri.metrics import classification_metrics
from btmri.models import MultiTaskNet, build_classifier
from btmri.seg_metrics import mean_scores, score_images
from btmri.segment import prepare_pairs, segmentation_loss
from btmri.utils import get_device, set_seed

RUNS = ROOT / "runs"
TASKS = ("single", "multi")
MODELS = ("resnet50", "swin_t")


def part_of(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Rows of one dataset, without the columns that are empty for it."""
    return df[df["dataset"] == dataset].reset_index(drop=True).dropna(axis=1, how="all")


class JointDataset(Dataset):
    """Images of both datasets, prepared as in E3, with an empty mask where none is known."""

    def __init__(self, df: pd.DataFrame, augment: str = "none", size: int | None = None):
        cfg = load_config("base")
        size = size or cfg["data"]["image_size"]
        stored = size * 8 // 7  # as in images.MRIDataset
        self.transform = build_transform(augment, size, cfg["data"]["mean"], cfg["data"]["std"])
        known = df["mask_path"].notna() if "mask_path" in df else pd.Series(False, df.index)
        # Images with a mask first; `df` is stored in the same order.
        self.df = pd.concat([df[known], df[~known]], ignore_index=True)
        self.n_masks, parts = int(known.sum()), []
        self.masks, self.mm = torch.zeros(0, stored, stored, dtype=torch.bool), np.zeros(0)
        if self.n_masks:
            x, y, self.mm = prepare_pairs(self.df[: self.n_masks], stored)
            self.masks = torch.from_numpy(y)
            parts.append(x)
        if self.n_masks < len(df):
            parts.append(prepare_all(self.df["path"][self.n_masks :].tolist(), stored))
        self.images = torch.from_numpy(np.concatenate(parts))
        self.empty = torch.zeros(stored, stored, dtype=torch.bool)
        self.labels = torch.tensor([cfg["classes"].index(c) for c in self.df["label"]])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        has_mask = i < self.n_masks
        image = tv_tensors.Image(self.images[i].expand(3, -1, -1))
        mask = tv_tensors.Mask(self.masks[i] if has_mask else self.empty)
        image, mask = self.transform(image, mask)
        return (image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor), self.labels[i],
                has_mask)


def make_config(**changes) -> dict:
    """The recipe of E3, plus the task. `lam` only exists for the multi-task model."""
    changes = {k: v for k, v in changes.items() if v is not None}
    task, lam = changes.pop("task"), changes.pop("lam", None)
    if task not in TASKS or (task == "multi") != (lam is not None):
        raise ValueError("use --task multi with --lam, or --task single without it")
    config = single.make_config(**{"split_file": "combined", **changes})
    return config | {"task": task, "lam": lam}


def make_model(config: dict, pretrained: bool = True) -> nn.Module:
    build = MultiTaskNet if config["task"] == "multi" else build_classifier
    return build(config["model"], len(config["classes"]), pretrained)


def joint_loss(ce, lam, class_logits, mask_logits, labels, masks, has_mask):
    """L_CE + lam * m * (L_Dice + L_BCE), averaged over all images of the batch."""
    loss = ce(class_logits.float(), labels)
    if lam is None:
        return loss
    return loss + lam * (has_mask * segmentation_loss(mask_logits, masks)).mean()


@torch.no_grad()
def predict(model: nn.Module, data: JointDataset, device, batch_size: int = 64):
    """Class probabilities of all images and, from a multi-task model, masks for the images that
    have a true one. Masks are enlarged to the stored size (256), the grid on which E5 is scored.
    """
    model.eval()
    probs, masks, done = [], [], 0
    for x, *_ in DataLoader(data, batch_size):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out = model(x.to(device))
        if isinstance(out, tuple):
            out, m = out
            m = m[: max(data.n_masks - done, 0)]
            if len(m):
                m = nn.functional.interpolate(
                    m[:, None].float(), data.masks.shape[1:], mode="bilinear", align_corners=False
                )
                masks.append((m[:, 0] > 0).cpu())
        done += len(x)
        probs.append(out.float().softmax(1).cpu())
    return torch.cat(probs).numpy(), torch.cat(masks).numpy() if masks else None


def score_table(data: JointDataset, masks: np.ndarray) -> pd.DataFrame:
    """Same columns as the score table of E5."""
    scores = score_images(masks, data.masks.numpy(), data.mm)
    return data.df[["path", "label", "patient_id"]][: data.n_masks].join(scores)


def evaluate(model: nn.Module, parts: dict[str, JointDataset], config: dict, out: Path,
             name: str, device) -> dict:
    """Write predictions and scores for BDNeuro and figshare; returns the metrics.

    <name>_predictions.csv is BDNeuro, as in E3; figshare_<name>_predictions.csv and
    <name>_scores.csv (masks, as in E5) are figshare.
    """
    result = {}
    for dataset, data in parts.items():
        probs, masks = predict(model, data, device)
        prefix = name if dataset == "bdneuro" else f"{dataset}_{name}"
        table = single.prediction_table(data, probs, config["classes"])
        table.to_csv(out / f"{prefix}_predictions.csv", index=False)
        result[prefix] = classification_metrics(data.labels.numpy(), probs, config["classes"])
        if masks is not None:
            scores = score_table(data, masks)
            scores.to_csv(out / f"{name}_scores.csv", index=False)
            result[f"{name}_masks"] = mean_scores(scores)
    return result


def train(
    config: dict, out: Path, device: torch.device | None = None, workers: int = 0,
    keep_weights: bool = True, pretrained: bool = True,
) -> dict:
    if done := open_run(out, config):
        return done
    device = device or get_device()
    set_seed(config["seed"])
    df, val = (load_split(config["split_file"], s) for s in ("train", "val"))
    if config["fraction"] < 1:
        df, val = (
            d.groupby(["dataset", "label"]).sample(frac=config["fraction"], random_state=0)
            for d in (df, val)
        )
    data = JointDataset(df, config["augment"], config["size"])
    parts = {d: JointDataset(part_of(val, d), "none", config["size"])
             for d in ("bdneuro", "figshare")}
    loader = make_loader(data, config, workers, device)
    model = make_model(config, pretrained).to(device)
    weights = single.class_weights(data.labels, len(config["classes"])).to(device)
    ce = nn.CrossEntropyLoss(weight=weights)

    def batch_loss(model, batch):
        x, masks, labels, has_mask = (t.to(device, non_blocking=True) for t in batch)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            result = model(x)
        class_logits, mask_logits = result if isinstance(result, tuple) else (result, None)
        return joint_loss(ce, config["lam"], class_logits, mask_logits, labels, masks, has_mask)

    def validate(model):
        # Early stopping looks at BDNeuro only, for both tasks and exactly as in E3.
        main = parts["bdneuro"]
        probs, _ = predict(model, main, device)
        log_probs = torch.from_numpy(probs).clamp_min(1e-12).log()
        loss = float(nn.functional.nll_loss(log_probs, main.labels, weights.cpu()))
        score = classification_metrics(main.labels.numpy(), probs, config["classes"])["macro_f1"]
        values = {"val_macro_f1": score}
        if config["task"] == "multi":
            _, preds = predict(model, parts["figshare"], device)
            true, area = parts["figshare"].masks.numpy(), (1, 2)
            dice = 2 * (preds & true).sum(area) / (preds.sum(area) + true.sum(area)).clip(1)
            values["val_dice"] = float(dice.mean())
        return score, loss, values

    result = fit(config, out, model, loader, device, batch_loss, validate)
    result |= evaluate(model, parts, config, out, "val", device)
    close_run(out, result, keep_weights)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiment", required=True, help="folder below runs/, e.g. e6")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--lam", type=float, help="weight of the segmentation loss")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--augment", choices=AUGMENTATIONS)
    p.add_argument("--optimizer", choices=["adamw", "sgd"])
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--name", help="run folder without the seed; made from the settings if left out")
    p.add_argument("--drop-weights", action="store_true", help="keep only the results")
    p.add_argument("--fraction", type=float, help="use only this share of the images (trial runs)")
    p.add_argument("--workers", type=int, default=2)
    args = vars(p.parse_args())
    experiment, workers = args.pop("experiment"), args.pop("workers")
    name, keep = args.pop("name"), not args.pop("drop_weights")
    config = make_config(**args)
    name = name or f"{config['model']}_{config['task']}"
    result = train(config, RUNS / experiment / f"{name}_s{config['seed']}", workers=workers,
                   keep_weights=keep)
    print(f"validation macro-F1 {result['val']['macro_f1']:.4f}"
          + (f", Dice {result['val_masks']['dice']:.4f}" if "val_masks" in result else ""))


if __name__ == "__main__":
    main()
