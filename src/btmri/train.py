"""Train one classifier: python -m btmri.train --experiment e3 --model resnet50 --seed 0

Everything goes to runs/<experiment>/<run>/. A finished run is skipped and an interrupted one
continues from its last epoch, so the same command can be repeated on Kaggle or Colab.
Only the train and validation splits are read here.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from btmri.config import load_config
from btmri.data import ROOT
from btmri.engine import close_run, fit, make_loader, open_run
from btmri.images import AUGMENTATIONS, MRIDataset, load_split
from btmri.metrics import classification_metrics
from btmri.models import build_classifier
from btmri.utils import get_device, set_seed

RUNS = ROOT / "runs"
MODES = ("finetune", "linear", "scratch")


def make_config(**changes) -> dict:
    """Settings of one run: configs/base.yaml plus the given changes."""
    base = load_config("base")
    config = {**base["train"], "classes": base["classes"], "size": base["data"]["image_size"]}
    config |= {"mode": "finetune", "seed": 0, "fraction": 1.0}
    config |= {k: v for k, v in changes.items() if v is not None}
    if load_config("models")[config["model"]]["timm"] is None:
        config["mode"] = "scratch"  # the baseline CNN has no pretrained weights
    if config["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    tuned = config.pop("lr_by_model").get(config["model"])
    if tuned and config["mode"] == "finetune" and isinstance(config["lr"], dict):
        config["lr"] = tuned
    if isinstance(config["lr"], dict):
        config["lr"] = config["lr"][config["optimizer"]][config["mode"]]
    return config


def run_name(config: dict) -> str:
    parts = [config[k] for k in ("model", "mode", "augment", "optimizer")]
    return "_".join([*parts, f"s{config['seed']}"])


def make_model(config: dict) -> nn.Module:
    model = build_classifier(
        config["model"], len(config["classes"]), pretrained=config["mode"] != "scratch"
    )
    if config["mode"] == "linear":
        model.requires_grad_(False)
        model.get_classifier().requires_grad_(True)
    return model


def set_train_mode(model: nn.Module, mode: str) -> None:
    """In linear probing the backbone stays in eval mode, so batch-norm statistics are frozen too."""
    model.train(mode != "linear")
    if mode == "linear":
        model.get_classifier().train()


def class_weights(labels: torch.Tensor, count: int) -> torch.Tensor:
    """Inverse frequency, so that every class has the same total weight."""
    return len(labels) / (count * torch.bincount(labels, minlength=count).float())


@torch.no_grad()
def predict(model: nn.Module, data: MRIDataset, device, batch_size: int = 64):
    """Class probabilities for every image, in the order of the dataset."""
    model.eval()
    probs = []
    for x, _, _ in DataLoader(data, batch_size):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x.to(device))
        probs.append(logits.float().softmax(1).cpu())
    return torch.cat(probs).numpy()


def prediction_table(data: MRIDataset, probs, classes: list[str]) -> pd.DataFrame:
    keep = [c for c in ("path", "label", "group", "patient_id") if c in data.df]
    return data.df[keep].join(pd.DataFrame(probs, columns=[f"p_{c}" for c in classes]))


def subsample(df: pd.DataFrame, fraction: float) -> pd.DataFrame:
    if fraction >= 1:
        return df
    return df.groupby("label").sample(frac=fraction, random_state=0).reset_index(drop=True)


def train(
    config: dict, out: Path, device: torch.device | None = None, workers: int = 0,
    keep_weights: bool = True,
) -> dict:
    if done := open_run(out, config):
        return done
    device = device or get_device()
    set_seed(config["seed"])
    splits = {
        s: subsample(load_split(config["split_file"], s), config["fraction"])
        for s in ("train", "val")
    }
    data = MRIDataset(splits["train"], config["augment"], config["size"])
    val = MRIDataset(splits["val"], "none", config["size"])
    y_val = val.labels.numpy()
    loader = make_loader(data, config, workers, device)
    model = make_model(config).to(device)
    weights = class_weights(data.labels, len(config["classes"])).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    def batch_loss(model, batch):
        x, y = (t.to(device, non_blocking=True) for t in batch[:2])
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        return loss_fn(logits.float(), y)

    def validate(model):
        probs = predict(model, val, device)
        m = classification_metrics(y_val, probs, config["classes"])
        log_probs = torch.from_numpy(probs).clamp_min(1e-12).log()
        val_loss = float(nn.functional.nll_loss(log_probs, val.labels, weights.cpu()))
        return m["macro_f1"], val_loss, {"val_accuracy": m["accuracy"],
                                         "val_macro_f1": m["macro_f1"]}

    result = fit(config, out, model, loader, device, batch_loss, validate,
                 lambda m: set_train_mode(m, config["mode"]))
    probs = predict(model, val, device)
    prediction_table(val, probs, config["classes"]).to_csv(out / "val_predictions.csv", index=False)
    result["val"] = classification_metrics(y_val, probs, config["classes"])
    close_run(out, result, keep_weights)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiment", required=True, help="folder below runs/, e.g. e3")
    p.add_argument("--model", required=True, choices=list(load_config("models")))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=MODES)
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
    folder = f"{name}_s{config['seed']}" if name else run_name(config)
    result = train(config, RUNS / experiment / folder, workers=workers, keep_weights=keep)
    print(f"best epoch {result['best_epoch']}: validation macro-F1 {result['val']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
