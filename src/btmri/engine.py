"""The training loop shared by all experiments: resumable, with early stopping on validation."""

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from timm.optim import param_groups_weight_decay
from torch import nn
from torch.utils.data import DataLoader


def make_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    groups = param_groups_weight_decay(model, config["weight_decay"])  # not on biases and norms
    if config["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, lr=config["lr"])
    if config["optimizer"] == "sgd":
        # Plain SGD adds the decay to the gradient; 0.05 is an AdamW value and far too strong here.
        for group in groups:
            group["weight_decay"] = min(group["weight_decay"], 1e-4)
        return torch.optim.SGD(groups, lr=config["lr"], momentum=0.9, nesterov=True)
    raise ValueError(f"unknown optimizer {config['optimizer']!r}")


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up, then cosine down to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def save(obj, path: Path) -> None:
    """Write next to the target first, so a killed session never leaves half a file."""
    part = path.with_suffix(".part")
    torch.save(obj, part)
    part.replace(path)


def open_run(out: Path, config: dict) -> dict | None:
    """Create the run folder; returns the result if this run is already finished."""
    out.mkdir(parents=True, exist_ok=True)
    config_file, metrics_file = out / "config.json", out / "metrics.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError(f"{out} belongs to a run with other settings")
    if metrics_file.exists():
        print(f"{out.name}: already finished")
        return json.loads(metrics_file.read_text())
    config_file.write_text(json.dumps(config, indent=2))
    return None


def close_run(out: Path, result: dict, keep_weights: bool) -> None:
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    (out / "last.pt").unlink()  # only needed to continue, and large
    if not keep_weights:
        (out / "best.pt").unlink()


def make_loader(data, config: dict, workers: int, device) -> DataLoader:
    return DataLoader(
        data, config["batch_size"], shuffle=True, drop_last=True, generator=torch.Generator(),
        num_workers=workers, persistent_workers=workers > 0, pin_memory=device.type == "cuda",
    )


def fit(
    config: dict, out: Path, model: nn.Module, loader: DataLoader, device,
    batch_loss: Callable, validate: Callable, train_mode: Callable = nn.Module.train,
) -> dict:
    """Train `model` and leave it with its best weights.

    batch_loss(model, batch) returns the loss of one batch. validate(model) returns the score to
    maximize, the validation loss and a dict of values for history.csv.
    """
    last_file, best_file = out / "last.pt", out / "best.pt"
    optimizer = make_optimizer(model, config)
    warmup, total = (config[k] * len(loader) for k in ("warmup_epochs", "epochs"))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    parts = {"model": model, "optimizer": optimizer, "schedule": schedule, "scaler": scaler}
    history, best = [], {"score": -1.0, "loss": math.inf, "epoch": -1}
    if last_file.exists():
        state = torch.load(last_file, map_location="cpu", weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(state[name])
        history, best = state["history"], state["best"]
        print(f"{out.name}: continuing after epoch {len(history) - 1}")

    for epoch in range(len(history), config["epochs"]):
        if epoch - best["epoch"] > config["patience"] and best["epoch"] >= 0:
            break
        start = time.time()
        # Fresh, known random state per epoch, so a continued run sees the same batches.
        torch.manual_seed(1000 * config["seed"] + epoch)
        loader.generator.manual_seed(1000 * config["seed"] + epoch)
        train_mode(model)
        running = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running += loss.item()
        if not math.isfinite(running):
            raise FloatingPointError(f"{out.name}: loss is not finite in epoch {epoch}")

        score, val_loss, values = validate(model)
        history.append({
            "epoch": epoch, "train_loss": running / len(loader), "val_loss": val_loss, **values,
            "seconds": round(time.time() - start, 1),
        })
        # Equal scores are common on a small validation set; the lower loss then decides.
        if (score, -val_loss) > (best["score"], -best["loss"]):
            best = {"score": score, "loss": val_loss, "epoch": epoch}
            save(model.state_dict(), best_file)
        save({n: p.state_dict() for n, p in parts.items()} | {"history": history, "best": best},
             last_file)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"{out.name} epoch {epoch}: loss {history[-1]['train_loss']:.3f} "
              f"val score {score:.4f} ({history[-1]['seconds']} s)", flush=True)

    model.load_state_dict(torch.load(best_file, map_location=device, weights_only=True))
    return {"best_epoch": best["epoch"], "epochs_run": len(history),
            "train_minutes": round(sum(h["seconds"] for h in history) / 60, 2)}
