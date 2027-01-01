import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from btmri import images
from btmri import train as train_module
from btmri.config import load_config
from btmri.engine import lr_factor
from btmri.models import build_classifier
from btmri.train import class_weights, make_config, run_name, set_train_mode, train

CPU = torch.device("cpu")


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """48 easy images: each class has its own bright quadrant inside a gray head."""
    monkeypatch.setattr(images, "DATA", tmp_path)
    monkeypatch.setattr(images, "SPLITS", tmp_path)
    rng, rows = np.random.default_rng(0), []
    for i in range(48):
        k = i % 4
        a = np.full((72, 72), 60) + rng.integers(0, 20, (72, 72))
        a[k // 2 * 36 : k // 2 * 36 + 36, k % 2 * 36 : k % 2 * 36 + 36] += 150
        Image.fromarray(a.astype(np.uint8)).save(tmp_path / f"{i}.png")
        label = ["glioma", "meningioma", "pituitary", "no_tumor"][k]
        rows.append({"path": f"{i}.png", "label": label, "split": "train" if i < 32 else "val"})
    pd.DataFrame(rows).to_csv(tmp_path / "tiny.csv", index=False)
    return make_config(
        model="baseline_cnn", split_file="tiny", size=56, batch_size=8, epochs=6,
        patience=6, lr=3e-3, augment="none",
    )


def test_schedule():
    assert lr_factor(0, 10, 100) == 0.1 and lr_factor(9, 10, 100) == 1
    assert lr_factor(10, 10, 100) == 1 and lr_factor(100, 10, 100) == pytest.approx(0)


def test_every_class_gets_the_same_total_weight():
    labels = torch.tensor([0] * 6 + [1] * 3 + [2] * 2 + [3])
    total = class_weights(labels, 4) * torch.bincount(labels)
    assert torch.allclose(total, total[0]) and total.sum() == pytest.approx(12)


def test_config_picks_the_learning_rate():
    assert make_config(model="resnet50")["lr"] == 1e-4
    assert make_config(model="resnet50", optimizer="sgd", mode="linear")["lr"] == 0.1
    assert make_config(model="baseline_cnn")["mode"] == "scratch"


def test_tuned_rate_of_a_model_is_used_for_fine_tuning_only(monkeypatch):
    base = load_config("base")
    base["train"]["lr_by_model"] = {"resnet50": 1e-3}
    monkeypatch.setattr(
        train_module, "load_config", lambda n: base if n == "base" else load_config(n)
    )
    assert make_config(model="resnet50")["lr"] == 1e-3
    assert "lr_by_model" not in make_config(model="resnet50")
    assert make_config(model="resnet50", lr=3e-4)["lr"] == 3e-4
    assert make_config(model="resnet50", mode="linear")["lr"] == 1e-3 == base["train"]["lr"]["adamw"]["linear"]
    assert make_config(model="swin_t")["lr"] == 1e-4


def test_linear_probe_changes_only_the_head():
    model = build_classifier("resnet50", pretrained=False).requires_grad_(False)
    model.get_classifier().requires_grad_(True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    set_train_mode(model, "linear")
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model(torch.randn(2, 3, 64, 64)).square().sum().backward()
    opt.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {"fc.weight", "fc.bias"}


def test_training_learns_then_is_skipped(tiny, tmp_path, capsys):
    out = tmp_path / run_name(tiny)
    result = train(tiny, out, CPU)
    assert result["val"]["macro_f1"] > 0.9
    assert {f.name for f in out.iterdir()} == {
        "config.json", "history.csv", "best.pt", "metrics.json", "val_predictions.csv",
    }
    train(tiny, out, CPU)
    assert "already finished" in capsys.readouterr().out
    with pytest.raises(ValueError):
        train(tiny | {"lr": 1.0}, out, CPU)


@pytest.mark.parametrize("augment", ["none", "full"])
def test_interrupted_run_ends_like_an_uninterrupted_one(tiny, tmp_path, monkeypatch, augment):
    config = tiny | {"augment": augment}
    train(config, tmp_path / "a", CPU)
    real, calls = torch.manual_seed, []

    def killed(seed):
        calls.append(seed)
        if calls.count(3) == 1 and seed == 3:  # start of epoch 3
            raise KeyboardInterrupt
        return real(seed)

    with monkeypatch.context() as m:
        m.setattr(torch, "manual_seed", killed)
        with pytest.raises(KeyboardInterrupt):
            train(config, tmp_path / "b", CPU)
    assert len(pd.read_csv(tmp_path / "b/history.csv")) == 3
    train(config, tmp_path / "b", CPU)
    a, b = (pd.read_csv(tmp_path / r / "history.csv").drop(columns="seconds") for r in "ab")
    pd.testing.assert_frame_equal(a, b, rtol=1e-4)


def test_early_stopping(tiny, tmp_path):
    result = train(tiny | {"lr": 0.0, "patience": 2, "epochs": 20}, tmp_path / "s", CPU)
    assert result["epochs_run"] < 20
    assert json.loads((tmp_path / "s/metrics.json").read_text()) == result
