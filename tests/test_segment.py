import time

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from btmri import e5, images, segment
from btmri import experiments as ex
from btmri.models import SEGMENTERS, build_segmenter
from btmri.seg_metrics import compare, hd95, load_scores, overlap, score_images, summarize_scores
from btmri.segment import MaskDataset, make_config, segmentation_loss, train

CPU = torch.device("cpu")


def box(top, bottom, left, right, size=64):
    m = np.zeros((size, size), bool)
    m[top:bottom, left:right] = True
    return m


def test_overlap_and_distance():
    a, empty = box(10, 20, 10, 20), box(0, 0, 0, 0)
    assert overlap(a, a) == (1, 1) and hd95(a, a) == 0
    dice, iou = overlap(a, box(10, 20, 15, 25))
    assert dice == 0.5 and iou == pytest.approx(1 / 3)
    assert hd95(a, box(10, 20, 13, 23)) == 3  # moved by 3 pixels
    assert overlap(empty, a) == (0, 0) and hd95(empty, a) == pytest.approx(64 * 2**0.5)
    assert overlap(empty, empty) == (1, 1) and hd95(empty, empty) == 0


def test_distance_uses_the_worse_direction():
    a, extra = box(10, 20, 10, 20), box(10, 20, 10, 20)
    extra[40:50, 40:50] = True  # a second, wrong region
    assert hd95(a, extra) == hd95(extra, a) > 25


def test_distance_is_given_in_mm():
    a, b = box(10, 20, 10, 20), box(10, 20, 13, 23)
    assert score_images(a[None], b[None], np.array([0.5]))["hd95_mm"][0] == 1.5


def test_loss_is_low_only_for_the_right_mask_and_counts_per_image():
    y = torch.from_numpy(np.stack([box(10, 30, 10, 30), box(30, 40, 5, 50)]))
    good, bad = 20.0 * y - 10, 10 - 20.0 * y
    assert (segmentation_loss(good, y) < 0.01).all() and (segmentation_loss(bad, y) > 5).all()
    mixed = segmentation_loss(torch.stack([good[0], bad[1]]), y)
    assert mixed[0] < 0.01 and mixed[1] > 5


@pytest.mark.parametrize("name", list(SEGMENTERS))
def test_models_return_one_map_in_input_size(name):
    model = build_segmenter(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 256, 256)).shape == (1, 1, 256, 256)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """24 heads with one bright square tumor each, 4 slices per patient."""
    monkeypatch.setattr(images, "DATA", tmp_path)
    monkeypatch.setattr(images, "SPLITS", tmp_path)
    rng, rows = np.random.default_rng(0), []
    for i in range(24):
        a = np.zeros((128, 128), np.uint8)
        a[14:114, 14:114] = 60 + rng.integers(0, 20, (100, 100))
        y, x = rng.integers(20, 80, 2)
        mask = box(y, y + 24, x, x + 24, 128)
        a[mask] += 150
        Image.fromarray(a).save(tmp_path / f"{i}.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(tmp_path / f"m{i}.png")
        rows.append({"path": f"{i}.png", "mask_path": f"m{i}.png", "patient_id": i // 4,
                     "label": ["glioma", "pituitary"][i // 4 % 2],
                     "split": "train" if i < 16 else "val"})
    pd.DataFrame(rows).to_csv(tmp_path / "tiny.csv", index=False)
    return make_config(model="unet", split_file="tiny", size=64, batch_size=4, epochs=5,
                       lr=1e-3, warmup_epochs=1)


@pytest.mark.parametrize("augment", images.AUGMENTATIONS)
def test_dataset_keeps_image_and_mask_together(tiny, augment):
    data = MaskDataset(images.load_split("tiny", "train"), augment, 64)
    torch.manual_seed(0)
    for x, y in data:
        assert x.shape == (3, 64, 64) and y.shape == (64, 64) and y.dtype == torch.bool
        if y.sum() > 50:
            assert x[0][y].mean() > x[0][~y].mean() + 1
    assert np.allclose(data.mm, 512 * 0.49 / 128 * 100 / data.images.shape[-1], rtol=0.03)


def test_training_learns_continues_and_is_skipped(tiny, tmp_path, monkeypatch, capsys):
    full = train(tiny, tmp_path / "a_s0", CPU, pretrained=False)
    assert full["val"]["n"] == 8 and set(full["val"]["per_class"]) == {"glioma", "pituitary"}
    history = pd.read_csv(tmp_path / "a_s0/history.csv")
    assert history["val_loss"].iloc[-1] < history["val_loss"].iloc[0]
    assert history["val_dice"].max() == pytest.approx(full["val"]["dice"], abs=1e-6)

    real, calls = torch.manual_seed, []

    def killed(seed):
        calls.append(seed)
        if seed == 2:  # start of epoch 2
            raise KeyboardInterrupt
        return real(seed)

    with monkeypatch.context() as m:
        m.setattr(torch, "manual_seed", killed)
        with pytest.raises(KeyboardInterrupt):
            train(tiny, tmp_path / "b_s0", CPU, pretrained=False)
    train(tiny, tmp_path / "b_s0", CPU, pretrained=False)
    again = pd.read_csv(tmp_path / "b_s0/history.csv")
    columns = ["train_loss", "val_loss", "val_dice"]
    pd.testing.assert_frame_equal(history[columns], again[columns], rtol=1e-3)
    train(tiny, tmp_path / "b_s0", CPU, pretrained=False)
    assert "already finished" in capsys.readouterr().out


def test_test_patients_are_locked():
    with pytest.raises(PermissionError):
        images.load_split("figshare", "test")


def fake_launch(job, gpu):
    out = ex.folder(job)
    out.mkdir(parents=True, exist_ok=True)
    good = {"unet": 3e-4, "segformer": 3e-5}[job["model"]] == job["lr"]
    pd.DataFrame({"val_dice": [0.2, 0.8 if good else 0.7]}).to_csv(out / "history.csv")
    shift = 0.1 * (job["model"] == "unet") + 0.01 * job["seed"]
    pd.DataFrame({
        "path": list("abcdef"), "label": ["glioma"] * 4 + ["pituitary"] * 2,
        "patient_id": [1, 1, 2, 2, 3, 3], "dice": np.linspace(0.5, 0.7, 6) + shift,
        "iou": np.linspace(0.4, 0.6, 6) + shift, "hd95_mm": np.linspace(9, 4, 6),
    }).to_csv(out / "val_scores.csv", index=False)
    (out / "metrics.json").write_text("{}")
    return 0


def test_whole_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    monkeypatch.setattr(ex, "launch", fake_launch)
    jobs = e5.pilot_jobs()
    assert len(jobs) == 8 and ex.run_all(jobs, time.time() + 60, 2)
    rates = e5.choose(jobs)
    assert rates == {"unet": 3e-4, "segformer": 3e-5}
    main = e5.main_jobs(rates)
    assert len(main) == 6 and all(j["keep"] for j in main)  # weights are needed for the final test
    assert ex.run_all(main, time.time() + 60, 2)
    table, tests = summarize_scores(load_scores(tmp_path / "e5", "val"), 200)
    assert len(table) == 2 * 3
    total = table[(table["model"] == "unet") & (table["tumor"] == "all")].iloc[0]
    assert total["dice_mean"] == pytest.approx(0.71) and total["dice_std"] == pytest.approx(0.01)
    assert total["dice_low"] < 0.71 < total["dice_high"]
    dice = tests[tests["metric"] == "dice"].iloc[0]
    sign = 1 if dice["a"] == "unet" else -1
    assert len(tests) == 3 and dice["n_seeds"] == 3
    assert sign * dice["diff"] == pytest.approx(0.1) == sign * dice["low"]


def test_difference_is_zero_for_equal_models():
    t = pd.DataFrame({"dice": [0.1, 0.9, 0.5], "patient_id": [1, 2, 2]})
    assert compare(t, t, "dice", 50) == {"diff": 0, "low": 0, "high": 0}


def test_jobs_become_valid_commands(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    monkeypatch.setattr(
        ex.subprocess, "run", lambda c, **k: seen.append(c) or type("R", (), {"returncode": 0})
    )
    for job in (e5.pilot_jobs()[0], e5.main_jobs({"unet": 1e-4, "segformer": 1e-4})[0]):
        ex.launch(job, 0)
        monkeypatch.setattr("sys.argv", ["segment", *seen[-1][3:]])
        got = {}
        monkeypatch.setattr(
            segment, "train", lambda config, out, workers, keep_weights: got.update(
                config, out=out, keep=keep_weights) or {"val": dict(dice=1, iou=1, hd95_mm=0)}
        )
        segment.main()
        assert seen[-1][2] == "btmri.segment" and got["lr"] == job["lr"]
        assert got["keep"] == job.get("keep", False)
        assert got["out"].name == f"{job['name']}_s{job['seed']}"
