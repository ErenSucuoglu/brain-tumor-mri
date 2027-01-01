import json
import time

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from btmri import e6, images, multitask
from btmri import experiments as ex
from btmri.combined import combine
from btmri.data import SPLITS
from btmri.evaluate import load_run
from btmri.models import MultiTaskNet, build_classifier
from btmri.multitask import JointDataset, joint_loss, make_config, predict, train
from btmri.segment import segmentation_loss

CPU = torch.device("cpu")
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]


def test_linked_images_never_cross_the_combined_split():
    b = pd.DataFrame({"path": ["b1", "b2", "b3"], "label": "glioma",
                      "split": ["train", "test", "val"]})
    f = pd.DataFrame({"path": ["f1", "f2", "f3"], "mask_path": "m", "label": "glioma",
                      "patient_id": [1, 2, 3], "split": ["train", "train", "val"]})
    groups = pd.Series({"b1": 0, "f1": 0, "b2": 1, "f2": 1, "b3": 2, "f3": 2})
    assert combine(b, f, groups)["path"].tolist() == ["b1", "b2", "b3", "f1", "f3"]


def test_real_combined_split():
    df = pd.read_csv(SPLITS / "combined.csv")
    assert (df.groupby("group")["split"].nunique() == 1).all()
    fig = df[df["dataset"] == "figshare"]
    assert fig["mask_path"].notna().all() and df[df["dataset"] == "bdneuro"]["mask_path"].isna().all()
    # Nothing is missing from the test sets, so E6 can be compared with E3 and E5.
    for name, part in df[df["split"] == "test"].groupby("dataset"):
        full = pd.read_csv(SPLITS / f"{'bdneuro_patient' if name == 'bdneuro' else name}.csv")
        assert set(part["path"]) == set(full[full["split"] == "test"]["path"])


@pytest.mark.parametrize("name", multitask.MODELS)
def test_shared_model_contains_the_single_task_model(name):
    torch.manual_seed(0)
    multi = MultiTaskNet(name, pretrained=False).eval()
    torch.manual_seed(0)
    single = build_classifier(name, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits, mask = multi(x)
        assert torch.allclose(logits, single(x), atol=1e-5) and mask.shape == (2, 224, 224)
    multi(x)[1].sum().backward()  # the mask loss reaches the shared encoder
    assert next(multi.classifier.parameters()).grad.abs().sum() > 0


def test_loss_follows_the_formula():
    torch.manual_seed(0)
    ce, labels = nn.CrossEntropyLoss(), torch.tensor([0, 1, 2, 3])
    logits, mask_logits = torch.randn(4, 4), torch.randn(4, 8, 8)
    masks, m = torch.rand(4, 8, 8) > 0.5, torch.tensor([True, False, True, False])
    plain = joint_loss(ce, None, logits, None, labels, masks, m)
    both = joint_loss(ce, 2.0, logits, mask_logits, labels, masks, m)
    extra = segmentation_loss(mask_logits, masks)[[0, 2]].sum() / 4
    assert both == pytest.approx(float(plain + 2 * extra))
    mask_logits[1] += 100  # an image without a mask must not matter
    assert joint_loss(ce, 2.0, logits, mask_logits, labels, masks, m) == both


def test_task_and_lambda_must_fit():
    for wrong in ({"task": "multi"}, {"task": "single", "lam": 1.0}, {"task": "both"}):
        with pytest.raises(ValueError):
            make_config(model="resnet50", **wrong)
    a = make_config(model="resnet50", task="single")
    b = make_config(model="resnet50", task="multi", lam=1.0)
    assert {k for k in a if a[k] != b[k]} == {"task", "lam"}


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Each class has a bright square in its own corner; half of the images have a mask."""
    monkeypatch.setattr(images, "DATA", tmp_path)
    monkeypatch.setattr(images, "SPLITS", tmp_path)
    rng, rows = np.random.default_rng(0), []
    for i in range(56):
        k, fig = i % 4, i % 8 < 3  # figshare has no "no tumor"
        a = (70 + rng.integers(0, 20, (72, 72))).astype(np.uint8)
        mask = np.zeros((72, 72), np.uint8)
        mask[k // 2 * 36 + 8 : k // 2 * 36 + 28, k % 2 * 36 + 8 : k % 2 * 36 + 28] = 255
        a[mask > 0] += 140
        Image.fromarray(a).save(tmp_path / f"{i}.png")
        Image.fromarray(mask).save(tmp_path / f"m{i}.png")
        rows.append({"path": f"{i}.png", "mask_path": f"m{i}.png" if fig else None,
                     "label": CLASSES[k], "split": "train" if i < 32 else "val",
                     "dataset": "figshare" if fig else "bdneuro",
                     "patient_id": i if fig else None, "group": i})
    pd.DataFrame(rows).to_csv(tmp_path / "combined.csv", index=False)
    return dict(model="resnet50", size=56, batch_size=8, epochs=3, lr=1e-3, warmup_epochs=1)


def test_dataset_pairs_every_image_with_its_own_mask(tiny):
    data = JointDataset(images.load_split("combined", "train"), "full", 56)
    assert data.n_masks == 12 and len(data) == 32 and data.masks.shape == (12, 64, 64)
    torch.manual_seed(0)
    for i, (x, mask, label, has_mask) in enumerate(data):
        assert CLASSES[label] == data.df["label"][i]
        assert has_mask == (data.df["dataset"][i] == "figshare") == bool(mask.any())
        if has_mask:
            assert x[0][mask].mean() > x[0][~mask].mean() + 1


def test_without_mask_loss_both_tasks_train_the_same_classifier(tiny, tmp_path):
    """The masks are the only difference between the two tasks."""
    single = train(make_config(**tiny, task="single"), tmp_path / "a_s0", CPU, pretrained=False)
    zero = train(make_config(**tiny, task="multi", lam=0.0), tmp_path / "b_s0", CPU,
                 pretrained=False)
    a, b = (pd.read_csv(tmp_path / f"{r}_s0/history.csv") for r in "ab")
    columns = ["train_loss", "val_loss", "val_macro_f1"]
    pd.testing.assert_frame_equal(a[columns], b[columns], rtol=1e-3)
    assert single["val"] == zero["val"] and "val_masks" not in single and "val_masks" in zero


def test_multitask_run_files_and_later_evaluation(tiny, tmp_path):
    out = tmp_path / "m_s0"
    result = train(make_config(**tiny, task="multi", lam=1.0), out, CPU, pretrained=False)
    history = pd.read_csv(out / "history.csv")
    assert history["train_loss"].iloc[-1] < history["train_loss"].iloc[0]
    assert result["val_masks"]["n"] == 9 and result["val"]["n"] == 15
    assert len(pd.read_csv(out / "val_scores.csv")) == 9
    assert len(pd.read_csv(out / "figshare_val_predictions.csv")) == 9
    # Step 9 loads only the classifier and has to get the same probabilities.
    model, config = load_run(out, CPU)
    table = pd.read_csv(out / "val_predictions.csv")
    val = multitask.part_of(images.load_split("combined", "val"), "bdneuro")
    probs, masks = predict(model, JointDataset(val, size=56), CPU)
    assert masks is None and np.allclose(probs, table[[f"p_{c}" for c in CLASSES]], atol=1e-5)


def fake_launch(job, gpu):
    out = ex.folder(job)
    out.mkdir(parents=True, exist_ok=True)
    best = {"resnet50": 2.0, "swin_t": 0.5}[job["model"]] == job.get("lam")
    (out / "metrics.json").write_text(json.dumps(
        {"val": {"macro_f1": 0.9}, "val_masks": {"dice": 0.8 if best else 0.7}}
    ))
    rng = np.random.default_rng(job["seed"])
    for name, classes in (("val", CLASSES), ("figshare_val", CLASSES[:3])):
        labels = classes * 5
        probs = pd.DataFrame(rng.dirichlet(np.ones(4), len(labels)),
                             columns=[f"p_{c}" for c in CLASSES])
        pd.DataFrame({"path": range(len(labels)), "label": labels,
                      "group": range(len(labels))}).join(probs).to_csv(
            out / f"{name}_predictions.csv", index=False)
    if job["task"] == "multi":
        pd.DataFrame({"path": list("abcd"), "label": CLASSES[:2] * 2, "patient_id": [1, 1, 2, 2],
                      "dice": rng.random(4), "iou": rng.random(4), "hd95_mm": rng.random(4),
                      }).to_csv(out / "val_scores.csv", index=False)
    return 0


def test_whole_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    monkeypatch.setattr(ex, "launch", fake_launch)
    jobs = e6.pilot_jobs()
    assert len(jobs) == 6 and {j["lam"] for j in jobs} == {0.5, 1, 2}
    assert ex.run_all(jobs, time.time() + 60, 2)
    lams = e6.choose(jobs)
    assert lams == {"resnet50": 2.0, "swin_t": 0.5}
    main = e6.main_jobs(lams)
    assert len(main) == 2 * 2 * 5 == len({ex.folder(j) for j in main})
    assert all(("lam" in j) == (j["task"] == "multi") for j in main)
    assert ex.run_all(main, time.time() + 60, 2)
    # An E5 run with one more image joins the mask table on the shared images.
    e5 = tmp_path / "e5/unet_s0"
    e5.mkdir(parents=True)
    pd.DataFrame({"path": list("abcde"), "label": "glioma", "patient_id": [1, 1, 2, 2, 3],
                  "dice": 0.5, "iou": 0.4, "hd95_mm": 1.0}).to_csv(e5 / "val_scores.csv")
    e6.report("val")
    assert len(pd.read_csv(tmp_path / "e6/summary_val.csv")) == 4
    table = pd.read_csv(tmp_path / "e6/summary_masks_val.csv")
    assert set(table["model"]) == {"resnet50_multi", "swin_t_multi", "unet"}
    assert (table[table["tumor"] == "all"]["images"] == 4).all()


def test_jobs_become_valid_commands(tmp_path, monkeypatch):
    seen, got = [], []
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    monkeypatch.setattr(
        ex.subprocess, "run", lambda c, **k: seen.append(c) or type("R", (), {"returncode": 0})
    )
    monkeypatch.setattr(multitask, "train", lambda config, out, **k: got.append((config, out, k))
                        or {"val": {"macro_f1": 1}})
    for job in [e6.pilot_jobs()[0], *e6.main_jobs({"resnet50": 1.0, "swin_t": 1.0})[:2]]:
        ex.launch(job, 0)
        monkeypatch.setattr("sys.argv", ["multitask", *seen[-1][3:]])
        multitask.main()
        config, out, options = got[-1]
        assert config["lam"] == job.get("lam") and config["task"] == job["task"]
        assert out.name == ex.folder(job).name and options["keep_weights"] == job.get("keep", False)


def test_e6_waits_for_the_tuned_learning_rates(monkeypatch):
    monkeypatch.setattr("sys.argv", ["e6"])
    monkeypatch.setattr(e6, "load_config", lambda n: {"train": {"lr_by_model": {"swin_t": 1e-4}}})
    with pytest.raises(SystemExit, match="resnet50"):
        e6.main()
