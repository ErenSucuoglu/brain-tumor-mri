import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from btmri.data import SPLITS
from btmri.dedup import find_pairs, make_groups, split_groups


def test_flipped_bright_and_noisy_copies_are_found():
    rng = np.random.default_rng(0)
    base = gaussian_filter(rng.normal(size=(3, 64, 64)), (0, 2, 2))
    base = (base - base.min()) / (base.max() - base.min())
    copies = [base[0][:, ::-1], base[0][::-1], base[1] ** 2, base[2] + rng.normal(0, 0.01, (64, 64))]
    thumbs = np.concatenate([base, copies]).astype(np.float32)
    n = len(thumbs)
    sig = {"thumb": thumbs, "feat": rng.normal(size=(n, 256)),
           "phash": rng.integers(0, 2**63, n).astype(np.uint64)}
    pairs = find_pairs(np.array([str(i) for i in range(n)], object), sig, block=4)
    found = {(r.i, r.j): r.flip for r in pairs[pairs["level"] == "copy"].itertuples()}
    assert found == {(0, 3): "left-right", (0, 4): "top-bottom", (3, 4): "180 deg",
                     (1, 5): "none", (2, 6): "none"}


def test_groups_follow_links_and_held_out_patients():
    images = pd.DataFrame({
        "dataset": ["bdneuro"] * 3 + ["figshare"] * 2,
        "split": ["train", "train", "val", "test", "test"],
        "patient_id": [None, None, None, "A", "A"],
    })
    pairs = pd.DataFrame({"i": [0, 1], "j": [3, 2], "level": ["copy", "phash only"]})
    images["group"] = make_groups(images, pairs)
    assert images["group"].tolist()[0] == images["group"][3] == images["group"][4]
    assert images["group"][1] != images["group"][2]  # a perceptual hash alone links nothing
    assert split_groups(images).tolist() == ["test", "train", "val"]


def test_committed_splits_do_not_leak():
    path = SPLITS / "links.csv"
    if not path.exists():
        pytest.skip("run btmri.dedup first")
    links = pd.read_csv(path, dtype=str)
    bdn = pd.read_csv(SPLITS / "bdneuro_patient.csv", dtype=str)
    nick = pd.read_csv(SPLITS / "nickparvar_clean.csv", dtype=str)
    assert (bdn.groupby("group")["split"].nunique() == 1).all()
    fig = links[links["dataset"] == "figshare"]
    for held_out in ("val", "test"):
        groups = set(fig.loc[fig["split"] == held_out, "group"])
        assert not groups & set(bdn.loc[bdn["split"] == "train", "group"])
    assert not set(nick["group"]) & set(links.loc[links["dataset"] != "nickparvar", "group"])
