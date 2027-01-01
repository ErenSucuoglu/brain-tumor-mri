import h5py
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from btmri.data import EXPECTED, SPLITS, check_counts, convert_mat, folder_manifest, split_patients


def make_patients():
    return pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(100)],
        "label": ["glioma"] * 60 + ["pituitary"] * 40,
    })


def test_patient_split_is_stratified_and_repeatable():
    patients = make_patients()
    split = split_patients(patients)
    assert split == split_patients(patients.sample(frac=1, random_state=1))
    table = pd.crosstab(patients["label"], patients["patient_id"].map(split))
    assert table.loc["glioma"].to_dict() == {"train": 42, "val": 9, "test": 9}
    assert table.loc["pituitary"].to_dict() == {"train": 28, "val": 6, "test": 6}


def test_convert_mat_turns_image_and_mask_upright(tmp_path):
    upright = np.zeros((8, 8), np.int16)
    upright[1, 5] = 100
    with h5py.File(tmp_path / "1.mat", "w") as f:
        f["cjdata/image"] = upright.T
        f["cjdata/tumorMask"] = (upright.T > 0).astype(np.uint8)
        f["cjdata/label"] = [[2.0]]
        f["cjdata/PID"] = np.array([[ord(c)] for c in "A1"], np.uint16)
    for sub in ("images", "masks"):
        (tmp_path / sub).mkdir()
    row = convert_mat(tmp_path / "1.mat", tmp_path)
    assert (row["label"], row["patient_id"]) == ("glioma", "A1")
    for sub in ("images", "masks"):
        assert np.argwhere(np.array(Image.open(tmp_path / sub / "1.png"))).tolist() == [[1, 5]]


def test_folder_names_give_class_and_split(tmp_path):
    for folder in ("set/Train/Glioma", "set/Validation/No Tumor", "set/test/no_tumor"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "a.jpg").touch()
    (tmp_path / "set/chart.png").touch()  # loose chart, must be skipped
    df = folder_manifest(tmp_path / "set", tmp_path)
    assert set(zip(df["split"], df["label"])) == {
        ("train", "glioma"), ("val", "no_tumor"), ("test", "no_tumor"),
    }


def test_unknown_folder_is_an_error(tmp_path):
    (tmp_path / "train/other").mkdir(parents=True)
    (tmp_path / "train/other/a.jpg").touch()
    with pytest.raises(ValueError):
        folder_manifest(tmp_path, tmp_path)


@pytest.mark.parametrize("name", list(EXPECTED))
def test_committed_manifest(name):
    path = SPLITS / f"{name}.csv"
    if not path.exists():
        pytest.skip(f"{path.name} not built yet")
    df = pd.read_csv(path, dtype=str)
    check_counts(df, EXPECTED[name])
    assert df["path"].is_unique
    if name == "figshare":
        assert df["patient_id"].nunique() == 233
        assert (df.groupby("patient_id")["split"].nunique() == 1).all()
