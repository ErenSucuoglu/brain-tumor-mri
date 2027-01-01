"""Turn the raw downloads into manifests: splits/<dataset>.csv

    python -m btmri.data figshare nickparvar bdneuro

Each manifest has one row per image, with paths relative to the data folder.
Counts are checked against the proposal, and any mismatch is an error.
"""

import argparse
import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SPLITS = ROOT / "splits"
SPLIT_SEED = 0  # fixed for the whole project; not one of the training seeds

FIGSHARE_LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}
# Folder spellings -> our class and split names (compared in lower case, letters only).
CLASS_FOLDERS = {
    "glioma": "glioma", "meningioma": "meningioma", "pituitary": "pituitary",
    "notumor": "no_tumor", "normal": "no_tumor", "healthy": "no_tumor",
}
SPLIT_FOLDERS = {
    "train": "train", "training": "train", "val": "val", "valid": "val",
    "validation": "val", "test": "test", "testing": "test",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

EXPECTED = {
    "bdneuro": {
        "label": {"glioma": 2191, "meningioma": 1478, "pituitary": 1485, "no_tumor": 787},
        "split": {"train": 4160, "val": 892, "test": 889},
    },
    "figshare": {"label": {"glioma": 1426, "meningioma": 708, "pituitary": 930}},
    "nickparvar": {
        "label": {"glioma": 1621, "meningioma": 1645, "pituitary": 1757, "no_tumor": 2000},
        "split": {"external": 7023},
    },
}
BDNEURO_SHA256 = "0d8fdb6a88b2c65019c11abfd20e0693ffb7b2296955598202303840b9be0c24"


def check_counts(df: pd.DataFrame, expected: dict) -> None:
    for column, want in expected.items():
        got = df[column].value_counts().to_dict()
        if got != want:
            raise ValueError(f"{column} counts differ from the proposal: got {got}, want {want}")


def split_patients(patients: pd.DataFrame, seed: int = SPLIT_SEED) -> dict[str, str]:
    """70/15/15 split of patients, done separately inside each class.

    `patients` has one row per patient with columns patient_id and label.
    """
    rng = np.random.default_rng(seed)
    assignment = {}
    for _, group in patients.groupby("label", sort=True):
        ids = rng.permutation(sorted(group["patient_id"]))
        n_val = n_test = round(0.15 * len(ids))
        for i, pid in enumerate(ids):
            split = "val" if i < n_val else "test" if i < n_val + n_test else "train"
            assignment[str(pid)] = split
    return assignment


def convert_mat(path: Path, out: Path) -> dict:
    """Save one figshare .mat as an 8-bit image PNG and a 0/255 mask PNG."""
    with h5py.File(path) as f:
        cj = f["cjdata"]
        # MATLAB stores columns first, so transpose to get the upright image.
        image = cj["image"][()].T.astype(np.float64)
        mask = cj["tumorMask"][()].T > 0
        label = FIGSHARE_LABELS[int(cj["label"][0, 0])]
        patient_id = "".join(map(chr, cj["PID"][()].ravel())).strip()
    if image.shape != mask.shape or not mask.any():
        raise ValueError(f"Bad mask in {path}")
    lo, hi = image.min(), image.max()
    image = np.round(255 * (image - lo) / max(hi - lo, 1)).astype(np.uint8)
    name = f"{path.stem}.png"
    Image.fromarray(image).save(out / "images" / name)
    Image.fromarray(mask.astype(np.uint8) * 255).save(out / "masks" / name)
    return {
        "path": f"processed/figshare/images/{name}",
        "mask_path": f"processed/figshare/masks/{name}",
        "label": label,
        "patient_id": patient_id,
    }


def prepare_figshare(data: Path = DATA) -> pd.DataFrame:
    mats = sorted((data / "raw/figshare/mat").glob("*.mat"), key=lambda p: int(p.stem))
    out = data / "processed/figshare"
    for sub in ("images", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(partial(convert_mat, out=out), mats, chunksize=32))
    df = pd.DataFrame(rows)
    patients = df[["patient_id", "label"]].drop_duplicates()
    if patients["patient_id"].duplicated().any():
        raise ValueError("A figshare patient has more than one tumor class")
    df["split"] = df["patient_id"].map(split_patients(patients))
    return df


def folder_manifest(folder: Path, data: Path, split: str | None = None) -> pd.DataFrame:
    """Read labels (and splits, unless `split` is given) from the folder names."""
    rows = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        # Loose top-level images are charts shipped with BDNeuro, not scans.
        if path.parent == folder or "__MACOSX" in path.parts:
            continue
        parts = [
            "".join(c for c in part.lower() if c.isalpha())
            for part in path.relative_to(folder).parts[:-1]
        ]
        labels = {CLASS_FOLDERS[p] for p in parts if p in CLASS_FOLDERS}
        splits = {split} if split else {SPLIT_FOLDERS[p] for p in parts if p in SPLIT_FOLDERS}
        if len(labels) != 1 or len(splits) != 1:
            raise ValueError(f"Cannot read class and split from {path}")
        rows.append({
            "path": path.relative_to(data).as_posix(),
            "label": labels.pop(),
            "split": splits.pop(),
        })
    if not rows:
        raise FileNotFoundError(f"No images in {folder}; see the README for the download")
    return pd.DataFrame(rows)


def prepare_nickparvar(data: Path = DATA) -> pd.DataFrame:
    # Its own Training/Testing folders are ignored: we only ever test on it.
    return folder_manifest(data / "raw/nickparvar", data, split="external")


def prepare_bdneuro(data: Path = DATA) -> pd.DataFrame:
    folder, archive = data / "raw/bdneuro", data / "archives/bdneuro_v9.zip"
    if archive.exists() and not (folder.exists() and any(folder.iterdir())):
        if hashlib.sha256(archive.read_bytes()).hexdigest() != BDNEURO_SHA256:
            raise ValueError(f"{archive} is not the published BDNeuro v9 file")
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
    return folder_manifest(folder, data)


PREPARE = {
    "figshare": prepare_figshare,
    "nickparvar": prepare_nickparvar,
    "bdneuro": prepare_bdneuro,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", choices=PREPARE)
    for name in parser.parse_args().datasets:
        df = PREPARE[name]()
        check_counts(df, EXPECTED[name])
        SPLITS.mkdir(exist_ok=True)
        df.to_csv(SPLITS / f"{name}.csv", index=False)
        print(f"\n{name}: {len(df)} images, counts match the proposal")
        print(pd.crosstab(df["label"], df["split"], margins=True))


if __name__ == "__main__":
    main()
