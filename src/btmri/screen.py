"""Screen a candidate external dataset: python -m btmri.screen data/raw/<folder>

Compares every image with BDNeuro, figshare and Nickparvar using the limits in btmri.dedup.
Prints the overlap per class folder and saves the flagged pairs to
data/processed/screen_<folder>.csv.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from btmri.data import DATA, IMAGE_SUFFIXES
from btmri.dedup import find_pairs, load_images
from btmri.signatures import cnn_features, signature


def load_candidate(folder: Path) -> tuple[pd.DataFrame, dict]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"No images in {folder}")
    paths = [p.relative_to(DATA).as_posix() for p in files]
    with ProcessPoolExecutor(max_workers=4) as pool:
        md5, phash, thumb, img = zip(*pool.map(signature, paths, chunksize=32))
    images = pd.DataFrame({"dataset": "candidate", "path": paths, "md5": md5,
                           "label": [p.parent.name for p in files]})
    sig = {"thumb": np.stack(thumb).reshape(-1, 64, 64), "feat": cnn_features(np.stack(img)),
           "phash": np.array(phash, np.uint64)}
    return images, sig


def screen(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cand, cand_sig = load_candidate(folder.resolve())
    known, known_sig = load_images()
    images = pd.concat([cand, known], ignore_index=True)
    sig = {k: np.concatenate([cand_sig[k], known_sig[k]]) for k in cand_sig}
    pairs = find_pairs(images["md5"].to_numpy(object), sig)
    pairs = pairs[(pairs["i"] < len(cand)) & (pairs["level"] != "phash only")].copy()
    for side in "ij":
        for col in ("path", "label", "dataset"):
            pairs[f"{col}_{side}"] = images[col].to_numpy(object)[pairs[side]]
    copy = pairs["level"] == "copy"
    for name in ("bdneuro", "figshare", "nickparvar"):
        cand[f"copy in {name}"] = cand.index.isin(pairs.loc[copy & (pairs["dataset_j"] == name), "i"])
    inside = pairs[copy & (pairs["dataset_j"] == "candidate")]
    cand["copy inside"] = cand.index.isin(np.union1d(inside["i"], inside["j"]))
    outside = pairs["dataset_j"] != "candidate"
    cand["any copy outside"] = cand.index.isin(pairs.loc[copy & outside, "i"])
    cand["copy or suspect outside"] = cand.index.isin(pairs.loc[outside, "i"])
    return cand, pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    cand, pairs = screen(folder)
    pairs.to_csv(DATA / f"processed/screen_{folder.name}.csv", index=False)
    flags = cand.columns[4:]
    table = cand.groupby("label")[list(flags)].sum()
    table.insert(0, "images", cand["label"].value_counts())
    table.loc["All"] = table.sum()
    print(table.to_string())


if __name__ == "__main__":
    main()
