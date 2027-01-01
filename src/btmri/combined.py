"""The training data of E6, BDNeuro and figshare together: python -m btmri.combined

Each dataset has its own patient-aware split, but that is not enough once both are used in one
training run: a few figshare training slices look like BDNeuro validation or test scans. Linked
images (splits/links.csv) therefore take the strictest split of their group over both datasets,
and a slice whose own split is less strict is left out. Repeat this after btmri.dedup.

Writes splits/combined.csv; images without a tumor mask have an empty mask_path.
"""

import pandas as pd

from btmri.data import SPLITS

ORDER = {"test": 0, "val": 1, "train": 2}


def combine(bdneuro: pd.DataFrame, figshare: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """`groups` maps an image path to its group of linked images."""
    both = pd.concat(
        [bdneuro.assign(dataset="bdneuro"), figshare.assign(dataset="figshare")], ignore_index=True
    )
    both["group"] = both["path"].map(groups)
    if both["group"].isna().any():
        raise ValueError("images without a group: run btmri.dedup first")
    own = both["split"].map(ORDER)
    both = both[own == own.groupby(both["group"]).transform("min")]
    columns = ["path", "mask_path", "label", "split", "dataset", "patient_id", "group"]
    return both[columns].astype({"group": int}).reset_index(drop=True)


def main() -> None:
    parts = [pd.read_csv(SPLITS / f"{n}.csv") for n in ("bdneuro_patient", "figshare")]
    links = pd.read_csv(SPLITS / "links.csv").set_index("path")["group"]
    both = combine(*parts, links)
    both.to_csv(SPLITS / "combined.csv", index=False)
    before = pd.concat(parts)["split"].value_counts()
    print(pd.crosstab([both["dataset"], both["label"]], both["split"], margins=True))
    print("left out:", (before - both["split"].value_counts()).to_dict())


if __name__ == "__main__":
    main()
