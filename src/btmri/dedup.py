"""Find shared images inside and between the datasets: python -m btmri.dedup

Needs data/processed/signatures (python -m btmri.signatures). Every pair is compared upright,
mirrored left-right, mirrored top-bottom and rotated by 180 degrees.

Two levels, calibrated on figshare, where all 4.69 million pairs are different slices:
  copy     same file, or pixel correlation >= 0.96, or edge correlation >= 0.90.
           No figshare pair reaches either limit. Used for the reported overlap rates.
  suspect  edge correlation >= 0.70 or CNN similarity >= 0.90. A copy or a neighbouring slice.
           Not counted as a copy, but never allowed across train and test.

Writes
  splits/links.csv             one row per image: group, matched figshare patient, overlaps
  splits/bdneuro_patient.csv   BDNeuro re-split so that no group crosses a split
  splits/nickparvar_clean.csv  Nickparvar images unrelated to BDNeuro and figshare
  reports/overlap.md           the overlap report
  data/processed/pairs.csv     every flagged pair with its scores
"""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

from btmri.data import DATA, ROOT, SPLITS
from btmri.signatures import DATASETS, SIG_DIR

COPY_PIXEL, COPY_EDGE = 0.96, 0.90
SUSPECT_EDGE, SUSPECT_CNN = 0.70, 0.90
PHASH_MAX = 5  # the limit BDNeuro's authors used, reported for comparison
FLIPS = {
    "none": lambda a: a,
    "left-right": lambda a: a[..., ::-1],
    "top-bottom": lambda a: a[..., ::-1, :],
    "180 deg": lambda a: a[..., ::-1, ::-1],
}


def unit(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1).astype(np.float32)
    x = x - x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def edge_map(thumbs: np.ndarray) -> np.ndarray:
    """Fine detail only: ranks remove brightness changes, the blur removes the head outline."""
    ranks = rankdata(thumbs.reshape(len(thumbs), -1), axis=1)
    ranks = ranks.reshape(thumbs.shape).astype(np.float32)
    return ranks - gaussian_filter(ranks, (0, 3, 3))


def load_images() -> tuple[pd.DataFrame, dict]:
    frames, sig = [], {"thumb": [], "feat": [], "phash": []}
    for name in DATASETS:
        df = pd.read_csv(SPLITS / f"{name}.csv", dtype=str)
        s = np.load(SIG_DIR / f"{name}.npz")
        if list(s["path"]) != list(df["path"]):
            raise ValueError(f"Signatures of {name} are out of date: run btmri.signatures")
        frames.append(df.assign(dataset=name, md5=s["md5"]))
        for key in sig:
            sig[key].append(s[key])
    sig = {k: np.concatenate(v) for k, v in sig.items()}
    sig["thumb"] = sig["thumb"].reshape(-1, 64, 64)
    cols = ["dataset", "path", "label", "split", "patient_id", "md5"]
    return pd.concat(frames, ignore_index=True)[cols], sig


def find_pairs(md5: np.ndarray, sig: dict, block: int = 2000) -> pd.DataFrame:
    """All pairs i < j that are at least suspects."""
    pixel, cnn = unit(sig["thumb"]), unit(sig["feat"] - sig["feat"].mean(0))
    edges = edge_map(sig["thumb"])
    edge = unit(edges)
    out = []
    for start in range(0, len(md5), block):
        rows = slice(start, start + block)
        px = np.stack([unit(f(sig["thumb"][rows])) @ pixel[start:].T for f in FLIPS.values()])
        ed = np.stack([unit(f(edges[rows])) @ edge[start:].T for f in FLIPS.values()])
        flip, px, ed = ed.argmax(0), px.max(0), ed.max(0)
        cn = cnn[rows] @ cnn[start:].T
        ph = np.bitwise_count(sig["phash"][rows][:, None] ^ sig["phash"][start:][None])
        same = md5[rows][:, None] == md5[start:][None]
        hit = same | (px >= COPY_PIXEL) | (ed >= SUSPECT_EDGE) | (cn >= SUSPECT_CNN) | (ph <= PHASH_MAX)
        i, j = np.nonzero(np.triu(hit, 1))
        out.append(pd.DataFrame({
            "i": i + start, "j": j + start, "same_file": same[i, j], "pixel": px[i, j],
            "edge": ed[i, j], "cnn": cn[i, j], "phash": ph[i, j],
            "flip": np.array(list(FLIPS))[flip[i, j]],
        }))
    p = pd.concat(out, ignore_index=True)
    copy = p["same_file"] | (p["pixel"] >= COPY_PIXEL) | (p["edge"] >= COPY_EDGE)
    suspect = (p["edge"] >= SUSPECT_EDGE) | (p["cnn"] >= SUSPECT_CNN)
    p["level"] = np.select([copy, suspect], ["copy", "suspect"], "phash only")
    return p


def make_groups(images: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    """Connected images share a group: linked pairs, plus slices of one figshare patient."""
    links = pairs[pairs["level"] != "phash only"]
    known = images["patient_id"].dropna()
    first = known.drop_duplicates()
    anchor = known.map(dict(zip(first, first.index)))
    i = np.concatenate([links["i"], known.index])
    j = np.concatenate([links["j"], anchor])
    n = len(images)
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), False)[1]


def split_groups(images: pd.DataFrame) -> pd.Series:
    """BDNeuro split without crossing groups.

    A group with figshare patients takes the figshare split (test wins over val over train),
    so held-out patients are held out in both datasets. Other groups keep an official split.
    """
    order = {"test": 0, "val": 1, "train": 2}
    names = {v: k for k, v in order.items()}
    fig = images[images["dataset"] == "figshare"]
    bdn = images[images["dataset"] == "bdneuro"]
    from_fig = fig["split"].map(order).groupby(fig["group"]).min().map(names)
    official = bdn.groupby("group")["split"].agg(lambda s: s.mode().iloc[0])
    return bdn["group"].map(from_fig).fillna(bdn["group"].map(official))


def overlap_table(images: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    ds = images["dataset"].to_numpy(object)
    a, b = ds[pairs["i"]], ds[pairs["j"]]
    tests = {
        "Same file (MD5)": pairs["same_file"],
        "Perceptual hash": pairs["phash"] <= PHASH_MAX,
        "Copy, upright": (pairs["level"] == "copy") & (pairs["flip"] == "none"),
        "Copy, any flip": pairs["level"] == "copy",
        "Copy or suspect": pairs["level"] != "phash only",
    }
    rows = []
    for x, y in [("bdneuro", "nickparvar"), ("bdneuro", "figshare"), ("nickparvar", "figshare"),
                 ("nickparvar", "bdneuro"), ("bdneuro", "bdneuro"),
                 ("nickparvar", "nickparvar"), ("figshare", "figshare")]:
        total, row = (ds == x).sum(), {"Images of": x, "found in": y if x != y else "itself"}
        for name, ok in tests.items():
            hits = np.union1d(pairs["i"][ok & (a == x) & (b == y)], pairs["j"][ok & (b == x) & (a == y)])
            row[name] = f"{len(hits)} ({len(hits) / total:.1%})"
        rows.append(row)
    return pd.DataFrame(rows)


def linked(images: pd.DataFrame, pairs: pd.DataFrame, dataset: str) -> np.ndarray:
    """True for images with a copy or suspect in `dataset` (another image)."""
    p = pairs[pairs["level"] != "phash only"]
    is_ds = (images["dataset"] == dataset).to_numpy()
    out = np.zeros(len(images), bool)
    i, j = p["i"].to_numpy(), p["j"].to_numpy()
    out[i[is_ds[j]]] = True
    out[j[is_ds[i]]] = True
    return out


def markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, r)) + " |" for r in [df.columns, *df.to_numpy()]]
    return "\n".join([lines[0], "|" + "---|" * df.shape[1], *lines[1:]])


def crossing(df: pd.DataFrame, split: str) -> int:
    return int((df.groupby("group")[split].nunique() > 1).sum())


def main() -> None:
    images, sig = load_images()
    pairs = find_pairs(images["md5"].to_numpy(object), sig)
    images["group"] = make_groups(images, pairs)
    for name in DATASETS:
        images[f"in_{name}"] = linked(images, pairs, name)
    patients = images.dropna(subset="patient_id").groupby("group")["patient_id"]
    images["figshare_patients"] = images["group"].map(patients.agg(lambda s: " ".join(sorted(set(s)))))

    bdn = images[images["dataset"] == "bdneuro"].copy()
    bdn["patient_split"] = split_groups(images)
    # Copies inside val/test would count one scan twice, so only the first is kept there.
    copies = make_groups(images.assign(patient_id=None), pairs[pairs["level"] == "copy"])
    bdn["copy_set"] = copies[bdn.index]
    extra = bdn.duplicated("copy_set") & (bdn["patient_split"] != "train")
    kept = bdn[~extra]

    nick = images[images["dataset"] == "nickparvar"].copy()
    nick["copy_set"] = copies[nick.index]
    other = set(images.loc[images["dataset"] != "nickparvar", "group"])
    free = nick[~nick["group"].isin(other)]
    clean = free[~free.duplicated("copy_set")]

    images.drop(columns="md5").to_csv(SPLITS / "links.csv", index=False)
    kept[["path", "label", "split", "patient_split", "group"]].rename(
        columns={"split": "official_split", "patient_split": "split"}
    ).to_csv(SPLITS / "bdneuro_patient.csv", index=False)
    clean[["path", "label", "split", "group"]].to_csv(SPLITS / "nickparvar_clean.csv", index=False)
    named = pairs.assign(path_i=images["path"].to_numpy(object)[pairs["i"]],
                         path_j=images["path"].to_numpy(object)[pairs["j"]])
    named.to_csv(DATA / "processed/pairs.csv", index=False)

    lab = images["label"].to_numpy(object)
    cp = pairs[pairs["level"] == "copy"]
    conflicts = int((lab[cp["i"]] != lab[cp["j"]]).sum())
    # BDNeuro labels against the expert figshare label of the same scan.
    ds = images["dataset"].to_numpy(object)
    a, b = cp["i"].to_numpy(), cp["j"].to_numpy()  # i < j, so BDNeuro always comes first
    same_scan = (ds[a] == "bdneuro") & (ds[b] == "figshare")
    checked = np.unique(a[same_scan])
    wrong = np.unique(a[same_scan & (lab[a] != lab[b])])
    fig_test = images[(images["dataset"] == "figshare") & (images["split"] == "test")]
    leaked = fig_test[fig_test["group"].isin(bdn.loc[bdn["split"] == "train", "group"])]
    either = bdn["in_nickparvar"] | bdn["in_figshare"]
    traced = pd.DataFrame({
        "Class": images["label"].unique(),
    })
    for name, df in (("BDNeuro", bdn), ("Nickparvar", nick)):
        g = df.groupby("label")["in_figshare"].agg(["sum", "size"])
        traced[f"{name} linked to figshare"] = [
            f"{g['sum'][c]} / {g['size'][c]} ({g['sum'][c] / g['size'][c]:.0%})" for c in traced["Class"]]
    traced["Nickparvar left after cleaning"] = [int((clean["label"] == c).sum()) for c in traced["Class"]]
    new = pd.crosstab(kept["label"], kept["patient_split"], margins=True)[["train", "val", "test", "All"]]

    report = f"""# Overlap report

Generated by `python -m btmri.dedup`. Method and limits are described in `src/btmri/dedup.py`.

## Images shared between and inside the datasets
{markdown(overlap_table(images, pairs))}

"Copy" allows mirroring, 180 degree rotation, noise and brightness changes. "Suspect" also
includes likely neighbouring slices, so that column is not a copy rate.

BDNeuro images with a copy or suspect in Nickparvar or figshare: {either.sum()} of {len(bdn)} ({either.mean():.1%}).
Copy pairs whose labels disagree: {conflicts} of {len(cp)}. Of the {len(checked)} BDNeuro images
that are copies of a figshare slice, {len(wrong)} have a different label from the figshare experts.

## Where the images come from
{markdown(traced)}

Nickparvar images unrelated to BDNeuro and figshare: {len(free)}, or {len(clean)} without internal copies.

## Leakage in the original splits
- Figshare test patients linked to BDNeuro's official training set: {leaked['patient_id'].nunique()} of {fig_test['patient_id'].nunique()}.
- Linked groups crossing BDNeuro's official splits: {crossing(bdn, 'split')} of {bdn['group'].nunique()}.

## Proposed patient-aware BDNeuro split
{markdown(new.reset_index())}

- Linked groups crossing splits: {crossing(kept, 'patient_split')}.
- {int(extra.sum())} repeated copies were removed from val and test.
- {int((kept['patient_split'] != kept['split']).sum())} of {len(kept)} images moved from their official split.

## Limits
- BDNeuro has no patient IDs. Patients are only known for images linked to figshare, so the other
  images can still share a patient without being detected.
- {crossing(images[images["dataset"] == "figshare"], "split")} groups link figshare patients from different figshare splits. These are look-alike
  suspects, not copies. Their BDNeuro images follow the stricter split.
- Nickparvar images that match nothing may still come from the same original collections.
"""
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/overlap.md").write_text(report)
    print(report)
    print("largest groups:", images["group"].value_counts().head(5).tolist())
    print("figshare patients in one group (max):", patients.nunique().max())
    print("flips among copies:", cp["flip"].value_counts().to_dict(), "| levels:", pairs["level"].value_counts().to_dict())


if __name__ == "__main__":
    main()
