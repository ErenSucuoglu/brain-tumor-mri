"""Dice, IoU and 95% Hausdorff distance, one value per image."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt

from btmri.stats import bootstrap_ci, holm, paired_tests

METRICS = ("dice", "iou", "hd95_mm")


def overlap(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    """Dice and IoU; both are 1 if there is nothing to find and nothing was found."""
    both, total = int((pred & true).sum()), int(pred.sum() + true.sum())
    if total == 0:
        return 1.0, 1.0
    return 2 * both / total, both / (total - both)


def hd95(pred: np.ndarray, true: np.ndarray) -> float:
    """95% Hausdorff distance in pixels: the larger one of the two directions.

    If only one of the masks is empty there is no distance. The image diagonal is used then, so
    that a missed tumor counts as the worst case instead of disappearing from the mean.
    """
    if not pred.any() or not true.any():
        return 0.0 if pred.any() == true.any() else float(np.hypot(*true.shape))
    edges = [m & ~binary_erosion(m) for m in (pred, true)]
    ways = [distance_transform_edt(~b)[a] for a, b in (edges, edges[::-1])]
    return float(max(np.percentile(d, 95) for d in ways))


def score_images(preds: np.ndarray, trues: np.ndarray, mm: np.ndarray) -> pd.DataFrame:
    """`mm` is the pixel size of every prepared image, because the crop to the head changes it."""
    rows = []
    for pred, true, scale in zip(preds, trues, mm, strict=True):
        dice, iou = overlap(pred, true)
        rows.append({"dice": dice, "iou": iou, "hd95_mm": hd95(pred, true) * scale,
                     "true_px": int(true.sum()), "pred_px": int(pred.sum())})
    return pd.DataFrame(rows)


def mean_scores(scores: pd.DataFrame) -> dict:
    """Means over images, in total and per tumor type, and the number of missed tumors."""
    metrics = list(METRICS)
    return {
        "n": len(scores), **scores[metrics].mean().to_dict(),
        "nothing_found": int(((scores["pred_px"] == 0) & (scores["true_px"] > 0)).sum()),
        "per_class": scores.groupby("label")[metrics].mean().to_dict("index"),
    }


def compare(a: pd.DataFrame, b: pd.DataFrame, metric: str, repeats: int = 2000) -> dict:
    """Mean difference a - b with its 95% interval, redrawing whole patients."""
    diff = (a[metric] - b[metric]).to_numpy()
    low, high = bootstrap_ci(lambda i: diff[i].mean(), len(diff), a["patient_id"], repeats)
    return {"diff": float(diff.mean()), "low": low, "high": high}


def load_scores(experiment: Path, part: str) -> dict[str, dict[int, pd.DataFrame]]:
    """Score tables of all runs in a folder: model name -> seed -> one row per image."""
    runs: dict = {}
    for file in sorted(experiment.glob(f"*/{part}_scores.csv")):
        name, seed = file.parent.name.rsplit("_s", 1)
        runs.setdefault(name, {})[int(seed)] = pd.read_csv(file)
    return runs


def summarize_scores(runs: dict, repeats: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and std over seeds with 95% intervals from redrawn patients, and all pairs of models.

    Only images that every run was scored on are used, so E5 and E6 can be compared.
    """
    tables = [t for seeds in runs.values() for t in seeds.values()]
    shared = set.intersection(*(set(t["path"]) for t in tables))
    runs = {
        m: {s: t[t["path"].isin(shared)].sort_values("path", ignore_index=True)
            for s, t in seeds.items()}
        for m, seeds in runs.items()
    }
    info = next(iter(next(iter(runs.values())).values()))[["path", "label", "patient_id"]]
    rows, average = [], {}
    for model, seeds in runs.items():
        # Every image gets its mean over the seeds; the interval then covers the patients.
        average[model] = info.join(sum(t[list(METRICS)] for t in seeds.values()) / len(seeds))
        for tumor in ("all", *sorted(info["label"].unique())):
            use = (info["label"] == tumor) | (tumor == "all")
            row = {"model": model, "tumor": tumor, "images": int(use.sum()), "seeds": len(seeds)}
            for k in METRICS:
                per_seed = pd.Series([t.loc[use, k].mean() for t in seeds.values()])
                values = average[model].loc[use, k].to_numpy()
                low, high = bootstrap_ci(
                    lambda i, v=values: v[i].mean(), len(values), info["patient_id"][use], repeats
                )
                row |= {f"{k}_mean": per_seed.mean(), f"{k}_std": per_seed.std(ddof=1),
                        f"{k}_low": low, f"{k}_high": high}
            rows.append(row)

    tests = []
    for (a, b), k in ((pair, k) for k in METRICS for pair in combinations(runs, 2)):
        row = {"metric": k, "a": a, "b": b, **compare(average[a], average[b], k, repeats)}
        seeds = sorted(runs[a].keys() & runs[b].keys())
        if len(seeds) >= 2:
            row |= paired_tests(*([runs[m][s][k].mean() for s in seeds] for m in (a, b)))
        tests.append(row)
    tests = pd.DataFrame(tests)
    for column in ("p_ttest", "p_wilcoxon"):
        if column in tests:
            for _, part in tests[tests[column].notna()].groupby("metric"):
                tests.loc[part.index, f"{column}_holm"] = holm(part[column])
    return pd.DataFrame(rows), tests
