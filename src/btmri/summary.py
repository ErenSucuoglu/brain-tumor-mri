"""Tables and tests over seeds: python -m btmri.summary runs/e3 [--part val]

Runs that differ only in the seed form one setting. Writes summary_<part>.csv (mean, std, 95%
interval) and tests_<part>.csv (all pairs of settings) into the experiment folder.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from btmri.config import load_config
from btmri.metrics import classification_metrics, macro_f1
from btmri.stats import bootstrap_ci, holm, mcnemar, paired_tests


def load_predictions(experiment: Path, part: str) -> dict[str, dict[int, pd.DataFrame]]:
    runs: dict = {}
    for file in sorted(experiment.glob(f"*/{part}_predictions.csv")):
        setting, seed = file.parent.name.rsplit("_s", 1)
        runs.setdefault(setting, {})[int(seed)] = pd.read_csv(file)
    if not runs:
        raise SystemExit(f"no {part} predictions in {experiment}")
    tables = [t for seeds in runs.values() for t in seeds.values()]
    if any(t["path"].tolist() != tables[0]["path"].tolist() for t in tables):
        raise ValueError("the runs were not tested on the same images")
    return runs


def summarize(runs: dict, repeats: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    classes = load_config("base")["classes"]
    columns = [f"p_{c}" for c in classes]
    first = next(iter(next(iter(runs.values())).values()))
    y = first["label"].map(classes.index).to_numpy()
    present = np.unique(y)
    groups = next((first[c] for c in ("patient_id", "group") if c in first), None)

    rows, f1, right = [], {}, {}
    for setting, seeds in runs.items():
        probs = {s: t[columns].to_numpy() for s, t in seeds.items()}
        m = pd.DataFrame({s: classification_metrics(y, p, classes) for s, p in probs.items()}).T
        preds = [p.argmax(1) for p in probs.values()]
        f1[setting] = m["macro_f1"].astype(float)
        # McNemar needs one answer per image: the class with the highest mean probability.
        right[setting] = np.mean(list(probs.values()), axis=0).argmax(1) == y
        # The interval is for the mean over seeds, with images (whole groups) redrawn.
        low, high = bootstrap_ci(
            lambda i, preds=preds: np.mean([macro_f1(y[i], p[i], present) for p in preds]),
            len(y), groups, repeats,
        )
        row = {"setting": setting, "seeds": len(seeds)}
        for k in ("accuracy", "macro_f1", "macro_auc"):
            values = m[k].astype(float)
            row |= {f"{k}_mean": values.mean(), f"{k}_std": values.std(ddof=1)}
        rows.append(row | {"macro_f1_low": low, "macro_f1_high": high})

    tests = []
    for a, b in combinations(runs, 2):
        row = {"a": a, "b": b, **mcnemar(right[a], right[b])}
        shared = f1[a].index.intersection(f1[b].index)
        if len(shared) >= 2:
            row |= paired_tests(f1[a][shared], f1[b][shared])
        tests.append(row)
    tests = pd.DataFrame(tests)
    for column in [c for c in tests if c.startswith("p_")]:
        known = tests[column].notna()
        tests.loc[known, f"{column}_holm"] = holm(tests.loc[known, column])
    table = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False, ignore_index=True)
    return table, tests


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("experiment", type=Path)
    p.add_argument("--part", default="val")
    args = p.parse_args()
    table, tests = summarize(load_predictions(args.experiment, args.part))
    table.to_csv(args.experiment / f"summary_{args.part}.csv", index=False)
    tests.to_csv(args.experiment / f"tests_{args.part}.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
