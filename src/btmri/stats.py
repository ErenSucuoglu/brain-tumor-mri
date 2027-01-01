"""Statistics from Sec. 2.5 of the proposal."""

import numpy as np
from scipy import stats


def bootstrap_ci(metric, n: int, groups=None, repeats: int = 2000, seed: int = 0) -> tuple:
    """95% percentile interval of metric(indices).

    With `groups` (patients, or linked images), whole groups are drawn, because images of
    one patient are not independent.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        members = [np.array([i]) for i in range(n)]
    else:
        codes = np.unique(np.asarray(groups), return_inverse=True)[1]
        members = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    values = [
        metric(np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))]))
        for _ in range(repeats)
    ]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_tests(a, b) -> dict:
    """Compare two models over the same seeds. With 5 seeds Wilcoxon cannot go below p = 0.0625."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("need the same seeds, at least two, for both models")
    diff = a - b
    result = {"mean_diff": float(diff.mean()), "n_seeds": len(diff)}
    if np.allclose(diff, 0):
        return result | {"cohens_d": 0.0, "p_ttest": 1.0, "p_wilcoxon": 1.0}
    spread = diff.std(ddof=1)
    if np.isclose(spread, 0):
        d, p = float(np.sign(diff.mean()) * np.inf), 0.0
    else:
        d, p = float(diff.mean() / spread), float(stats.ttest_rel(a, b).pvalue)
    return result | {
        "cohens_d": d,  # paired version: mean difference / std of the differences
        "p_ttest": p, "p_wilcoxon": float(stats.wilcoxon(a, b).pvalue),
    }


def mcnemar(correct_a, correct_b) -> dict:
    """Exact McNemar test on per-image right/wrong answers."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    total = only_a + only_b
    p = float(stats.binomtest(only_a, total, 0.5).pvalue) if total else 1.0
    return {"only_a_right": only_a, "only_b_right": only_b, "p_mcnemar": p}


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out
