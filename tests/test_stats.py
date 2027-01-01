import numpy as np
import pandas as pd
import pytest

from btmri.metrics import classification_metrics, macro_f1
from btmri.stats import bootstrap_ci, holm, mcnemar, paired_tests
from btmri.summary import summarize

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]


def test_metrics_by_hand():
    y = np.array([0, 0, 1, 3])
    m = classification_metrics(y, np.eye(4)[[0, 1, 1, 3]], CLASSES)
    assert m["accuracy"] == 0.75
    # glioma: P 1, R 1/2; meningioma: P 1/2, R 1; no tumor: perfect; pituitary does not occur
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert set(m["per_class"]) == {"glioma", "meningioma", "no_tumor"}
    assert m["confusion"][0] == [1, 1, 0, 0] and m["confusion_normalized"][0][1] == 0.5


def test_three_class_set_counts_no_tumor_answers_as_misses():
    m = classification_metrics(np.array([0, 0, 1, 2]), np.eye(4)[[0, 3, 1, 2]], CLASSES)
    assert m["accuracy"] == 0.75 and m["per_class"]["glioma"]["recall"] == 0.5


def test_holm_textbook_values():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_mcnemar_exact():
    a = np.array([1] * 8 + [0] * 2 + [1] * 5)
    b = np.array([0] * 8 + [1] * 2 + [1] * 5)
    result = mcnemar(a, b)
    assert (result["only_a_right"], result["only_b_right"]) == (8, 2)
    assert result["p_mcnemar"] == pytest.approx(0.109375)
    assert mcnemar(a, a)["p_mcnemar"] == 1.0


def test_paired_tests():
    r = paired_tests([0.92, 0.94, 0.93, 0.95, 0.96], [0.91, 0.92, 0.90, 0.91, 0.91])
    assert r["mean_diff"] == pytest.approx(0.03)
    assert r["cohens_d"] == pytest.approx(0.03 / np.std([1, 2, 3, 4, 5], ddof=1) * 100)
    assert r["p_wilcoxon"] == pytest.approx(0.0625)
    assert paired_tests([0.9, 0.8], [0.9, 0.8])["p_ttest"] == 1.0


def test_bootstrap_draws_whole_groups():
    x = np.repeat([0.0, 1.0], 50)
    single = bootstrap_ci(lambda i: x[i].mean(), 100)
    grouped = bootstrap_ci(lambda i: x[i].mean(), 100, groups=np.repeat(["a", "b"], 50))
    assert 0.35 < single[0] < 0.45 < 0.55 < single[1] < 0.65
    assert grouped == (0.0, 1.0)


def test_summary_table():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 20)

    def table(error):
        pred = np.where(rng.random(80) < error, (y + 1) % 4, y)
        probs = pd.DataFrame(np.eye(4)[pred], columns=[f"p_{c}" for c in CLASSES])
        return probs.assign(path=range(80), label=[CLASSES[k] for k in y], group=range(80))

    runs = {"good": {s: table(0.02) for s in range(5)}, "bad": {s: table(0.5) for s in range(5)}}
    summary, tests = summarize(runs, repeats=200)
    assert summary["setting"].tolist() == ["good", "bad"]
    assert (summary["macro_f1_low"] < summary["macro_f1_mean"]).all()
    assert (summary["macro_f1_mean"] < summary["macro_f1_high"]).all()
    assert tests.loc[0, "p_ttest_holm"] < 0.01 and tests.loc[0, "p_mcnemar_holm"] < 0.01


def test_fast_macro_f1_equals_the_full_metric():
    rng = np.random.default_rng(1)
    for classes in (4, 3):
        y, pred = rng.integers(0, classes, 200), rng.integers(0, 4, 200)
        full = classification_metrics(y, np.eye(4)[pred], CLASSES)["macro_f1"]
        assert macro_f1(y, pred, np.unique(y)) == pytest.approx(full)
