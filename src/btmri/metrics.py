"""Classification metrics from class probabilities."""

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score


def macro_f1(y: np.ndarray, pred: np.ndarray, labels) -> float:
    """Same value as in classification_metrics, but fast enough for thousands of bootstrap draws."""
    size = max(y.max(), pred.max(), *labels) + 1
    hits = np.bincount(y[y == pred], minlength=size)
    total = np.bincount(y, minlength=size) + np.bincount(pred, minlength=size)
    return float((2 * hits / np.maximum(total, 1))[labels].mean())


def classification_metrics(y: np.ndarray, probs: np.ndarray, classes: list[str]) -> dict:
    """Macro averages run over the classes that occur in `y`.

    A three-class external set is therefore averaged over three classes, while a wrong
    "no tumor" answer still counts as a miss.
    """
    y, pred = np.asarray(y), probs.argmax(1)
    present = [k for k in range(len(classes)) if (y == k).any()]
    precision, recall, f1, count = precision_recall_fscore_support(
        y, pred, labels=present, average=None, zero_division=0
    )
    confusion = confusion_matrix(y, pred, labels=range(len(classes)))
    auc = [roc_auc_score(y == k, probs[:, k]) for k in present] if len(present) > 1 else [np.nan]
    return {
        "n": len(y),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1.mean()),
        "macro_auc": float(np.mean(auc)),
        "per_class": {
            classes[k]: {
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "n": int(count[i]),
            }
            for i, k in enumerate(present)
        },
        "confusion": confusion.tolist(),  # rows: true class, columns: predicted class
        "confusion_normalized": (confusion / confusion.sum(1, keepdims=True).clip(1)).tolist(),
    }
