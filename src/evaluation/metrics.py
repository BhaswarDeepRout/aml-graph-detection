"""Metrics for rare-event detection: PR-AUC, daily alert budgets and F1."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def expected_hits(label: np.ndarray, score: np.ndarray, k: int) -> float:
    """Laundering found in the k highest scores, averaged over ties.

    Simple rules give many payments the same score. If a tie crosses the cut-off,
    each tied payment gets an equal chance of being picked, so row order is
    never used to break it.
    """
    if len(score) <= k:
        return float(label.sum())
    cutoff = np.partition(score, -k)[-k]
    above, tied = score > cutoff, score == cutoff
    places_left = k - above.sum()
    return float(label[above].sum() + places_left * label[tied].mean())


def top_k_per_day(day: np.ndarray, label, score, k: int) -> dict:
    """Review the k highest scores each day. Recall is over all laundering."""
    hits = alerts = 0.0
    for d in np.unique(day):
        today = day == d
        hits += expected_hits(label[today], score[today], k)
        alerts += min(k, today.sum())
    return {f"precision@{k}": hits / alerts, f"recall@{k}": hits / label.sum()}


def best_f1_threshold(label, score) -> float:
    """The threshold with the highest F1. Choose it on validation data only."""
    precision, recall, thresholds = precision_recall_curve(label, score)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, np.zeros_like(total), where=total > 0)
    return float(thresholds[np.argmax(f1[:-1])])


def f1_at(label, score, threshold: float) -> float:
    flagged = score >= threshold
    caught = label[flagged].sum()
    return float(2 * caught / (flagged.sum() + label.sum()))


def evaluate(df: pd.DataFrame, score: np.ndarray, ks: list[int]) -> dict:
    """Every metric, on all payments and again on ACH payments only.

    F1 uses the best threshold on this same data, so it is slightly optimistic.
    """
    score = np.asarray(score, dtype="float64")
    label = df["is_laundering"].to_numpy().astype("int64")
    day = df["timestamp"].to_numpy("datetime64[D]")
    is_ach = (df["payment_format"] == "ACH").to_numpy(dtype=bool)
    result = {}
    for view, rows in (("all", np.ones(len(df), dtype=bool)), ("ach", is_ach)):
        y, s, d = label[rows], score[rows], day[rows]
        threshold = best_f1_threshold(y, s)
        result[view] = {
            "pr_auc": float(average_precision_score(y, s)),
            "base_rate": float(y.mean()),
            "f1": f1_at(y, s, threshold),
            "threshold": threshold,
        }
        for k in ks:
            result[view] |= top_k_per_day(d, y, s, k)
    return result
