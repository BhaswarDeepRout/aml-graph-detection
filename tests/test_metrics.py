import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    best_f1_threshold,
    evaluate,
    expected_hits,
    f1_at,
    top_k_per_day,
)


def test_expected_hits_without_ties():
    label, score = np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])
    assert expected_hits(label, score, 1) == 1
    assert expected_hits(label, score, 3) == 2


def test_ties_are_shared_equally_and_ignore_row_order():
    label, score = np.array([1, 1, 0, 0, 0]), np.array([5, 1, 1, 1, 1])
    # One certain hit, then one place shared by four tied rows with one hit.
    assert expected_hits(label, score, 2) == pytest.approx(1.25)
    assert expected_hits(label[::-1], score[::-1], 2) == pytest.approx(1.25)


def test_top_k_is_applied_to_each_day():
    day = np.array([1, 1, 2, 2])
    label, score = np.array([0, 1, 1, 0]), np.array([0.9, 0.8, 0.2, 0.1])
    result = top_k_per_day(day, label, score, 1)
    assert result == {"precision@1": 0.5, "recall@1": 0.5}


def test_best_threshold_matches_trying_them_all():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 200)
    score = np.round(label * 0.3 + rng.random(200), 2)
    best = max(f1_at(label, score, t) for t in np.unique(score))
    assert f1_at(label, score, best_f1_threshold(label, score)) == pytest.approx(best)


def test_ach_view_uses_ach_rows_only():
    df = pd.DataFrame(
        {
            "timestamp": pd.Timestamp("2022-09-01"),
            "payment_format": ["ACH", "ACH", "Cheque", "Cheque"],
            "is_laundering": [1, 0, 1, 0],
        }
    )
    result = evaluate(df, np.array([0.9, 0.1, 0.2, 0.8]), ks=[1])
    assert result["ach"]["pr_auc"] == 1.0
    assert result["all"]["pr_auc"] < 1.0
    assert result["all"]["recall@1"] == 0.5
