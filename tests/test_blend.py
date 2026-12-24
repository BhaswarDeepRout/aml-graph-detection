import numpy as np
import pandas as pd
import pytest

from src.blend.blend import alerts, blend, control, gine_runs, overlap
from src.blend.check import BLEND, CONTROL, LIGHTGBM, decide
from src.blend.choose import best_weight
from src.config import load_config
from src.gnn.repeat_runs import repeat_spread


def test_blend_is_a_weighted_average_of_log_odds():
    a, b = np.array([0.0, 2.0]), np.array([10.0, -2.0])
    assert blend(a, b, 0.0).tolist() == a.tolist()
    assert np.allclose(blend(a, b, 0.2), [2.0, 1.2])
    with pytest.raises(ValueError, match="different payments"):
        blend(a, b[:1], 0.2)


def test_control_only_mixes_lightgbm_seeds():
    cfg = load_config("blend")
    seeds = [np.array([1.0]), np.array([2.0]), np.array([4.0])]
    assert [float(x[0]) for x in control(seeds, cfg)] == [1.5, 3.0, 2.5]


def test_smaller_weight_wins_a_tie():
    assert best_weight({0.0: 0.3, 0.1: 0.4, 0.2: 0.4, 0.3: 0.2}) == 0.1
    assert best_weight({0.2: 0.4, 0.0: 0.4}) == 0.0


def test_retrained_runs_come_from_their_own_folder():
    cfg = load_config("blend")
    again = {
        (fold, seed)
        for fold in "AB"
        for seed in cfg["seeds"]
        if gine_runs(cfg, fold, seed).name == "gnn_runs_reverse_retrained"
    }
    assert again == {("A", 0), ("A", 1), ("B", 0)}


def test_overlap_counts_each_case_once_and_per_day():
    days = ["2022-09-07"] * 4 + ["2022-09-08"] * 4
    rows = pd.DataFrame(
        {"timestamp": pd.to_datetime(days), "is_laundering": [1, 1, 1, 0] * 2}
    )
    first = np.array([9, 1, 2, 3, 9, 1, 2, 3.0])
    second = np.array([1, 9, 2, 3, 9, 1, 2, 3.0])
    mixed = np.array([1, 9, 2, 3, 1, 2, 9, 3.0])
    assert alerts(rows, first, 1).tolist() == [True, False, False, False] * 2
    assert overlap(rows, first, second, mixed, 1) == {
        "LightGBM + graph only": [1, 0],
        "GINE only": [1, 1],
        "both": [1, 0],
        "neither": [3, 1],
    }


def fold(mean, precision=0.9):
    metrics = {"pr_auc": mean, "recall@500": mean, "recall@1000": mean}
    metrics["precision@100"] = precision
    view = {name: {"mean": x, "sd": 0.01} for name, x in metrics.items()}
    return {"all": view, "ach": view}


@pytest.mark.parametrize(
    ("new", "old", "same", "met"),
    [
        (fold(0.6), fold(0.5), fold(0.5), [8, 8]),
        (fold(0.6), fold(0.5), fold(0.59), [8, 2]),  # the gain is only averaging
        (fold(0.6, 0.8), fold(0.5), fold(0.5), [6, 6]),  # precision@100 got worse
    ],
)
def test_blend_has_to_beat_lightgbm_and_the_control(new, old, same, met):
    checks = decide({BLEND: new, LIGHTGBM: old, CONTROL: same})
    assert [sum(c[-1] for c in found) for found in checks.values()] == met
    assert all(len(found) == 8 for found in checks.values())


def test_repeat_spread_is_the_standard_deviation_of_pairs():
    pairs = [(0.25, 0.28), (0.26, 0.25)]
    expected = np.sqrt(np.mean([np.var(pair, ddof=1) for pair in pairs]))
    assert repeat_spread([b - a for a, b in pairs]) == pytest.approx(expected)
