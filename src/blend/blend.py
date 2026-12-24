"""Shared parts of the blend: load both models' scores, mix them, count what they catch.

Every score is a log-odds, one per validation payment, in the order of the stored rows.
"""

import numpy as np
import pandas as pd

from src.baselines.models import between
from src.config import ROOT
from src.gnn.saved import load_scores, run_folder


def blend(first: np.ndarray, second: np.ndarray, weight: float) -> np.ndarray:
    """Weighted average of two models' log-odds. `weight` is the second one's share."""
    if len(first) != len(second):
        raise ValueError("The two models scored different payments")
    return (1 - weight) * first + weight * second


def load_fold(cfg: dict, base: dict, fold: str) -> tuple[pd.DataFrame, list, list]:
    """The fold's validation payments, and one array per seed for each model."""
    rows = pd.read_parquet(ROOT / base["rows"])
    val = np.flatnonzero(between(rows, base["folds"][fold]["val"]))
    lightgbm, gine = [], []
    for seed in cfg["seeds"]:
        lightgbm.append(
            np.load(ROOT / cfg["lightgbm_scores"] / f"{fold}_seed{seed}.npy")
        )
        folder = run_folder(gine_runs(cfg, fold, seed), run_name(cfg, fold, seed))
        payments, scores = load_scores(folder, cfg["epoch"])
        if not np.array_equal(payments, val):
            raise ValueError(f"{folder} holds the scores of other payments")
        gine.append(scores.astype("float64"))
    return rows.iloc[val].reset_index(drop=True), lightgbm, gine


def run_name(cfg: dict, fold: str, seed: int) -> str:
    return f"{cfg['gine']}_{fold}_seed{seed}"


def gine_runs(cfg: dict, fold: str, seed: int):
    """The folder of this run: the retrained one if the first kept no scores."""
    again = seed in cfg["retrained"][fold]
    return ROOT / cfg["retrained_runs" if again else "runs"]


def blends(lightgbm: list, gine: list, weight: float) -> list[np.ndarray]:
    """LightGBM + graph with the GINE, seed by seed."""
    return [blend(a, b, weight) for a, b in zip(lightgbm, gine, strict=True)]


def control(lightgbm: list, cfg: dict) -> list[np.ndarray]:
    """LightGBM + graph with itself, using two seeds at a time."""
    return [
        blend(lightgbm[a], lightgbm[b], cfg["control_weight"])
        for a, b in cfg["control_pairs"]
    ]


def alerts(rows: pd.DataFrame, scores: np.ndarray, k: int) -> np.ndarray:
    """Which payments are among the k highest scores of their day."""
    day = rows["timestamp"].dt.normalize()
    rank = pd.Series(scores, index=rows.index).groupby(day).rank(ascending=False)
    return (rank <= k).to_numpy()


def overlap(rows: pd.DataFrame, lightgbm, gine, mixed, k: int) -> dict:
    """Laundering cases by which model catches them, for one seed.

    {group: [cases, how many of them the blend catches]}
    """
    laundering = (rows["is_laundering"] == 1).to_numpy()
    a, b, c = (alerts(rows, s, k)[laundering] for s in (lightgbm, gine, mixed))
    groups = {
        "LightGBM + graph only": a & ~b,
        "GINE only": ~a & b,
        "both": a & b,
        "neither": ~a & ~b,
    }
    return {name: [int(g.sum()), int((g & c).sum())] for name, g in groups.items()}
