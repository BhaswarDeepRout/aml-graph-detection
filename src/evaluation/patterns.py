"""Recall for each laundering pattern. Tags are used for scoring only."""

import numpy as np
import pandas as pd


def pattern_recall(rows: pd.DataFrame, scores: list[np.ndarray], k: int) -> dict:
    """Share of each pattern found in the top k payments per day, over seeds."""
    laundering = rows["is_laundering"] == 1
    is_ach = rows["payment_format"] == "ACH"
    group = rows["pattern"].fillna("none, other formats").astype(object)
    group[rows["pattern"].isna() & is_ach] = "none, ACH"
    day = rows["timestamp"].dt.normalize()
    found = pd.concat(
        [
            pd.Series(s, index=rows.index).groupby(day).rank(ascending=False) <= k
            for s in scores
        ],
        axis=1,
    ).mean(axis=1)
    table = found[laundering].groupby(group[laundering]).agg(["mean", "size"])
    return {name: [float(r["mean"]), int(r["size"])] for name, r in table.iterrows()}
