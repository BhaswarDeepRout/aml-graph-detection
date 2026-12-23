"""Split transactions by time, always at midnight."""

import pandas as pd

PARTS = ["train", "val", "test"]


def assign_split(timestamp: pd.Series, cfg: dict) -> pd.Series:
    """Label each main-period transaction as train, val or test."""
    day = timestamp.dt.normalize()
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    part = pd.Series("test", index=timestamp.index)
    part[day <= val_end] = "val"
    part[day <= train_end] = "train"
    return part


def candidate_splits(daily_counts: pd.Series, targets: list[float]) -> pd.DataFrame:
    """Every whole-day split, closest to the target shares first."""
    days = list(daily_counts.index)
    total = daily_counts.sum()
    rows = []
    for i in range(1, len(days) - 1):
        for j in range(i + 1, len(days)):
            sizes = [
                daily_counts.iloc[:i],
                daily_counts.iloc[i:j],
                daily_counts.iloc[j:],
            ]
            shares = [s.sum() / total for s in sizes]
            distance = sum(abs(s - t) for s, t in zip(shares, targets, strict=True))
            rows.append([days[i - 1], days[j - 1], *shares, distance])
    columns = ["train_end", "val_end", *PARTS, "distance"]
    return pd.DataFrame(rows, columns=columns).sort_values(
        "distance", ignore_index=True
    )
