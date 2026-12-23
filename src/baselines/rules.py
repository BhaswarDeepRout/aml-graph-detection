"""Baselines that need no learning. Each returns 1 for "flag" and 0 for "ignore"."""

import pandas as pd


def flag_ach(df: pd.DataFrame) -> pd.Series:
    """Flag every ACH payment."""
    return (df["payment_format"] == "ACH").astype("int8")


def flag_ach_same_currency(df: pd.DataFrame) -> pd.Series:
    """Flag ACH payments that do not convert between currencies."""
    same = df["payment_currency"] == df["receiving_currency"]
    return (flag_ach(df).astype(bool) & same).astype("int8")


def rule_metrics(df: pd.DataFrame, flagged: pd.Series) -> dict:
    """Precision, recall and F1 on the laundering class, plus the alert workload."""
    alerts = int(flagged.sum())
    laundering = int(df["is_laundering"].sum())
    caught = int(df.loc[flagged == 1, "is_laundering"].sum())
    precision = caught / alerts if alerts else 0.0
    recall = caught / laundering if laundering else 0.0
    f1 = 2 * precision * recall / (precision + recall) if caught else 0.0
    return {
        "alerts": alerts,
        "caught": caught,
        "laundering": laundering,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "lift": precision / (laundering / len(df)) if laundering else 0.0,
        "alerts_per_day": alerts / df["timestamp"].dt.normalize().nunique(),
    }
