"""Build features for the training and validation days and store them.

Usage: python -m src.features.make
"""

import pandas as pd

from src.config import ROOT, load_config
from src.data.currency import fit_usd_rates
from src.data.load import load_development
from src.data.patterns import parse_patterns, tag_patterns
from src.features.build import build_features


def load_payments(cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Development payments and exchange rates. Also stores the scoring facts."""
    data_cfg = load_config("data")
    df = load_development(data_cfg, ROOT)
    # Rates come from the first fold's training days, so no fold sees later ones.
    first_train_end = pd.Timestamp(cfg["folds"]["A"]["train"][1])
    rates = fit_usd_rates(df[df["timestamp"].dt.normalize() <= first_train_end])

    # Labels and pattern tags live in their own file, away from the features.
    rows = tag_patterns(df, parse_patterns(ROOT / data_cfg["paths"]["patterns"]))
    columns = ["timestamp", "payment_format", "is_laundering", "pattern"]
    rows[columns].to_parquet(ROOT / cfg["rows"])
    print(f"{len(df):,} payments, last one at {df['timestamp'].max()}")
    return df, rates


def main() -> None:
    cfg = load_config("baselines")
    df, rates = load_payments(cfg)
    build_features(df, rates, cfg["windows"]).to_parquet(ROOT / cfg["features"])


if __name__ == "__main__":
    main()
