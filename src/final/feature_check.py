"""Check that adding 9-10 September changes no input of a payment on 1-8 September.

Usage: python -m src.final.feature_check

It compares every baseline feature and every GINE input with the stored ones, which
were built without those days. It prints only pass or fail, and nothing about the
two days themselves. Labels are dropped as soon as the file is read.
"""

import numpy as np
import pandas as pd
import torch

from src.baselines.models import between
from src.config import ROOT, load_config
from src.data.currency import fit_usd_rates
from src.data.load import load_transactions
from src.features.build import build_features
from src.gnn.data import PaymentGraph, build_graph
from src.gnn.sampler import History

# Payments whose messages are compared one by one, spread over all eight days.
SAMPLED = 20_000


def same_features(new: pd.DataFrame, stored: pd.DataFrame) -> bool:
    """Exactly the same columns, categories and values in the stored rows.

    Reading a file can rename the type of a text column, so categories are compared
    by their words and order, which is what the models see.
    """
    if list(new.columns) != list(stored.columns) or len(new) < len(stored):
        return False
    for name in stored:
        a, b = new[name].iloc[: len(stored)], stored[name]
        if isinstance(b.dtype, pd.CategoricalDtype):
            if list(a.cat.categories) != list(b.cat.categories):
                return False
            a, b = a.cat.codes, b.cat.codes
        if a.dtype != b.dtype or not np.array_equal(a.to_numpy(), b.to_numpy()):
            return False
    return True


def same_messages(new: PaymentGraph, stored: PaymentGraph, cfg: dict) -> bool:
    """The same payment facts, and the same earlier payments for sampled payments."""
    n = len(stored.minute)
    for part in ("minute", "numeric", "categorical"):
        if not torch.equal(getattr(new, part)[:n], getattr(stored, part)):
            return False
    rng = np.random.default_rng(0)
    scored = torch.from_numpy(np.sort(rng.choice(n, min(SAMPLED, n), replace=False)))
    histories = [History(g, cfg["history_hours"]) for g in (new, stored)]
    for batch in scored.split(1000):
        a, b = (h.sample(batch, cfg["neighbours"], reverse=True) for h in histories)
        # Account numbers may differ, but they are only used to look payments up.
        for part in ("source", "target", "payment", "age", "sent", "ego"):
            if not torch.equal(getattr(a, part), getattr(b, part)):
                return False
    return True


def check() -> bool:
    base, cfg = load_config("baselines"), load_config("gnn_reverse")
    df = load_transactions(load_config("data"), ROOT).assign(is_laundering=0)
    last_validation_day = pd.Timestamp(base["folds"]["B"]["val"][1])
    if df["timestamp"].max() < last_validation_day + pd.Timedelta(days=1):
        return False  # nothing was added, so this would prove nothing
    rates = fit_usd_rates(df[between(df, base["folds"]["A"]["train"])])
    features = pd.read_parquet(ROOT / base["features"])
    if not same_features(build_features(df, rates, base["windows"]), features):
        return False
    stored = torch.load(ROOT / cfg["graph"])
    stored.pop("category_sizes")
    return same_messages(build_graph(df, rates), PaymentGraph(**stored), cfg)


def main() -> None:
    try:
        passed = check()
    except Exception as error:  # noqa: BLE001  a message could describe a test payment
        raise SystemExit(f"FAIL ({type(error).__name__})") from None
    if not passed:
        raise SystemExit("FAIL")
    print("PASS")


if __name__ == "__main__":
    main()
