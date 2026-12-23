"""Random payments shared by the leak tests."""

import numpy as np
import pandas as pd

RATES = pd.Series({"US Dollar": 1.0, "Euro": 0.8})


def make_payments(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Random payments with few accounts and minutes, so repeats and ties are common."""
    rng = np.random.default_rng(seed)
    minutes = np.sort(rng.integers(0, 4 * 24 * 6, n)) * 10
    bank, account = rng.integers(0, 3, (2, n)), rng.integers(0, 4, (2, n))
    currency = rng.choice(["US Dollar", "Euro"], n)
    df = pd.DataFrame(
        {
            "timestamp": pd.Timestamp("2022-09-01") + pd.to_timedelta(minutes, "min"),
            "from_bank": bank[0].astype(str),
            "to_bank": bank[1].astype(str),
            "from_account": account[0].astype(str),
            "to_account": account[1].astype(str),
            "amount_paid": rng.integers(1, 100_000, n) / 100,
            "payment_currency": currency,
            "receiving_currency": currency,
            "payment_format": rng.choice(["ACH", "Cheque", "Wire"], n),
            "is_laundering": rng.integers(0, 2, n),
        }
    )
    return add_keys(df)


def add_keys(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        sender=df["from_bank"] + "_" + df["from_account"],
        receiver=df["to_bank"] + "_" + df["to_account"],
    )


def scramble(df: pd.DataFrame, rows: pd.Series, seed: int = 9) -> pd.DataFrame:
    """Replace everything except the timestamp on the chosen rows."""
    other = make_payments(len(df), seed).drop(columns="timestamp")
    changed = df.copy()
    changed.loc[rows, other.columns] = other.loc[rows]
    return changed


def rename_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Give every bank and account a new ID, keeping who paid whom."""
    renamed = df.copy()
    for column in ("from_bank", "to_bank"):
        renamed[column] = df[column].map({"0": "77", "1": "5", "2": "901"})
    for column in ("from_account", "to_account"):
        renamed[column] = df[column].map({"0": "Z", "1": "Q", "2": "M", "3": "A"})
    return add_keys(renamed)
