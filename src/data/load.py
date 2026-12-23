"""Load the transactions file and remove its known traps."""

from pathlib import Path

import pandas as pd

# The CSV has two columns both named "Account", so names are set by position.
COLUMNS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]
NUMERIC = {
    "amount_received": "float64",
    "amount_paid": "float64",
    "is_laundering": "int8",
}
# Bank IDs stay as text: read as numbers, "010" and "0010" would become the same bank.
DTYPES = {c: NUMERIC.get(c, "string") for c in COLUMNS}


def read_transactions(source, header: int | None = 0) -> pd.DataFrame:
    """Read transactions with clear column names, keeping the file's row order."""
    df = pd.read_csv(source, header=header, names=COLUMNS, dtype=DTYPES)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    return df


def add_account_keys(df: pd.DataFrame) -> pd.DataFrame:
    """An account ID can exist at two banks, so an account is bank + ID."""
    return df.assign(
        sender=df["from_bank"] + "_" + df["from_account"],
        receiver=df["to_bank"] + "_" + df["to_account"],
    )


def keep_main_period(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    day = df["timestamp"].dt.normalize()
    first = pd.Timestamp(cfg["main_period"]["first_day"])
    last = pd.Timestamp(cfg["main_period"]["last_day"])
    return df[day.between(first, last)]


def sort_without_file_order(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Sort by time, with rows in the same minute in random order.

    Laundering rows sit near the top of each day in the CSV. Sorting by time
    alone would keep that order within each minute, which gives away the label.
    """
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled.sort_values("timestamp", kind="stable").reset_index(drop=True)


def load_transactions(cfg: dict, root: Path) -> pd.DataFrame:
    """Transactions ready for modelling: main period only, file order removed."""
    df = read_transactions(root / cfg["paths"]["transactions"])
    df = add_account_keys(keep_main_period(df, cfg))
    return sort_without_file_order(df, cfg["seed"])


def load_development(cfg: dict, root: Path) -> pd.DataFrame:
    """Training and validation days only. Use this for every modelling choice."""
    df = load_transactions(cfg, root)
    return drop_test_days(df, cfg)


def drop_test_days(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    test_start = pd.Timestamp(cfg["split"]["val_end"]) + pd.Timedelta(days=1)
    return df[df["timestamp"] < test_start].reset_index(drop=True)
