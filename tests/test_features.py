"""Prove that features use only the payment itself and strictly earlier minutes."""

import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features, feature_names

WINDOWS = [1, 24, 48]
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


def features(df: pd.DataFrame) -> pd.DataFrame:
    result = build_features(df, RATES, WINDOWS)
    # Compare categories as text, as the list of known categories may differ.
    return result.astype({c: str for c in result.select_dtypes("category")})


def scramble(df: pd.DataFrame, rows: pd.Series, seed: int = 9) -> pd.DataFrame:
    """Replace everything except the timestamp on the chosen rows."""
    other = make_payments(len(df), seed).drop(columns="timestamp")
    changed = df.copy()
    changed.loc[rows, other.columns] = other.loc[rows]
    return changed


def slow_features(df: pd.DataFrame, i: int, hours: int) -> dict:
    """The same definitions, written as plain filters."""
    dollars = df["amount_paid"] / df["payment_currency"].map(RATES)
    df = df.assign(usd=(dollars * 100).round() / 100)
    row = df.loc[i]
    start = row["timestamp"] - pd.Timedelta(hours=hours)
    past = df[(df["timestamp"] >= start) & (df["timestamp"] < row["timestamp"])]
    past = past[past["sender"] != past["receiver"]]
    usd = past["usd"]
    s, r = row["sender"], row["receiver"]
    same = past["payment_format"] == row["payment_format"]
    s_sent, s_got = past["sender"] == s, past["receiver"] == s
    r_sent, r_got = past["sender"] == r, past["receiver"] == r
    return {
        "sender_sent_count": s_sent.sum(),
        "sender_sent_usd": usd[s_sent].sum(),
        "sender_payees": past[s_sent]["receiver"].nunique(),
        "sender_payees_same_format": past[s_sent & same]["receiver"].nunique(),
        "sender_received_count": s_got.sum(),
        "sender_received_usd": usd[s_got].sum(),
        "sender_payers": past[s_got]["sender"].nunique(),
        "receiver_received_count": r_got.sum(),
        "receiver_received_usd": usd[r_got].sum(),
        "receiver_payers": past[r_got]["sender"].nunique(),
        "receiver_payers_same_format": past[r_got & same]["sender"].nunique(),
        "receiver_sent_count": r_sent.sum(),
        "receiver_sent_usd": usd[r_sent].sum(),
        "receiver_payees": past[r_sent]["receiver"].nunique(),
        "pair_count": (s_sent & r_got).sum(),
        "reverse_pair_count": (r_sent & s_got).sum(),
    }


@pytest.mark.parametrize("hours", WINDOWS)
def test_matches_slow_version(hours):
    df = make_payments(300)
    fast = features(df)
    for i in df.index:
        for name, expected in slow_features(df, i, hours).items():
            assert fast.loc[i, f"{name}_{hours}h"] == pytest.approx(expected), name


@pytest.mark.parametrize("seed", range(3))
def test_changing_future_rows_changes_nothing(seed):
    df = make_payments(seed=seed)
    now = df["timestamp"].iloc[300]
    future = df["timestamp"] > now
    before, after = features(df), features(scramble(df, future))
    pd.testing.assert_frame_equal(before[~future], after[~future], check_exact=True)
    assert not before[future].equals(after[future])  # the change was real


def test_removing_future_rows_changes_nothing():
    df = make_payments()
    past = df["timestamp"] <= df["timestamp"].iloc[300]
    pd.testing.assert_frame_equal(
        features(df)[past], features(df[past]), check_exact=True
    )


def test_changing_other_rows_in_the_same_minute_changes_nothing():
    df = make_payments()
    before = features(df)
    checked = 0
    for i in range(0, len(df), 10):
        others = (df["timestamp"] == df.loc[i, "timestamp"]) & (df.index != i)
        if not others.any():
            continue
        after = features(scramble(df, others))
        pd.testing.assert_series_equal(before.loc[i], after.loc[i], check_exact=True)
        checked += 1
    assert checked > 10


def test_row_order_does_not_matter():
    df = make_payments()
    mixed = features(df.sample(frac=1, random_state=3)).sort_index()
    pd.testing.assert_frame_equal(features(df), mixed, check_exact=True)


def test_labels_are_not_used():
    df = make_payments()
    flipped = df.assign(is_laundering=1 - df["is_laundering"], pattern="cycle")
    pd.testing.assert_frame_equal(features(df), features(flipped), check_exact=True)
    pd.testing.assert_frame_equal(
        features(df), features(df.drop(columns="is_laundering")), check_exact=True
    )


def test_ids_are_not_used():
    """Renaming every bank and account must leave all features unchanged."""
    df = make_payments()
    renamed = df.copy()
    for column in ("from_bank", "to_bank"):
        renamed[column] = df[column].map({"0": "77", "1": "5", "2": "901"})
    for column in ("from_account", "to_account"):
        renamed[column] = df[column].map({"0": "Z", "1": "Q", "2": "M", "3": "A"})
    pd.testing.assert_frame_equal(
        features(df), features(add_keys(renamed)), check_exact=True
    )


def test_feature_list_has_no_forbidden_columns():
    names = feature_names(WINDOWS, graph=True)
    assert list(features(make_payments()).columns) == names
    words = ("bank_id", "account", "launder", "pattern", "date", "day", "timestamp")
    assert not [n for n in names if any(word in n for word in words)]
