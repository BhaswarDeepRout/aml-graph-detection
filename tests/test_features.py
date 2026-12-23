"""Prove that features use only the payment itself and strictly earlier minutes."""

import pandas as pd
import pytest

from src.features.build import build_features, feature_names
from tests.helpers import RATES, make_payments, rename_ids, scramble

WINDOWS = [1, 24, 48]


def features(df: pd.DataFrame) -> pd.DataFrame:
    result = build_features(df, RATES, WINDOWS)
    # Compare categories as text, as the list of known categories may differ.
    return result.astype({c: str for c in result.select_dtypes("category")})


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
    pd.testing.assert_frame_equal(
        features(df), features(rename_ids(df)), check_exact=True
    )


def test_feature_list_has_no_forbidden_columns():
    names = feature_names(WINDOWS, graph=True)
    assert list(features(make_payments()).columns) == names
    words = ("bank_id", "account", "launder", "pattern", "date", "day", "timestamp")
    assert not [n for n in names if any(word in n for word in words)]
