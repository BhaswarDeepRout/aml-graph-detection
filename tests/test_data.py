"""Data checks on a tiny made-up fixture, so the real dataset is not needed."""

import io

import pandas as pd
import pytest

from src.baselines.rules import flag_ach, flag_ach_same_currency, rule_metrics
from src.data.currency import fit_usd_rates, to_usd
from src.data.load import (
    add_account_keys,
    drop_test_days,
    keep_main_period,
    read_transactions,
    sort_without_file_order,
)
from src.data.patterns import parse_patterns, tag_patterns
from src.data.split import assign_split, candidate_splits

HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
)
LAUNDERING = "2022/09/02 10:00,010,A1,0010,B1,50.00,US Dollar,50.00,US Dollar,ACH,1"
ROWS = [
    LAUNDERING,
    "2022/09/01 09:00,010,A1,010,A1,100.00,US Dollar,80.00,Euro,ACH,0",
    "2022/09/06 23:59,020,A1,030,C1,10.00,Euro,10.00,Euro,Cheque,0",
    "2022/09/07 00:00,020,A1,030,C1,10.00,Euro,10.00,Euro,ACH,0",
    "2022/09/09 00:00,020,A1,030,C1,10.00,Euro,10.00,Euro,Cash,1",
    "2022/09/10 23:59,020,A1,030,C1,10.00,Euro,10.00,Euro,Cash,0",
    "2022/09/11 00:00,020,A1,030,C1,10.00,Euro,10.00,Euro,ACH,1",
]
CFG = {
    "main_period": {"first_day": "2022-09-01", "last_day": "2022-09-10"},
    "split": {"train_end": "2022-09-06", "val_end": "2022-09-08"},
}


@pytest.fixture
def raw():
    return read_transactions(io.StringIO(HEADER + "\n".join(ROWS)))


def test_accounts_are_named_and_bank_zeros_kept(raw):
    keyed = add_account_keys(raw)
    assert keyed.loc[0, "sender"] == "010_A1"
    assert keyed.loc[0, "receiver"] == "0010_B1"
    # The same ID at another bank is a different account.
    assert keyed.loc[2, "sender"] == "020_A1"


def test_main_period_keeps_last_minute_and_drops_next_day(raw):
    kept = keep_main_period(raw, CFG)["timestamp"]
    assert kept.max() == pd.Timestamp("2022-09-10 23:59")
    assert len(kept) == len(raw) - 1


def test_split_changes_at_midnight(raw):
    main = keep_main_period(raw, CFG)
    parts = assign_split(main["timestamp"], CFG).tolist()
    assert parts == ["train", "train", "train", "val", "test", "test"]


def test_development_data_has_no_test_days(raw):
    development = drop_test_days(keep_main_period(raw, CFG), CFG)
    assert development["timestamp"].max() == pd.Timestamp("2022-09-07 00:00")
    assert "test" not in assign_split(development["timestamp"], CFG).tolist()


def test_sort_is_by_time_and_removes_file_order():
    # 1,000 rows in one minute with all laundering first, plus one earlier row.
    minute = pd.Timestamp("2022-09-01 10:00")
    df = pd.DataFrame({"timestamp": minute, "is_laundering": [1] * 100 + [0] * 900})
    early = pd.DataFrame(
        {"timestamp": [pd.Timestamp("2022-09-01")], "is_laundering": 0}
    )
    df = pd.concat([df, early], ignore_index=True)

    result = sort_without_file_order(df, seed=1)
    assert result["timestamp"].is_monotonic_increasing
    assert result["is_laundering"].sum() == 100
    # About 10 of the first 100 rows should be laundering, not all 100.
    assert result["is_laundering"].head(100).sum() < 30
    pd.testing.assert_frame_equal(result, sort_without_file_order(df, seed=1))


def test_patterns_are_parsed_and_tagged(raw, tmp_path):
    path = tmp_path / "patterns.txt"
    path.write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out\n"
        f"{LAUNDERING}\n"
        "END LAUNDERING ATTEMPT - FAN-OUT\n\n"
    )
    tagged = tag_patterns(raw, parse_patterns(path))
    assert len(tagged) == len(raw)
    assert tagged["pattern"].notna().tolist() == [True] + [False] * 6
    assert tagged.loc[0, "pattern"] == "fan-out"


def test_usd_rates():
    raw = read_transactions(io.StringIO(HEADER + "\n".join(ROWS)))
    rates = fit_usd_rates(raw)
    assert rates["Euro"] == pytest.approx(0.8)
    usd = to_usd(pd.Series([8.0, 5.0]), pd.Series(["Euro", "US Dollar"]), rates)
    assert usd.tolist() == pytest.approx([10.0, 5.0])
    with pytest.raises(ValueError, match="Yen"):
        to_usd(pd.Series([1.0]), pd.Series(["Yen"]), rates)


def test_rules_and_metrics(raw):
    assert flag_ach(raw).tolist() == [1, 1, 0, 1, 0, 0, 1]
    assert flag_ach_same_currency(raw).tolist() == [1, 0, 0, 1, 0, 0, 1]
    result = rule_metrics(raw, flag_ach(raw))
    assert (result["alerts"], result["caught"], result["laundering"]) == (4, 2, 3)
    assert result["precision"] == pytest.approx(1 / 2)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(4 / 7)


def test_candidate_splits_puts_closest_first():
    counts = pd.Series([30, 30, 20, 20], index=pd.date_range("2022-09-01", periods=4))
    best = candidate_splits(counts, [0.6, 0.2, 0.2]).iloc[0]
    assert (best["train"], best["val"], best["test"]) == (0.6, 0.2, 0.2)
    assert best["train_end"] == pd.Timestamp("2022-09-02")
