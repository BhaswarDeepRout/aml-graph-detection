"""Choosing and linking cases, the reasons in plain English, and the fact check."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cases import check, select, summarise
from src.cases.reasons import HISTORY, explain, family, sentence
from src.config import ROOT, load_config
from src.features.build import ACTIVITY, GRAPH

CHOOSE = {"top": 1, "random": 1, "false_alarms": 1, "random_seed": 0}


def alerts_from(pairs, scores=None, laundering=None):
    n = len(pairs)
    return pd.DataFrame(
        {
            "sender": [a for a, _ in pairs],
            "receiver": [b for _, b in pairs],
            "score": scores or [float(n - i) for i in range(n)],
            "is_laundering": laundering or [0] * n,
        }
    )


def test_alerts_are_the_highest_scores_of_each_day():
    times = pd.to_datetime(["2022-09-09"] * 3 + ["2022-09-10"] * 3)
    payments = pd.DataFrame({"timestamp": times, "score": [1.0, 3, 2, 9, 8, 7]})
    found = select.find_alerts(payments, 2)
    assert found.index.tolist() == [1, 2, 3, 4]
    assert found["day_rank"].tolist() == [1, 2, 1, 2]


def test_alerts_sharing_an_account_are_one_case():
    # a-b and c-b share b, c-d joins through c. x-y is alone.
    case = select.link(alerts_from([("a", "b"), ("c", "b"), ("x", "y"), ("c", "d")]))
    assert case[0] == case[1] == case[3] != case[2]


def test_choice_repeats_and_uses_labels_only_for_the_false_alarms():
    pairs = [(f"a{i}", f"b{i}") for i in range(8)]
    labels = [1, 0, 1, 0, 1, 0, 1, 0]
    alerts = alerts_from(pairs, laundering=labels)
    alerts["case"] = select.link(alerts)
    cases = select.rank_cases(alerts)
    chosen = select.choose_cases(cases, CHOOSE)
    assert chosen.equals(select.choose_cases(cases, CHOOSE))
    assert chosen.index.is_unique and chosen.tolist() == [
        "top",
        "random",
        "false alarm",
    ]
    assert cases.loc[chosen.index[2], "laundering"] == 0
    # With other labels, the first two groups stay the same.
    other = cases.assign(laundering=1 - cases["laundering"])
    assert chosen.index[:2].equals(select.choose_cases(other, CHOOSE).index[:2])


def test_context_never_shows_later_payments_and_counts_what_is_left_out():
    start = pd.Timestamp("2022-09-09 12:00")
    hours = [-50, -40, -30, -1, 0, 1]
    df = pd.DataFrame(
        {
            "timestamp": [start + pd.Timedelta(hours=h) for h in hours],
            "sender": ["a", "a", "b", "a", "a", "a"],
            "receiver": ["z", "z", "a", "y", "b", "z"],
        }
    )
    other, left = select.context(df, df.loc[[4]], hours=48, most=2)
    # Row 2 is between the case's own accounts, so it is kept before newer ones.
    assert other.index.tolist() == [2, 3] and left == 1


def test_every_history_feature_has_a_sentence():
    assert set(HISTORY) == set(ACTIVITY + GRAPH)
    assert family("pair_count_48h") == ("pair_count", 48)
    assert family("payment_format") == ("payment_format", None)


def test_reasons_add_up_windows_and_state_the_values():
    X = pd.DataFrame({f"sender_payees_{w}h": [2.0, 5.0] for w in (1, 24)})
    X["amount_usd"] = [10.0, 10.0]
    shap = pd.DataFrame(
        {
            "sender_payees_1h": [0.1, 0.1],
            "sender_payees_24h": [0.4, 0.6],
            "amount_usd": [-0.2, -0.4],
        }
    )
    up, down = explain(X, shap, up=5, down=2)
    assert up["effect"] == pytest.approx(0.6) and down["effect"] == pytest.approx(-0.3)
    assert up["text"] == (
        "In the 24 hours before, the sender had paid 2 to 5 different accounts"
    )
    assert down["text"] == "The amount is about $10"
    zero = pd.DataFrame({"sender_sent_usd_1h": [0.0]})
    assert sentence("sender_sent_usd", 1, zero).endswith("the sender had sent $0")
    pairs = pd.DataFrame({"pair_count_1h": [1.0, 0.0]})
    assert sentence("pair_count", 1, pairs).endswith("receiver 0 to 1 times")
    assert sentence("pair_count", 1, pairs[:1]).endswith("receiver once")
    payers = pd.DataFrame({"receiver_payers_same_format_1h": [1.0]})
    text = sentence("receiver_payers_same_format", 1, payers)
    assert text.startswith("In the hour before, 1 account had paid the receiver")


CASE = {
    "id": "case_01",
    "shown_because": "false alarm",
    "first": "2022-09-09 14:05",
    "last": "2022-09-09 15:10",
    "total_usd": 3500.4,
    "accounts": [
        {"id": "010_8000EBD30", "bank": "010", "account": "8000EBD30", "payments": 2},
        {"id": "020_80AA11220", "bank": "020", "account": "80AA11220", "payments": 1},
        {"id": "030_812345670", "bank": "030", "account": "812345670", "payments": 1},
    ],
    "payments": [
        {
            "role": "flagged",
            "time": "2022-09-09 14:05",
            "from": "010_8000EBD30",
            "to": "020_80AA11220",
            "paid": "1,250.50 Euro",
            "received": "1,250.50 Euro",
            "format": "ACH",
        },
        {
            "role": "flagged",
            "time": "2022-09-09 15:10",
            "from": "010_8000EBD30",
            "to": "030_812345670",
            "paid": "2,000.00 US Dollar",
            "received": "2,000.00 US Dollar",
            "format": "ACH",
        },
        {
            "role": "context",
            "time": "2022-09-08 09:00",
            "from": "040_899999990",
            "to": "010_8000EBD30",
            "paid": "77.00 Euro",
            "received": "77.00 Euro",
            "format": "Cheque",
        },
    ],
    "reasons": [
        {
            "text": "In the 48 hours before, the sender had paid 14 different accounts",
            "effect": 1.0,
        }
    ],
    "outcome": {"laundering": 0, "patterns": ["secret pattern"]},
}
GOOD = (
    "Two payments were flagged for review. On 2022-09-09 at 14:05, money went from "
    "account 8000EBD30 (bank 010) to account 80AA11220 (bank 020): 1,250.50 Euro. At "
    "15:10 the same sender paid 2,000.00 US Dollar to account 812345670 (bank 030). "
    "The total is about $3,500. In the 48 hours before, the sender had paid 14 "
    "different accounts. A person could check who owns the three accounts."
)


def test_a_true_summary_passes():
    assert check.problems(GOOD, CASE, 120) == []


@pytest.mark.parametrize(
    ("old", "new", "what"),
    [
        ("80AA11220", "80AA11221", "account"),
        ("8000EBD30 (bank 010)", "8000EBD30 (bank 020)", "wrong bank"),
        ("1,250.50 Euro", "1,250.51 Euro", "amount"),
        ("1,250.50 Euro", "1,250.50 US Dollar", "amount"),
        ("1,250.50 Euro", "1250.5 Yuan", "number"),
        ("$3,500", "$3,600", "amount"),
        ("2022-09-09", "2022-09-10", "2022-09-10 at 14:05"),
        ("2022-09-09", "9 September", "date"),
        ("14:05", "14:06", "time"),
        ("15:10", "Sunday", "weekday"),
        ("14 different", "15 different", "number"),
        ("14 different", "thirteen different", "number"),
        ("14 different", "14% of all", "number"),
        ("Two payments", "Nine payments", "number"),
        ("flagged for review", "found", "does not say"),
        ("who owns", "who is guilty among", "accusing"),
        ("money went", "laundered money went", "accusing"),
        ("the three", "the suspicious three", "accusing"),
    ],
)
def test_a_wrong_summary_is_rejected(old, new, what):
    assert old in GOOD
    assert any(what in p for p in check.problems(GOOD.replace(old, new), CASE, 120))


def test_payments_in_the_wrong_direction_are_rejected():
    text = "Flagged for review: from account 80AA11220 to account 8000EBD30."
    assert check.problems(text, CASE, 120) == [
        "no such payment: 80AA11220 to 8000EBD30"
    ]


def test_a_long_summary_is_rejected():
    assert check.problems(GOOD, CASE, 20) == ["longer than 20 words"]


def test_the_prompt_never_holds_the_label_or_why_the_case_is_shown():
    prompt = summarise.PROMPT.format(facts=summarise.write_facts(CASE))
    for secret in ("secret pattern", "false alarm", "case_01", "outcome"):
        assert secret not in prompt
    changed = CASE | {"outcome": {}, "shown_because": "top", "id": "case_09"}
    assert summarise.key_of(changed) == summarise.key_of(CASE)


def test_failed_drafts_are_logged_and_never_shown():
    key, cfg = summarise.key_of(CASE), {"attempts": 2, "max_words": 120}
    cases = {key: CASE}
    first = summarise.add_answers(cases, {}, {key: "They are guilty."}, cfg)
    assert first[key]["text"] is None and len(first[key]["rejected"]) == 1
    second = summarise.add_answers(cases, first, {key: GOOD}, cfg)
    assert second[key]["text"] == GOOD and len(second[key]["rejected"]) == 1
    # An accepted summary is never replaced, and two failures close the case.
    assert summarise.add_answers(cases, second, {key: "Other"}, cfg) == second
    failed = summarise.add_answers(cases, first, {key: "No."}, cfg)
    assert summarise.still_open(cases, failed, cfg["attempts"]) == {}


DEMO = ROOT / load_config("cases")["demo"]


@pytest.mark.skipif(not (DEMO / "cases.json").exists(), reason="demo data not built")
def test_the_committed_demo_data_is_complete_and_checked():
    cfg = load_config("cases")
    data = json.loads((DEMO / "cases.json").read_text(encoding="utf-8"))
    saved = summarise.read(DEMO / "summaries.json")
    assert "synthetic" in data["note"]
    assert len(data["cases"]) == sum(
        cfg["choose"][k] for k in ("top", "random", "false_alarms")
    )
    for case in data["cases"]:
        text = saved[summarise.key_of(case)]["text"]
        assert text is None or not check.problems(
            text, case, cfg["summary"]["max_words"]
        )
    for case in data["cases"] + data["missed"]:
        assert "Synthetic data" in (DEMO / f"graphs/{case['id']}.svg").read_text(
            "utf-8"
        )
        shown = {p["from"] for p in case["payments"]}
        shown |= {p["to"] for p in case["payments"]}
        assert {a["id"] for a in case["accounts"]} <= shown
    assert np.all([c["outcome"]["laundering"] == 0 for c in data["cases"][-6:]])
