"""Build the demo's cases from the saved scores. This never scores or trains anything.

Usage: python -m src.cases.build --rehearsal   7-8 September, not for the demo
       python -m src.cases.build               9-10 September, the test days

The rule was written first: reports/case_rule.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory

from src.baselines.models import between
from src.cases.graph import draw
from src.cases.reasons import contributions, explain
from src.cases.select import (
    choose_cases,
    choose_missed,
    context,
    find_alerts,
    link,
    rank_cases,
)
from src.config import ROOT, load_config
from src.data.currency import fit_usd_rates, to_usd
from src.features.build import build_features
from src.final.models import FINAL
from src.final.results import score_path
from src.final.score import load_until

SYNTHETIC = (
    "All accounts and payments are synthetic: a simulator made them. "
    "No real people, banks or accounts are involved."
)


def load(days, folder: Path, seed: int, hours: int):
    """Recent payments, the scored ones with their saved scores, and their features."""
    df, _ = load_until(days[1])
    base = load_config("baselines")
    rates = fit_usd_rates(df[between(df, base["folds"]["A"]["train"])])
    X = build_features(df, rates, base["windows"])
    df["usd"] = to_usd(df["amount_paid"], df["payment_currency"], rates)
    df = df.drop(columns="is_laundering")
    facts = pd.read_parquet(folder / "payments.parquet")
    scored = df[between(df, days)]
    if not np.array_equal(scored["timestamp"], facts["timestamp"]):
        raise SystemExit("The saved scores belong to other payments")
    extra = {c: facts[c].to_numpy() for c in ("is_laundering", "pattern", "group")}
    extra["score"] = np.load(score_path(folder, FINAL, seed))
    # Older payments were needed for the features, but no case shows them.
    start = pd.Timestamp(days[0]) - pd.Timedelta(hours=hours)
    recent = df[df["timestamp"] >= start]
    return recent, scored.assign(**extra), X.loc[scored.index]


def amount(value: float, currency: str) -> str:
    """1234.5 -> "1,234.50 Euro". Bitcoin keeps its six decimals."""
    return f"{value:,.{6 if currency == 'Bitcoin' else 2}f} {currency}"


def account(key: str) -> dict:
    bank, number = key.split("_")
    return {"id": key, "bank": bank, "account": number}


def payment_rows(focus: pd.DataFrame, other: pd.DataFrame, role: str) -> list[dict]:
    rows = pd.concat([focus.assign(role=role), other.assign(role="context")])
    rows = rows.sort_values("timestamp", kind="stable")
    return [
        {
            "id": f"P{i}",
            "role": row.role,
            "time": f"{row.timestamp:%Y-%m-%d %H:%M}",
            "from": row.sender,
            "to": row.receiver,
            "paid": amount(row.amount_paid, row.payment_currency),
            "received": amount(row.amount_received, row.receiving_currency),
            "usd": round(row.usd, 2),
            "format": row.payment_format,
            **({"day_rank": int(row.day_rank)} if row.role != "context" else {}),
        }
        for i, row in enumerate(rows.itertuples(), 1)
    ]


def describe(df, focus: pd.DataFrame, X, shap, up: int, down: int, cfg, role) -> dict:
    """Everything a case page shows, except its label."""
    other, left_out = context(df, focus, cfg["context_hours"], cfg["max_context"])
    keys = pd.concat([focus["sender"], focus["receiver"]]).value_counts()
    return {
        "first": f"{focus['timestamp'].min():%Y-%m-%d %H:%M}",
        "last": f"{focus['timestamp'].max():%Y-%m-%d %H:%M}",
        "total_usd": round(float(focus["usd"].sum()), 2),
        "accounts": [account(k) | {"payments": int(n)} for k, n in keys.items()],
        "payments": payment_rows(focus, other, role),
        "context_left_out": left_out,
        "reasons": explain(X.loc[focus.index], shap.loc[focus.index], up, down),
    }


def flagged_cases(df, alerts, cases, X, shap, cfg) -> list[dict]:
    chosen = choose_cases(cases, cfg["choose"])
    up, down = cfg["reasons_up"], cfg["reasons_down"]
    out = []
    for number, (case, why) in enumerate(chosen.items(), 1):
        focus = alerts[alerts["case"] == case]
        out.append(
            {
                "id": f"case_{number:02}",
                "shown_because": why,
                "priority": int(cases.loc[case, "priority"]),
                **describe(df, focus, X, shap, up, down, cfg, "flagged"),
                # Kept apart: never shown to the language model.
                "outcome": {
                    "flagged": len(focus),
                    "laundering": int(focus["is_laundering"].sum()),
                    "patterns": sorted(focus["pattern"].dropna().unique()),
                },
            }
        )
    return out


def missed_groups(df, missed, alerts, X, shap, cfg) -> list[dict]:
    """Here the reasons say what a missed payment lacked, next to the average alert."""
    shap = shap - shap.loc[alerts.index].mean()
    out = []
    groups = choose_missed(missed, cfg["missed"], cfg["choose"]["random_seed"])
    for kind, members in groups.items():
        for member in members:
            in_group = missed["group"] == member
            focus = missed[in_group] if kind == "listed" else missed.loc[[member]]
            found = int((alerts["group"] == member).sum()) if kind == "listed" else 0
            pattern = focus["pattern"].iloc[0] if kind == "listed" else None
            out.append(
                {
                    "id": f"missed_{len(out) + 1:02}",
                    "kind": kind,
                    "pattern": pattern,
                    "found_in_same_scheme": found,
                    **describe(df, focus, X, shap, 0, cfg["reasons_up"], cfg, "missed"),
                }
            )
    return out


def overview(scored, alerts, cases, missed) -> dict:
    """The true mix, so nobody reads the chosen cases as the model's precision."""
    name = np.where(
        scored["pattern"].notna(),
        scored["pattern"].astype(object),
        np.where(scored["payment_format"] == "ACH", "none, ACH", "none, other formats"),
    )
    names = pd.Series(name, index=scored.index)
    laundering = scored[scored["is_laundering"] == 1]
    return {
        "payments": len(scored),
        "alerts": len(alerts),
        "alerts_laundering": int(alerts["is_laundering"].sum()),
        "cases": len(cases),
        "cases_with_laundering": int((cases["laundering"] > 0).sum()),
        "cases_false": int((cases["laundering"] == 0).sum()),
        "largest_case": int(cases["alerts"].max()),
        "laundering": len(laundering),
        "missed": len(missed),
        "by_pattern": {
            p: {"laundering": int(n), "missed": int((names[missed.index] == p).sum())}
            for p, n in names[laundering.index].value_counts().sort_index().items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehearsal", action="store_true")
    rehearsal = parser.parse_args().rehearsal
    cfg, final = load_config("cases"), load_config("final")
    seed = cfg["seed_of_model"]
    if rehearsal:
        days, folder = final["rehearsal_days"], ROOT / final["rehearsal"]["scores"]
        target = ROOT / cfg["work"] / "rehearsal"
    else:
        days = load_config("baselines_frozen")["test_days"]
        folder = ROOT / final["test"]["scores"] / "run_1"
        target = ROOT / cfg["demo"]
    # Loading is slow, so the result is kept until this function changes.
    cached = Memory(ROOT / cfg["work"] / "cache", verbose=0).cache(load)
    df, scored, X = cached(days, folder, seed, cfg["context_hours"])

    alerts = find_alerts(scored, cfg["alerts_per_day"])
    alerts = alerts.assign(case=link(alerts))
    cases = rank_cases(alerts)
    is_missed = (scored["is_laundering"] == 1) & ~scored.index.isin(alerts.index)
    # Ranks among all payments of the day, also for the missed ones.
    missed = find_alerts(scored, len(scored))[is_missed]
    rows = alerts.index.union(missed.index)
    shap = contributions(X.loc[rows], seed, scored.loc[rows, "score"].to_numpy())

    result = {
        "note": SYNTHETIC,
        "days": [str(d) for d in days],
        "model": f"{FINAL}, seed {seed}",
        "overview": overview(scored, alerts, cases, missed),
        "cases": flagged_cases(df, alerts, cases, X, shap, cfg),
        "missed": missed_groups(df, missed, alerts, X, shap, cfg),
    }
    (target / "graphs").mkdir(parents=True, exist_ok=True)
    for case in result["cases"] + result["missed"]:
        draw(case, target / "graphs" / f"{case['id']}.svg")
    text = json.dumps(result, indent=1, ensure_ascii=False)
    (target / "cases.json").write_text(text + "\n", encoding="utf-8")
    print(
        f"Wrote {len(result['cases'])} cases and {len(result['missed'])} missed groups"
    )


if __name__ == "__main__":
    main()
