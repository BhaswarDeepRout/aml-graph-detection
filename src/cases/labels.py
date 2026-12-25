"""Look up the simulator's label of every payment the demo shows.

Usage: python -m src.cases.labels

cases.json only counts labels. The site also marks which payments were labelled, once a
visitor has decided, and draws all cases in rank order. Both are in files of their own,
so cases.json stays as it was.
"""

import json

import numpy as np
import pandas as pd

from src.baselines.models import between
from src.cases.build import amount
from src.cases.select import find_alerts, link, rank_cases
from src.config import ROOT, load_config
from src.final.models import FINAL
from src.final.results import score_path
from src.final.score import load_until


def key(p) -> tuple:
    return p["time"], p["from"], p["to"], p["paid"], p["received"], p["format"]


def leading_with_laundering(cases: pd.DataFrame) -> int:
    """How many of the highest-ranked cases hold laundering before the first without."""
    clean = np.flatnonzero(cases["laundering"].to_numpy() == 0)
    return int(clean[0]) if len(clean) else len(cases)


def labelled(shown: list[dict], known: dict) -> list[str]:
    """IDs of the payments labelled as laundering."""
    found = []
    for p in shown:
        labels = known[key(p)]
        if len(labels) != 1:
            raise SystemExit(f"Same payment with different labels: {p}")
        if 1 in labels:
            found.append(p["id"])
    return found


def main() -> None:
    cfg = load_config("cases")
    folder = ROOT / cfg["demo"]
    data = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    df, facts = load_until(pd.Timestamp(data["days"][1]))
    df["is_laundering"] = facts["is_laundering"].to_numpy()

    # The ranking again, only to count the leading cases.
    scored = df[between(df, data["days"])].reset_index(drop=True)
    saved = ROOT / load_config("final")["test"]["scores"] / "run_1"
    scored["score"] = np.load(score_path(saved, FINAL, cfg["seed_of_model"]))
    alerts = find_alerts(scored, cfg["alerts_per_day"])
    cases = rank_cases(alerts.assign(case=link(alerts)))
    if (len(cases), int((cases["laundering"] == 0).sum())) != (
        data["overview"]["cases"],
        data["overview"]["cases_false"],
    ):
        raise SystemExit("These are not the cases in cases.json")

    everything = data["cases"] + data["missed"]
    accounts = {
        p[end] for c in everything for p in c["payments"] for end in ("from", "to")
    }
    near = df[df["sender"].isin(accounts) & df["receiver"].isin(accounts)]
    known = {}
    for row in near.itertuples():
        payment = {
            "time": f"{row.timestamp:%Y-%m-%d %H:%M}",
            "from": row.sender,
            "to": row.receiver,
            "paid": amount(row.amount_paid, row.payment_currency),
            "received": amount(row.amount_received, row.receiving_currency),
            "format": row.payment_format,
        }
        known.setdefault(key(payment), set()).add(row.is_laundering)
    result = {
        "note": data["note"],
        "leading_cases_with_laundering": leading_with_laundering(cases),
        "laundering": {c["id"]: labelled(c["payments"], known) for c in everything},
    }
    for case in data["cases"]:
        flagged = {p["id"] for p in case["payments"] if p["role"] == "flagged"}
        count = len(flagged & set(result["laundering"][case["id"]]))
        if count != case["outcome"]["laundering"]:
            raise SystemExit(f"{case['id']}: the labels do not match cases.json")
    ranking = {
        "note": data["note"],
        "about": "One digit per case, highest rank first: 1 holds labelled laundering.",
        "cases": "".join("1" if n else "0" for n in cases["laundering"]),
    }
    text = json.dumps(ranking, indent=1)
    (folder / "ranking.json").write_text(text + "\n", encoding="utf-8")
    text = json.dumps(result, indent=1, ensure_ascii=False)
    (folder / "labels.json").write_text(text + "\n", encoding="utf-8")
    print(f"First {result['leading_cases_with_laundering']} cases all hold laundering")


if __name__ == "__main__":
    main()
