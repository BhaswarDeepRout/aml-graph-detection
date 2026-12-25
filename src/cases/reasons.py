"""Say in plain English which facts raised or lowered a case's score.

LightGBM works out exact SHAP values itself (`pred_contrib`). They add up to the score
in log-odds. Values of the same fact over 1, 24 and 48 hours are added together.
"""

import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config
from src.final.models import FINAL, boosted_path, columns

# Facts that say more about how the simulator was set up than about laundering.
QUIRKS = set(load_config("baselines")["quirks"])
# "{n}" is a count and "{usd}" an amount. "{h}" is the window in hours.
HISTORY = {
    "sender_sent_count": "the sender had made {n} payments",
    "sender_sent_usd": "the sender had sent about {usd}",
    "receiver_received_count": "the receiver had been paid {n} times",
    "receiver_received_usd": "the receiver had taken in about {usd}",
    "sender_payees": "the sender had paid {n} different accounts",
    "receiver_payers": "the receiver had been paid by {n} different accounts",
    "sender_payees_same_format": "the sender had paid {n} different accounts "
    "in this payment format",
    "receiver_payers_same_format": "{n} different accounts had paid the receiver "
    "in this payment format",
    "sender_received_count": "the sender had been paid {n} times",
    "sender_received_usd": "the sender had taken in about {usd}",
    "sender_payers": "the sender had been paid by {n} different accounts",
    "receiver_sent_count": "the receiver had made {n} payments",
    "receiver_sent_usd": "the receiver had sent about {usd}",
    "receiver_payees": "the receiver had paid {n} different accounts",
    "pair_count": "the sender had paid this same receiver {n} times",
    "reverse_pair_count": "the receiver had paid this sender {n} times",
}

# "0 to 1 times" stays as it is.
ONE = {
    "times": "once",
    "payments": "1 payment",
    "different accounts": "1 account",
}


def family(feature: str) -> tuple[str, int | None]:
    """`pair_count_48h` -> ("pair_count", 48). Facts of the payment have no window."""
    name, _, window = feature.rpartition("_")
    return (name, int(window[:-1])) if name in HISTORY else (feature, None)


def contributions(X: pd.DataFrame, seed: int, saved: np.ndarray) -> pd.DataFrame:
    """SHAP values, one column per feature. They must add up to the saved scores."""
    model = lgb.Booster(model_file=boosted_path(FINAL, seed))
    names = columns(FINAL)
    values = model.predict(X[names], pred_contrib=True)
    if np.abs(values.sum(axis=1) - saved).max() > 1e-6:
        raise SystemExit("The SHAP values do not add up to the saved scores")
    return pd.DataFrame(values[:, :-1], columns=names, index=X.index)


def spread(values: pd.Series, money: bool) -> str:
    low, high = float(values.min()), float(values.max())
    write = (lambda v: f"${v:,.0f}") if money else (lambda v: f"{v:,.0f}")
    low, high = write(low), write(high)
    return low if low == high else f"{low} to {high}"


def yes_no(values: pd.Series, yes: str, no: str) -> str:
    share = values.astype(float).mean()
    if share in (0, 1):
        return yes if share else no
    return f"{yes} in some of the payments, but not in all"


def sentence(name: str, window: int | None, X: pd.DataFrame) -> str:
    """What the fact says for these payments. It states values, never a judgement."""
    if window:
        text, values = HISTORY[name], X[f"{name}_{window}h"]
        text = text.format(n=spread(values, False), usd=spread(values, True))
        text = text.replace("about $0", "$0") if text.endswith("$0") else text
        for plural, single in ONE.items():
            text = re.sub(rf"(?<!to )\b1 {plural}", single, text)
        hours = "hour" if window == 1 else f"{window} hours"
        return f"In the {hours} before, {text}"
    values = X[name]
    if name == "amount_usd":
        return f"The amount is about {spread(values, True)}"
    if name == "hour":
        return f"Sent between {values.min():02.0f}:00 and {values.max() + 1:02.0f}:00"
    if name == "is_conversion":
        return yes_no(
            values, "The currency was changed", "The currency was not changed"
        )
    if name == "is_self_transfer":
        return yes_no(
            values,
            "The money went from an account to itself",
            "The sender and the receiver are different accounts",
        )
    if name == "is_same_bank":
        return yes_no(
            values, "Both accounts are at one bank", "The banks are different"
        )
    kinds = " or ".join(sorted(values.astype(str).unique()))
    words = {
        "payment_format": f"The payment format is {kinds}",
        "payment_currency": f"Paid in {kinds}",
        "receiving_currency": f"Received in {kinds}",
    }
    return words[name]


def explain(X: pd.DataFrame, shap: pd.DataFrame, up: int, down: int) -> list[dict]:
    """The facts that moved the score most, averaged over the payments given."""
    mean = shap.mean()
    parts = pd.DataFrame([family(f) for f in mean.index], columns=["name", "window"])
    parts["value"] = mean.to_numpy()
    total = parts.groupby("name")["value"].sum().sort_values()
    chosen = [n for n in total.index[::-1][:up] if total[n] > 0]
    chosen += [n for n in total.index[:down] if total[n] < 0]
    reasons = []
    for name in chosen:
        rows = parts[parts["name"] == name]
        # Describe the window that did most of the work, in the same direction.
        window = rows.loc[(rows["value"] * np.sign(total[name])).idxmax(), "window"]
        window = None if pd.isna(window) else int(window)
        reasons.append(
            {
                "fact": name,
                "text": sentence(name, window, X),
                "effect": round(float(total[name]), 3),
                "simulator_quirk": name in QUIRKS,
            }
        )
    return reasons
