"""Turn transactions into model features.

Allowed: facts about the payment itself, and activity in strictly earlier minutes.
Never used: account or bank IDs, labels, pattern tags, dates or file position.
IDs are only used to look up an account's own history.
"""

import numpy as np
import pandas as pd

from src.data.currency import to_usd
from src.features.windows import EventStream

PAYMENT = [
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "amount_usd",
    "is_conversion",
    "is_self_transfer",
    "is_same_bank",
    "hour",
]
CATEGORICAL = ["payment_format", "payment_currency", "receiving_currency"]
# What each account did by itself.
ACTIVITY = [
    "sender_sent_count",
    "sender_sent_usd",
    "receiver_received_count",
    "receiver_received_usd",
]
# What depends on who is connected to whom, or on money passing through an account.
GRAPH = [
    "sender_payees",
    "receiver_payers",
    "sender_payees_same_format",
    "receiver_payers_same_format",
    "sender_received_count",
    "sender_received_usd",
    "sender_payers",
    "receiver_sent_count",
    "receiver_sent_usd",
    "receiver_payees",
    "pair_count",
    "reverse_pair_count",
]


def feature_names(windows: list[int], graph: bool) -> list[str]:
    families = ACTIVITY + (GRAPH if graph else [])
    return PAYMENT + [f"{family}_{w}h" for family in families for w in windows]


def _number(*columns: pd.Series) -> list[np.ndarray]:
    """Give each distinct value one number, shared across the given columns."""
    codes, _ = pd.factorize(pd.concat(columns, ignore_index=True))
    return np.split(codes, len(columns))


def build_features(
    df: pd.DataFrame, rates: pd.Series, windows: list[int]
) -> pd.DataFrame:
    """Features for every row of df, in the same row order. Windows are in hours."""
    minute = df["timestamp"].to_numpy("datetime64[m]").astype("int64")
    sender, receiver = _number(df["sender"], df["receiver"])
    usd = to_usd(df["amount_paid"], df["payment_currency"], rates).to_numpy()
    cents = np.rint(usd * 100).astype("int64")
    is_self = sender == receiver

    out = {
        "payment_format": df["payment_format"].astype("category").array,
        "payment_currency": df["payment_currency"].astype("category").array,
        "receiving_currency": df["receiving_currency"].astype("category").array,
        "amount_usd": usd,
        "is_conversion": (df["payment_currency"] != df["receiving_currency"]).array,
        "is_self_transfer": is_self,
        "is_same_bank": (df["from_bank"] == df["to_bank"]).array,
        "hour": df["timestamp"].dt.hour.array,
    }

    # An account in one payment format, and a sender-receiver pair, each get a number.
    fmt, _ = pd.factorize(df["payment_format"])
    n_fmt, n_acc = fmt.max() + 1, max(sender.max(), receiver.max()) + 1
    pair, reverse = _number(
        pd.Series(sender * n_acc + receiver), pd.Series(receiver * n_acc + sender)
    )

    # Self-transfers move no money between accounts, so history ignores them.
    past = ~is_self
    m, s, r, c = minute[past], sender[past], receiver[past], cents[past]
    sent = EventStream(s, m, value=c, partner=r)
    received = EventStream(r, m, value=c, partner=s)
    sent_fmt = EventStream((sender * n_fmt + fmt)[past], m, partner=r)
    received_fmt = EventStream((receiver * n_fmt + fmt)[past], m, partner=s)
    pairs = EventStream(pair[past], m)

    lookups = {
        "sender_sent_count": (sent.count, sender),
        "sender_sent_usd": (sent.total, sender),
        "sender_payees": (sent.distinct, sender),
        "sender_received_count": (received.count, sender),
        "sender_received_usd": (received.total, sender),
        "sender_payers": (received.distinct, sender),
        "receiver_received_count": (received.count, receiver),
        "receiver_received_usd": (received.total, receiver),
        "receiver_payers": (received.distinct, receiver),
        "receiver_sent_count": (sent.count, receiver),
        "receiver_sent_usd": (sent.total, receiver),
        "receiver_payees": (sent.distinct, receiver),
        "sender_payees_same_format": (sent_fmt.distinct, sender * n_fmt + fmt),
        "receiver_payers_same_format": (received_fmt.distinct, receiver * n_fmt + fmt),
        "pair_count": (pairs.count, pair),
        "reverse_pair_count": (pairs.count, reverse),
    }
    for family, (lookup, entity) in lookups.items():
        for w in windows:
            value = lookup(entity, minute, w * 60)
            out[f"{family}_{w}h"] = value / 100 if family.endswith("usd") else value

    features = pd.DataFrame(out, index=df.index)[feature_names(windows, graph=True)]
    numeric = [name for name in features.columns if name not in CATEGORICAL]
    return features.astype(dict.fromkeys(numeric, "float32"))
