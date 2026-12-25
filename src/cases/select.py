"""Turn saved scores into alerts, link alerts into cases, and choose which to show.

The rule is in reports/case_rule.md. Labels are used in two places only: to pick the
extra false alarms, and to find the laundering that was missed.
"""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def find_alerts(payments: pd.DataFrame, per_day: int) -> pd.DataFrame:
    """The highest-scored payments of each day. `day_rank` 1 is the top alert."""
    day = payments["timestamp"].dt.normalize()
    rank = payments.groupby(day)["score"].rank(ascending=False, method="first")
    ranked = payments.assign(day_rank=rank.astype(int))
    return ranked[ranked["day_rank"] <= per_day]


def link(alerts: pd.DataFrame) -> pd.Series:
    """One case number per alert. Alerts that share an account are in the same case."""
    codes, _ = pd.factorize(pd.concat([alerts["sender"], alerts["receiver"]]))
    sender, receiver = np.split(codes, 2)
    size = codes.max() + 1
    edges = coo_matrix((np.ones(len(alerts)), (sender, receiver)), shape=(size, size))
    _, group = connected_components(edges, directed=False)
    return pd.Series(group[sender], index=alerts.index)


def rank_cases(alerts: pd.DataFrame) -> pd.DataFrame:
    """One row per case, highest alert score first. `priority` 1 is the first case."""
    cases = alerts.groupby("case").agg(
        score=("score", "max"),
        alerts=("score", "size"),
        laundering=("is_laundering", "sum"),
    )
    cases = cases.sort_values("score", ascending=False, kind="stable")
    return cases.assign(priority=range(1, len(cases) + 1))


def choose_cases(cases: pd.DataFrame, cfg: dict) -> pd.Series:
    """{case: why it is shown}. Only the last group looks at the labels."""
    top = list(cases.index[: cfg["top"]])
    rest = cases.index[cfg["top"] :].to_numpy()
    rng = np.random.default_rng(cfg["random_seed"])
    drawn = list(rng.choice(rest, size=cfg["random"], replace=False))
    left = cases.drop(index=top + drawn)
    false = list(left.index[left["laundering"] == 0][: cfg["false_alarms"]])
    reasons = (
        ["top"] * len(top) + ["random"] * len(drawn) + ["false alarm"] * len(false)
    )
    return pd.Series(reasons, index=top + drawn + false)


def choose_missed(missed: pd.DataFrame, cfg: dict, random_seed: int) -> dict:
    """{kind: groups of missed laundering}. A group is one scheme or one payment."""
    mixed = missed.sample(frac=1, random_state=random_seed)
    listed = mixed["pattern"].notna()
    ach = mixed["payment_format"] == "ACH"
    schemes = mixed[listed].drop_duplicates("group")["group"]
    return {
        "listed": schemes.head(cfg["listed"]).tolist(),
        "unlisted_ach": mixed.index[~listed & ach][: cfg["unlisted_ach"]].tolist(),
        "unlisted_other": mixed.index[~listed & ~ach][: cfg["unlisted_other"]].tolist(),
    }


def context(df: pd.DataFrame, focus: pd.DataFrame, hours: int, most: int):
    """Other payments of the same accounts, from `hours` before the first to the last.

    Payments between two of the accounts come first, then the most recent ones.
    Returns them in time order, with the number that was left out.
    """
    accounts = set(focus["sender"]) | set(focus["receiver"])
    first = focus["timestamp"].min() - pd.Timedelta(hours=hours)
    near = df[df["timestamp"].between(first, focus["timestamp"].max())]
    sent, received = near["sender"].isin(accounts), near["receiver"].isin(accounts)
    other = near[(sent | received) & (near["sender"] != near["receiver"])]
    other = other[~other.index.isin(focus.index)]
    inside = (sent & received).reindex(other.index)
    order = other.assign(inside=inside).sort_values(
        ["inside", "timestamp"], ascending=False, kind="stable"
    )
    kept = order.head(most).drop(columns="inside").sort_index()
    return kept, len(other) - len(kept)
