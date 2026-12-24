"""95% intervals for the gaps between LightGBM + graph and the other models.

Whole groups of payments are drawn with replacement, as described in
reports/test_plan.md. A payment then counts as often as its group was drawn, so
nothing has to be copied or sorted again: only the weights change.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


class Ranked:
    """One model's payments in order of score, ready for any set of weights.

    Between two laundering payments the number caught does not change, so totals are
    only needed where a tie that holds laundering payments starts and ends.
    """

    def __init__(self, label: np.ndarray, score: np.ndarray):
        order = np.argsort(-score, kind="stable")
        ranked, positive = score[order], np.flatnonzero(label[order])
        new_tie = np.append(True, ranked[1:] != ranked[:-1])
        starts = np.append(np.flatnonzero(new_tie), len(ranked))
        tie = np.searchsorted(starts, positive, side="right") - 1
        self.ties, self.tie_of = np.unique(tie, return_inverse=True)
        # Cut the ranking at the start and end of these ties.
        cuts = np.unique(np.append(starts[self.ties], starts[self.ties + 1]))
        self.pieces = np.append(0, cuts[cuts > 0])
        self.order, self.positive = order[: cuts[-1]], order[positive]
        self.first = np.searchsorted(self.pieces, starts[self.ties])
        self.last = np.searchsorted(self.pieces, starts[self.ties + 1])

    def _totals(self, weight):
        """Payments before and up to each tie, and laundering up to its end."""
        pieces = np.add.reduceat(weight[self.order], self.pieces[:-1], dtype="int64")
        seen = np.append(0, np.cumsum(pieces))
        caught = np.bincount(self.tie_of, weight[self.positive], len(self.ties))
        return seen[self.first], seen[self.last], np.cumsum(caught)

    def pr_auc(self, weight) -> float:
        _, seen, caught = self._totals(weight)
        precision = np.divide(caught, seen, np.zeros(len(seen)), where=seen > 0)
        return float(np.sum(np.diff(caught, prepend=0) * precision) / caught[-1])

    def hits(self, weight, ks: list[int]) -> np.ndarray:
        """Laundering among the k highest scores. Within a tie, its average share."""
        before, seen, caught = self._totals(weight)
        places = np.column_stack([before, seen]).ravel()
        found = np.column_stack([np.append(0, caught[:-1]), caught]).ravel()
        return np.interp(ks, places, found)


def measure(ranked: dict, weights: dict, laundering: dict) -> dict[str, float]:
    """PR-AUC, recall@500 and precision@100 for one model and one set of weights.

    Each dictionary has an entry for "both" days together and one for each day.
    `laundering` is the weighted number of laundering payments.
    """
    out = {"both pr_auc": ranked["both"].pr_auc(weights["both"])}
    days, found = [scope for scope in ranked if scope != "both"], []
    for day in days:
        top_100, top_500 = ranked[day].hits(weights[day], [100, 500])
        found.append([top_100, top_500])
        out[f"{day} pr_auc"] = ranked[day].pr_auc(weights[day])
        out[f"{day} recall@500"] = top_500 / laundering[day]
        out[f"{day} precision@100"] = top_100 / 100
    top_100, top_500 = np.sum(found, axis=0)
    out["both recall@500"] = top_500 / laundering["both"]
    out["both precision@100"] = top_100 / (100 * len(days))
    return out


def scopes_of(facts: pd.DataFrame) -> dict[str, np.ndarray]:
    """Positions of the payments of both days together and of each day."""
    day = facts["timestamp"].dt.strftime("%Y-%m-%d").to_numpy()
    days = {d: np.flatnonzero(day == d) for d in np.unique(day)}
    return {"both": np.arange(len(facts))} | days


def gaps(facts: pd.DataFrame, scores: dict[str, list], pairs: list, cfg: dict) -> dict:
    """{(new, old): {measure: {gap, low, high}}} for new minus old, over the seeds."""
    label, scopes = facts["is_laundering"].to_numpy(), scopes_of(facts)
    group = pd.factorize(facts["group"])[0]
    count = group.max() + 1
    ranked = {
        name: [
            {scope: Ranked(label[rows], s[rows]) for scope, rows in scopes.items()}
            for s in runs
        ]
        for name, runs in scores.items()
    }

    def compare(weight) -> list[dict]:
        weights = {scope: weight[rows] for scope, rows in scopes.items()}
        total = {
            scope: w[label[scopes[scope]] == 1].sum() for scope, w in weights.items()
        }
        means = {}
        for name, runs in ranked.items():
            found = [measure(run, weights, total) for run in runs]
            means[name] = {m: np.mean([f[m] for f in found]) for m in found[0]}
        return [{m: means[a][m] - means[b][m] for m in means[a]} for a, b in pairs]

    def resample(seed) -> list[dict]:
        drawn = np.random.default_rng(seed).integers(count, size=count)
        times = np.bincount(drawn, minlength=count)
        # One byte per payment keeps this fast. No group is drawn 255 times.
        if times.max() > 255:
            raise ValueError("A group was drawn too often for one byte")
        return compare(times.astype("uint8")[group])

    seeds = np.random.SeedSequence(cfg["seed"]).spawn(cfg["resamples"])
    # Threads share the data. NumPy does the heavy work outside Python's lock.
    drawn = Parallel(n_jobs=8, prefer="threads")(delayed(resample)(s) for s in seeds)
    actual = compare(np.ones(len(label), dtype="uint8"))
    tail = (100 - cfg["interval"]) / 2
    result = {}
    for i, pair in enumerate(pairs):
        result[pair] = {}
        for m, gap in actual[i].items():
            low, high = np.percentile([d[i][m] for d in drawn], [tail, 100 - tail])
            result[pair][m] = {
                "gap": float(gap),
                "low": float(low),
                "high": float(high),
            }
    return result
