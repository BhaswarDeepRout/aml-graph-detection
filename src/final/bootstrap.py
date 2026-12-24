"""95% intervals for the gaps between LightGBM + graph and the other models.

Whole groups of payments are drawn with replacement, as described in
reports/test_plan.md. A payment then counts as often as its group was drawn, so
nothing has to be copied or sorted again: only the weights change.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


class Ranked:
    """One model's payments in order of score, ready for any set of weights."""

    def __init__(self, label: np.ndarray, score: np.ndarray):
        self.order = np.argsort(-score, kind="stable")
        ranked = score[self.order]
        self.label = label[self.order].astype("float64")
        # Payments with equal scores belong together, so look only where a tie ends.
        self.ends = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))

    def _totals(self, weight):
        """Payments and laundering payments down to the end of each tie."""
        w = weight[self.order].astype("float64")
        return np.cumsum(w)[self.ends], np.cumsum(w * self.label)[self.ends]

    def pr_auc(self, weight) -> float:
        seen, caught = self._totals(weight)
        precision = np.divide(caught, seen, np.zeros_like(seen), where=seen > 0)
        return float(np.sum(np.diff(caught, prepend=0) * precision) / caught[-1])

    def hits(self, weight, ks: list[int]) -> np.ndarray:
        """Laundering among the k highest scores. Within a tie, its average share."""
        seen, caught = self._totals(weight)
        return np.interp(ks, np.append(0, seen), np.append(0, caught))


def measure(ranked: dict, weight, days: dict, label) -> dict[str, float]:
    """PR-AUC, recall@500 and precision@100 for one model and one set of weights.

    `ranked` holds the model's payments for both days together and for each day.
    """
    out = {"both pr_auc": ranked["both"].pr_auc(weight)}
    found = {}
    for day, rows in days.items():
        w = weight[rows]
        found[day] = (*ranked[day].hits(w, [100, 500]), float((w * label[rows]).sum()))
        out[f"{day} pr_auc"] = ranked[day].pr_auc(w)
        out[f"{day} recall@500"] = found[day][1] / found[day][2]
        out[f"{day} precision@100"] = found[day][0] / 100
    top_100, top_500, total = np.sum(list(found.values()), axis=0)
    out["both recall@500"] = top_500 / total
    out["both precision@100"] = top_100 / (100 * len(days))
    return out


def gaps(facts: pd.DataFrame, scores: dict[str, list], pairs: list, cfg: dict) -> dict:
    """{(new, old): {measure: {gap, low, high}}} for new minus old, over the seeds."""
    label = facts["is_laundering"].to_numpy().astype("float64")
    day = facts["timestamp"].dt.strftime("%Y-%m-%d").to_numpy()
    days = {d: np.flatnonzero(day == d) for d in np.unique(day)}
    group = pd.factorize(facts["group"])[0]
    count = group.max() + 1
    ranked = {
        name: [
            {"both": Ranked(label, s)}
            | {d: Ranked(label[rows], s[rows]) for d, rows in days.items()}
            for s in runs
        ]
        for name, runs in scores.items()
    }

    def compare(weight) -> list[dict]:
        means = {}
        for name, runs in ranked.items():
            found = [measure(run, weight, days, label) for run in runs]
            means[name] = {m: np.mean([f[m] for f in found]) for m in found[0]}
        return [{m: means[a][m] - means[b][m] for m in means[a]} for a, b in pairs]

    def resample(seed) -> list[dict]:
        drawn = np.random.default_rng(seed).integers(count, size=count)
        return compare(np.bincount(drawn, minlength=count)[group])

    seeds = np.random.SeedSequence(cfg["seed"]).spawn(cfg["resamples"])
    # Threads share the data. NumPy does the heavy work outside Python's lock.
    drawn = Parallel(n_jobs=8, prefer="threads")(delayed(resample)(s) for s in seeds)
    actual = compare(np.ones(len(label)))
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
