"""Compare all baselines on the validation days and write the report.

Usage: python -m src.baselines.validate   (after src.baselines.tune)

Test days are never loaded: the stored features stop at the last validation day.
"""

import json

import numpy as np
import pandas as pd

from src.baselines.models import (
    between,
    load_features,
    train_lightgbm,
    train_logistic,
)
from src.baselines.report import write_report
from src.baselines.rules import flag_ach
from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate, f1_at
from src.features.build import feature_names


def rule_scores(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Baselines with no learning. Higher means more suspicious."""
    ach = flag_ach(X).to_numpy()
    activity = (
        X["sender_sent_count_24h"] + X["receiver_received_count_24h"]
    ).to_numpy()
    return {
        "ACH rule": ach,
        "ACH rule, no conversion": ach * (X["is_conversion"] == 0).to_numpy(),
        "Account activity (24h)": activity,
        "ACH, then activity": np.where(ach == 1, activity, -1),
    }


def average(runs: list[dict]) -> dict:
    """Mean and standard deviation over seeds for every metric in both views."""
    return {
        view: {
            m: {
                "mean": float(np.mean([r[view][m] for r in runs])),
                "sd": float(np.std([r[view][m] for r in runs], ddof=1))
                if len(runs) > 1
                else 0.0,
            }
            for m in runs[0][view]
        }
        for view in runs[0]
    }


def family(feature: str) -> str:
    """sender_payees_24h -> sender_payees, so window variants count as one."""
    name, _, last = feature.rpartition("_")
    return name if last.endswith("h") and last[:-1].isdigit() else feature


def importance(model, X, rows, seed: int) -> pd.DataFrame:
    """Loss in PR-AUC when one feature family is shuffled between payments."""
    rng = np.random.default_rng(seed)
    families: dict[str, list[str]] = {}
    for name in X.columns:
        families.setdefault(family(name), []).append(name)

    result = {}
    for view, keep in (("all", slice(None)), ("ach", rows["payment_format"] == "ACH")):
        X_view = X.loc[keep].reset_index(drop=True)
        rows_view = rows.loc[keep].reset_index(drop=True)

        def score(data, rows_view=rows_view):
            return evaluate(rows_view, model.predict(data), ks=[])["all"]["pr_auc"]

        base = score(X_view)
        order = rng.permutation(len(X_view))
        losses = {}
        for name, columns in families.items():
            shuffled = X_view.copy()
            for column in columns:
                shuffled[column] = X_view[column].array[order]
            losses[name] = base - score(shuffled)
        result[view] = losses
    return pd.DataFrame(result).sort_values("ach", ascending=False)


def pattern_recall(rows: pd.DataFrame, scores: list[np.ndarray], k: int) -> dict:
    """Share of each pattern found in the top k payments per day, over seeds."""
    laundering = rows["is_laundering"] == 1
    is_ach = rows["payment_format"] == "ACH"
    group = rows["pattern"].fillna("none, other formats").astype(object)
    group[rows["pattern"].isna() & is_ach] = "none, ACH"
    day = rows["timestamp"].dt.normalize()
    found = pd.concat(
        [
            pd.Series(s, index=rows.index).groupby(day).rank(ascending=False) <= k
            for s in scores
        ],
        axis=1,
    ).mean(axis=1)
    table = found[laundering].groupby(group[laundering]).agg(["mean", "size"])
    return {name: [float(r["mean"]), int(r["size"])] for name, r in table.iterrows()}


def quirk_evidence(X: pd.DataFrame, y: np.ndarray) -> dict:
    """Laundering rates in ACH training payments behind the quirk flags."""
    ach = (X["payment_format"] == "ACH").to_numpy()
    X, y = X[ach], pd.Series(y[ach])
    between_accounts = X["is_self_transfer"] == 0
    first_time = X["pair_count_48h"] == 0
    groups = {
        "first to this receiver in 48h": between_accounts & first_time,
        "repeat to this receiver in 48h": between_accounts & ~first_time,
        "same bank": X["is_same_bank"] == 1,
        "different banks": X["is_same_bank"] == 0,
        "currency conversion": X["is_conversion"] == 1,
        "self-transfer": X["is_self_transfer"] == 1,
        "Saudi Riyal": X["payment_currency"] == "Saudi Riyal",
        "other currencies": X["payment_currency"] != "Saudi Riyal",
        "under $500": X["amount_usd"] < 500,
        "$500 to $20,000": X["amount_usd"].between(500, 20_000),
        "$50,000 to $1M": X["amount_usd"].between(50_000, 1_000_000),
        "11:00 to 16:59": X["hour"].between(11, 16),
        "20:00 to 04:59": (X["hour"] >= 20) | (X["hour"] <= 4),
    }
    out = {}
    for name, mask in groups.items():
        mask = mask.to_numpy()
        out[name] = [int(mask.sum()), int(y[mask].sum()), float(y[mask].mean())]
    return out


def main() -> None:
    cfg = load_config("baselines")
    ks, seeds = cfg["alerts_per_day"], cfg["seeds"]
    tuning = json.loads((ROOT / cfg["tuning"]).read_text(encoding="utf-8"))
    X, rows = load_features(cfg)
    y = rows["is_laundering"].to_numpy()

    tabular = feature_names(cfg["windows"], graph=False)
    graph = feature_names(cfg["windows"], graph=True)
    no_quirks = [c for c in graph if c not in cfg["quirks"]]
    # name: (features, tuned settings, first training day or None for the fold's own)
    late = cfg["history_only_start"]
    variants = {
        "LightGBM, tabular": (tabular, "lightgbm_tabular", None),
        "LightGBM, tabular + graph": (graph, "lightgbm_graph", None),
        "Tabular + pair count": (
            tabular + [c for c in graph if c.startswith("pair_count")],
            "lightgbm_graph",
            None,
        ),
        "Tabular, 1 Sep as history": (tabular, "lightgbm_tabular", late),
        "Graph, 1 Sep as history": (graph, "lightgbm_graph", late),
        "Graph without quirks": (no_quirks, "lightgbm_graph", None),
        "Graph without quirks or amount": (
            [c for c in no_quirks if c != "amount_usd"],
            "lightgbm_graph",
            None,
        ),
    }

    results: dict = {"folds": {}, "f1_with_fold_a_threshold": {}}
    thresholds: dict = {}
    for fold, days in cfg["folds"].items():
        val = between(rows, days["val"])
        rows_val = rows[val].reset_index(drop=True)
        X_val = X[val].reset_index(drop=True)
        table = {
            name: average([evaluate(rows_val, score, ks)])
            for name, score in rule_scores(X_val).items()
        }

        train = between(rows, days["train"])
        alpha = tuning["logistic"]["chosen"]["params"]["alpha"]
        model = train_logistic(X.loc[train, tabular], y[train], alpha, cfg)
        scores = {"Logistic regression": [model.predict_proba(X_val[tabular])[:, 1]]}

        for name, (columns, tuned, start) in variants.items():
            chosen = tuning[tuned]["chosen"]
            train = between(rows, [start or days["train"][0], days["train"][1]])
            data, labels = X.loc[train, columns], y[train]
            scores[name] = []
            for seed in seeds:
                model = train_lightgbm(
                    data, labels, chosen["params"], chosen["trees"], cfg, seed
                )
                scores[name].append(model.predict(X_val[columns]))
                if fold == "B" and name == "LightGBM, tabular + graph" and seed == 0:
                    graph_model = model
            print(f"fold {fold}: {name} done", flush=True)

        for name, runs in scores.items():
            evaluated = [evaluate(rows_val, s, ks) for s in runs]
            table[name] = average(evaluated)
            if fold == "A":
                thresholds[name] = [
                    {v: e[v]["threshold"] for v in ("all", "ach")} for e in evaluated
                ]
            else:
                is_ach = (rows_val["payment_format"] == "ACH").to_numpy(dtype=bool)
                label = rows_val["is_laundering"].to_numpy().astype("int64")
                results["f1_with_fold_a_threshold"][name] = {
                    view: float(
                        np.mean(
                            [
                                f1_at(label[m], s[m], t[view])
                                for s, t in zip(runs, thresholds[name], strict=True)
                            ]
                        )
                    )
                    for view, m in (("all", np.full(len(label), True)), ("ach", is_ach))
                }
        results["folds"][fold] = table

    # What follows describes the graph model on fold B.
    learned = ["LightGBM, tabular", "LightGBM, tabular + graph"]
    results["patterns"] = {
        name: pattern_recall(rows_val, scores[name], cfg["pattern_alerts"])
        for name in learned
    }
    results["importance"] = importance(graph_model, X_val[graph], rows_val, 0).to_dict()
    train_b = between(rows, cfg["folds"]["B"]["train"])
    results["quirk_evidence"] = quirk_evidence(X[train_b], y[train_b])

    text = json.dumps(results, indent=2)
    (ROOT / cfg["numbers"]).write_text(text + "\n", encoding="utf-8")
    write_report(results, tuning, cfg)
    print(f"Wrote {cfg['report']}")


if __name__ == "__main__":
    main()
