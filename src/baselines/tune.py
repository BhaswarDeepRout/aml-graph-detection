"""Choose settings for the learned baselines on the two time folds.

Usage: python -m src.baselines.tune

The winner has the highest PR-AUC on all payments, averaged over both folds.
"""

import json
import time

from src.baselines.models import (
    between,
    load_features,
    train_lightgbm,
    train_logistic,
)
from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate
from src.features.build import feature_names


def tune(name: str, options: list[dict], score_option, folds) -> dict:
    """score_option(option, fold) returns {tree count or None: PR-AUC by view}."""
    tried = []
    for option in options:
        start = time.time()
        by_fold = {fold: score_option(option, fold) for fold in folds}
        for trees in by_fold["A"]:
            scores = {fold: by_fold[fold][trees] for fold in folds}
            mean = sum(s["all"] for s in scores.values()) / len(folds)
            tried.append({"params": option, "trees": trees, "mean": mean} | scores)
        best = max(tried, key=lambda t: t["mean"])
        print(
            f"{name} {option}: best so far {best['mean']:.4f} "
            f"({time.time() - start:.0f}s)",
            flush=True,
        )
    return {"chosen": max(tried, key=lambda t: t["mean"]), "tried": tried}


def main() -> None:
    cfg = load_config("baselines")
    X, rows = load_features(cfg)
    y = rows["is_laundering"].to_numpy()
    folds = {
        name: (between(rows, f["train"]), between(rows, f["val"]))
        for name, f in cfg["folds"].items()
    }
    checks = cfg["lightgbm"]["trees"]

    def pr_auc(score, val) -> dict:
        result = evaluate(rows[val], score, ks=[])
        return {view: m["pr_auc"] for view, m in result.items()}

    def try_lightgbm(names):
        def score_option(params, fold):
            train, val = folds[fold]
            model = train_lightgbm(
                X.loc[train, names], y[train], params, checks[-1], cfg
            )
            X_val = X.loc[val, names]
            return {
                n: pr_auc(model.predict(X_val, num_iteration=n), val) for n in checks
            }

        return score_option

    def try_logistic(params, fold):
        train, val = folds[fold]
        model = train_logistic(X.loc[train, tabular], y[train], params["alpha"], cfg)
        return {None: pr_auc(model.predict_proba(X.loc[val, tabular])[:, 1], val)}

    tabular = feature_names(cfg["windows"], graph=False)
    graph = feature_names(cfg["windows"], graph=True)
    grid = cfg["lightgbm"]["grid"]
    results = {
        "lightgbm_tabular": tune("tabular", grid, try_lightgbm(tabular), folds),
        "lightgbm_graph": tune("graph", grid, try_lightgbm(graph), folds),
        "logistic": tune(
            "logistic",
            [{"alpha": a} for a in cfg["logistic"]["alpha"]],
            try_logistic,
            folds,
        ),
    }
    text = json.dumps(results, indent=2)
    (ROOT / cfg["tuning"]).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
