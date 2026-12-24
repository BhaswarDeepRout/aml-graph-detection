"""Train the frozen LightGBM + graph again and keep its validation log-odds.

Usage: python -m src.blend.lightgbm_scores

The scores were never stored. Nothing is tuned here, and the PR-AUC has to match the
frozen report. The scores go to data/processed and are not committed.
"""

import json

import numpy as np

from src.baselines.models import between, load_features, train_lightgbm
from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate

MODEL = "LightGBM, tabular + graph"


def main() -> None:
    cfg, base = load_config("blend"), load_config("baselines")
    settings = load_config("baselines_frozen")["models"][MODEL]
    known = json.loads((ROOT / base["numbers"]).read_text(encoding="utf-8"))["folds"]
    X, rows = load_features(base)
    y = rows["is_laundering"].to_numpy()
    out = ROOT / cfg["lightgbm_scores"]
    out.mkdir(parents=True, exist_ok=True)
    for fold, days in base["folds"].items():
        train, val = (between(rows, days[part]) for part in ("train", "val"))
        rows_val, pr_auc, log_odds = rows[val].reset_index(drop=True), [], []
        for seed in cfg["seeds"]:
            model = train_lightgbm(
                X[train], y[train], settings["params"], settings["trees"], base, seed
            )
            chance = model.predict(X[val])
            pr_auc.append(evaluate(rows_val, chance, ks=[])["all"]["pr_auc"])
            log_odds.append(model.predict(X[val], raw_score=True))
        expected = known[fold][MODEL]["all"]["pr_auc"]["mean"]
        if not np.isclose(np.mean(pr_auc), expected, rtol=0, atol=1e-9):
            raise SystemExit(f"PR-AUC {np.mean(pr_auc)} is not the frozen {expected}")
        for seed, scores in zip(cfg["seeds"], log_odds, strict=True):
            np.save(out / f"{fold}_seed{seed}.npy", scores)
        print(f"fold {fold}: PR-AUC matches the frozen baseline", flush=True)


if __name__ == "__main__":
    main()
