"""Recall per laundering pattern on fold A for the frozen LightGBM + graph.

Usage: python -m src.baselines.patterns_fold_a

The baseline report has this for fold B only. The same frozen model is trained
again, and its PR-AUC has to match the frozen one. Nothing is tuned or replaced.
"""

import json

import numpy as np

from src.baselines.models import between, load_features, train_lightgbm
from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate
from src.evaluation.patterns import pattern_recall

MODEL = "LightGBM, tabular + graph"


def main() -> None:
    cfg, frozen = load_config("baselines"), load_config("baselines_frozen")
    settings, days = frozen["models"][MODEL], cfg["folds"]["A"]
    X, rows = load_features(cfg)
    train, val = (between(rows, days[part]) for part in ("train", "val"))
    y, rows_val = (
        rows["is_laundering"].to_numpy()[train],
        rows[val].reset_index(drop=True),
    )
    scores = [
        train_lightgbm(
            X[train], y, settings["params"], settings["trees"], cfg, seed
        ).predict(X[val])
        for seed in cfg["seeds"]
    ]
    pr_auc = np.mean([evaluate(rows_val, s, ks=[])["all"]["pr_auc"] for s in scores])
    known = json.loads((ROOT / cfg["numbers"]).read_text(encoding="utf-8"))
    expected = known["folds"]["A"][MODEL]["all"]["pr_auc"]["mean"]
    if not np.isclose(pr_auc, expected, rtol=0, atol=1e-9):
        raise SystemExit(f"PR-AUC {pr_auc} is not the frozen {expected}")
    patterns = pattern_recall(rows_val, scores, cfg["pattern_alerts"])
    path = ROOT / cfg["patterns_fold_a"]
    path.write_text(json.dumps(patterns, indent=2) + "\n", encoding="utf-8")
    print(f"PR-AUC matches the frozen baseline. Wrote {cfg['patterns_fold_a']}")


if __name__ == "__main__":
    main()
