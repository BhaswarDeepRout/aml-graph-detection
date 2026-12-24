"""Choose the GINE's share of the blend on fold A. Fold B is never opened here.

Usage: python -m src.blend.choose

The rule is in reports/blend_plan.md: best mean PR-AUC on all payments over the
seeds, and the smaller weight if two are equal.
"""

import json

import numpy as np

from src.blend.blend import blends, load_fold
from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate


def best_weight(pr_auc: dict[float, float]) -> float:
    return min(pr_auc, key=lambda weight: (-pr_auc[weight], weight))


def main() -> None:
    cfg, base = load_config("blend"), load_config("baselines")
    rows, lightgbm, gine = load_fold(cfg, base, "A")
    pr_auc = {}
    for weight in cfg["weights"]:
        runs = [
            evaluate(rows, scores, ks=[])["all"]["pr_auc"]
            for scores in blends(lightgbm, gine, weight)
        ]
        pr_auc[weight] = float(np.mean(runs))
        print(f"GINE weight {weight}: PR-AUC {pr_auc[weight]:.4f}", flush=True)
    choice = {"weight": best_weight(pr_auc), "fold_a_pr_auc": pr_auc}
    text = json.dumps(choice, indent=2)
    (ROOT / cfg["choice"]).write_text(text + "\n", encoding="utf-8")
    print(f"Chosen: {choice['weight']}. Commit {cfg['choice']} before opening fold B.")


if __name__ == "__main__":
    main()
