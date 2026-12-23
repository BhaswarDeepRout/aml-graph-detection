"""The frozen baselines must stay equal to what tuning chose."""

import json

from src.config import ROOT, load_config


def test_frozen_settings_match_tuning():
    frozen, cfg = load_config("baselines_frozen"), load_config("baselines")
    tuning = json.loads((ROOT / cfg["tuning"]).read_text(encoding="utf-8"))
    models = frozen["models"]
    for name, tuned in {
        "LightGBM, tabular": "lightgbm_tabular",
        "LightGBM, tabular + graph": "lightgbm_graph",
    }.items():
        assert models[name]["params"] == tuning[tuned]["chosen"]["params"]
        assert models[name]["trees"] == tuning[tuned]["chosen"]["trees"]
    chosen = tuning["logistic"]["chosen"]["params"]
    assert models["Logistic regression"]["alpha"] == chosen["alpha"]
    assert models["LightGBM, tabular"]["train_start"] == cfg["history_only_start"]
    for key in ("windows", "seeds", "alerts_per_day"):
        assert frozen[key] == cfg[key]
    assert frozen["threshold_days"] == cfg["folds"]["B"]["val"]
    assert frozen["train_end"] == cfg["folds"]["B"]["train"][1]
