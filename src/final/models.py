"""Store the frozen fold B models, and load them only if their files are unchanged.

Usage: python -m src.final.models

LightGBM and the logistic regression were never stored. They are trained again on
1-6 September with the frozen settings. The GINE weights already exist. The SHA-256
of every model file is committed, so the test can only use exactly these models.
"""

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np

from src.baselines.models import (
    between,
    load_features,
    train_lightgbm,
    train_logistic,
)
from src.blend.blend import gine_runs, run_name
from src.config import ROOT, load_config
from src.features.build import feature_names
from src.gnn.saved import load_model, run_folder

FINAL = "LightGBM + graph"
TABULAR = "LightGBM, tabular"
LOGISTIC = "Logistic regression"
GINE = "GINE (reverse + ego)"
BLEND = "Blend"
RULES = [
    "ACH rule",
    "ACH rule, no conversion",
    "Account activity (24h)",
    "ACH, then activity",
]
BOOSTED = {FINAL: "LightGBM, tabular + graph", TABULAR: "LightGBM, tabular"}


def boosted_path(name: str, seed: int) -> Path:
    short = {FINAL: "lightgbm_graph", TABULAR: "lightgbm_tabular"}[name]
    return ROOT / load_config("final")["models"] / f"{short}_seed{seed}.txt"


def logistic_path() -> Path:
    return ROOT / load_config("final")["models"] / "logistic.joblib"


def gine_folder(seed: int) -> Path:
    cfg = load_config("blend")
    return run_folder(gine_runs(cfg, "B", seed), run_name(cfg, "B", seed))


def model_files() -> dict[str, Path]:
    """{name used in the committed list: file}."""
    seeds, epoch = (
        load_config("baselines_frozen")["seeds"],
        load_config("blend")["epoch"],
    )
    files = {f"{n}, seed {s}": boosted_path(n, s) for n in BOOSTED for s in seeds}
    files[LOGISTIC] = logistic_path()
    for seed in seeds:
        files[f"{GINE}, seed {seed}"] = gine_folder(seed) / f"epoch_{epoch:02}.pt"
    return files


def fingerprints() -> dict[str, str]:
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in model_files().items()
    }


def check_fingerprints() -> None:
    path = ROOT / load_config("final")["model_hashes"]
    if fingerprints() != json.loads(path.read_text(encoding="utf-8")):
        raise SystemExit("A model file is not the committed one. Nothing was scored.")


def columns(name: str) -> list[str]:
    windows = load_config("baselines_frozen")["windows"]
    return feature_names(windows, graph=name == FINAL)


def feature_models() -> dict[str, list]:
    """The models that read the baseline features: {name: [scorer per seed]}."""
    seeds = load_config("baselines_frozen")["seeds"]
    logistic = joblib.load(logistic_path())
    boosted = {
        name: [lgb.Booster(model_file=boosted_path(name, seed)) for seed in seeds]
        for name in BOOSTED
    }

    # Log-odds for LightGBM, because the blend needs them.
    def log_odds(model, name):
        return lambda X: model.predict(X[columns(name)], raw_score=True)

    scorers = {n: [log_odds(m, n) for m in models] for n, models in boosted.items()}
    scorers[LOGISTIC] = [lambda X: logistic.predict_proba(X[columns(LOGISTIC)])[:, 1]]
    return scorers


def gine_model(seed: int):
    return load_model(gine_folder(seed), load_config("blend")["epoch"])


def main() -> None:
    base, frozen = load_config("baselines"), load_config("baselines_frozen")
    X, rows = load_features(base)
    y = rows["is_laundering"].to_numpy()
    logistic_path().parent.mkdir(parents=True, exist_ok=True)
    for name, title in BOOSTED.items():
        settings = frozen["models"][title]
        train = between(rows, [settings["train_start"], frozen["train_end"]])
        data = X.loc[train, columns(name)]
        for seed in frozen["seeds"]:
            model = train_lightgbm(
                data, y[train], settings["params"], settings["trees"], base, seed
            )
            model.save_model(boosted_path(name, seed))
            stored = lgb.Booster(model_file=boosted_path(name, seed))
            if not np.array_equal(
                model.predict(data[:50_000]), stored.predict(data[:50_000])
            ):
                raise SystemExit(
                    f"{name}, seed {seed}: the stored model scores differently"
                )
        print(f"{name}: stored", flush=True)
    settings = frozen["models"][LOGISTIC]
    train = between(rows, [settings["train_start"], frozen["train_end"]])
    data = X.loc[train, columns(LOGISTIC)]
    joblib.dump(
        train_logistic(data, y[train], settings["alpha"], base), logistic_path()
    )
    text = json.dumps(fingerprints(), indent=2)
    path = ROOT / load_config("final")["model_hashes"]
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {load_config('final')['model_hashes']}")


if __name__ == "__main__":
    main()
