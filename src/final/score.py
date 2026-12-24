"""Score the test days once with every model, save the scores, write the results.

Usage: python -m src.final.score --rehearsal          7-8 September as the test days
       python -m src.final.score --test               9-10 September, once
       python -m src.final.score --test --override "reason"

The rules are in reports/test_plan.md. Labels are set aside before any feature is
built. All scores are saved before the first result is worked out.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.baselines.models import between
from src.baselines.validate import rule_scores
from src.blend.blend import blend
from src.config import ROOT, load_config
from src.data.currency import fit_usd_rates
from src.data.load import load_transactions
from src.data.patterns import parse_patterns, tag_patterns
from src.features.build import build_features
from src.final import results, run_once
from src.final.models import (
    BLEND,
    FINAL,
    GINE,
    check_fingerprints,
    feature_models,
    gine_model,
)
from src.gnn.data import build_graph
from src.gnn.sampler import History
from src.gnn.train import predict


def load_until(last_day) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Payments up to `last_day` without their labels, and the facts for scoring."""
    data = load_config("data")
    df = load_transactions(data, ROOT)
    end = pd.Timestamp(last_day) + pd.Timedelta(days=1)
    df = df[df["timestamp"] < end].reset_index(drop=True)
    tagged = tag_patterns(df, parse_patterns(ROOT / data["paths"]["patterns"]))
    facts = tagged[["timestamp", "payment_format", "is_laundering", "pattern"]]
    facts = facts.assign(group=resampling_groups(tagged))
    return df.assign(is_laundering=0), facts


def resampling_groups(tagged: pd.DataFrame) -> np.ndarray:
    """One number per group: a listed laundering scheme, or else the sender."""
    scheme = "scheme " + tagged["attempt"].astype("string")
    names = scheme.where(tagged["attempt"].notna(), "sender " + tagged["sender"])
    return pd.factorize(names)[0]


def save_scores(folder: Path, name: str, seed: int, make) -> None:
    """Skip a score that an interrupted run already saved."""
    path = results.score_path(folder, name, seed)
    if path.exists():
        return
    scores = np.asarray(make(), dtype="float64")
    if not np.isfinite(scores).all():
        raise SystemExit(f"{name}, seed {seed}: some scores are not numbers")
    # Written in one go, so a half-written file never looks complete.
    partial = path.with_suffix(".part")
    with open(partial, "wb") as file:
        np.save(file, scores)
    partial.replace(path)
    print(f"saved: {name}, seed {seed}", flush=True)


def score_all(df: pd.DataFrame, scored: np.ndarray, folder: Path) -> None:
    """Score the payments at positions `scored` with every model. `df` has no labels."""
    base, cfg = load_config("baselines"), load_config("gnn_reverse")
    # From the same two days as in training, never from later ones.
    rates = fit_usd_rates(df[between(df, base["folds"]["A"]["train"])])

    X = build_features(df, rates, base["windows"]).iloc[scored].reset_index(drop=True)
    for name, scores in rule_scores(X).items():
        save_scores(folder, name, 0, lambda scores=scores: scores)
    for name, scorers in feature_models().items():
        for seed, scorer in enumerate(scorers):
            save_scores(folder, name, seed, lambda scorer=scorer: scorer(X))

    graph = build_graph(df, rates)
    history = History(graph, cfg["history_hours"])
    payments, size = torch.from_numpy(scored), cfg["training"]["batch_size"]

    def sample(batch):
        return history.sample(batch, cfg["neighbours"], reverse=True)

    weight = load_config("final")["blend_weight"]
    for seed in load_config("baselines_frozen")["seeds"]:
        model = gine_model(seed)
        save_scores(
            folder,
            GINE,
            seed,
            lambda m=model: predict(m, graph, sample, payments, size),
        )
        parts = [np.load(results.score_path(folder, n, seed)) for n in (FINAL, GINE)]
        save_scores(folder, BLEND, seed, lambda p=parts: blend(*p, weight))


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--test", action="store_true")
    parser.add_argument("--override", metavar="REASON")
    args = parser.parse_args()
    cfg = load_config("final")
    check_fingerprints()

    log = ROOT / cfg["run_log"]
    if args.test:
        days, folder = (
            load_config("baselines_frozen")["test_days"],
            cfg["test"]["scores"],
        )
        code = run_once.git(ROOT, "rev-parse", "HEAD:src")
        number = run_once.start(
            log, run_once.changes_since_tag(ROOT), code, args.override
        )
        folder = ROOT / folder / f"run_{number}"
    else:
        days, folder = cfg["rehearsal_days"], ROOT / cfg["rehearsal"]["scores"]
        for old in folder.glob("*.npy"):
            old.unlink()
    folder.mkdir(parents=True, exist_ok=True)

    df, facts = load_until(days[1])
    scored = np.flatnonzero(between(df, days))
    facts.iloc[scored].reset_index(drop=True).to_parquet(folder / "payments.parquet")
    del facts
    score_all(df, scored, folder)
    if args.test:
        run_once.finish(log)
    results.write("test" if args.test else "rehearsal")


if __name__ == "__main__":
    main()
