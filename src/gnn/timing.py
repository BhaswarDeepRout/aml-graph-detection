"""Turn the one-epoch timing runs into an estimate for the full job.

Usage: python -m src.gnn.timing --config gnn_reverse --setup-minutes 12

The timing runs are `python -m src.gnn.train --timing`: one epoch of each variant on
fold B. Assumption: time grows in proportion to the number of payments trained on
and scored.
"""

import argparse
import json

import pandas as pd

from src.config import ROOT, load_config
from src.gnn.train import between


def run_hours(epoch: dict, sizes: dict, epochs: int) -> dict:
    """Hours for one full run on each fold. `sizes` is {fold: (train, val)}."""
    train, val = sizes["B"]
    per_train = epoch["train_seconds"] / train
    per_val = (epoch["seconds"] - epoch["train_seconds"]) / val
    return {
        fold: epochs * (n_train * per_train + n_val * per_val) / 3600
        for fold, (n_train, n_val) in sizes.items()
    }


def split_sessions(runs: list[float], budget: float) -> list[float]:
    """Training hours used in each session, if runs are done in this order."""
    sessions = [0.0]
    for hours in runs:
        if hours > budget:
            raise SystemExit(f"One run needs {hours:.1f} h, more than a whole session.")
        if sessions[-1] + hours > budget:
            sessions.append(0.0)
        sessions[-1] += hours
    return sessions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="gnn")
    parser.add_argument("--setup-minutes", type=float, required=True)
    args = parser.parse_args()
    setup = args.setup_minutes / 60

    cfg, base = load_config(args.config), load_config("baselines")
    folder = ROOT / f"{cfg['runs']}_timing"
    rows = pd.read_parquet(ROOT / base["rows"], columns=["timestamp"])
    sizes = {
        fold: tuple(int(between(rows, days[part]).sum()) for part in ("train", "val"))
        for fold, days in base["folds"].items()
    }
    hours = {}
    for name in cfg["variants"]:
        path = folder / f"{name}_B_seed0.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        epoch = run["epochs"][0]
        hours[name] = run_hours(epoch, sizes, cfg["training"]["epochs"])
        each = ", ".join(f"fold {fold} {h:.2f} h" for fold, h in hours[name].items())
        print(
            f"{name}: {epoch['seconds']:.0f} s per epoch on fold B "
            f"({epoch['train_seconds']:.0f} s training), "
            f"{run['peak_gpu_gb']:.1f} GB GPU memory at most. One full run: {each}"
        )

    print(f"Setup before training: {setup * 60:.0f} min")
    limit, slowest = cfg["kaggle"]["session_hours"], []
    for job in cfg["kaggle"]["jobs"]:
        runs = [
            hours[name][fold]
            for _ in cfg["training"]["seeds"]
            for fold in base["folds"]
            for name in job
        ]
        print(f"GPU for {', '.join(job)}: {sum(runs):.1f} h of training")
        slowest.append(split_sessions(runs, limit - setup))
    # The GPUs work side by side, so a session lasts as long as the slower one.
    count = max(len(s) for s in slowest)
    padded = [s + [0.0] * (count - len(s)) for s in slowest]
    total = [setup + max(pair) for pair in zip(*padded, strict=True)]
    each = " + ".join(f"{h:.1f}" for h in total)
    print(f"Full job: {sum(total):.1f} h in {count} session(s) ({each})")


if __name__ == "__main__":
    main()
