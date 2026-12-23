"""Turn the one-epoch timing run into an estimate for the full job.

Usage: python -m src.gnn.timing --setup-minutes 12

The timing run is `python -m src.gnn.train --timing`: one epoch of `raw` on fold B.
Assumptions:
- Time grows in proportion to the number of payments trained on and scored.
- `no_quirks` is as slow as `raw`, because it samples the same neighbours.
- `no_messages` takes somewhere between no time and as long as `raw`, so the
  estimate is a range.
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
    parser.add_argument("--setup-minutes", type=float, required=True)
    setup = parser.parse_args().setup_minutes / 60

    cfg, base = load_config("gnn"), load_config("baselines")
    folder = ROOT / f"{cfg['runs']}_timing"
    run = json.loads((folder / "raw_B_seed0.json").read_text(encoding="utf-8"))
    rows = pd.read_parquet(ROOT / base["rows"], columns=["timestamp"])
    sizes = {
        fold: tuple(int(between(rows, days[part]).sum()) for part in ("train", "val"))
        for fold, days in base["folds"].items()
    }
    epoch, limit = run["epochs"][0], cfg["kaggle"]["session_hours"]
    hours = run_hours(epoch, sizes, cfg["training"]["epochs"])

    print(f"Measured on {run['device']}: {epoch['seconds']:.0f} s for one epoch")
    print(f"  training {epoch['train_seconds']:.0f} s, scoring the rest")
    print(f"Setup before training: {setup * 60:.0f} min")
    for fold, value in hours.items():
        print(f"One full run on fold {fold}: {value:.2f} h")
    for label, control in (("At least", 0.0), ("At most", 1.0)):
        slowest = []
        for job in cfg["kaggle"]["jobs"]:
            runs = [
                hours[fold] * (control if name == "no_messages" else 1.0)
                for _ in cfg["training"]["seeds"]
                for fold in base["folds"]
                for name in job
            ]
            slowest.append(split_sessions(runs, limit - setup))
        # The GPUs work side by side, so a session lasts as long as the slower one.
        count = max(len(s) for s in slowest)
        padded = [s + [0.0] * (count - len(s)) for s in slowest]
        total = [setup + max(pair) for pair in zip(*padded, strict=True)]
        each = " + ".join(f"{h:.1f}" for h in total)
        print(f"{label}: {sum(total):.1f} h in {count} session(s) ({each})")


if __name__ == "__main__":
    main()
