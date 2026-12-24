"""Train the GINE on the two time folds and store each run's results.

Usage: python -m src.gnn.train                       every run
       python -m src.gnn.train --variants raw        one variant
       python -m src.gnn.train --smoke               quick laptop check
       python -m src.gnn.train --timing              one epoch, to plan the full job
       python -m src.gnn.train --config gnn_reverse  the job with reverse messages

A finished run is skipped, so an interrupted job can simply be started again.
With --until, no run is started that is not expected to finish by then.
The weights and validation scores of every epoch are kept too (see src/gnn/saved.py).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate
from src.evaluation.patterns import pattern_recall
from src.gnn.data import PaymentGraph
from src.gnn.sampler import History
from src.gnn.saved import build_model, run_folder, save_epoch


def between(rows: pd.DataFrame, days: list) -> np.ndarray:
    day = rows["timestamp"].dt.normalize()
    return day.between(pd.Timestamp(days[0]), pd.Timestamp(days[1])).to_numpy()


def small_sample(rows: pd.DataFrame, mask: np.ndarray, normal: int) -> np.ndarray:
    """All laundering plus some normal payments. For checking the code only."""
    rng = np.random.default_rng(0)
    laundering = (rows["is_laundering"] == 1).to_numpy()
    picked = rng.choice(np.flatnonzero(mask & ~laundering), normal, replace=False)
    return np.sort(np.concatenate([np.flatnonzero(mask & laundering), picked]))


@torch.no_grad()
def predict(model, graph, sample, payments, batch_size) -> np.ndarray:
    model.eval()
    scores = [model(graph, sample(batch)) for batch in payments.split(batch_size)]
    return torch.cat(scores).cpu().numpy()


def train_one(
    graph, history, sizes, rows, train, val, variant, seed, cfg, base, folder=None
):
    """Train one model. Returns the validation results after every epoch.

    With `folder`, the weights and scores of every epoch are kept there.
    """
    device = graph.minute.device
    settings, reverse = cfg["training"], variant.get("reverse", False)
    drop = base["quirks"] if variant["drop"] == "quirks" else variant["drop"]
    options = cfg["model"] | {
        "category_sizes": sizes,
        "history_hours": cfg["history_hours"],
        "layers": variant["layers"],
        "drop": tuple(drop),
        "reverse": reverse,
        "ego": variant.get("ego", False),
    }
    torch.manual_seed(seed)
    model = build_model(options).to(device)
    # The control has no layers, so it needs no neighbours.
    limits = cfg["neighbours"][: variant["layers"]]

    def sample(batch):
        return history.sample(batch, limits, reverse)

    train = torch.from_numpy(train).to(device)
    val_payments = torch.from_numpy(val).to(device)
    model.fit_scaling(graph.numeric[train], float(graph.label[train].mean()))
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    decay = None
    if settings.get("decay") == "cosine":
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=settings["epochs"]
        )
    rows_val = rows.iloc[val].reset_index(drop=True)

    epochs = []
    for epoch in range(1, settings["epochs"] + 1):
        start, total = time.time(), torch.zeros((), device=device)
        model.train()
        order = train[torch.randperm(len(train), device=device)]
        for batch in order.split(settings["batch_size"]):
            logits = model(graph, sample(batch))
            loss = binary_cross_entropy_with_logits(logits, graph.label[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.detach() * len(batch)
        rate = optimiser.param_groups[0]["lr"]
        if decay:
            decay.step()
        mean_loss = float(total / len(train))  # also waits for the GPU to finish
        train_seconds = time.time() - start
        scores = predict(
            model, graph, sample, val_payments, settings["score_batch_size"]
        )
        result = {
            "epoch": epoch,
            "learning_rate": rate,
            "loss": mean_loss,
            "metrics": evaluate(rows_val, scores, base["alerts_per_day"]),
            "patterns": pattern_recall(rows_val, [scores], base["pattern_alerts"]),
            "train_seconds": train_seconds,
            "seconds": time.time() - start,
        }
        epochs.append(result)
        if folder:
            save_epoch(folder, epoch, model, options, val, scores)
        pr_auc = {v: round(m["pr_auc"], 4) for v, m in result["metrics"].items()}
        print(
            f"  epoch {epoch}: loss {result['loss']:.5f}, PR-AUC {pr_auc}, "
            f"{result['seconds']:.0f}s",
            flush=True,
        )
    return epochs


def longest_run(out: Path, variant: str, fold: str) -> float:
    """Seconds taken by the slowest finished run of this variant on this fold.

    If it has none yet, the slowest run of any variant on this fold, or else 0.
    """
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*.json")]
    runs = [r for r in runs if r["fold"] == fold]
    runs = [r for r in runs if r["variant"] == variant] or runs
    return max((sum(e["seconds"] for e in r["epochs"]) for r in runs), default=0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="gnn")
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--folds", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--until", type=float, help="Unix time to finish by")
    quick = parser.add_mutually_exclusive_group()
    quick.add_argument("--smoke", action="store_true")
    quick.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    cfg, base = load_config(args.config), load_config("baselines")
    args.variants = args.variants or list(cfg["variants"])
    args.folds = args.folds or list(base["folds"])
    args.seeds = args.seeds or cfg["training"]["seeds"]

    out = ROOT / cfg["runs"]
    if args.smoke:
        out = out.with_name(out.name + "_smoke")
        cfg["training"]["epochs"] = cfg["smoke"]["epochs"]
    if args.timing:
        out = out.with_name(out.name + "_timing")
        cfg["training"]["epochs"] = 1
        args.folds, args.seeds = ["B"], [0]
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}")
    stored = torch.load(ROOT / cfg["graph"])
    sizes = stored.pop("category_sizes")
    graph = PaymentGraph(**stored).to(device)
    history = History(graph, cfg["history_hours"])
    rows = pd.read_parquet(ROOT / base["rows"])

    todo = [(v, f, s) for s in args.seeds for f in args.folds for v in args.variants]
    settings = {k: cfg[k] for k in ("history_hours", "neighbours", "model", "training")}
    for number, (name, fold, seed) in enumerate(todo, start=1):
        path = out / f"{name}_{fold}_seed{seed}.json"
        used = settings | {"variant": cfg["variants"][name]}
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8"))["settings"] != used:
                raise SystemExit(f"{path} used other settings. Move it away first.")
            print(f"[{number}/{len(todo)}] {path.stem}: already done")
            continue
        if args.until and time.time() + longest_run(out, name, fold) > args.until:
            # Stop, rather than look for a shorter run: the next session goes on here.
            print(f"[{number}/{len(todo)}] {path.stem}: left for a later session")
            break
        print(f"[{number}/{len(todo)}] {path.stem}", flush=True)
        masks = [between(rows, base["folds"][fold][part]) for part in ("train", "val")]
        if args.smoke:
            normal = cfg["smoke"]["normal_payments"]
            train, val = (small_sample(rows, m, normal) for m in masks)
        else:
            train, val = (np.flatnonzero(m) for m in masks)
        variant = cfg["variants"][name]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        folder = run_folder(out, path.stem)
        epochs = train_one(
            graph, history, sizes, rows, train, val, variant, seed, cfg, base, folder
        )
        result = {
            "variant": name,
            "fold": fold,
            "seed": seed,
            "smoke": args.smoke,
            "settings": used,
            "torch": torch.__version__,
            "device": device,
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,  # 0 on CPU
            "epochs": epochs,
        }
        # Written in one go, so a half-finished run never looks complete.
        partial = path.with_suffix(".part")
        partial.write_text(json.dumps(result), encoding="utf-8")
        partial.replace(path)


if __name__ == "__main__":
    main()
