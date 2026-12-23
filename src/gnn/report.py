"""Compare the finished GNN runs with the frozen baselines.

Usage: python -m src.gnn.report
"""

import json
import math

import numpy as np

from src.baselines.report import VIEWS, show, table
from src.config import ROOT, load_config
from src.gnn.curves import best_epochs, draw_curves, still_improving

BASELINE = "LightGBM, tabular + graph"
BASELINE_NO_QUIRKS = "Graph without quirks"
TABULAR = "Tabular, 1 Sep as history"
FIGURE = "figures/gnn_plain_curves.png"
TARGETS = ["stack", "cycle", "bipartite", "random"]
TITLES = {
    "raw": "Plain GINE",
    "no_quirks": "Plain GINE without quirks",
    "no_messages": "Same network, no messages",
}


def mean_sd(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def load_runs(cfg: dict, folds: list[str]) -> dict:
    """{variant: {fold: [run per seed]}}. Stops if any run is missing."""
    runs, missing = {}, []
    for name in cfg["variants"]:
        for fold in folds:
            for seed in cfg["training"]["seeds"]:
                path = ROOT / cfg["runs"] / f"{name}_{fold}_seed{seed}.json"
                if path.exists():
                    run = json.loads(path.read_text(encoding="utf-8"))
                    runs.setdefault(name, {}).setdefault(fold, []).append(run)
                else:
                    missing.append(path.name)
    if missing:
        raise SystemExit(f"Not finished yet, missing: {', '.join(missing)}")
    return runs


def choose_epoch(by_fold: dict) -> tuple[int, list[float]]:
    """One training length for both folds, by mean PR-AUC on all payments."""
    curves = [
        [e["metrics"]["all"]["pr_auc"] for e in run["epochs"]]
        for runs in by_fold.values()
        for run in runs
    ]
    curve = np.mean(curves, axis=0)
    return int(np.argmax(curve)) + 1, curve.tolist()


def together(patterns: dict) -> float:
    """Recall over the four target patterns as one group."""
    cases = sum(patterns[p][1] for p in TARGETS)
    return sum(patterns[p][0] * patterns[p][1] for p in TARGETS) / cases


def summarise(by_fold: dict, epoch: int) -> dict:
    out = {}
    for fold, runs in by_fold.items():
        chosen = [run["epochs"][epoch - 1] for run in runs]
        out[fold] = {
            view: {
                m: mean_sd([c["metrics"][view][m] for c in chosen])
                for m in chosen[0]["metrics"][view]
            }
            for view in VIEWS
        }
        out[fold]["patterns"] = {
            p: mean_sd([c["patterns"][p][0] for c in chosen]) | {"cases": cases}
            for p, (_, cases) in chosen[0]["patterns"].items()
        }
        out[fold]["targets"] = mean_sd([together(c["patterns"]) for c in chosen])
    return out


def verdict(new: dict, old: dict) -> str:
    """Better or worse only if the gap is larger than both spreads together."""
    gap, spread = new["mean"] - old["mean"], new["sd"] + old["sd"]
    if abs(gap) <= spread:
        return "no clear difference"
    return "better" if gap > 0 else "worse"


def goal_one(new: dict, old: dict) -> list[list]:
    """The checks of goal 1 in gnn_goal.md: [where, metric, new, old, result, met]."""
    checks = []
    for fold in new:
        for view, title in VIEWS.items():
            for metric in ("pr_auc", "recall@500", "recall@1000"):
                a, b = new[fold][view][metric], old[fold][view][metric]
                result = verdict(a, b)
                checks.append([f"{fold}, {title}", metric, a, b, result])
                checks[-1].append(result == "better")
    for view, title in VIEWS.items():  # on fold B, precision@100 only has to hold
        a, b = new["B"][view]["precision@100"], old["B"][view]["precision@100"]
        result = verdict(a, b)
        checks.append([f"B, {title}", "precision@100 (has to hold)", a, b, result])
        checks[-1].append(result != "worse")
    return checks


def goal_two(new: dict, old: float, cases: int) -> tuple[float, float, str]:
    """Gap in recall, two standard errors for this many cases, and the result."""
    gap, noise = new["mean"] - old, 2 * math.sqrt(old * (1 - old) / cases)
    if abs(gap) <= noise:
        return gap, noise, "no clear difference"
    return gap, noise, "better" if gap > 0 else "worse"


def percent(m: dict) -> str:
    return f"{m['mean']:.1%} ± {m['sd']:.1%}"


def summary(checks: list, clear: dict, improving: bool, last: int) -> list[str]:
    """The verdict on both goals, and whether the result can be called final."""
    met = sum(check[-1] for check in checks)
    higher = sum(clear[p][0] for p in TARGETS)
    clearly = sum(clear[p][1] == "better" for p in TARGETS)
    lines = [
        f"- **Goal 1: {'met' if met == len(checks) else 'not met'}** "
        f"({met} of {len(checks)} checks).",
        f"- **Goal 2: {'met' if clearly == len(TARGETS) else 'not met'}** "
        f"(recall is higher on {higher} of {len(TARGETS)} patterns, clearly on "
        f"{clearly}; the four together: {clear['the four * together'][1]}).",
    ]
    if improving:
        lines.append(
            "- **Not a final result: the model was still improving.** Most Plain GINE "
            f"runs were best in epoch {last - 1} or {last}. Longer training may help."
        )
    return ["## Result", "\n".join(lines)]


def main() -> None:
    cfg, base = load_config("gnn"), load_config("baselines")
    frozen = json.loads((ROOT / base["numbers"]).read_text(encoding="utf-8"))
    extra_path = (ROOT / base["extra_check"]).with_suffix(".json")
    extra = json.loads(extra_path.read_text(encoding="utf-8"))["folds"]
    folds, ks = list(base["folds"]), base["alerts_per_day"]
    runs = load_runs(cfg, folds)
    epochs = {name: choose_epoch(by_fold) for name, by_fold in runs.items()}
    results = {name: summarise(runs[name], epochs[name][0]) for name in runs}
    example = runs["raw"]["A"][0]
    everything = [r for by_fold in runs.values() for rs in by_fold.values() for r in rs]
    trained_on = {f"{r['device']} with PyTorch {r['torch']}" for r in everything}

    parts = [
        "# Plain GINE: validation results",
        "Generated by `python -m src.gnn.report`. Do not edit by hand. "
        "The goal was written first, in [gnn_goal.md](gnn_goal.md).",
        "**No test-set numbers here.** 9-10 September has not been scored.",
        f"- Mean ± standard deviation over {len(cfg['training']['seeds'])} seeds, "
        "on the baselines' folds and metrics.\n"
        '- "Same network, no messages" sees only the payment itself. The gap to '
        "Plain GINE is what the graph adds.\n"
        "- LightGBM was tuned over 12 settings. The GINE uses one setting, and only "
        "its number of epochs was chosen on these folds.\n"
        f"- Trained on {', '.join(sorted(trained_on))}.",
    ]

    header = ["Model", "View", "PR-AUC"]
    for k in ks:
        header += [f"P@{k}", f"R@{k}"]
    for fold in folds:
        lines = {
            "LightGBM, tabular (frozen)": frozen["folds"][fold][TABULAR],
            "LightGBM + graph (frozen)": frozen["folds"][fold][BASELINE],
            TITLES["no_messages"]: results["no_messages"][fold],
            TITLES["raw"]: results["raw"][fold],
        }
        rows = []
        for view, title in VIEWS.items():
            for name, by_view in lines.items():
                m = by_view[view]
                row = [name, title, show(m["pr_auc"])]
                for k in ks:
                    row += [
                        f"{m[f'precision@{k}']['mean']:.1%}",
                        f"{m[f'recall@{k}']['mean']:.1%}",
                    ]
                rows.append([*row, show(m["f1"])])
        parts += [f"## Fold {fold}", table([*header, "Best F1"], rows)]

    boosted = {fold: frozen["folds"][fold][BASELINE] for fold in folds}
    checks = goal_one(results["raw"], boosted)
    parts += [
        "## Goal 1: beat LightGBM + graph by more than the seed spread",
        "Better or worse means the gap is larger than the two spreads added together.",
        table(
            ["Fold and view", "Metric", "Plain GINE", "LightGBM + graph", "Result"]
            + ["Goal met"],
            [
                [where, metric, show(new), show(old), result, "yes" if met else "no"]
                for where, metric, new, old, result, met in checks
            ],
        ),
    ]

    old_patterns = frozen["patterns"][BASELINE]
    gine, control = results["raw"]["B"], results["no_messages"]["B"]

    pattern_rows, clear = [], {}
    groups = {p: (new, old_patterns[p][0]) for p, new in gine["patterns"].items()}
    all_four = gine["targets"] | {"cases": sum(old_patterns[p][1] for p in TARGETS)}
    groups["the four * together"] = (all_four, together(old_patterns))
    for name, (new, old) in groups.items():
        gap, noise, result = goal_two(new, old, new["cases"])
        clear[name] = (gap > 0, result)
        without = control["patterns"].get(name, control["targets"])["mean"]
        pattern_rows.append(
            [
                name + ("*" if name in TARGETS else ""),
                f"{new['cases']:,}",
                f"{old:.1%}",
                percent(new),
                f"{gap * 100:+.1f}",
                f"{noise * 100:.1f}",
                result,
                f"{without:.1%}",
            ]
        )
    message_rows = []
    for fold in folds:
        for view, title in VIEWS.items():
            for metric in ("pr_auc", "recall@500", "recall@1000"):
                new = results["raw"][fold][view][metric]
                without = results["no_messages"][fold][view][metric]
                gap = f"{new['mean'] - without['mean']:+.3f}"
                message_rows.append(
                    [f"{fold}, {title}", metric, show(new), show(without), gap]
                    + [verdict(new, without)]
                )
    seeds, last = cfg["training"]["seeds"], cfg["training"]["epochs"]
    improving = {name: still_improving(by_fold) for name, by_fold in runs.items()}
    best = {name: best_epochs(by_fold) for name, by_fold in runs.items()}
    best_rows = [
        [TITLES[name], *(str(e) for f in folds for e in best[name][f])]
        + [str(epochs[name][0]), "yes" if improving[name] else "no"]
        for name in runs
    ]
    cells = [(f, v) for f in folds for v in VIEWS]
    quirk_lines = {
        "LightGBM + graph": {f: frozen["folds"][f][BASELINE] for f in folds},
        "LightGBM + graph, without quirk features, same-format counts kept": {
            f: frozen["folds"][f][BASELINE_NO_QUIRKS] for f in folds
        },
        "LightGBM + graph, without quirk features or same-format counts "
        "(extra check)": extra,
        TITLES["raw"]: results["raw"],
        TITLES["no_quirks"]: results["no_quirks"],
    }
    parts += [
        f"## Goal 2: recall by pattern, top {base['pattern_alerts']} per day, fold B",
        "The goal covers the four patterns marked with *. Noise is about two standard "
        "errors for a group of that size, so smaller gaps prove little. Gap and noise "
        "are in percentage points.",
        table(
            [
                "Pattern",
                "Cases",
                "LightGBM + graph",
                "Plain GINE",
                "Gap",
                "Noise",
                "Result",
                "No messages",
            ],
            pattern_rows,
        ),
        "## PR-AUC without the quirk features",
        "Retrained without " + ", ".join(f"`{q}`" for q in base["quirks"]) + ".",
        "The frozen LightGBM without these features still has the same-format counts, "
        "such as how many accounts the sender paid in this payment's format. So it "
        "still learns something from the format, while the GINE without quirks sees "
        "no format at all. The fair comparison is the [extra check]"
        "(baselines_extra_check.md), which drops those counts too. It was run after "
        "the baselines were frozen and is not one of them.",
        table(
            ["Model", *(f"{f}, {VIEWS[v]}" for f, v in cells)],
            [
                [name, *(show(source[f][v]["pr_auc"]) for f, v in cells)]
                for name, source in quirk_lines.items()
            ],
        ),
        "## What the messages add",
        "Plain GINE against the same network without messages.",
        table(
            ["Fold and view", "Metric", "Plain GINE", "No messages", "Gap", "Result"],
            message_rows,
        ),
        "## Learning curves",
        f"![Learning curves]({FIGURE})",
        "Line: mean over the seeds. Band: lowest to highest seed.",
        "## Best epoch of each run",
        "By PR-AUC on all payments. This only checks the training length. The results "
        "above use one epoch for both folds, as the goal requires.",
        table(
            ["Model", *(f"{f}, seed {s}" for f in folds for s in seeds)]
            + ["Used for results", "Still improving"],
            best_rows,
        ),
        "Still improving: more than half of the runs were best in one of the last two "
        f"epochs ({last - 1} or {last}).",
        "Mean PR-AUC on all payments over both folds and all seeds, after each epoch:",
        table(
            ["Model", *(str(i + 1) for i in range(last))],
            [
                [TITLES[name], *(f"{x:.3f}" for x in curve)]
                for name, (_, curve) in epochs.items()
            ],
        ),
    ]
    parts[3:3] = summary(checks, clear, improving["raw"], last)
    draw_curves(
        runs,
        TITLES,
        {f: boosted[f]["all"]["pr_auc"]["mean"] for f in folds},
        ROOT / "reports" / FIGURE,
    )
    (ROOT / cfg["report"]).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    numbers = {
        "best_epoch": best,
        "still_improving": improving,
        "chosen_epoch": {name: e[0] for name, e in epochs.items()},
        "curves": {name: e[1] for name, e in epochs.items()},
        "settings": example["settings"],
        "results": results,
    }
    text = json.dumps(numbers, indent=2)
    (ROOT / cfg["numbers"]).write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {cfg['report']}")


if __name__ == "__main__":
    main()
