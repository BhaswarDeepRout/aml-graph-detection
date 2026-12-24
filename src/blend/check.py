"""Check the blend on fold B with the weight chosen on fold A, and write the report.

Usage: python -m src.blend.check   (after src.blend.choose)

The decision rule is in reports/blend_plan.md. 9-10 September is never loaded.
"""

import json

import numpy as np

from src.baselines.report import VIEWS, show, table
from src.baselines.validate import average
from src.blend.blend import blends, control, gine_runs, load_fold, overlap, run_name
from src.blend.lightgbm_scores import MODEL
from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate
from src.evaluation.patterns import pattern_recall
from src.gnn.report import TARGETS, goal_one, goal_two, together

LIGHTGBM, GINE = "LightGBM + graph", "GINE (reverse + ego)"
BLEND, CONTROL = "Blend", "Control (two LightGBM seeds)"


def decide(found: dict) -> dict:
    """The goal's fold B checks, against LightGBM + graph and against the control."""
    return {
        old: goal_one({"B": found[BLEND]}, {"B": found[old]})
        for old in (LIGHTGBM, CONTROL)
    }


def read_epoch(path, epoch: int) -> float:
    run = json.loads(path.read_text(encoding="utf-8"))
    return run["epochs"][epoch - 1]["metrics"]["all"]["pr_auc"]


def retrained_rows(cfg: dict) -> list[list[str]]:
    """PR-AUC of each retrained run, next to the published run it stands in for."""
    rows = []
    for fold, seeds in cfg["retrained"].items():
        for seed in seeds:
            name = run_name(cfg, fold, seed) + ".json"
            first = read_epoch(ROOT / cfg["runs"] / name, cfg["epoch"])
            again = read_epoch(gine_runs(cfg, fold, seed) / name, cfg["epoch"])
            rows.append([f"{fold}, seed {seed}", f"{first:.3f}", f"{again:.3f}"])
            rows[-1].append(f"{again - first:+.3f}")
    return rows


def overlap_table(by_seed: list[dict]) -> str:
    """Laundering cases per group, averaged over the seeds."""
    rows = []
    for group in by_seed[0]:
        cases = [found[group][0] for found in by_seed]
        caught = np.mean([found[group][1] for found in by_seed])
        row = [group, f"{np.mean(cases):.1f}", ", ".join(map(str, cases))]
        rows.append([*row, f"{caught:.1f}"])
    header = ["Caught by", "Cases (mean)", "Each seed", "Of these, the blend catches"]
    return table(header, rows)


def pattern_table(patterns: dict) -> str:
    """Recall by pattern. The result compares the blend with LightGBM + graph."""
    rows = []
    for name in [*patterns[LIGHTGBM], None]:
        if name is None:
            recall = {model: together(found) for model, found in patterns.items()}
            cases = sum(patterns[LIGHTGBM][p][1] for p in TARGETS)
        else:
            recall = {model: found[name][0] for model, found in patterns.items()}
            cases = patterns[LIGHTGBM][name][1]
        new = {"mean": recall[BLEND]}
        gap, noise, result = goal_two(new, recall[LIGHTGBM], cases)
        title = name or "the four * together"
        rows.append([title + ("*" if name in TARGETS else ""), str(cases)])
        rows[-1] += [f"{recall[model]:.1%}" for model in patterns]
        rows[-1] += [f"{gap * 100:+.1f}", f"{noise * 100:.1f}", result]
    return table(["Pattern", "Cases", *patterns, "Gap", "Noise", "Result"], rows)


def main() -> None:
    cfg, base = load_config("blend"), load_config("baselines")
    choice = json.loads((ROOT / cfg["choice"]).read_text(encoding="utf-8"))
    weight, k = choice["weight"], base["pattern_alerts"]
    frozen = json.loads((ROOT / base["numbers"]).read_text(encoding="utf-8"))["folds"]
    results, counts, patterns = {}, {}, {}
    for fold in base["folds"]:
        rows, lightgbm, gine = load_fold(cfg, base, fold)
        models = {
            LIGHTGBM: lightgbm,
            GINE: gine,
            BLEND: blends(lightgbm, gine, weight),
            CONTROL: control(lightgbm, cfg),
        }
        results[fold] = {
            name: average([evaluate(rows, s, base["alerts_per_day"]) for s in scores])
            for name, scores in models.items()
        }
        expected = frozen[fold][MODEL]["all"]["pr_auc"]["mean"]
        ours = results[fold][LIGHTGBM]["all"]["pr_auc"]["mean"]
        if not np.isclose(ours, expected, rtol=0, atol=1e-6):
            raise SystemExit(f"LightGBM scores {ours} on fold {fold}, not {expected}")
        counts[fold] = [
            overlap(rows, *three, k)
            for three in zip(lightgbm, gine, models[BLEND], strict=True)
        ]
        patterns[fold] = {
            name: pattern_recall(rows, scores, k) for name, scores in models.items()
        }

    checks = decide(results["B"])
    met = {old: sum(check[-1] for check in found) for old, found in checks.items()}
    use = all(met[old] == len(checks[old]) for old in checks)
    final = f"the blend, with a GINE share of {weight}" if use else LIGHTGBM
    passed = "; ".join(f"{met[o]} of {len(checks[o])} against {o}" for o in checks)

    parts = [
        "# Blending LightGBM + graph with the GINE: validation results",
        "Generated by `python -m src.blend.check`. Do not edit by hand. The "
        "[plan](blend_plan.md) was committed before any blended score was computed.",
        "**No test-set numbers here.** 9-10 September has not been scored.",
        "## Result",
        f"**Final model: {final}.** The blend {'passes' if use else 'does not pass'} "
        f"every check on fold B. Checks met: {passed}.",
        "- Mean ± standard deviation over 3 seeds, or 3 pairs of seeds for the "
        "control.\n"
        "- Clearly better or worse means the gap is larger than the two spreads added "
        "together.",
        "## The weight, chosen on fold A only",
        table(
            ["GINE weight", "Mean PR-AUC, all payments", "Chosen"],
            [
                [w, f"{score:.4f}", "yes" if float(w) == weight else ""]
                for w, score in choice["fold_a_pr_auc"].items()
            ],
        ),
    ]
    metrics = [("pr_auc", "PR-AUC")]
    metrics += [(f"precision@{n}", f"P@{n}") for n in base["alerts_per_day"]]
    metrics += [(f"recall@{n}", f"R@{n}") for n in base["alerts_per_day"]]
    for fold, found in results.items():
        lines = [
            [name, title, *(show(by_view[view][m]) for m, _ in metrics)]
            for view, title in VIEWS.items()
            for name, by_view in found.items()
        ]
        seen = " The weight was chosen here, so this is optimistic." * (fold == "A")
        parts += [
            f"## Fold {fold}",
            f"The blend uses a GINE weight of {weight}.{seen}",
            table(["Model", "View", *(title for _, title in metrics)], lines),
        ]
    for old, found in checks.items():
        parts += [
            f"## Fold B checks against {old}",
            table(
                ["View", "Metric", "Blend", old, "Gap", "Result", "Met"],
                [
                    [where, metric, show(a), show(b)]
                    + [f"{a['mean'] - b['mean']:+.4f}", result, "yes" if ok else "no"]
                    for where, metric, a, b, result, ok in found
                ],
            ),
        ]
    parts += [
        f"## Who catches what, at {k} alerts per day",
        "Laundering cases among all payments, averaged over the three seeds. Each "
        "model has its own alerts, so LightGBM + graph and the GINE together have up "
        "to twice as many as the blend.",
    ]
    for fold, by_seed in counts.items():
        parts += [f"### Fold {fold}", overlap_table(by_seed)]
    parts += [
        f"## Recall by pattern, top {k} per day",
        "The result compares the blend with LightGBM + graph. Gap and noise (about two "
        "standard errors) are in percentage points. This decides nothing.",
    ]
    for fold, found in patterns.items():
        parts += [f"### Fold {fold}", pattern_table(found)]
    parts += [
        "## The retrained GINE runs",
        "These runs finished before scores were kept, so they were trained again with "
        "the same code and settings. A GPU does not repeat a run exactly. The "
        "[published table](gnn_reverse.md) keeps the first runs. PR-AUC on all "
        f"payments after epoch {cfg['epoch']}:",
        table(["Fold and seed", "Published", "Retrained", "Gap"], retrained_rows(cfg)),
        "## Limits",
        "- Fold B is not completely fresh. It helped to choose LightGBM's settings, "
        "the GINE's epoch and which network to blend. Only the weight had not seen "
        "it.\n"
        "- The control's three blends share models, so their spread is probably too "
        "small.\n"
        "- Both models use payment facts that look like simulator settings.",
    ]
    (ROOT / cfg["report"]).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    numbers = {
        "weight": weight,
        "use_blend": use,
        "checks_met": met,
        "results": results,
        "overlap": counts,
        "patterns": patterns,
    }
    text = json.dumps(numbers, indent=2)
    (ROOT / cfg["numbers"]).write_text(text + "\n", encoding="utf-8")
    print(f"Final model: {final}. Wrote {cfg['report']}")


if __name__ == "__main__":
    main()
