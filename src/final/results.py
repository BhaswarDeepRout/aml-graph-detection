"""Work out every result from the saved scores. This never scores a payment.

Usage: python -m src.final.results --rehearsal
       python -m src.final.results --test

It can be run again at any time. The rehearsal also writes down the F1 thresholds
for the test, and compares its numbers with the published validation results.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.report import VIEWS, show, table
from src.baselines.validate import average
from src.config import ROOT, load_config
from src.evaluation.metrics import evaluate, f1_at
from src.evaluation.patterns import pattern_recall
from src.final.bootstrap import gaps
from src.final.models import BLEND, BOOSTED, FINAL, GINE, LOGISTIC, RULES, TABULAR
from src.final.run_once import read_log

SINGLE = [GINE, TABULAR, LOGISTIC, *RULES]
MODELS = [FINAL, BLEND, *SINGLE]
SEEDED = [FINAL, BLEND, GINE, TABULAR]
BOTH = "both days"
MAIN = "both pr_auc"
# Published numbers have to come back this closely. See the plan.
EXACT, ROUNDED = 1e-6, 5e-4


def score_path(folder: Path, name: str, seed: int) -> Path:
    short = "".join(c if c.isalnum() else "_" for c in name.lower())
    return folder / f"{short}_seed{seed}.npy"


def read_scores(folder: Path) -> tuple[pd.DataFrame, dict[str, list]]:
    facts, scores = pd.read_parquet(folder / "payments.parquet"), {}
    for name in MODELS:
        seeds = load_config("baselines_frozen")["seeds"] if name in SEEDED else [0]
        scores[name] = [np.load(score_path(folder, name, seed)) for seed in seeds]
        if any(len(s) != len(facts) for s in scores[name]):
            raise SystemExit(f"{name}: not one score per payment")
    return facts, scores


def find_thresholds(facts, scores) -> dict:
    """The threshold with the best F1 for each model, seed and view."""
    found = {}
    for name, runs in scores.items():
        results = [evaluate(facts, s, ks=[]) for s in runs]
        found[name] = [{v: r[v]["threshold"] for v in VIEWS} for r in results]
    return found


def evaluate_scope(facts, scores, rows: np.ndarray, thresholds: dict) -> dict:
    """All metrics on the payments in `rows`. F1 uses the thresholds given."""
    part, out = facts[rows].reset_index(drop=True), {}
    label = part["is_laundering"].to_numpy().astype("int64")
    masks = {"all": np.full(len(part), True)}
    masks["ach"] = (part["payment_format"] == "ACH").to_numpy(dtype=bool)
    for name, runs in scores.items():
        found = []
        for score, limits in zip(runs, thresholds[name], strict=True):
            result = evaluate(
                part, score[rows], load_config("baselines")["alerts_per_day"]
            )
            for view, mask in masks.items():
                del result[view]["threshold"]
                result[view]["f1"] = f1_at(label[mask], score[rows][mask], limits[view])
            found.append(result)
        out[name] = average(found)
        out[name]["pr_auc_each_seed"] = [r["all"]["pr_auc"] for r in found]
    return out


def published() -> tuple[dict, dict]:
    """Published validation numbers on 7-8 September: metrics, and pattern recall."""
    read = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))  # noqa: E731
    frozen, mixed = (
        read(load_config("baselines")["numbers"]),
        read("reports/blend.json"),
    )
    metrics = {n: frozen["folds"]["B"][n] for n in [*RULES, LOGISTIC]}
    metrics[FINAL] = frozen["folds"]["B"][BOOSTED[FINAL]]
    metrics[TABULAR] = frozen["folds"]["B"]["Tabular, 1 Sep as history"]
    metrics |= {n: mixed["results"]["B"][n] for n in (GINE, BLEND)}
    patterns = {FINAL: frozen["patterns"][BOOSTED[FINAL]]}
    patterns |= {n: mixed["patterns"]["B"][n] for n in (GINE, BLEND)}
    return metrics, patterns


def compare_with_published(results: dict, patterns: dict) -> list[list]:
    """[model, numbers compared, largest difference, allowed, passed]."""
    rows, (metrics, known_patterns) = [], published()
    for name in MODELS:
        ours, known = results[BOTH][name], metrics[name]
        differences = [
            abs(ours[view][m][part] - known[view][m][part])
            for view in VIEWS
            for m in ours[view]
            for part in ("mean", "sd")
        ]
        for pattern, (recall, cases) in known_patterns.get(name, {}).items():
            differences.append(abs(patterns[name][pattern][0] - recall))
            differences.append(abs(patterns[name][pattern][1] - cases))
        allowed = ROUNDED if name in (GINE, BLEND) else EXACT
        worst = max(differences)
        rows.append([name, len(differences), worst, allowed, worst <= allowed])
    return rows


def beats_all(intervals: dict) -> bool:
    """Question 1: is the whole interval above zero against every single model?"""
    return all(intervals[FINAL, name][MAIN]["low"] > 0 for name in SINGLE)


def blend_answer(found: dict) -> str:
    """Question 2, in the words of the plan."""
    if found["gap"] <= 0:
        return "the gain does not hold"
    if found["low"] > 0:
        return "the gain holds"
    return "same direction, but not shown"


def interval(found: dict) -> str:
    return f"{found['gap']:+.3f} ({found['low']:+.3f} to {found['high']:+.3f})"


def write(mode: str) -> None:
    cfg, base = load_config("final"), load_config("baselines")
    rehearsal, paths = mode == "rehearsal", cfg[mode]
    folder = ROOT / paths["scores"]
    if not rehearsal:
        runs = read_log(ROOT / cfg["run_log"])
        if not runs or "finished" not in runs[-1]:
            raise SystemExit("The test has not been run to the end.")
        folder = folder / f"run_{len(runs)}"
    facts, scores = read_scores(folder)
    limits_path = ROOT / cfg["thresholds"]
    if rehearsal:
        thresholds = find_thresholds(facts, scores)
        text = json.dumps(thresholds, indent=2)
        limits_path.write_text(text + "\n", encoding="utf-8")
    else:
        thresholds = json.loads(limits_path.read_text(encoding="utf-8"))

    day = facts["timestamp"].dt.normalize()
    scopes = {BOTH: np.full(len(facts), True)}
    scopes |= {
        f"{d:%a} {d.day} {d:%b}": (day == d).to_numpy() for d in sorted(day.unique())
    }
    results = {
        n: evaluate_scope(facts, scores, m, thresholds) for n, m in scopes.items()
    }
    patterns = {
        name: pattern_recall(facts, scores[name], base["pattern_alerts"])
        for name in SEEDED
    }
    pairs = [(BLEND, FINAL), *((FINAL, name) for name in SINGLE)]
    intervals = gaps(facts, scores, pairs, cfg["bootstrap"])
    parts = report(mode, scopes, facts, results, patterns, intervals)

    numbers = {
        "results": results,
        "patterns": patterns,
        "gaps": {f"{a} minus {b}": found for (a, b), found in intervals.items()},
        "question_1_beats_every_single_model": beats_all(intervals),
        "question_2_blend": blend_answer(intervals[BLEND, FINAL][MAIN]),
        "score_files_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.glob("*.npy"))
        },
    }
    failed = []
    if rehearsal:
        checks = compare_with_published(results, patterns)
        failed = [row[0] for row in checks if not row[-1]]
        numbers["compared_with_published"] = checks
        verdict = f"FAILED for {', '.join(failed)}" if failed else "PASSED"
        parts[3:3] = [
            f"## Rehearsal: {verdict}",
            "Every number published before is compared with the published one: "
            "all metrics, their spreads, and recall by pattern where it exists. "
            "The network's published scores came from a GPU, so they may differ in the "
            "last digits.",
            table(
                [
                    "Model",
                    "Numbers compared",
                    "Largest difference",
                    "Allowed",
                    "Result",
                ],
                [
                    [name, str(count), f"{worst:.1e}", f"{allowed:.0e}"]
                    + ["pass" if passed else "FAIL"]
                    for name, count, worst, allowed, passed in checks
                ],
            ),
        ]
    (ROOT / paths["report"]).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    text = json.dumps(numbers, indent=2)
    (ROOT / paths["numbers"]).write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {paths['report']}")
    if failed:
        raise SystemExit(f"Published numbers not reproduced: {', '.join(failed)}")


def report(mode, scopes, facts, results, patterns, intervals) -> list[str]:
    cfg, base = load_config("final"), load_config("baselines")
    rehearsal, k = mode == "rehearsal", base["pattern_alerts"]
    against_blend = intervals[BLEND, FINAL][MAIN]
    title = "Test rehearsal: 7-8 September" if rehearsal else "Test: 9-10 September"
    note = (
        "**This is a rehearsal on validation days that were used to choose the models. "
        "It says nothing new about them.** 9-10 September has not been scored."
        if rehearsal
        else "**9-10 September, scored once.** The final model was fixed beforehand: "
        f"{FINAL}."
    )
    parts = [
        f"# {title}",
        f"Generated by `python -m src.final.results --{mode}` from the saved scores. "
        "Do not edit by hand. The [plan](test_plan.md) was written first.",
        note,
        "## Main questions",
        "PR-AUC on all payments, both days together.\n\n"
        f"1. **Does {FINAL} beat every single model? "
        f"{'Yes' if beats_all(intervals) else 'No, or not clearly'}.**\n"
        f"2. **Does the blend's gain hold?** "
        f"{blend_answer(against_blend).capitalize()}: {interval(against_blend)}.",
        f"## Gaps with {cfg['bootstrap']['interval']}% intervals",
        f"All payments. {cfg['bootstrap']['resamples']:,} resamples of whole groups: a "
        "laundering scheme, or all other payments of one sender. The intervals do not "
        "cover other days or training with other seeds.",
    ]
    names = {"both": BOTH} | dict(
        zip(
            sorted(facts["timestamp"].dt.strftime("%Y-%m-%d").unique()),
            [scope for scope in scopes if scope != BOTH],
            strict=True,
        )
    )
    for metric, label in (
        ("pr_auc", "PR-AUC"),
        ("recall@500", "Recall at 500 alerts per day"),
        ("precision@100", "Precision at 100 alerts per day"),
    ):
        rows = [
            [f"{a} minus {b}", *(interval(found[f"{s} {metric}"]) for s in names)]
            for (a, b), found in intervals.items()
        ]
        parts += [f"### {label}", table(["Gap", *names.values()], rows)]

    metrics = [("pr_auc", "PR-AUC")]
    for n in base["alerts_per_day"]:
        metrics += [(f"precision@{n}", f"P@{n}"), (f"recall@{n}", f"R@{n}")]
    metrics.append(("f1", "F1"))
    label = facts["is_laundering"] == 1
    for scope, mask in scopes.items():
        parts += [
            f"## Results, {scope}",
            f"{mask.sum():,} payments, {(label & mask).sum():,} of them laundering. "
            "Mean ± standard deviation over the seeds. F1 uses the thresholds from "
            "7-8 September"
            + (", the same days, so it is the best F1." if rehearsal else "."),
        ]
        for view, words in VIEWS.items():
            rows = [
                [name, *(show(results[scope][name][view][m]) for m, _ in metrics)]
                for name in MODELS
            ]
            header = ["Model", *(t for _, t in metrics)]
            parts += [f"### {scope}, {words}", table(header, rows)]

    seeds = load_config("baselines_frozen")["seeds"]
    again = load_config("blend")["retrained"]["B"]
    rows = []
    for name in SEEDED:
        values = results[BOTH][name]["pr_auc_each_seed"]
        star = ["*" if s in again and name in (GINE, BLEND) else "" for s in seeds]
        rows.append([name, *(f"{v:.3f}{x}" for v, x in zip(values, star, strict=True))])
    first = patterns[FINAL]
    parts += [
        "## PR-AUC of each seed",
        "All payments, both days together. * uses the **retrained** GINE run, because "
        "the published run kept no weights.",
        table(["Model", *(f"Seed {s}" for s in seeds)], rows),
        f"## Recall by pattern, top {k} per day",
        "Both days together. Many groups are small.",
        table(
            ["Pattern", "Cases", *patterns],
            [
                [
                    p,
                    str(first[p][1]),
                    *(f"{found[p][0]:.1%}" for found in patterns.values()),
                ]
                for p in first
            ],
        ),
    ]
    return parts


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--test", action="store_true")
    write("test" if parser.parse_args().test else "rehearsal")


if __name__ == "__main__":
    main()
