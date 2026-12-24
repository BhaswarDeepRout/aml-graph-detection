import pytest

from src.gnn.curves import best_epochs, still_improving
from src.gnn.first_look import decide
from src.gnn.report import goal_one, goal_two
from src.gnn.reverse_report import pick


def run(*pr_auc):
    return {"epochs": [{"metrics": {"all": {"pr_auc": x}}} for x in pr_auc]}


def test_best_epoch_and_still_improving():
    late = {"A": [run(1, 2, 3, 4), run(1, 2, 4, 3)], "B": [run(4, 1, 1, 1)]}
    assert best_epochs(late) == {"A": [4, 3], "B": [1]}
    assert still_improving(late)
    half = {"A": [run(1, 2, 3, 4)], "B": [run(4, 1, 1, 1)]}
    assert not still_improving(half)


def results(mean, precision=0.9):
    metrics = {"pr_auc": mean, "recall@500": mean, "recall@1000": mean}
    metrics["precision@100"] = precision
    view = {name: {"mean": x, "sd": 0.01} for name, x in metrics.items()}
    return {fold: {"all": view, "ach": view} for fold in ("A", "B")}


@pytest.mark.parametrize(
    ("new", "precision", "met"),
    [(0.55, 0.9, 14), (0.515, 0.9, 2), (0.40, 0.9, 2), (0.55, 0.8, 12)],
)
def test_goal_one_needs_a_gap_larger_than_both_spreads(new, precision, met):
    checks = goal_one(results(new, precision), results(0.5))
    assert len(checks) == 14
    assert sum(check[-1] for check in checks) == met


def test_goal_two_needs_a_gap_larger_than_the_noise():
    # Two standard errors at 50% recall and 100 cases are 10 percentage points.
    assert goal_two({"mean": 0.61}, 0.5, 100)[2] == "better"
    assert goal_two({"mean": 0.59}, 0.5, 100)[2] == "no clear difference"
    assert goal_two({"mean": 0.39}, 0.5, 100)[2] == "worse"


def test_rule_for_more_gpu_time():
    assert decide({"raw": 0.3, "reverse": 0.4, "reverse_ego": 0.4}) == (True, True)
    assert decide({"raw": 0.4, "reverse": 0.4, "reverse_ego": 0.5}) == (False, True)
    assert decide({"raw": 0.3, "reverse": 0.4, "reverse_ego": 0.39}) == (True, False)


def test_pick_is_the_best_mean_pr_auc():
    assert pick({"raw": [0.1, 0.3, 0.2], "reverse": [0.2, 0.25, 0.4]}) == "reverse"
