import json

import pytest

from src.gnn.timing import run_hours, split_sessions
from src.gnn.train import longest_run


def test_run_hours_scales_with_payments():
    epoch = {"train_seconds": 300.0, "seconds": 360.0}  # 1 s per 10 trained, 1 per 10
    sizes = {"A": (1000, 1200), "B": (3000, 600)}
    hours = run_hours(epoch, sizes, epochs=10)
    assert hours["B"] == pytest.approx(10 * 360 / 3600)
    assert hours["A"] == pytest.approx(10 * (100 + 120) / 3600)


def test_runs_are_never_split_between_sessions():
    assert split_sessions([3, 3, 3, 3], budget=8) == [6, 6]
    assert split_sessions([2, 2, 2], budget=8) == [6]
    with pytest.raises(SystemExit):
        split_sessions([9], budget=8)


def test_longest_run_prefers_the_same_variant(tmp_path):
    for variant, fold, seconds in [("raw", "A", 1), ("raw", "B", 2), ("slow", "B", 9)]:
        run = {"variant": variant, "fold": fold, "epochs": [{"seconds": seconds}] * 2}
        (tmp_path / f"{variant}_{fold}.json").write_text(json.dumps(run))
    assert longest_run(tmp_path, "raw", "B") == 4
    assert longest_run(tmp_path, "slow", "A") == 2  # none yet: slowest on the fold
    assert longest_run(tmp_path, "new", "B") == 18
    assert longest_run(tmp_path, "raw", "C") == 0
