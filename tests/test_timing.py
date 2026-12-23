import pytest

from src.gnn.timing import run_hours, split_sessions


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
