"""The test is run once, sees no labels, and its intervals are worked out correctly."""

import subprocess

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluation.metrics import evaluate
from src.features.build import build_features
from src.final import run_once, score
from src.final.bootstrap import Ranked, gaps, measure, scopes_of
from src.final.feature_check import same_features, same_messages
from src.final.models import BLEND, FINAL
from src.final.results import MAIN, SINGLE, beats_all, blend_answer
from src.gnn.data import build_graph
from tests.helpers import RATES, make_payments, scramble

# --- Running once


def test_a_finished_test_does_not_run_again(tmp_path):
    log = tmp_path / "runs.json"
    assert run_once.start(log, "", "code", None) == 1
    run_once.finish(log)
    with pytest.raises(SystemExit, match="already run"):
        run_once.start(log, "", "code", None)
    assert run_once.start(log, "", "code", "power cut") == 2
    assert [r["override"] for r in run_once.read_log(log)] == [None, "power cut"]


def test_an_interrupted_test_goes_on_only_with_the_same_code(tmp_path):
    log = tmp_path / "runs.json"
    run_once.start(log, "", "code", None)
    assert run_once.start(log, "", "code", None) == 1
    assert len(run_once.read_log(log)) == 1
    with pytest.raises(SystemExit, match="other code"):
        run_once.start(log, "", "new code", None)


def test_changed_files_stop_the_test_before_it_is_logged(tmp_path):
    log = tmp_path / "runs.json"
    with pytest.raises(SystemExit, match="differ from the tag"):
        run_once.start(log, "configs/final.yaml", "code", None)
    assert not log.exists()


def test_changes_since_the_tag_are_found(tmp_path):
    def git(*command):
        who = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *who, *command], cwd=tmp_path, check=True)

    for name in ("src/a.py", "configs/a.yaml", "README.md"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("1\n")
    for name in run_once.FIXED[2:]:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "first")
    git("tag", run_once.TAG)
    (tmp_path / "README.md").write_text("2\n")
    assert run_once.changes_since_tag(tmp_path) == ""
    (tmp_path / "configs/a.yaml").write_text("2\n")
    (tmp_path / "src/new.py").write_text("2\n")
    changed = run_once.changes_since_tag(tmp_path)
    assert changed.split() == ["configs/a.yaml", "src/new.py"]


# --- Labels and later days


def fake_file(monkeypatch, tmp_path, df):
    patterns = tmp_path / "patterns.txt"
    patterns.write_text("")
    monkeypatch.setattr(score, "load_transactions", lambda *_: df)
    monkeypatch.setattr(score, "parse_patterns", lambda _: None)
    monkeypatch.setattr(
        score, "tag_patterns", lambda d, _: d.assign(attempt=pd.NA, pattern=pd.NA)
    )


def test_models_never_get_labels_or_later_days(monkeypatch, tmp_path):
    df = make_payments()
    fake_file(monkeypatch, tmp_path, df)
    payments, facts = score.load_until("2022-09-02")
    assert payments["timestamp"].max() < pd.Timestamp("2022-09-03")
    assert (payments["is_laundering"] == 0).all()
    assert facts["is_laundering"].sum() > 0  # kept for scoring only
    fake_file(monkeypatch, tmp_path, df.assign(is_laundering=1 - df["is_laundering"]))
    pd.testing.assert_frame_equal(payments, score.load_until("2022-09-02")[0])


def test_saved_scores_are_not_worked_out_again(tmp_path):
    score.save_scores(tmp_path, FINAL, 0, lambda: [1.0, 2.0])
    score.save_scores(tmp_path, FINAL, 0, lambda: pytest.fail("scored twice"))
    with pytest.raises(SystemExit, match="not numbers"):
        score.save_scores(tmp_path, FINAL, 1, lambda: [1.0, np.nan])
    assert len(list(tmp_path.iterdir())) == 1


# --- The feature check has to catch a leak


def test_feature_check_accepts_a_stored_file(tmp_path):
    new = build_features(make_payments(), RATES, [24])
    new.iloc[:400].to_parquet(tmp_path / "stored.parquet")
    stored = pd.read_parquet(tmp_path / "stored.parquet")
    assert same_features(new, stored)
    assert not same_features(new.iloc[:399], stored)
    other = stored.assign(payment_format=stored["payment_format"].iloc[::-1].array)
    assert not same_features(new, other)
    other = stored.assign(
        payment_format=stored["payment_format"].cat.add_categories("New")
    )
    assert not same_features(new, other)


def test_feature_check_catches_a_change():
    df = make_payments()
    past = df[df["timestamp"] <= df["timestamp"].iloc[400]]
    stored = build_features(past, RATES, [24])
    new = build_features(df, RATES, [24])
    assert same_features(new, stored)
    leaky = new.copy()
    # A count over the whole file, so later payments change it.
    leaky["pair_count_24h"] = df.groupby("sender")["sender"].transform("size")
    short = stored.copy()
    short["pair_count_24h"] = past.groupby("sender")["sender"].transform("size")
    assert not same_features(leaky, short)


def test_message_check_catches_a_change():
    cfg = {"history_hours": 48, "neighbours": [100, 100]}
    df = make_payments()
    past = df["timestamp"] <= df["timestamp"].iloc[400]
    stored = build_graph(df[past], RATES)
    assert same_messages(build_graph(df, RATES), stored, cfg)
    later = build_graph(scramble(df, ~past), RATES)
    assert same_messages(later, stored, cfg)
    earlier = build_graph(scramble(df, df.index < 50), RATES)
    assert not same_messages(earlier, stored, cfg)


# --- Intervals


def scored_payments(n=3000, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.3).astype(int)
    value = rng.normal(size=n) + label
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                np.sort(rng.choice(["2022-09-07", "2022-09-08"], n))
            ),
            "payment_format": "ACH",
            "is_laundering": label,
            "group": rng.integers(0, 500, n),
            "score": np.round(value, 1) if ties else value,
        }
    )


def measured(df, weight):
    label, value = df["is_laundering"].to_numpy(), df["score"].to_numpy()
    scopes = scopes_of(df)
    ranked = {s: Ranked(label[rows], value[rows]) for s, rows in scopes.items()}
    weights = {s: weight[rows] for s, rows in scopes.items()}
    total = {s: (weights[s] * label[rows]).sum() for s, rows in scopes.items()}
    return measure(ranked, weights, total)


@pytest.mark.parametrize("ties", [False, True])
def test_measures_agree_with_the_metrics_of_the_project(ties):
    df = scored_payments(ties=ties)
    known = evaluate(df, df["score"].to_numpy(), [100, 500])["all"]
    ours = measured(df, np.ones(len(df), dtype="uint8"))
    for name in ("pr_auc", "recall@500", "precision@100"):
        assert ours[f"both {name}"] == pytest.approx(known[name], abs=1e-12)
    day = df[df["timestamp"] == "2022-09-08"]
    known = evaluate(day, day["score"].to_numpy(), [100, 500])["all"]
    for name in ("pr_auc", "recall@500", "precision@100"):
        assert ours[f"2022-09-08 {name}"] == pytest.approx(known[name], abs=1e-12)


@pytest.mark.parametrize("ties", [False, True])
def test_a_weight_means_that_many_copies(ties):
    df = scored_payments(ties=ties)
    weight = np.random.default_rng(1).integers(0, 4, len(df))
    copies = df.loc[df.index.repeat(weight)].reset_index(drop=True)
    ours = measured(df, weight)
    known = evaluate(copies, copies["score"].to_numpy(), [100, 500])["all"]
    for name in ("pr_auc", "recall@500", "precision@100"):
        assert ours[f"both {name}"] == pytest.approx(known[name], abs=1e-12)


def test_gaps_repeat_exactly_and_contain_the_measured_gap():
    df = scored_payments()
    good = df["score"].to_numpy()
    noise = np.random.default_rng(2).normal(size=len(df))
    scores = {"good": [good], "same": [good], "bad": [good * 0.2 + noise]}
    pairs, cfg = [("good", "bad"), ("good", "same")], load_config("final")["bootstrap"]
    cfg = cfg | {"resamples": 200}
    found = gaps(df, scores, pairs, cfg)
    assert found == gaps(df, scores, pairs, cfg)
    main = found["good", "bad"][MAIN]
    assert 0 < main["low"] < main["gap"] < main["high"]
    assert set(found["good", "same"][MAIN].values()) == {0.0}


def test_resampling_whole_groups_gives_wider_intervals():
    # Every payment appears 20 times. As groups, that is no new information.
    df = scored_payments(400).loc[lambda d: d.index.repeat(20)].reset_index(drop=True)
    noise = np.random.default_rng(2).normal(size=400).repeat(20)
    scores = {"good": [df["score"].to_numpy()], "bad": [noise]}
    cfg = {"seed": 0, "resamples": 200, "interval": 95}

    def width(group):
        found = gaps(df.assign(group=group), scores, [("good", "bad")], cfg)
        return found["good", "bad"][MAIN]["high"] - found["good", "bad"][MAIN]["low"]

    assert width(np.arange(400).repeat(20)) > 3 * width(np.arange(8000))


def test_schemes_and_senders_form_the_groups():
    tagged = pd.DataFrame(
        {
            "sender": ["a", "a", "a", "b", "b"],
            "attempt": pd.array([7, pd.NA, pd.NA, 7, pd.NA], dtype="Int64"),
        }
    )
    assert score.resampling_groups(tagged).tolist() == [0, 1, 1, 0, 2]


# --- The answers to the two main questions


def test_answers_follow_the_plan():
    clear, unsure = {"gap": 0.1, "low": 0.01, "high": 0.2}, {"gap": 0.1, "low": -0.01}
    all_clear = {(FINAL, name): {MAIN: clear} for name in SINGLE}
    assert len(SINGLE) == 7
    assert BLEND not in SINGLE
    assert beats_all(all_clear)
    assert not beats_all(all_clear | {(FINAL, SINGLE[0]): {MAIN: unsure}})
    assert blend_answer(clear) == "the gain holds"
    assert blend_answer(unsure) == "same direction, but not shown"
    assert blend_answer({"gap": -0.1, "low": -0.2}) == "the gain does not hold"
