"""Saving must not change training, and a saved model must give its scores back."""

import numpy as np
import pytest
import torch

from src.gnn.data import build_graph, category_sizes
from src.gnn.sampler import History
from src.gnn.saved import load_model, load_scores
from src.gnn.train import predict, train_one
from tests.helpers import RATES, make_payments
from tests.test_gnn import HOURS, LIMITS, VARIANTS

CFG = {
    "history_hours": HOURS,
    "neighbours": LIMITS,
    "model": {"hidden": 16, "dropout": 0.1},
    "training": {
        "epochs": 3,
        "batch_size": 64,
        "score_batch_size": 100,
        "learning_rate": 0.01,
        "decay": "cosine",
    },
}
BASE = {"quirks": [], "alerts_per_day": [10], "pattern_alerts": 10}


@pytest.mark.parametrize("name", VARIANTS)
def test_saving_changes_nothing_and_reloads_exactly(name, tmp_path):
    rows = make_payments().assign(pattern=None)
    graph, sizes = build_graph(rows, RATES), category_sizes(RATES)
    history, variant = (
        History(graph, HOURS),
        {"drop": [], "layers": 2, **VARIANTS[name]},
    )
    train, val = np.arange(400), np.arange(400, 600)

    def run(folder):
        epochs = train_one(
            graph, history, sizes, rows, train, val, variant, 0, CFG, BASE, folder
        )
        timed = ("seconds", "train_seconds")
        return [{k: v for k, v in e.items() if k not in timed} for e in epochs]

    assert run(None) == run(tmp_path)

    def sample(batch):
        return history.sample(batch, LIMITS, variant.get("reverse", False))

    all_scores = []
    for epoch in (1, 2, 3):
        payments, saved = load_scores(tmp_path, epoch)
        assert np.array_equal(payments, val)
        model = load_model(tmp_path, epoch)
        again = predict(model, graph, sample, torch.from_numpy(payments), 100)
        assert np.array_equal(again, saved)
        all_scores.append(saved)
    assert not np.array_equal(all_scores[0], all_scores[2])  # really one per epoch
