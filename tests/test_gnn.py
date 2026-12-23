"""Prove that a GNN score depends only on strictly earlier minutes."""

import pytest
import torch

from src.gnn.data import NUMERIC, build_graph, category_sizes
from src.gnn.model import PlainGINE
from src.gnn.sampler import History
from tests.helpers import RATES, make_payments, rename_ids, scramble

HOURS = 24
LIMITS = [5, 3]


@pytest.fixture(scope="module")
def model():
    """Random weights are enough: a leak is a path through the network."""
    torch.manual_seed(0)
    net = PlainGINE(category_sizes(RATES), HOURS, hidden=16, dropout=0.1, layers=2)
    net.fit_scaling(build_graph(make_payments(), RATES).numeric, base_rate=0.5)
    return net.eval()


@torch.no_grad()
def scores(net, df) -> torch.Tensor:
    """Score one payment at a time, so equal inputs give exactly equal scores."""
    graph = build_graph(df, RATES)
    history = History(graph, HOURS)
    one_by_one = torch.arange(len(df)).split(1)
    return torch.cat([net(graph, history.sample(i, LIMITS)) for i in one_by_one])


@pytest.mark.parametrize("seed", range(3))
def test_changing_later_payments_changes_no_score(model, seed):
    df = make_payments(seed=seed)
    later = df["timestamp"] > df["timestamp"].iloc[300]
    before, after = scores(model, df), scores(model, scramble(df, later))
    keep = torch.from_numpy(~later.to_numpy())
    assert torch.equal(before[keep], after[keep])
    assert not torch.equal(before[~keep], after[~keep])  # the change was real


def test_removing_later_payments_changes_no_score(model):
    df = make_payments()
    past = df["timestamp"] <= df["timestamp"].iloc[300]
    keep = torch.from_numpy(past.to_numpy())
    assert torch.equal(scores(model, df)[keep], scores(model, df[past]))


def test_changing_other_payments_in_the_same_minute_changes_no_score(model):
    df = make_payments()
    before, checked = scores(model, df), 0
    for i in range(0, len(df), 20):
        others = (df["timestamp"] == df.loc[i, "timestamp"]) & (df.index != i)
        if others.any():
            assert scores(model, scramble(df, others))[i] == before[i]
            checked += 1
    assert checked > 10


def test_changing_earlier_payments_does_change_scores(model):
    """Without this, the tests above could pass on a model that ignores history."""
    df = make_payments()
    now = df["timestamp"].iloc[300]
    earlier = df["timestamp"] < now
    keep = torch.from_numpy((df["timestamp"] == now).to_numpy())
    assert not torch.equal(
        scores(model, df)[keep], scores(model, scramble(df, earlier))[keep]
    )


def test_labels_and_ids_are_not_used(model):
    df = make_payments()
    flipped = df.assign(is_laundering=1 - df["is_laundering"], pattern="cycle")
    assert torch.equal(scores(model, df), scores(model, flipped))
    assert torch.equal(scores(model, df), scores(model, rename_ids(df)))


def test_payments_scored_together_do_not_affect_each_other(model):
    graph = build_graph(make_payments(), RATES)
    history = History(graph, HOURS)
    with torch.no_grad():
        together = model(graph, history.sample(torch.arange(600), LIMITS))
    alone = scores(model, make_payments())
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-5)


def test_sampler_matches_slow_version():
    df = make_payments()
    graph = build_graph(df, RATES)
    history = History(graph, HOURS)
    sender, receiver, minute = (
        t.tolist() for t in (graph.sender, graph.receiver, graph.minute)
    )

    def slow(account, before, limit):
        found = [
            j
            for j in range(len(df))
            if receiver[j] == account
            and sender[j] != receiver[j]
            and before - HOURS * 60 <= minute[j] < before
        ]
        return sorted(minute[j] for j in found)[-limit:]

    for i in range(0, len(df), 15):
        tree = history.sample(torch.tensor([i]), LIMITS)
        links = list(zip(tree.source.tolist(), tree.target.tolist(), strict=True))
        payment = dict(zip(tree.source.tolist(), tree.payment.tolist(), strict=True))
        account = {0: sender[i], 1: receiver[i]}
        account |= {node: sender[p] for node, p in payment.items()}
        first_hop = {s for s, t in links if t < 2}
        for node in {0, 1} | first_hop:
            got = sorted(minute[payment[s]] for s, t in links if t == node)
            limit = LIMITS[0] if node < 2 else LIMITS[1]
            assert got == slow(account[node], minute[i], limit)
            # Every message comes from a payment that really went to this account.
            assert all(
                receiver[payment[s]] == account[node] for s, t in links if t == node
            )
        assert (tree.age > 0).all()


def test_dropped_facts_have_no_effect():
    df = make_payments()
    graph = build_graph(df, RATES)
    drop = ("payment_format", "payment_currency", "receiving_currency", "hour")
    net = PlainGINE(category_sizes(RATES), HOURS, 16, 0.1, layers=2, drop=drop).eval()
    tree = History(graph, HOURS).sample(torch.arange(50), LIMITS)
    before = net(graph, tree)
    graph.categorical = torch.zeros_like(graph.categorical)
    for name in ("hour_sin", "hour_cos"):
        graph.numeric[:, NUMERIC.index(name)] = 7
    assert torch.equal(before, net(graph, tree))
