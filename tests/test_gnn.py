"""Prove that a GNN score depends only on strictly earlier minutes.

Each rule is a check that raises `Leak` when it is broken. The models must pass
every check, and deliberately broken versions must fail the check meant for them.
"""

from dataclasses import dataclass, replace

import pandas as pd
import pytest
import torch

from src.gnn.data import NUMERIC, build_graph, category_sizes
from src.gnn.model import PaymentGINE
from src.gnn.sampler import History
from tests.helpers import RATES, add_keys, make_payments, rename_ids, scramble

HOURS = 24
LIMITS = [5, 3]
VARIANTS = {
    "raw": {},
    "reverse": {"reverse": True},
    "reverse_ego": {"reverse": True, "ego": True},
}


class Leak(AssertionError):
    """A score used something it must not see."""


def same(before: torch.Tensor, after: torch.Tensor) -> None:
    if not torch.equal(before, after):
        raise Leak


def renumber(graph, seed: int = 0):
    """Give every account another number. Who paid whom stays the same."""
    accounts = int(max(graph.sender.max(), graph.receiver.max())) + 1
    new = torch.randperm(accounts, generator=torch.Generator().manual_seed(seed))
    return replace(graph, sender=new[graph.sender], receiver=new[graph.receiver])


@dataclass
class Scorer:
    """A model with random weights is enough: a leak is a path through the network."""

    net: PaymentGINE
    reverse: bool
    history: type = History  # replaced to plant a leak
    prepare: object = staticmethod(lambda graph: graph)  # the same

    @torch.no_grad()
    def graph_scores(self, graph, rows=None, size: int = 1) -> torch.Tensor:
        """Score one payment at a time, so equal inputs give exactly equal scores."""
        history = self.history(graph, HOURS)
        rows = torch.arange(len(graph.minute)) if rows is None else torch.tensor(rows)
        return torch.cat(
            [
                self.net(graph, history.sample(batch, LIMITS, self.reverse))
                for batch in rows.split(size)
            ]
        )

    def scores(self, df, rows=None) -> torch.Tensor:
        return self.graph_scores(self.prepare(build_graph(df, RATES)), rows)


def make_scorer(name: str) -> Scorer:
    options = VARIANTS[name]
    torch.manual_seed(0)
    net = PaymentGINE(
        category_sizes(RATES), HOURS, hidden=16, dropout=0.1, layers=2, **options
    )
    net.fit_scaling(build_graph(make_payments(), RATES).numeric, base_rate=0.5)
    return Scorer(net.eval(), options.get("reverse", False))


@pytest.fixture(scope="module", params=VARIANTS)
def scorer(request):
    return make_scorer(request.param)


# The checks


def check_later_payments(scorer, seed=0):
    """Changing or removing later payments changes no score."""
    df = make_payments(seed=seed)
    past = df["timestamp"] <= df["timestamp"].iloc[300]
    keep = torch.from_numpy(past.to_numpy(copy=True))
    before, after = scorer.scores(df), scorer.scores(scramble(df, ~past))
    assert not torch.equal(before[~keep], after[~keep])  # the change was real
    same(before[keep], after[keep])
    same(before[keep], scorer.scores(df[past]))


def check_same_minute(scorer):
    """Changing other payments in the scored minute changes no score."""
    df = make_payments()
    before, checked = scorer.scores(df), 0
    for i in range(0, len(df), 10):
        others = (df["timestamp"] == df.loc[i, "timestamp"]) & (df.index != i)
        if others.any():
            same(before[[i]], scorer.scores(scramble(df, others), rows=[i]))
            checked += 1
    assert checked > 20


def check_labels(scorer):
    """Labels and pattern tags are not used, neither the payment's own nor others'."""
    df = make_payments()
    flipped = df.assign(is_laundering=1 - df["is_laundering"], pattern="cycle")
    same(scorer.scores(df), scorer.scores(flipped))


def check_new_ids(scorer):
    """Account and bank IDs are not used."""
    df = make_payments()
    same(scorer.scores(df), scorer.scores(rename_ids(df)))


def check_new_numbers(scorer):
    """Nor is the number an account has in the graph.

    Accounts are numbered in order of appearance, so new IDs keep the old numbers.
    That is why this needs a check of its own.
    """
    graph = scorer.prepare(build_graph(make_payments(), RATES))
    same(scorer.graph_scores(graph), scorer.graph_scores(renumber(graph)))


def check_scored_together(scorer):
    """Payments scored together do not affect each other."""
    graph = scorer.prepare(build_graph(make_payments(), RATES))
    alone, together = scorer.graph_scores(graph), scorer.graph_scores(graph, size=600)
    if not torch.allclose(together, alone, atol=1e-5, rtol=1e-5):
        raise Leak


# The models pass every check


@pytest.mark.parametrize("seed", range(3))
def test_later_payments_are_not_used(scorer, seed):
    check_later_payments(scorer, seed)


@pytest.mark.parametrize(
    "check",
    [
        check_same_minute,
        check_labels,
        check_new_ids,
        check_new_numbers,
        check_scored_together,
    ],
)
def test_no_leak(scorer, check):
    check(scorer)


# Planted leaks: each check catches the mistake it is there for


def look_ahead(minutes: int, sent: bool, hop: int | None = None) -> type:
    """A history that sees payments made up to `minutes` - 1 after the limit."""

    class Broken(History):
        def latest(self, is_sent, account, before, limit):
            if is_sent == sent and hop in (None, LIMITS.index(limit) + 1):
                before = before + minutes
            return super().latest(is_sent, account, before, limit)

    return Broken


def changed_marks(marks) -> type:
    """A history with other ego marks: marks(graph, tree, node accounts, payments)."""

    class Broken(History):
        def sample(self, scored, limits, reverse=False):
            tree, g = super().sample(scored, limits, reverse), self.graph
            # Rebuild which account, and which scored payment, each node stands for.
            other = torch.where(
                tree.sent, g.receiver[tree.payment], g.sender[tree.payment]
            )
            account = torch.cat([g.sender[scored], g.receiver[scored], other])
            minute = g.minute[tree.payment] + tree.age
            assert len(account) == tree.num_nodes
            return replace(tree, ego=marks(g, scored, account, minute))

    return Broken


def account_number(g, scored, account, minute):
    return account.float()


def everyone_in_the_batch(g, scored, account, minute):
    """What Multi-GNN does. Harmless one at a time, but not when scored together."""
    return torch.isin(account, torch.cat([g.sender[scored], g.receiver[scored]]))


def will_be_paid_later(g, scored, account, minute):
    """Marks accounts that the scored sender pays at any time, even afterwards."""
    ever_paid = g.receiver[torch.isin(g.sender, g.sender[scored])]
    return torch.isin(account, ever_paid)


def label_in_amount(graph):
    numeric = graph.numeric.clone()
    numeric[:, NUMERIC.index("amount_usd")] += graph.label
    return replace(graph, numeric=numeric)


HISTORY_LEAKS = {
    "sent, same minute": (look_ahead(1, sent=True), check_same_minute),
    "sent, same minute, second hop only": (
        look_ahead(1, sent=True, hop=2),
        check_same_minute,
    ),
    "sent, next hour": (look_ahead(60, sent=True), check_later_payments),
    "sent, next hour, second hop only": (
        look_ahead(60, sent=True, hop=2),
        check_later_payments,
    ),
    "received, same minute": (look_ahead(1, sent=False), check_same_minute),
    "received, next hour": (look_ahead(60, sent=False), check_later_payments),
    "mark uses later payments": (
        changed_marks(will_be_paid_later),
        check_later_payments,
    ),
    "mark holds the account number": (
        changed_marks(account_number),
        check_new_numbers,
    ),
    "mark covers the whole batch": (
        changed_marks(everyone_in_the_batch),
        check_scored_together,
    ),
}


@pytest.mark.parametrize("name", HISTORY_LEAKS)
def test_planted_history_leak_is_caught(name):
    history, check = HISTORY_LEAKS[name]
    with pytest.raises(Leak):
        check(replace(make_scorer("reverse_ego"), history=history))


def test_planted_label_is_caught():
    with pytest.raises(Leak):
        check_labels(replace(make_scorer("reverse_ego"), prepare=label_in_amount))


# History is used, and used correctly


def test_changing_earlier_payments_does_change_scores(scorer):
    """Without this, the checks above could pass on a model that ignores history."""
    df = make_payments()
    now = df["timestamp"].iloc[300]
    rows = df.index[df["timestamp"] == now].tolist()
    changed = scramble(df, df["timestamp"] < now)
    assert not torch.equal(scorer.scores(df, rows), scorer.scores(changed, rows))


def test_only_reverse_models_see_what_an_account_sent():
    """A pays C, then A pays B. Only the first payment's amount is changed."""
    df = make_payments().iloc[:2].reset_index(drop=True)
    df["timestamp"] = [
        pd.Timestamp("2022-09-01 10:00"),
        pd.Timestamp("2022-09-01 11:00"),
    ]
    df["from_bank"], df["from_account"] = "0", "0"
    df["to_bank"], df["to_account"] = "1", ["1", "2"]
    df = add_keys(df)
    changed = df.assign(amount_paid=[df["amount_paid"][0] * 5, df["amount_paid"][1]])
    for name, sees_it in {"raw": False, "reverse": True, "reverse_ego": True}.items():
        scorer = make_scorer(name)
        equal = torch.equal(scorer.scores(df, [1]), scorer.scores(changed, [1]))
        assert equal != sees_it


def test_only_the_ego_model_uses_the_marks():
    graph = build_graph(make_payments(), RATES)
    tree = History(graph, HOURS).sample(torch.arange(300, 350), LIMITS, reverse=True)
    flipped = replace(tree, ego=~tree.ego)
    for name, uses_it in {"reverse": False, "reverse_ego": True}.items():
        net = make_scorer(name).net
        assert torch.equal(net(graph, tree), net(graph, flipped)) != uses_it


@pytest.mark.parametrize("reverse", [False, True])
def test_sampler_matches_slow_version(reverse):
    df = make_payments()
    graph = build_graph(df, RATES)
    history = History(graph, HOURS)
    sender, receiver, minute = (
        t.tolist() for t in (graph.sender, graph.receiver, graph.minute)
    )

    def slow(sent, account, before, limit):
        found = [
            j
            for j in range(len(df))
            if (sender if sent else receiver)[j] == account
            and sender[j] != receiver[j]
            and before - HOURS * 60 <= minute[j] < before
        ]
        return sorted(minute[j] for j in found)[-limit:]

    for i in range(0, len(df), 15):
        tree = history.sample(torch.tensor([i]), LIMITS, reverse)
        links = list(
            zip(
                tree.source.tolist(),
                tree.target.tolist(),
                tree.payment.tolist(),
                tree.sent.tolist(),
                strict=True,
            )
        )
        account = {0: sender[i], 1: receiver[i]}
        account |= {s: (receiver if sent else sender)[p] for s, _, p, sent in links}
        first_hop = {s for s, t, _, _ in links if t < 2}
        for node in {0, 1} | first_hop:
            limit = LIMITS[0] if node < 2 else LIMITS[1]
            for sent in (False, True):
                mine = [p for _, t, p, way in links if t == node and way == sent]
                expected = slow(sent, account[node], minute[i], limit)
                if sent and not reverse:
                    expected = []
                assert sorted(minute[p] for p in mine) == expected
                # Every message comes from a payment this account really made or got.
                end = sender if sent else receiver
                assert all(end[p] == account[node] for p in mine)
        assert (tree.age > 0).all()
        assert tree.age.tolist() == [minute[i] - minute[p] for _, _, p, _ in links]
        # A mark says exactly: this node is the scored sender or receiver.
        own = {sender[i], receiver[i]}
        assert tree.ego.dtype == torch.bool
        assert tree.ego.tolist() == [account[n] in own for n in range(tree.num_nodes)]


def test_dropped_facts_have_no_effect():
    df = make_payments()
    graph = build_graph(df, RATES)
    drop = ("payment_format", "payment_currency", "receiving_currency", "hour")
    net = PaymentGINE(category_sizes(RATES), HOURS, 16, 0.1, layers=2, drop=drop).eval()
    tree = History(graph, HOURS).sample(torch.arange(50), LIMITS)
    before = net(graph, tree)
    graph.categorical = torch.zeros_like(graph.categorical)
    for name in ("hour_sin", "hour_cos"):
        graph.numeric[:, NUMERIC.index(name)] = 7
    assert torch.equal(before, net(graph, tree))
