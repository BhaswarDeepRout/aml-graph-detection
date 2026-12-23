"""Neighbour sampling that can only look back in time.

To score a payment made at minute t, start from its sender and its receiver.
For each, take the payments it received at minute < t, most recent first. Then do
the same for the accounts that sent those payments, still with minute < t.

With reverse messages, the payments each account sent are looked up in the same
way, and lead to the accounts that received them. The idea is from Egressy et al.
(arXiv 2306.11586).

Each scored payment gets its own small tree, so payments scored together never
share information.
"""

from dataclasses import dataclass

import torch

from src.features.windows import MINUTE_BITS
from src.gnn.data import PaymentGraph


def make_key(account: torch.Tensor, minute: torch.Tensor) -> torch.Tensor:
    """One sortable number for account and minute, as in the baseline features."""
    return (account << MINUTE_BITS) + minute


@dataclass
class Tree:
    """Messages flow from node `source` to node `target` along payment `payment`.

    Nodes 0..B-1 are the senders and B..2B-1 the receivers of the B scored payments.
    `sent` is True where the target sent the payment, and False where it received it.
    `ego` is True for nodes that are the sender or receiver of their own tree's
    scored payment. It says yes or no, never which account it is.
    """

    scored: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    payment: torch.Tensor
    age: torch.Tensor  # minutes between the earlier payment and the scored one
    sent: torch.Tensor
    ego: torch.Tensor
    num_nodes: int


class History:
    """Finds the payments an account received or sent before a given minute."""

    def __init__(self, graph: PaymentGraph, hours: int):
        self.graph, self.window = graph, hours * 60
        # As in the baselines, self-transfers are not part of an account's history.
        between = torch.nonzero(graph.sender != graph.receiver).squeeze(1)
        self.received = self._sorted(graph.receiver, between)
        self.sent = self._sorted(graph.sender, between)

    def _sorted(self, account, payments):
        """Payments in order of account, then minute, with their sort keys."""
        key = make_key(account[payments], self.graph.minute[payments])
        key, order = torch.sort(key, stable=True)
        return key, payments[order]

    def latest(self, sent: bool, account, before, limit: int):
        """Up to `limit` latest payments per account in [before - window, before).

        Returns the payments, and for each one which account it was found for.
        """
        key, payments = self.sent if sent else self.received
        # searchsorted gives the first position with minute >= before, so payments
        # in minute `before` itself are always left out.
        end = torch.searchsorted(key, make_key(account, before))
        start = torch.searchsorted(key, make_key(account, before - self.window))
        start = torch.maximum(start, end - limit)
        count = end - start
        owner = torch.repeat_interleave(count)
        first = torch.cumsum(count, 0) - count
        step = torch.arange(len(owner), device=owner.device) - first[owner]
        return payments[start[owner] + step], owner

    def sample(self, scored: torch.Tensor, limits: list[int], reverse=False) -> Tree:
        """The trees of the scored payments. `reverse` adds the payments sent."""
        g = self.graph
        account = torch.cat([g.sender[scored], g.receiver[scored]])
        tree = torch.arange(len(scored), device=scored.device).repeat(2)
        node = torch.arange(len(account), device=scored.device)
        num_nodes = len(account)
        accounts, trees = [account], [tree]
        sources, targets, payments, sents = [], [], [], []
        for limit in limits:
            found = []
            for sent in (False, True) if reverse else (False,):
                # Every hop looks back from the scored minute.
                before = g.minute[scored[tree]]
                payment, owner = self.latest(sent, account, before, limit)
                other = g.receiver if sent else g.sender
                is_sent = torch.full_like(payment, sent, dtype=torch.bool)
                found.append((payment, node[owner], tree[owner], other[payment]))
                sents.append(is_sent)
            payment, target, tree, account = map(torch.cat, zip(*found, strict=True))
            node = torch.arange(len(payment), device=node.device) + num_nodes
            num_nodes += len(payment)
            sources.append(node)
            targets.append(target)
            payments.append(payment)
            accounts.append(account)
            trees.append(tree)
        empty = scored.new_zeros(0)
        payment = torch.cat([empty, *payments])
        tree, account = torch.cat(trees), torch.cat(accounts)
        own = scored[tree]  # the scored payment each node belongs to
        return Tree(
            scored=scored,
            source=torch.cat([empty, *sources]),
            target=torch.cat([empty, *targets]),
            payment=payment,
            age=g.minute[own[2 * len(scored) :]] - g.minute[payment],
            sent=torch.cat([empty.bool(), *sents]),
            ego=(account == g.sender[own]) | (account == g.receiver[own]),
            num_nodes=num_nodes,
        )
