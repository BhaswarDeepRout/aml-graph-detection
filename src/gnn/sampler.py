"""Neighbour sampling that can only look back in time.

To score a payment made at minute t, start from its sender and its receiver.
For each, take the payments it received at minute < t, most recent first. Then do
the same for the accounts that sent those payments, still with minute < t.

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
    """

    scored: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    payment: torch.Tensor
    age: torch.Tensor  # minutes between the earlier payment and the scored one
    num_nodes: int


class History:
    """Finds the payments an account received before a given minute."""

    def __init__(self, graph: PaymentGraph, hours: int):
        self.graph, self.window = graph, hours * 60
        # As in the baselines, self-transfers are not part of an account's history.
        between = torch.nonzero(graph.sender != graph.receiver).squeeze(1)
        key = make_key(graph.receiver[between], graph.minute[between])
        self.key, order = torch.sort(key, stable=True)
        self.payment = between[order]

    def received(self, account, before, limit: int):
        """Up to `limit` latest payments per account in [before - window, before).

        Returns the payments, and for each one which account it was found for.
        """
        # searchsorted gives the first position with minute >= before, so payments
        # in minute `before` itself are always left out.
        end = torch.searchsorted(self.key, make_key(account, before))
        start = torch.searchsorted(self.key, make_key(account, before - self.window))
        start = torch.maximum(start, end - limit)
        count = end - start
        owner = torch.repeat_interleave(count)
        first = torch.cumsum(count, 0) - count
        step = torch.arange(len(owner), device=owner.device) - first[owner]
        return self.payment[start[owner] + step], owner

    def sample(self, scored: torch.Tensor, limits: list[int]) -> Tree:
        g = self.graph
        account = torch.cat([g.sender[scored], g.receiver[scored]])
        time = g.minute[scored].repeat(2)  # the scored minute, used at every hop
        node = torch.arange(len(account), device=account.device)
        num_nodes = len(account)
        sources, targets, payments, ages = [], [], [], []
        for limit in limits:
            payment, owner = self.received(account, time, limit)
            targets.append(node[owner])
            account, time = g.sender[payment], time[owner]
            node = torch.arange(len(payment), device=node.device) + num_nodes
            num_nodes += len(payment)
            sources.append(node)
            payments.append(payment)
            ages.append(time - g.minute[payment])
        empty = scored.new_zeros(0)
        return Tree(
            scored,
            torch.cat([empty, *sources]),
            torch.cat([empty, *targets]),
            torch.cat([empty, *payments]),
            torch.cat([empty, *ages]),
            num_nodes,
        )
