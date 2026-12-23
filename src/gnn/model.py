"""GINE that classifies payments (edges).

GINE: Hu et al., "Strategies for Pre-training Graph Neural Networks" (2020),
through PyTorch Geometric's GINEConv. Classifying an edge from its two end
accounts and its own facts follows IBM's Multi-GNN (arXiv 2306.11586), and so do
the two options: reverse messages and ego IDs.
"""

import torch
from torch import nn
from torch_geometric.nn import GINEConv

from src.gnn.data import CATEGORICAL, NUMERIC, PaymentGraph
from src.gnn.sampler import Tree


def mlp(inputs: int, hidden: int, outputs: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, outputs),
    )


class PaymentGINE(nn.Module):
    """With both options off, this is the plain GINE.

    reverse: also use the payments each account sent, with weights of their own.
    ego: mark the nodes that are the scored payment's own sender or receiver.
    """

    def __init__(
        self,
        category_sizes: list[int],
        history_hours: int,
        hidden: int,
        dropout: float,
        layers: int,
        drop: tuple[str, ...] = (),
        reverse: bool = False,
        ego: bool = False,
    ):
        super().__init__()
        self.keep = [
            i for i, n in enumerate(NUMERIC) if n.removesuffix("_sin") not in drop
            and n.removesuffix("_cos") not in drop
        ]  # fmt: skip
        self.keep_categories = [i for i, n in enumerate(CATEGORICAL) if n not in drop]
        self.window = history_hours * 60
        self.numeric = nn.Linear(len(self.keep), hidden)
        self.categories = nn.ModuleList(
            nn.Embedding(category_sizes[i], hidden) for i in self.keep_categories
        )
        self.age = nn.Linear(2, hidden)
        # Accounts have no facts of their own, so all start from the same vector.
        self.start = nn.Parameter(torch.randn(hidden) * 0.1)
        self.convs = nn.ModuleList(
            GINEConv(mlp(hidden, hidden, hidden, dropout)) for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.output = mlp(3 * hidden, hidden, 1, dropout)
        # Created last, so all variants start from the same weights where they agree.
        self.sent_convs = nn.ModuleList(
            GINEConv(mlp(hidden, hidden, hidden, dropout))
            for _ in range(layers if reverse else 0)
        )
        self.ego = nn.Parameter(torch.randn(hidden) * 0.1) if ego else None
        self.register_buffer("mean", torch.zeros(len(NUMERIC)))
        self.register_buffer("std", torch.ones(len(NUMERIC)))

    def fit_scaling(self, numeric: torch.Tensor, base_rate: float) -> None:
        """Set input scaling and the starting guess. Pass training payments only."""
        self.mean.copy_(numeric.mean(0))
        self.std.copy_(numeric.std(0).clamp(min=1e-6))
        odds = base_rate / (1 - base_rate)
        nn.init.constant_(self.output[-1].bias, float(torch.tensor(odds).log()))

    def encode(self, graph: PaymentGraph, payment: torch.Tensor) -> torch.Tensor:
        scaled = (graph.numeric[payment] - self.mean) / self.std
        out = self.numeric(scaled[:, self.keep])
        for i, table in zip(self.keep_categories, self.categories, strict=True):
            out = out + table(graph.categorical[payment, i])
        return out

    def forward(self, graph: PaymentGraph, tree: Tree) -> torch.Tensor:
        share = tree.age.float() / self.window
        age = torch.stack([share, torch.log1p(tree.age.float()) / 8], dim=1)
        messages = self.encode(graph, tree.payment) + self.age(age)
        edges = torch.stack([tree.source, tree.target])
        h = self.start.expand(tree.num_nodes, -1)
        if self.ego is not None:
            h = h + tree.ego.unsqueeze(1) * self.ego
        if self.sent_convs:
            got, sent = ~tree.sent, tree.sent
            for conv, sent_conv, norm in zip(
                self.convs, self.sent_convs, self.norms, strict=True
            ):
                received = conv(h, edges[:, got], messages[got])
                h = norm(received + sent_conv(h, edges[:, sent], messages[sent])).relu()
        else:
            for conv, norm in zip(self.convs, self.norms, strict=True):
                h = norm(conv(h, edges, messages)).relu()
        n = len(tree.scored)
        own = self.encode(graph, tree.scored)
        return self.output(torch.cat([h[:n], h[n : 2 * n], own], dim=1)).squeeze(1)
