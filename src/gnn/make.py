"""Store the payment graph for the training and validation days.

Usage: python -m src.gnn.make
"""

from dataclasses import asdict

import torch

from src.config import ROOT, load_config
from src.features.make import load_payments
from src.gnn.data import build_graph, category_sizes


def main() -> None:
    df, rates = load_payments(load_config("baselines"))
    graph = build_graph(df, rates)
    stored = asdict(graph) | {"category_sizes": category_sizes(rates)}
    torch.save(stored, ROOT / load_config("gnn")["graph"])
    print(f"{int(max(graph.sender.max(), graph.receiver.max())) + 1:,} accounts")


if __name__ == "__main__":
    main()
