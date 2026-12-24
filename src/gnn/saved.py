"""Keep a run's weights and validation scores after every epoch, and load them again.

One folder per run, next to its results and never committed:
    payments.npy         row numbers of the validation payments
    epoch_01.pt          the weights, and what is needed to rebuild the model
    epoch_01_scores.npy  one score per validation payment, in the same order
"""

from pathlib import Path

import numpy as np
import torch

from src.gnn.model import PaymentGINE


def run_folder(runs: Path, name: str) -> Path:
    return runs / "saved" / name


def build_model(options: dict) -> PaymentGINE:
    return PaymentGINE(**options)


def save_epoch(folder: Path, epoch: int, model, options, payments, scores) -> None:
    """Only reads the model, so training goes on as if nothing had been saved."""
    folder.mkdir(parents=True, exist_ok=True)
    if epoch == 1:
        np.save(folder / "payments.npy", payments)
    weights = {name: value.cpu() for name, value in model.state_dict().items()}
    stored = {"epoch": epoch, "options": options, "weights": weights}
    torch.save(stored, folder / f"epoch_{epoch:02}.pt")
    np.save(folder / f"epoch_{epoch:02}_scores.npy", scores)


def load_model(folder: Path, epoch: int) -> PaymentGINE:
    stored = torch.load(folder / f"epoch_{epoch:02}.pt", weights_only=True)
    model = build_model(stored["options"])
    model.load_state_dict(stored["weights"])
    return model.eval()


def load_scores(folder: Path, epoch: int) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of the validation payments, and the score of each."""
    scores = np.load(folder / f"epoch_{epoch:02}_scores.npy")
    return np.load(folder / "payments.npy"), scores
