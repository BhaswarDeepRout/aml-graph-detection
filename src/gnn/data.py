"""Turn transactions into tensors: accounts are nodes, payments are directed edges."""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
import torch

from src.features.build import build_features

FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
# "hour" becomes two numbers, so that 23:00 and 00:00 are close together.
NUMERIC = [
    "amount_usd",
    "is_conversion",
    "is_self_transfer",
    "is_same_bank",
    "hour_sin",
    "hour_cos",
]
CATEGORICAL = ["payment_format", "payment_currency", "receiving_currency"]


@dataclass
class PaymentGraph:
    """Row i of each tensor is payment i. Account numbers are for lookup only."""

    sender: torch.Tensor
    receiver: torch.Tensor
    minute: torch.Tensor
    numeric: torch.Tensor
    categorical: torch.Tensor
    label: torch.Tensor

    def to(self, device) -> "PaymentGraph":
        return PaymentGraph(*(getattr(self, f.name).to(device) for f in fields(self)))


def category_sizes(rates: pd.Series) -> list[int]:
    return [len(FORMATS), len(rates), len(rates)]


def _codes(values: pd.Series, known: list[str]) -> np.ndarray:
    codes = pd.Categorical(values.astype(str), categories=known).codes
    if (codes < 0).any():
        raise ValueError(f"Unknown value in {values.name}")
    return codes.astype("int64")


def build_graph(df: pd.DataFrame, rates: pd.Series) -> PaymentGraph:
    # With no windows this returns only the payment facts, defined as in the baselines.
    facts = build_features(df, rates, windows=[])
    angle = facts["hour"].to_numpy() * 2 * np.pi / 24
    numeric = {
        "amount_usd": np.log1p(facts["amount_usd"].to_numpy()),
        "is_conversion": facts["is_conversion"].to_numpy(),
        "is_self_transfer": facts["is_self_transfer"].to_numpy(),
        "is_same_bank": facts["is_same_bank"].to_numpy(),
        "hour_sin": np.sin(angle),
        "hour_cos": np.cos(angle),
    }
    currencies = sorted(rates.index)
    known = [FORMATS, currencies, currencies]
    accounts, _ = pd.factorize(pd.concat([df["sender"], df["receiver"]]))
    minute = df["timestamp"].to_numpy("datetime64[m]").astype("int64")
    return PaymentGraph(
        sender=torch.from_numpy(accounts[: len(df)].astype("int64")),
        receiver=torch.from_numpy(accounts[len(df) :].astype("int64")),
        minute=torch.from_numpy(minute),
        numeric=torch.from_numpy(
            np.column_stack([numeric[n] for n in NUMERIC]).astype("float32")
        ),
        categorical=torch.from_numpy(
            np.column_stack(
                [_codes(facts[c], k) for c, k in zip(CATEGORICAL, known, strict=True)]
            )
        ),
        label=torch.from_numpy(df["is_laundering"].to_numpy().astype("float32")),
    )
