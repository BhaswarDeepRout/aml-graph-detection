"""Read the patterns file and tag laundering transactions with their pattern.

Tags are for analysis only. They come from the labels, so a model must never see them.
"""

import io
from pathlib import Path

import pandas as pd

from src.data.load import COLUMNS, read_transactions

BEGIN = "BEGIN LAUNDERING ATTEMPT - "
END = "END LAUNDERING ATTEMPT"


def parse_patterns(path: Path) -> pd.DataFrame:
    """One row per listed transaction, with its pattern and attempt number."""
    rows, patterns, attempts = [], [], []
    pattern, attempt = None, -1
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(BEGIN):
            # "FAN-OUT:  Max 16-degree Fan-Out" -> "fan-out"
            pattern = line.removeprefix(BEGIN).split(":")[0].strip().lower()
            attempt += 1
        elif line.startswith(END):
            pattern = None
        elif line:
            if pattern is None:
                raise ValueError(f"Transaction outside a laundering attempt: {line}")
            rows.append(line)
            patterns.append(pattern)
            attempts.append(attempt)
    # Use the same reader as the main file, so values match exactly.
    df = read_transactions(io.StringIO("\n".join(rows)), header=None)
    return df.assign(pattern=patterns, attempt=attempts)


def tag_patterns(df: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
    """Add `pattern` and `attempt` columns, left missing where none is listed."""
    tagged = df.merge(patterns, on=COLUMNS, how="left", validate="many_to_one")
    return tagged.astype({"attempt": "Int64", "pattern": "string"})
