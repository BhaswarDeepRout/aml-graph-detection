"""Start the plain GINE notebook on Kaggle with the official Kaggle CLI.

Usage: python scripts/kaggle_run.py timing     one epoch and a time estimate
       python scripts/kaggle_run.py 1          first session of the full job
       python scripts/kaggle_run.py 2          next session, continues from session 1

Sign in first with `kaggle auth login`. The CLI keeps the sign-in in your user
folder. This script never reads or prints it, and only asks for your username.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_plain_gine.ipynb"
DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
ACCELERATOR = "NvidiaTeslaT4"  # Kaggle's name for GPU T4 x2
TITLE = "AML plain GINE"
FULL, TIMING = 'MODE = "full"', 'MODE = "timing"'


def slug(session: str) -> str:
    return f"{TITLE} {session}".lower().replace(" ", "-")


def build(folder: Path, user: str, session: str) -> None:
    """Write the notebook and its Kaggle settings into `folder`."""
    text = NOTEBOOK.read_text(encoding="utf-8")
    code = json.dumps(FULL)[1:-1]
    if text.count(code) != 1:
        raise SystemExit(f"Expected exactly one {FULL} in {NOTEBOOK.name}")
    if session == "timing":
        text = text.replace(code, json.dumps(TIMING)[1:-1])
    (folder / NOTEBOOK.name).write_text(text, encoding="utf-8")

    # A later session reads the results of the one before it.
    earlier = [] if session in ("timing", "1") else [slug(str(int(session) - 1))]
    settings = {
        "id": f"{user}/{slug(session)}",
        "title": f"{TITLE} {session}",
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": ACCELERATOR,
        "dataset_sources": [DATASET],
        "kernel_sources": [f"{user}/{name}" for name in earlier],
    }
    path = folder / "kernel-metadata.json"
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def main() -> None:
    session = sys.argv[1] if len(sys.argv) == 2 else ""
    if session != "timing" and not (session.isdigit() and int(session) > 0):
        raise SystemExit(__doc__)
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get("username")
    if not user:
        raise SystemExit("Not signed in. Run: kaggle auth login")
    with tempfile.TemporaryDirectory() as folder:
        build(Path(folder), user, session)
        push = ["kernels", "push", "-p", folder, "--accelerator", ACCELERATOR]
        subprocess.run([sys.executable, "-m", "kaggle", *push], check=True)


if __name__ == "__main__":
    main()
