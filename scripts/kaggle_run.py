"""Start a GNN notebook on Kaggle with the official Kaggle CLI.

Usage: python scripts/kaggle_run.py reverse timing   one epoch and a time estimate
       python scripts/kaggle_run.py reverse 1        first session of the full job
       python scripts/kaggle_run.py reverse 2        continues from session 1
       python scripts/kaggle_run.py reverse retrain  three runs again, to keep weights

Use `plain` instead of `reverse` for the plain GINE. The full jobs run a public tag of
this repo. The `reverse` timing run carries your last commit inside the private
notebook, so code can be timed before it is published.

Sign in first with `kaggle auth login`. The CLI keeps the sign-in in your user
folder. This script never reads or prints it, and only asks for your username.
"""

import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
JOBS = {  # name: (notebook, title on Kaggle)
    "plain": ("kaggle_plain_gine.ipynb", "AML plain GINE"),
    "reverse": ("kaggle_reverse_gine.ipynb", "AML reverse GINE"),
}
CARRIED = ["configs", "data", "src", "tests"]
DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
ACCELERATOR = "NvidiaTeslaT4"  # Kaggle's name for GPU T4 x2
FULL, TIMING = 'MODE = "full"', 'MODE = "timing"'
RETRAIN = 'MODE = "retrain"'
NO_CODE = 'CODE = ""'


def slug(title: str, session: str) -> str:
    return f"{title} {session}".lower().replace(" ", "-")


def committed_code() -> str:
    """The last commit's code as text. Data files are not in git, so none are sent."""
    git = ["git", "-C", str(ROOT)]
    if subprocess.check_output([*git, "status", "--porcelain", "--", *CARRIED]):
        raise SystemExit("Commit your changes first, so the run matches a commit.")
    packed = subprocess.check_output(
        [*git, "archive", "--format=tar.gz", "HEAD", *CARRIED]
    )
    return base64.b64encode(packed).decode()


def swap(text: str, old: str, new: str) -> str:
    """Change one line of a notebook. Its code is stored as JSON strings."""
    old, new = json.dumps(old)[1:-1], json.dumps(new)[1:-1]
    if text.count(old) != 1:
        raise SystemExit(f"Expected exactly one {old} in the notebook")
    return text.replace(old, new)


def build(folder: Path, user: str, job: str, session: str) -> None:
    """Write the notebook and its Kaggle settings into `folder`."""
    name, title = JOBS[job]
    text = (ROOT / "notebooks" / name).read_text(encoding="utf-8")
    if session == "timing":
        text = swap(text, FULL, TIMING)
        if job == "reverse":
            text = swap(text, NO_CODE, f'CODE = "{committed_code()}"')
    elif session == "retrain":
        text = swap(text, FULL, RETRAIN)
    (folder / name).write_text(text, encoding="utf-8")

    # A later session reads the results of the one before it.
    later = session.isdigit() and int(session) > 1
    earlier = [slug(title, str(int(session) - 1))] if later else []
    settings = {
        "id": f"{user}/{slug(title, session)}",
        "title": f"{title} {session}",
        "code_file": name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": ACCELERATOR,
        "dataset_sources": [DATASET],
        "kernel_sources": [f"{user}/{before}" for before in earlier],
    }
    path = folder / "kernel-metadata.json"
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def signed_in_user() -> str:
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get("username")
    if not user:
        raise SystemExit("Not signed in. Run: kaggle auth login")
    return user


def main() -> None:
    job, session = sys.argv[1:] if len(sys.argv) == 3 else ("", "")
    numbered = session.isdigit() and int(session) > 0
    known = numbered or session == "timing" or (job, session) == ("reverse", "retrain")
    if job not in JOBS or not known:
        raise SystemExit(__doc__)
    user = signed_in_user()
    with tempfile.TemporaryDirectory() as folder:
        build(Path(folder), user, job, session)
        push = ["kernels", "push", "-p", folder, "--accelerator", ACCELERATOR]
        subprocess.run([sys.executable, "-m", "kaggle", *push], check=True)


if __name__ == "__main__":
    main()
