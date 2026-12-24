"""Make sure the test is run once, with the code and settings that were tagged.

Every start is written to reports/test_runs.json before any payment is scored.
"""

import json
import subprocess
import time
from pathlib import Path

TAG = "test-plan-v1"
FIXED = [
    "src",
    "configs",
    "reports/test_plan.md",
    "reports/test_models.json",
    "reports/test_thresholds.json",
]


def git(root: Path, *command: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), *command], capture_output=True, text=True
    )
    if done.returncode:
        raise SystemExit(f"git {command[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def changes_since_tag(root: Path) -> str:
    """Files that differ from the tag, including new ones. Empty if none."""
    changed = git(root, "diff", "--name-only", TAG, "--", *FIXED)
    new = git(root, "ls-files", "--others", "--exclude-standard", "--", *FIXED)
    return "\n".join(filter(None, [changed, new]))


def read_log(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def write_log(path: Path, runs: list[dict]) -> None:
    path.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")


def start(path: Path, changed: str, code: str, override: str | None) -> int:
    """Number of the run to work on. Stops the script if it may not run.

    An unfinished run goes on, because no result of it was ever shown.
    """
    runs = read_log(path)
    unfinished = bool(runs) and "finished" not in runs[-1]
    if override is None:
        if changed:
            raise SystemExit(f"These differ from the tag {TAG}:\n{changed}")
        if runs and not unfinished:
            raise SystemExit(
                f"The test was already run on {runs[-1]['finished']}. The saved scores "
                "are enough for later analysis: python -m src.final.results --test. "
                'To run it again anyway: --override "reason".'
            )
        if unfinished and runs[-1]["code"] != code:
            raise SystemExit("The unfinished run used other code. It cannot go on.")
        if unfinished:
            print(f"Going on with run {len(runs)}, which was interrupted.")
            return len(runs)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    runs.append({"started": now, "code": code, "override": override})
    write_log(path, runs)
    return len(runs)


def finish(path: Path) -> None:
    runs = read_log(path)
    runs[-1]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_log(path, runs)
