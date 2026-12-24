"""Wait until a session of a Kaggle job has ended.

Usage: python scripts/kaggle_wait.py reverse 2

Kaggle keeps the state, so this can be stopped and started again at any time. A
network error is logged and tried again. Every check goes to a log file in
data/processed, so a watcher that died can be told from a job that is still running.
"""

import subprocess
import sys
import time

from kaggle_run import JOBS, ROOT, signed_in_user, slug

MINUTES = 1
ENDED = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}


def read_status(text: str) -> str | None:
    """The status in the CLI's answer, or None if it holds none (an error)."""
    _, found, status = text.partition("KernelWorkerStatus.")
    return status.split('"')[0].strip() if found else None


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in JOBS:
        raise SystemExit(__doc__)
    job, session = sys.argv[1:]
    # Version 1 by number: without it, Kaggle can answer for an older version.
    name = f"{signed_in_user()}/{slug(JOBS[job][1], session)}/1"
    log = ROOT / "data" / "processed" / f"kaggle_wait_{job}_{session}.log"
    while True:
        ask = [sys.executable, "-m", "kaggle", "kernels", "status", name]
        try:
            done = subprocess.run(ask, capture_output=True, text=True, timeout=120)
            answer = done.stdout + done.stderr
        except subprocess.TimeoutExpired:
            answer = "no answer in 2 minutes"
        status = read_status(answer)
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {status or answer.strip()[-200:]}"
        with open(log, "a", encoding="utf-8") as file:
            file.write(line + "\n")
        if status in ENDED:
            print(line)
            return
        time.sleep(MINUTES * 60)


if __name__ == "__main__":
    main()
