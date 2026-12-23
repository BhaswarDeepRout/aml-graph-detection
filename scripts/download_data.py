"""Download the HI-Small split of IBM's AMLworld dataset into data/raw.

Usage: python scripts/download_data.py
"""

import shutil
import zipfile
from pathlib import Path

import kagglehub

DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
FILES = ["HI-Small_Trans.csv", "HI-Small_Patterns.txt"]
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def copy_file(cached: Path, target: Path) -> None:
    """Copy a cached download to target, unzipping it if Kaggle sent a zip."""
    # Write to a temporary name first so an interrupted copy is never
    # mistaken for a complete file on the next run.
    partial = target.with_name(target.name + ".part")
    if zipfile.is_zipfile(cached):
        with zipfile.ZipFile(cached) as archive:
            with archive.open(target.name) as src, open(partial, "wb") as dst:
                shutil.copyfileobj(src, dst)
    else:
        shutil.copyfile(cached, partial)
    partial.replace(target)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW_DIR / name
        if target.exists():
            print(f"{name}: already present, skipping")
            continue
        cached = Path(kagglehub.dataset_download(DATASET, path=name))
        copy_file(cached, target)
        print(f"{name}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
