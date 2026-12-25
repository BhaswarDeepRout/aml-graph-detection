"""Build the demo as a static site in docs/, ready for GitHub Pages.

Usage: python -m src.cases.site

Everything comes from files in this repo, so it needs no dataset, no model and no key.
docs/site.css and docs/site.js are written by hand. All HTML files are generated.
docs/preview.png is made by src/cases/preview.py.
"""

import json
from concurrent.futures import ProcessPoolExecutor

from src.cases import pages
from src.cases.summarise import key_of
from src.config import ROOT, load_config

DOCS = ROOT / "docs"


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def in_mixed_order(cases: list) -> list:
    """An order that says nothing about the label: the order of the summaries."""
    return sorted(cases, key=key_of)


def build() -> dict[str, str]:
    """{path in docs/: content} of every generated file."""
    folder = ROOT / load_config("cases")["demo"]
    data, summaries = read(folder / "cases.json"), read(folder / "summaries.json")
    labels = read(folder / "labels.json")["laundering"]
    ranking = read(folder / "ranking.json")["cases"]
    test = read(ROOT / "reports/test_results.json")
    o, leading = data["overview"], ranking.index("0")
    cases, missed = in_mixed_order(data["cases"]), data["missed"]
    budget = load_config("cases")["alerts_per_day"]

    jobs = {
        "index.html": (pages.start_page, data, cases, ranking),
        "cases.html": (pages.cases_page, cases, o, leading),
        "missed.html": (pages.missed_overview, missed, o),
        "about.html": (pages.about_page, data, test, leading),
    }
    for i, case in enumerate(cases, 1):
        text, marked = summaries[key_of(case)]["text"], set(labels[case["id"]])
        name = f"cases/{i:02}.html"
        jobs[name] = (pages.case_page, cases, i, text, marked, o["cases"])
    for i in range(1, len(missed) + 1):
        jobs[f"missed/{i:02}.html"] = (pages.missed_page, missed, i, budget)
    # The layouts of the graphs take time, so the pages are made side by side.
    with ProcessPoolExecutor(6) as pool:
        waiting = {name: pool.submit(*job) for name, job in jobs.items()}
        files = {name: page.result() for name, page in waiting.items()}
    licence = (folder / pages.LICENCE).read_text(encoding="utf-8")
    return files | {pages.LICENCE: licence, ".nojekyll": ""}


def main() -> None:
    files = build()
    for name, content in files.items():
        path = DOCS / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(files)} files to docs/")


if __name__ == "__main__":
    main()
