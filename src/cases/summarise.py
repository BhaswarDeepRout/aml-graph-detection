"""One short summary per case, written by a language model, checked, and saved.

Usage: python -m src.cases.summarise --prompts FILE   the prompts still to answer
       python -m src.cases.summarise --answers FILE   check the answers and save them

Both files map a key to a text, so any language model can sit in between. The key says
nothing about the case, and neither the label nor the reason for showing the case is in
the prompt. This is done once: the demo only reads the saved file and needs no key.

A summary that fails src/cases/check.py is thrown away, and its prompt is given again,
at most `attempts` times. Nobody edits a summary by hand.
"""

import argparse
import hashlib
import json
from pathlib import Path

from src.cases.check import problems
from src.config import ROOT, load_config

PROMPT = """You write short notes for a bank investigator. A computer model flagged the
payments below for review. The data is synthetic. Being flagged is a lead for a person
to look at, not evidence of wrongdoing.

Write one paragraph of 60 to 100 words in plain English:
- Say that the payments were flagged for review (use the words "flagged for review").
- Say how the money moved: who paid whom, how much, and when.
- Say what mainly raised the score, and what a person could check next.

Rules:
- Use only facts given below. Do not add up, round, convert or estimate anything.
- Copy accounts as "account 8000EBD30 (bank 010)" and amounts with their currency.
- Write dates as 2022-09-09 and times as 14:05.
- Do not say or hint that anyone did something wrong. Do not guess at a purpose.
- Do not mention any count that is not given below.
- Answer with the paragraph only.

{facts}
"""


def label(key: str) -> str:
    bank, number = key.split("_")
    return f"account {number} (bank {bank})"


def write_facts(case: dict) -> str:
    """The case as text. The label (`outcome`) is left out on purpose."""
    flagged = [p for p in case["payments"] if p["role"] == "flagged"]
    lines = [
        f"Flagged payments: {len(flagged)}",
        f"Accounts in the case: {len(case['accounts'])}",
        f"Total of the flagged payments: about ${case['total_usd']:,.0f}",
        f"First: {case['first']}. Last: {case['last']}.",
        "",
        "Payments:",
    ]
    for p in flagged:
        text = f"- {p['time']}: {label(p['from'])} to {label(p['to'])}, {p['paid']}"
        if p["received"] != p["paid"]:
            text += f", received as {p['received']}"
        lines.append(f"{text}, {p['format']}")
    lines += ["", "How many flagged payments each account is part of:"]
    lines += [f"- {label(a['id'])}: {a['payments']}" for a in case["accounts"]]
    lines += ["", "What raised the score, strongest first:"]
    lines += [f"- {r['text']}" for r in case["reasons"] if r["effect"] > 0]
    return "\n".join(lines)


def key_of(case: dict) -> str:
    """Also changes when the case changes, so an old summary is never shown for it."""
    return hashlib.sha256(write_facts(case).encode()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path: Path, content: dict) -> None:
    text = json.dumps(content, indent=1, ensure_ascii=False, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")


def still_open(cases: dict, saved: dict, attempts: int) -> dict:
    """Cases without an accepted summary that have not used up their attempts."""
    empty = {"text": None, "rejected": []}
    return {
        key: case
        for key, case in cases.items()
        if (old := saved.get(key, empty))["text"] is None
        and len(old["rejected"]) < attempts
    }


def add_answers(cases: dict, saved: dict, answers: dict, cfg: dict) -> dict:
    """Check each answer. A failed one is kept only as a record of what was wrong."""
    saved = {key: saved[key] for key in saved if key in cases}
    for key, case in still_open(cases, saved, cfg["attempts"]).items():
        if key not in answers:
            continue
        text = " ".join(answers[key].split())
        rejected = saved.get(key, {}).get("rejected", [])
        if wrong := problems(text, case, cfg["max_words"]):
            text, rejected = None, [*rejected, {"text": text, "problems": wrong}]
        saved[key] = {"text": text, "rejected": rejected}
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    step = parser.add_mutually_exclusive_group(required=True)
    step.add_argument("--prompts", type=Path)
    step.add_argument("--answers", type=Path)
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args()
    cfg = load_config("cases")
    folder = ROOT / (f"{cfg['work']}/rehearsal" if args.rehearsal else cfg["demo"])
    cases = {key_of(c): c for c in read(folder / "cases.json")["cases"]}
    path, rules = folder / "summaries.json", cfg["summary"]
    saved = read(path)
    if args.answers:
        saved = add_answers(cases, saved, read(args.answers), rules)
        write(path, saved)
    todo = still_open(cases, saved, rules["attempts"])
    if args.prompts:
        # Sorted by key, which is a random order of the cases.
        write(
            args.prompts,
            {k: PROMPT.format(facts=write_facts(c)) for k, c in todo.items()},
        )
    passed = sum(s["text"] is not None for s in saved.values())
    thrown = sum(len(s["rejected"]) for s in saved.values())
    print(
        f"{passed} of {len(cases)} summaries passed, {thrown} drafts rejected, "
        f"{len(todo)} still to write"
    )


if __name__ == "__main__":
    main()
