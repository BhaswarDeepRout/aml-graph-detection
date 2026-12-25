"""Check a written summary against its case. Any problem means it is rejected.

Every account, amount, date, time and count in the text must be in the case. The
check cannot tell whether a true number is used in a wrong sentence, except for
"from A to B", which must be a payment in the case.
"""

import re
from datetime import date

ACCOUNT = r"\b(?=[0-9A-F]*\d)[0-9A-F]{8,}\b"
MONTHS = (
    "january february march april may june july august september october november "
    "december"
).split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
WORDS = (
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty hundred "
    "thousand million dozen"
).split()
VALUES = {word: i for i, word in enumerate(WORDS[:19], 2)}
# A flag is a lead for a person to look at. These words would claim more than that.
ACCUSING = (
    r"\b(guilt\w*|crim\w*|illegal\w*|illicit\w*|fraud\w*|launder\w*|suspicious\w*|"
    r"suspect\w*|culprit\w*|offen[cd]\w*|prove[sdn]?|proof|confirm\w*|dirty|stolen)\b"
)
REQUIRED = "flagged for review"


def number(text: str) -> float:
    return float(text.replace(",", ""))


def allowed_facts(case: dict) -> dict:
    """Everything a summary may mention."""
    flagged = [p for p in case["payments"] if p["role"] == "flagged"]
    reasons = " ".join(r["text"] for r in case["reasons"])
    money = [m for p in flagged for m in (p["paid"], p["received"])]
    counts = {len(flagged), len(case["accounts"])}
    counts |= {a["payments"] for a in case["accounts"]}
    counts |= {
        number(n) for n in re.findall(r"(?<![\d$,.:])\d[\d,]*(?![\d:])", reasons)
    }
    usd = {case["total_usd"], round(case["total_usd"])}
    usd |= {number(n) for n in re.findall(r"\$([\d,]+)", reasons)}
    return {
        "accounts": {a["account"]: a["bank"] for a in case["accounts"]},
        "money": {(number(m.split(" ", 1)[0]), m.split(" ", 1)[1]) for m in money},
        "usd": usd,
        "times": {p["time"] for p in flagged},
        "hours": set(re.findall(r"\b\d\d:\d\d\b", reasons)),
        "counts": counts,
        "routes": {(p["from"].split("_")[1], p["to"].split("_")[1]) for p in flagged},
    }


def problems(text: str, case: dict, max_words: int) -> list[str]:
    """What is wrong with the text. An empty list means it passed."""
    facts, found = allowed_facts(case), []
    if REQUIRED not in text.lower():
        found.append(f'does not say "{REQUIRED}"')
    if len(text.split()) > max_words:
        found.append(f"longer than {max_words} words")
    found += [f"accusing word: {m[0]}" for m in re.finditer(ACCUSING, text, re.I)]

    route = (
        rf"from (?:account )?({ACCOUNT})(?: \(bank \d+\))? to (?:account )?({ACCOUNT})"
    )
    for a, b in re.findall(route, text):
        if (a, b) not in facts["routes"]:
            found.append(f"no such payment: {a} to {b}")
    for name, bank in re.findall(rf"({ACCOUNT}) \(bank (\d+)\)", text):
        if facts["accounts"].get(name, bank) != bank:
            found.append(f"wrong bank for {name}: {bank}")

    # Each kind of fact is taken out of the text once checked. What is left over
    # must be a count, so no number can slip through.
    rest = text

    def take(pattern: str, is_right, what: str) -> None:
        nonlocal rest
        for match in re.finditer(pattern, rest, re.I):
            if not is_right(match):
                found.append(f"{what} not in the case: {match[0]}")
        rest = re.sub(pattern, " ", rest, flags=re.I)

    banks, days = set(facts["accounts"].values()), {t[:10] for t in facts["times"]}
    clock = {t[11:] for t in facts["times"]} | facts["hours"]
    names = {DAYS[date.fromisoformat(d).weekday()] for d in days}
    currencies = "|".join(sorted({re.escape(c) for _, c in facts["money"]}))
    take(ACCOUNT, lambda m: m[0].upper() in facts["accounts"], "account")
    take(r"\bbanks? (\d+)\b", lambda m: m[1] in banks, "bank")
    take(
        r"\b(\d{4}-\d\d-\d\d)[ T](?:at )?(\d\d:\d\d)\b",
        lambda m: f"{m[1]} {m[2]}" in facts["times"],
        "time",
    )
    take(r"\b\d{4}-\d\d-\d\d\b", lambda m: m[0] in days, "date")
    take(r"\b\d\d?:\d\d\b", lambda m: m[0] in clock, "time")
    take(r"\$\s?(\d[\d,]*(?:\.\d+)?)", lambda m: number(m[1]) in facts["usd"], "amount")
    take(
        rf"\b(\d[\d,]*(?:\.\d+)?) ({currencies})",
        lambda m: any(
            number(m[1]) == value and m[2].lower() == currency.lower()
            for value, currency in facts["money"]
        ),
        "amount",
    )
    take(
        rf"\b({'|'.join(MONTHS)})\b", lambda m: False, "date not written as 2022-09-09,"
    )
    take(rf"\b({'|'.join(DAYS)})s?\b", lambda m: m[1].lower() in names, "weekday")
    take(
        r"\d[\d,]*(?:\.\d+)?%?",
        lambda m: not m[0].endswith("%") and number(m[0]) in facts["counts"],
        "number",
    )
    take(
        rf"\b({'|'.join(WORDS)})\b",
        lambda m: VALUES.get(m[1].lower()) in facts["counts"],
        "number",
    )
    return found
