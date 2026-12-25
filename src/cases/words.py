"""Titles and reasons in plain English, made from a case's structure and facts."""

import re
from collections import Counter

# How a payment format reads after a verb: "had paid 3 accounts by ACH".
BY = {"ACH": "by ACH", "Cheque": "by cheque", "Cash": "in cash"}
SETTING = (
    "A simulator setting says more about how this made-up data was generated than "
    "about laundering. In real bank data it could mean little."
)


def focus(case: dict) -> list[dict]:
    """The payments the case is about, without those shown for context."""
    return [p for p in case["payments"] if p["role"] != "context"]


def letters(case: dict) -> dict[str, str]:
    """{account: letter}. A is part of the most payments; ties go by first use."""
    order = []
    for p in focus(case):
        order += [p["from"], p["to"]]
    times = Counter({a["id"]: a["payments"] for a in case["accounts"]})
    ranked = sorted(dict.fromkeys(order), key=lambda a: -times[a])
    return {account: chr(ord("A") + i) for i, account in enumerate(ranked)}


def is_chain(pairs: set) -> bool:
    """Every payment starts where another one ended, without a loop or a branch."""
    senders, receivers = {a for a, _ in pairs}, {b for _, b in pairs}
    accounts = senders | receivers
    return (
        len(pairs) > 1
        and len(senders) == len(receivers) == len(pairs) == len(accounts) - 1
    )


def title(case: dict) -> str:
    payments = focus(case)
    pairs = {(p["from"], p["to"]) for p in payments if p["from"] != p["to"]}
    senders, receivers = {a for a, _ in pairs}, {b for _, b in pairs}
    accounts = senders | receivers
    n = len(payments)
    if n == 1:
        return f"One account paid another about ${payments[0]['usd']:,.0f}"
    if len(accounts) == 2:
        if len(pairs) == 2:
            return "Two accounts paid each other"
        return f"One account paid another {n} times"
    if len(senders) == 1:
        return f"One account paid {len(receivers)} others"
    if len(receivers) == 1:
        count = "Two" if len(senders) == 2 else len(senders)
        return f"{count} accounts paid the same account"
    if len(accounts) == 2 * len(pairs):
        return f"{n} separate payments between {len(accounts)} accounts"
    if is_chain(pairs):
        return f"Money passed along a chain of {len(accounts)} accounts"
    if len(accounts) == 3 and any((b, a) in pairs for a, b in pairs):
        return "3 accounts sent money back and forth"
    return f"{n} payments among {len(accounts)} accounts"


def values(text: str) -> tuple[str, str]:
    """Smallest and largest value in a saved reason, without its time window."""
    text = re.sub(r"^In the (\d+ hours|hour) before, ", "", text)
    text = text.replace(" once", " 1 times")
    found = re.findall(r"\$?\d[\d,]*", text)
    return found[0], found[-1]


def reason(saved: dict, case: dict) -> str:
    """One saved reason in plain English. Its numbers are copied, never changed."""
    payments, letter = focus(case), letters(case)
    many = len(payments) > 1
    senders, receivers = {p["from"] for p in payments}, {p["to"] for p in payments}
    sender = letter[senders.pop()] if len(senders) == 1 else "the sender"
    receiver = letter[receivers.pop()] if len(receivers) == 1 else "the receiver"
    kinds = sorted({p["format"] for p in payments})
    by = BY.get(kinds[0], f"by {kinds[0]}") if len(kinds) == 1 else "in the same way"
    text, fact = saved["text"], saved["fact"]

    if fact == "payment_format":
        what = " and ".join(BY.get(k, f"by {k}") for k in kinds)
        extra = ", a type of electronic bank transfer" if kinds == ["ACH"] else ""
        return f"The money was sent {what}{extra}."
    if fact == "payment_currency":
        return f"The money was sent in {text.removeprefix('Paid in ')}."
    if fact == "receiving_currency":
        return f"The money arrived in {text.removeprefix('Received in ')}."
    if fact == "is_self_transfer":
        return "The money went to another account, not back to the same one."
    if fact == "hour":
        return text.replace("Sent", "The money was sent") + "."
    low, high = values(text)
    span = low if low == high else f"{low} to {high}"
    span = "0 or 1" if span == "0 to 1" else span
    if fact == "amount_usd":
        if low == high:
            return f"{'Each amount' if many else 'The amount'} was about {low}."
        return f"The amounts were between about {low} and {high}."

    window = re.match(r"In the (\d+ hours|hour) before", text)[1]
    when = f"in the {window} before{' each payment' if many else ''}"
    none = high.strip("$") == "0"
    one = high == "1"
    accounts = f"{span} other account{'' if span == '1' else 's'}"
    times = "at most once" if one and low != high else f"{span} times"
    times = {"1 times": "once", "2 times": "twice"}.get(times, times)
    who, _, what = fact.partition("_")
    name, other = (sender, receiver) if who == "sender" else (receiver, sender)
    if fact == "pair_count":
        said = f"{sender} had not paid {receiver}" if none else ""
        said = said or f"{sender} had paid {receiver} {times}"
    elif fact == "reverse_pair_count":
        said = f"{receiver} had not paid {sender}" if none else ""
        said = said or f"{receiver} had paid {sender} {times}"
    elif what.startswith("payees"):
        way = f" {by}" if what.endswith("same_format") else ""
        said = f"{name} had paid {'nobody' if none else accounts}{way}"
    elif what.startswith("payers"):
        way = f" {by}" if what.endswith("same_format") else ""
        said = f"{'nobody' if none else accounts} had paid {name}{way}"
        said = said.replace("other account", "account" if one else "different account")
    elif what == "sent_count":
        ending = "" if span == "1" else "s"
        said = f"{name} had made {'no' if none else span} payment{ending}"
    elif what == "received_count":
        said = f"{name} had {'not been paid' if none else f'been paid {times}'}"
    elif what == "sent_usd":
        said = f"{name} had sent {'nothing' if none else f'about {span} in total'}"
    elif what == "received_usd":
        said = f"{name} had received {'nothing' if none else f'about {span} in total'}"
    else:
        raise ValueError(f"No sentence for {fact}")
    said = f"{said} {when}."
    return said[0].upper() + said[1:]
