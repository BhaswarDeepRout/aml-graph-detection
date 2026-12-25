# ruff: noqa: E501  (long lines of page text)
"""The new look of the site: the start page and one case page so far.

src/cases/site.py builds every other page in the old look until this one is approved.
docs/site.css and docs/site.js are written by hand and only used by these pages.
"""

import re
from html import escape

from src.cases.flow import Size, draw
from src.cases.site import (
    GROUPS,
    LICENCE,
    REPO,
    account_cell,
    answer_text,
    case_facts,
    plural,
)
from src.cases.words import SETTING, focus, letters, reason, title

# Position in the list of the case page that has the new look.
NEW_CASE = 16
HERO = Size(640, 560, 10.5, 4, head=12, gap=40)


def shapes(case: dict) -> tuple[Size, Size]:
    """A wide drawing for large screens and a narrow one for phones."""
    accounts = len(case["accounts"])
    nodes = len({x for p in case["payments"] for x in (p["from"], p["to"])})
    if accounts <= 4:
        return Size(1000, 480, 23, 6, 15, 210), Size(380, 330, 16, 4, 11, 84, 3)
    if nodes <= 12:
        return Size(1000, 500, 21, 5.5, 14, 90), Size(380, 330, 15, 4, 10, 40, 3)
    if accounts <= 12:
        return Size(1000, 560, 20, 5, 13, 60), Size(380, 420, 14, 3.5, 9, 26, 3)
    return Size(1000, 660, 18, 5, 12, 40), Size(380, 620, 13.5, 3.5, 8, 20, 3)


def layout(name: str, body: str, here: str, up: str, note: str) -> str:
    links = [
        ("index.html", "Start"),
        ("cases.html", "Flagged cases"),
        ("missed.html", "Missed laundering"),
        ("about.html", "About"),
    ]
    menu = "".join(
        f'<li><a href="{up}{url}"{" aria-current=page" if url == here else ""}>'
        f"{text}</a></li>"
        for url, text in links
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="description" content="{escape(note)} Synthetic data only.">
<title>{escape(name)} | AML graph detection</title>
<link rel="preload" href="{up}fonts/archivo.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{up}site.css">
<noscript><style>[data-answer]{{display:revert!important}}.bar{{display:none!important}}.arrow[data-label=no]{{opacity:.3}}</style></noscript>
<script src="{up}site.js" defer></script>
</head>
<body>
<a class="skip" href="#main">Skip to the content</a>
<p class="banner"><strong>Synthetic data.</strong> A simulator made every account and
payment. Being flagged is a lead for a person to review, nothing more.</p>
<header class="blue"><nav aria-label="Main"><ul>{menu}</ul></nav></header>
<main id="main" tabindex="-1">
{body}
</main>
<footer><div class=wrap><p>Sample data from IBM AMLworld (HI-Small), selected and changed,
under <a href="{up}{LICENCE}">CDLA-Sharing-1.0</a>.
<a href="{up}about.html#data">What was changed</a>. <a href="{REPO}">Code on GitHub</a>.
Font: Archivo, under the <a href="{up}fonts/OFL.txt">Open Font License</a>.</p></div></footer>
</body>
</html>
"""


def strip(ranking: str) -> str:
    """One mark per case in rank order: tall if it holds laundering, short if not."""
    marks = "".join("<i class=y></i>" if x == "1" else "<i></i>" for x in ranking)
    yes = ranking.count("1")
    return (
        f'<div class=strip role=img aria-label="{len(ranking)} marks, one per case in '
        f"rank order. {yes} contain labelled laundering, among them all of the first "
        f'{ranking.index("0")}. {len(ranking) - yes} contain none.">{marks}</div>'
    )


def start_page(data: dict, cases: list, ranking: str) -> str:
    o, missed = data["overview"], data["missed"]
    # The largest case, because it shows best what a case can look like.
    hero = max(cases, key=lambda c: len(c["accounts"]))
    lost = max(missed, key=lambda c: len(focus(c)))
    leading = ranking.index("0")
    trail = draw(
        hero,
        HERO,
        name=f"Money-flow graph of one of the cases: {title(hero)}. The flagged "
        "payments are amber.",
        kind="trail",
    )
    gone = draw(
        lost,
        Size(640, 560, 13, 4.5, head=13, gap=95),
        name=f"Money-flow graph of payments the model missed: {title(lost)}, "
        "drawn as dashed lines.",
    )
    body = f"""<section class="blue hero"><div class="wrap two">
<div><h1>A model flagged these payments. Would you?</h1>
<p class=lead>It checked {o["payments"]:,} bank payments for signs of money laundering and
raised {o["alerts"]:,} alerts. Look at a case, make the call, then see the answer. Every
bank, account and payment is synthetic.</p>
<p><a class="button main" href="cases/01.html">Review your first case</a></p></div>
<figure>{trail}<figcaption><span>One of the {len(cases)} cases you can review:
{title(hero)}.</span> <span><span class="key flagged"></span>Flagged payment</span></figcaption></figure>
</div></section>

<section class=numbers><div class=wrap>
<h2>Right at the top of its list, often wrong further down</h2>
<p class=big><b>{leading}</b> <span>The {leading} highest-ranked cases all contain labelled
laundering.</span></p>
{strip(ranking)}
<p class=legend><span><i class=y></i>Case with labelled laundering</span>
<span><i></i>Case without</span> <span>Highest rank first</span></p>
<p class="big right"><b>{o["cases_false"]}</b> <span>of all {o["cases"]} cases contain no
labelled laundering.</span></p>
<p>Alerts that share an account form one case. These numbers come from synthetic data, so
they say nothing about how the model would do in a real bank.</p>
</div></section>

<section class="ink lost"><div class="wrap two">
<div><h2>{o["missed"]} laundering payments got past it</h2>
<p class=lead>That is {o["missed"] / o["laundering"]:.0%} of all laundering in the data. Most of them
follow no listed pattern, and the model finds almost none of those.</p>
<p><a class="button line" href="missed.html">See what it missed</a></p></div>
<figure>{gone}<figcaption><span>{plural(len(focus(lost)), "payment")} from one scheme.</span>
<span><span class="key missed"></span>Not caught by the model</span></figcaption></figure>
</div></section>"""
    note = "Review alerts from a money laundering detector and see what it missed."
    return layout("Start", body, "index.html", "", note)


def bars(reasons: list[dict], case: dict) -> str:
    longest = max(abs(r["effect"]) for r in case["reasons"])
    items = "".join(
        f"<li><span>{escape(reason(r, case))}"
        f"{' <span class=setting>Simulator setting</span>' if r['simulator_quirk'] else ''}"
        "</span><span class=track aria-hidden=true>"
        f'<i style="width:{max(2, round(100 * abs(r["effect"]) / longest))}%"></i>'
        "</span></li>"
        for r in reasons
    )
    return f"<ul class=reasons>{items}</ul>"


def reasons_band(case: dict) -> str:
    raised = [r for r in case["reasons"] if r["effect"] > 0]
    lowered = [r for r in case["reasons"] if r["effect"] < 0]
    note = ""
    if any(r["simulator_quirk"] for r in case["reasons"]):
        note = f"<p class=quiet><b>What is a simulator setting?</b> {SETTING}</p>"
    low = f"<h3>Lowered the score</h3><div class=low>{bars(lowered, case)}</div>"
    return f"""<section><div class="wrap side">
<div><h2>Why the model flagged it</h2>
<p>The longer the bar, the more that fact moved the model's score.</p>{note}</div>
<div><h3>Raised the score</h3>{bars(raised, case)}{low if lowered else ""}</div>
</div></section>"""


def payment_list(payments: list, letter: dict, labels: set, caption: str) -> str:
    """A table on large screens and one block per payment on a phone."""
    heads = ("No.", "Sender", "Receiver", "Amount", "Time and format")
    head = "".join(f"<th role=columnheader scope=col>{h}</th>" for h in heads)
    rows = ""
    for i, p in enumerate(payments, 1):
        got = ""
        if p["received"] != p["paid"]:
            got = f"<br>received as {escape(p['received'])}"
        tag = ""
        if p["id"] in labels:
            tag = "<span class='tag yes' data-answer hidden>Labelled laundering</span>"
        elif p["role"] == "flagged":
            tag = "<span class='tag no' data-answer hidden>Not labelled</span>"
        cells = (
            f"{i} {tag}",
            account_cell(p["from"], letter),
            account_cell(p["to"], letter),
            f"<b>{escape(p['paid'])}</b><br><span class=quiet>about ${p['usd']:,.0f}"
            f"{got}</span>",
            f"{p['time']}<br><span class=quiet>{p['format']}</span>",
        )
        row = "".join(
            f'<td role=cell data-name="{h}"><div>{c}</div></td>'
            for h, c in zip(heads, cells, strict=True)
        )
        rows += f"<tr role=row>{row}</tr>"
    return (
        f"<table role=table><caption>{caption}</caption>"
        f"<thead role=rowgroup><tr role=row>{head}</tr></thead>"
        f"<tbody role=rowgroup>{rows}</tbody></table>"
    )


def payments_band(case: dict, letter: dict, labels: set) -> str:
    own = focus(case)
    other = [p for p in case["payments"] if p["role"] == "context"]
    text = payment_list(own, letter, labels, "Flagged payments")
    if other:
        left = case["context_left_out"]
        text += (
            f"<details><summary>{plural(len(other), 'other payment')} of these accounts, "
            "for context</summary><p>From the 48 hours before the first flagged payment "
            f"to the last one.{f' {left:,} more are not shown.' if left else ''}</p>"
            f"{payment_list(other, letter, labels, 'Other payments')}</details>"
        )
    return (
        f"<section class=tint><div class=wrap><h2>Flagged payments</h2>{text}</div>"
        "</section>"
    )


def case_page(cases: list, number: int, text: str | None, labels: set, total: int):
    case = cases[number - 1]
    letter, own = letters(case), focus(case)
    says = "; ".join(
        f"{letter[p['from']]} paid "
        f"{letter[p['to']] if p['from'] != p['to'] else 'itself'}"
        for p in own
    )
    wide, narrow = shapes(case)
    name = f"Money-flow graph of the flagged payments: {says}."
    graphs = draw(case, wide, letter, labels, name, "wide")
    graphs += draw(case, narrow, letter, labels, name, "narrow")
    keys = "".join(f"<li>{account_cell(key, letter)}</li>" for key in letter)
    faded = ""
    if any(p["id"] not in labels for p in own):
        faded = "<span data-answer hidden><span class='key faded'></span>Flagged, but not labelled laundering</span>"
    summary = (
        f"<p class=lead>{escape(text)}</p><p class=quiet>Written by a language model. "
        "Every account, amount and date in it was checked against this case.</p>"
        if text
        else "<p>No summary passed the check for this case.</p>"
    )
    before = f'<a href="{number - 1:02}.html">Previous case</a>' if number > 1 else ""
    after = (
        f'<a href="{number + 1:02}.html">Next case</a>' if number < len(cases) else ""
    )
    laundering = int(case["outcome"]["laundering"] > 0)
    facts = re.sub(
        r"(\d{4}-\d\d-\d\d)", r"<span class=date>\1</span>", case_facts(case)
    )
    body = f"""<div class=case data-case="{number:02}" data-laundering="{laundering}">
<section class="blue top"><div class=wrap>
<p>Case {number} of {len(cases)}</p>
<h1>{escape(title(case))}</h1>
<p class=facts><span class="tag flag">Flagged for review</span> {facts}</p>
<figure id=graph>{graphs}<figcaption>
<span><span class="key flagged"></span>Flagged payment</span>
<span><span class="key context"></span>Other payment, for context</span>
<span><span class="key dot"></span>Other account</span>
{faded}</figcaption></figure>
<div class=answer data-answer hidden tabindex="-1"><h2>The answer</h2>
<p class=verdict></p>
<p>{answer_text(case, labels)} The labels come from the simulator. The graph
above shows those of the flagged payments, and the lists below show all of them.</p>
<p>The model ranked this case {case["priority"]:,} of {total:,}.
{GROUPS[case["shown_because"]]}</p></div>
<h2 class=small>Accounts</h2><ul class=accounts>{keys}</ul>
</div></section>
{reasons_band(case)}
{payments_band(case, letter, labels)}
<section><div class="wrap side"><h2>Summary</h2><div>{summary}</div></div></section>
<nav class="wrap pager" aria-label="Cases">{before}<a href="../cases.html">All cases</a>{after}</nav>
<div class="bar ink"><div class=wrap>
<div class=ask role=group aria-labelledby=ask><p id=ask>What would you do?</p>
<button type=button data-choice=escalate>Escalate</button>
<button type=button data-choice=dismiss>Dismiss</button></div>
<div class=told hidden><p></p>
<button type=button class=again>Decide again</button></div>
</div></div></div>"""
    return layout(title(case), body, "cases.html", "../", case_facts(case) + ".")
