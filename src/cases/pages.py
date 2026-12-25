# ruff: noqa: E501  (long lines of page text)
"""Every page of the demo site. The style is in docs/site.css, the script in docs/site.js.

Nothing is worked out here: all numbers come from files in demo/data and reports.
"""

import re
from html import escape

from src.cases.flow import Size, draw
from src.cases.words import SETTING, focus, letters, reason, title

NAME = "AML Graph Detection"
OWNER = "https://github.com/BhaswarDeepRout"
REPO = f"{OWNER}/aml-graph-detection"
SITE = "https://bhaswardeeprout.github.io/aml-graph-detection/"
REPORTS = f"{REPO}/blob/main/reports"
DATASET = (
    "https://www.kaggle.com/datasets/ealtman2019/"
    "ibm-transactions-for-anti-money-laundering-aml"
)
LICENCE = "LICENSE-CDLA-Sharing-1.0.txt"
HEADLINE = "A model flagged these payments. Would you?"
MENU = [
    ("cases.html", "Flagged cases"),
    ("missed.html", "Missed laundering"),
    ("about.html", "About"),
]
PATTERNS = {
    "fan-out": "One account pays many others.",
    "fan-in": "Many accounts pay the same one.",
    "gather-scatter": "Many accounts pay one, which then pays many others.",
    "scatter-gather": "One account pays many, and they all pay the same one.",
    "cycle": "Money moves in a circle, back to where it started.",
    "bipartite": "One group of accounts pays another group.",
    "stack": "Money moves through several layers of accounts.",
    "random": "Money moves from account to account without a clear shape.",
    "none, ACH": "Sent by ACH, not part of a listed pattern.",
    "none, other formats": "Sent by cheque, card, cash or Bitcoin, no listed pattern.",
}
PATTERN_NAMES = {
    "none, ACH": "No pattern, ACH",
    "none, other formats": "No pattern, other formats",
}
GROUPS = {
    "top": "It is here as one of the 8 highest-ranked cases.",
    "random": "It is here because it was drawn at random.",
    "false alarm": (
        "It is here as a false alarm: one of the 6 highest-ranked cases left that hold "
        "no labelled laundering."
    ),
}
# Up to this many payments, the arrows carry the numbers of the payment list.
MOST_NUMBERS = 9
HERO = Size(640, 560, 10.5, 4, head=12, gap=40)
LOST = Size(640, 560, 13, 4.5, head=13, gap=95)


def shapes(case: dict) -> tuple[Size, Size]:
    """A wide drawing for large screens and a narrow one for phones."""
    accounts, own = len(case["accounts"]), len(focus(case))
    nodes = len({x for p in case["payments"] for x in (p["from"], p["to"])})
    wide, narrow = (22, 18) if own <= MOST_NUMBERS else (0, 0)
    if accounts <= 4:
        height = 360 if own > 4 else 330
        gap = 230 if own > 3 else 200
        return (
            Size(1136, 470, 22, 6, 14, gap, 4, wide),
            Size(380, height, 16, 4, 11, 90, 3, narrow),
        )
    if accounts <= 12:
        height = 360 if nodes <= 12 else 430 if accounts <= 8 else 540
        return (
            Size(1136, 470, 20, 5.5, 13, 80, 4, wide),
            Size(380, height, 14, 3.5, 9, 56, 3, narrow),
        )
    return Size(1136, 470, 17, 5, 11, 38, 4), Size(380, 620, 13.5, 3.5, 8, 20, 3)


def small_shape(case: dict) -> Size:
    """The drawing in a list, in which every arrowhead has to be visible."""
    accounts = len(case["accounts"])
    if accounts > 12:
        return Size(400, 240, 6.5, 3, 5.5, 12, 2, spread=36)
    if accounts > 4:
        return Size(400, 240, 10, 3, 8, 36, 3, spread=34)
    return Size(400, 240, 11, 3, 8, 90, 3, spread=34)


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def one_line_dates(text: str) -> str:
    return re.sub(r"(\d{4}-\d\d-\d\d)", r"<span class=date>\1</span>", text)


def case_facts(case: dict) -> str:
    n, days = len(focus(case)), sorted({case["first"][:10], case["last"][:10]})
    return (
        f"{plural(n, 'payment')}, {len(case['accounts'])} accounts, about "
        f"${case['total_usd']:,.0f} in total, {' and '.join(days)}"
    )


def layout(name: str, note: str, path: str, body: str, here="", band="blue") -> str:
    """The parts every page shares. `path` is the page's own place in the site."""
    up = "../" * path.count("/")
    menu = "".join(
        f'<li><a href="{up}{url}"{" aria-current=page" if url == here else ""}>'
        f"{text}</a></li>"
        for url, text in MENU
    )
    home = " aria-current=page" if path == "index.html" else ""
    full = f"{name} | {NAME}" if name else f"{NAME}: would you flag these payments?"
    address = SITE + ("" if path == "index.html" else path)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{escape(full)}</title>
<meta name="description" content="{escape(note)}">
<link rel="canonical" href="{address}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="{NAME}">
<meta property="og:title" content="{escape(full)}">
<meta property="og:description" content="{escape(note)}">
<meta property="og:url" content="{address}">
<meta property="og:image" content="{SITE}preview.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{NAME}. {HEADLINE} Synthetic data.">
<meta name="twitter:card" content="summary_large_image">
<link rel="preload" href="{up}fonts/archivo.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{up}site.css">
<script src="{up}site.js" defer></script>
</head>
<body>
<a class="skip" href="#main">Skip to the content</a>
<p class="banner"><strong>Synthetic data.</strong> <span class=long>A simulator made every
account and payment. Being flagged is a lead for a person to review, nothing more.</span>
<span class=short>A flag is only a lead for review.</span></p>
<header class="{band}"><nav aria-label="Main"><a class=brand href="{up}index.html"{home}>{NAME}</a>
<ul>{menu}</ul></nav></header>
<main id="main" tabindex="-1">
{body}
</main>
<footer><div class=wrap><p><b>Built by <a href="{OWNER}">BhaswarDeepRout</a></b>.
<a href="{REPO}">Code on GitHub</a>, under the
<a href="{REPO}/blob/main/LICENSE">MIT licence</a>.</p>
<p>Sample data from IBM AMLworld (HI-Small), selected and changed, under
<a href="{up}{LICENCE}">CDLA-Sharing-1.0</a>.
<a href="{up}about.html#data">What was changed</a>. Font: Archivo, under the
<a href="{up}fonts/OFL.txt">Open Font License</a>.</p></div></footer>
</body>
</html>
"""


# Start page


def strip(ranking: str) -> str:
    """One mark per case in rank order: tall if it holds laundering, short if not."""
    marks = "".join("<i class=y></i>" if x == "1" else "<i></i>" for x in ranking)
    yes = ranking.count("1")
    return (
        f'<div class=strip role=img aria-label="{len(ranking)} marks, one per case in '
        f"rank order. {yes} contain labelled laundering, among them all of the first "
        f'{ranking.index("0")}. {len(ranking) - yes} contain none.">{marks}</div>'
    )


def hero_graph(cases: list) -> tuple[dict, str]:
    """The largest case, because it shows best what a case can look like."""
    case = max(cases, key=lambda c: len(c["accounts"]))
    name = f"Money-flow graph of one of the cases: {title(case)}. The flagged payments are amber."
    return case, draw(case, HERO, name=name, kind="trail")


def start_page(data: dict, cases: list, ranking: str) -> str:
    o, leading = data["overview"], ranking.index("0")
    hero, trail = hero_graph(cases)
    lost = max(data["missed"], key=lambda c: len(focus(c)))
    gone = draw(
        lost,
        LOST,
        name=f"Money-flow graph of payments the model missed: {title(lost)}, "
        "drawn as dashed lines.",
    )
    body = f"""<section class="blue hero"><div class="wrap two">
<div><h1>{HEADLINE}</h1>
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
<p class=lead>That is {o["missed"] / o["laundering"]:.0%} of all laundering in the data. Most
of them follow no listed pattern, and the model finds almost none of those.</p>
<p><a class="button line" href="missed.html">See what it missed</a></p></div>
<figure>{gone}<figcaption><span>{plural(len(focus(lost)), "payment")} from one scheme.</span>
<span><span class="key missed"></span>Not caught by the model</span></figcaption></figure>
</div></section>"""
    note = (
        f"A model checked {o['payments']:,} synthetic bank payments for money laundering. "
        f"Review {len(cases)} cases, make the call, then see the answer."
    )
    return layout("", note, "index.html", body)


# Parts of the pages about one case


def account_cell(key: str, letter: dict[str, str]) -> str:
    """The letter with the full number beside it. Accounts outside the case have none."""
    bank, number = key.split("_")
    name = f"<b class=chip>{letter[key]}</b>" if key in letter else "Other"
    return f'{name} <span class="number">{number}<br>bank {bank}</span>'


def graph_figure(case: dict, letter: dict, labels: set | None) -> str:
    """Both drawings, of which the style sheet shows one, and the key."""
    own, missed = focus(case), labels is None
    says = "; ".join(
        f"{i}: {letter[p['from']]} paid "
        f"{letter[p['to']] if p['from'] != p['to'] else 'itself'}"
        for i, p in enumerate(own, 1)
    )
    word = "missed" if missed else "flagged"
    name = f"Money-flow graph of the {word} payments. {says}."
    wide, narrow = shapes(case)
    graphs = draw(case, wide, letter, labels, name, "wide")
    graphs += draw(case, narrow, letter, labels, name, "narrow")
    number = ", numbered as in the list" if 1 < len(own) <= MOST_NUMBERS else ""
    first = "Payment the model missed" if missed else "Flagged payment"
    hollow = ""
    if not missed and any(p["id"] not in labels for p in own):
        hollow = "<span data-answer hidden><span class='key hollow'></span>Flagged, but not labelled laundering</span>"
    return f"""<figure id=graph>{graphs}<figcaption>
<span><span class="key {word}"></span>{first}{number}</span>
<span><span class="key context"></span>Other payment, for context</span>
<span><span class="key dot"></span>Other account</span>
{hollow}</figcaption></figure>"""


def accounts_list(letter: dict) -> str:
    items = "".join(f"<li>{account_cell(key, letter)}</li>" for key in letter)
    return f"<h2 class=small>Accounts</h2><ul class=accounts>{items}</ul>"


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


def reasons_band(case: dict, missed: bool) -> str:
    raised = [r for r in case["reasons"] if r["effect"] > 0]
    lowered = [r for r in case["reasons"] if r["effect"] < 0]
    note = ""
    if any(r["simulator_quirk"] for r in case["reasons"]):
        note = f"<p class=quiet><b>What is a simulator setting?</b> {SETTING}</p>"
    if missed:
        head = "Why the model missed it"
        text = (
            "These facts added less to the score than they do in the average alert. The "
            "longer the bar, the more was missing."
        )
        lists = f"<h3>Added less than usual</h3>{bars(lowered, case)}"
    else:
        head = "Why the model flagged it"
        text = "The longer the bar, the more that fact moved the model's score."
        lists = f"<h3>Raised the score</h3>{bars(raised, case)}"
        if lowered:
            lists += (
                f"<h3>Lowered the score</h3><div class=low>{bars(lowered, case)}</div>"
            )
    return f"""<section><div class="wrap side">
<div><h2>{head}</h2>
<p>{text}</p>{note}</div>
<div>{lists}</div>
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


def payments_band(case: dict, letter: dict, labels: set, word: str) -> str:
    other = [p for p in case["payments"] if p["role"] == "context"]
    text = payment_list(focus(case), letter, labels, f"{word} payments")
    if other:
        left = case["context_left_out"]
        text += (
            f"<details><summary>{plural(len(other), 'other payment')} of these accounts, "
            f"for context</summary><p>From the 48 hours before the first {word.lower()} "
            f"payment to the last one.{f' {left:,} more are not shown.' if left else ''}"
            f"</p>{payment_list(other, letter, labels, 'Other payments')}</details>"
        )
    return (
        f"<section class=tint><div class=wrap><h2>{word} payments</h2>{text}</div>"
        "</section>"
    )


def pager(number: int, count: int, word: str, everything: str) -> str:
    before = after = "<span></span>"
    if number > 1:
        before = f'<a href="{number - 1:02}.html">Previous {word}</a>'
    if number < count:
        after = f'<a href="{number + 1:02}.html">Next {word}</a>'
    return f"""<nav class="wrap pager" aria-label="More">{before}
<a href="../{everything}.html">All {word}s</a>{after}</nav>"""


def answer_text(case: dict, labels: set) -> str:
    """Which of the flagged payments are labelled laundering, in words."""
    own = focus(case)
    yes = [i for i, p in enumerate(own, 1) if p["id"] in labels]
    no = [i for i in range(1, len(own) + 1) if i not in yes]
    around = sum(p["role"] == "context" and p["id"] in labels for p in case["payments"])
    single = len(own) == 1
    if not yes:
        fact = (
            "The flagged payment is not labelled laundering."
            if single
            else f"None of the {len(own)} flagged payments is labelled laundering."
        )
        fact += " This was a false alarm."
    elif not no:
        fact = (
            "The flagged payment is labelled laundering."
            if single
            else f"All {len(own)} flagged payments are labelled laundering."
        )
    else:
        fact = (
            f"{len(yes)} of the {len(own)} flagged payments are labelled laundering: "
            f"numbers {', '.join(map(str, yes))}. Not labelled: "
            f"{', '.join(map(str, no))}."
        )
    if around:
        fact += (
            f" {plural(around, 'payment')} among the others shown for context "
            f"{'is' if around == 1 else 'are'} labelled too."
        )
    return fact


def case_page(cases: list, number: int, text: str | None, labels: set, total: int):
    case = cases[number - 1]
    letter = letters(case)
    summary = (
        f"<p class=lead>{escape(text)}</p><p class=quiet>Written by a language model. "
        "Every account, amount and date in it was checked against this case.</p>"
        if text
        else "<p>No summary passed the check for this case.</p>"
    )
    laundering = int(case["outcome"]["laundering"] > 0)
    body = f"""<div class=case data-case="{number:02}" data-laundering="{laundering}">
<section class="blue top"><div class=wrap>
<p>Case {number} of {len(cases)}</p>
<h1>{escape(title(case))}</h1>
<p class=facts><span class="tag flag">Flagged for review</span> {one_line_dates(case_facts(case))}</p>
{graph_figure(case, letter, labels)}
<div class=answer id=answer data-answer hidden tabindex="-1"><h2>The answer</h2>
<p class=verdict></p>
<p>{answer_text(case, labels)} The labels come from the simulator. The graph above shows
those of the flagged payments, and the lists below show all of them.</p>
<p>The model ranked this case {case["priority"]:,} of {total:,}.
{GROUPS[case["shown_because"]]}</p></div>
{accounts_list(letter)}
</div></section>
{reasons_band(case, False)}
{payments_band(case, letter, labels, "Flagged")}
<section><div class="wrap side"><h2>Summary</h2><div>{summary}</div></div></section>
{pager(number, len(cases), "case", "cases")}
<div class="bar ink"><div class=wrap>
<div class=ask role=group aria-labelledby=ask hidden><p id=ask>What would you do?</p>
<button type=button data-choice=escalate>Escalate</button>
<button type=button data-choice=dismiss>Dismiss</button></div>
<div class=told hidden><p></p>
<button type=button class=again>Decide again</button></div>
<noscript><div class=ask><p>What would you do? Decide, then look.</p>
<a class=button href="#answer">Show the answer</a></div></noscript>
</div></div></div>"""
    note = f"{case_facts(case)}. Would you escalate it or dismiss it? Synthetic data."
    path = f"cases/{number:02}.html"
    return layout(title(case), note, path, body, "cases.html")


def missed_page(cases: list, number: int, budget: int) -> str:
    case = cases[number - 1]
    letter, ranks = letters(case), [p["day_rank"] for p in focus(case)]
    place = (
        f"The missed payment ranked {ranks[0]:,} that day."
        if len(ranks) == 1
        else f"The missed payments ranked between {min(ranks):,} and {max(ranks):,} on "
        "their day."
    )
    if case["pattern"]:
        found = case["found_in_same_scheme"]
        kind = (
            f"Part of a <b>{case['pattern']}</b> scheme. {PATTERNS[case['pattern']]} "
        )
        kind += (
            f"The model did flag {plural(found, 'other payment')} of this scheme."
            if found
            else "The model flagged no payment of this scheme."
        )
    else:
        kind = "Not part of any pattern the simulator lists."
    # The labels are no secret here, so nothing is hidden or asked.
    body = f"""<section class="ink top"><div class=wrap>
<p>Missed example {number} of {len(cases)}</p>
<h1>{escape(title(case))}</h1>
<p class=facts><span class="tag miss">Missed by the model</span> {one_line_dates(case_facts(case))}</p>
{graph_figure(case, letter, None)}
<p class="lead story">{kind} {place} Only the top {budget} of each day become alerts.</p>
{accounts_list(letter)}
</div></section>
{reasons_band(case, True)}
{payments_band(case, letter, set(), "Missed")}
{pager(number, len(cases), "example", "missed")}"""
    note = f"{case_facts(case)}. The model did not flag it. Synthetic data."
    path = f"missed/{number:02}.html"
    return layout(title(case), note, path, body, "missed.html", "ink")


# Lists


def cards(cases: list, folder: str) -> str:
    """Each case with a small drawing of its own payments, all in one colour."""
    items = ""
    for i, case in enumerate(cases, 1):
        own = case | {"payments": focus(case)}
        items += (
            f'<li><a href="{folder}/{i:02}.html" data-case="{i:02}">'
            f"<span class=tile aria-hidden=true>{draw(own, small_shape(case), kind='small')}</span>"
            f"<b>{escape(title(case))}</b>"
            f"<span class=quiet>{one_line_dates(case_facts(case))}</span></a></li>"
        )
    return f"<ol class='cards {folder}'>{items}</ol>"


def cases_page(cases: list, o: dict, leading: int) -> str:
    body = f"""<section class="blue opening"><div class=wrap>
<h1>{len(cases)} cases to review</h1>
<p class=lead>They come from the model's {o["cases"]} cases, by
<a href="about.html#choice">a rule written beforehand</a>. Some are false alarms. Open one,
decide, and see whether the simulator's labels agree with you.</p>
</div></section>
<section><div class=wrap>
<p class=progress role=status></p>
<p class=quiet>The order is mixed and the model's rank stays hidden until you decide. The
top {leading} cases all contain laundering, so a rank would give the answer away.</p>
{cards(cases, "cases")}</div></section>"""
    note = (
        f"{len(cases)} cases a money laundering model flagged for review, some of them "
        "false alarms. Synthetic data."
    )
    return layout("Flagged cases", note, "cases.html", body, "cases.html")


def missed_overview(examples: list, o: dict) -> str:
    rows = sorted(
        o["by_pattern"].items(), key=lambda e: -e[1]["missed"] / e[1]["laundering"]
    )
    items = "".join(
        f"<li><span><b>{PATTERN_NAMES.get(name, name.capitalize())}</b> "
        f"<span class=quiet>{PATTERNS[name]}</span></span>"
        f"<span>{n['missed']} of {n['laundering']} missed</span>"
        f"<span class=track aria-hidden=true>"
        f'<i style="width:{100 * n["missed"] / n["laundering"]:.0f}%"></i></span></li>'
        for name, n in rows
    )
    without = sum(o["by_pattern"][n]["missed"] for n in PATTERN_NAMES)
    body = f"""<section class="ink opening"><div class=wrap>
<h1>{o["missed"]} laundering payments got past the model</h1>
<p class=lead>That is {o["missed"]} of {o["laundering"]} at 500 alerts per day. {without} of
them belong to no listed pattern, and the model finds almost none of those.</p>
</div></section>
<section><div class="wrap side"><div><h2>Missed by pattern</h2>
<p>The longer the bar, the larger the share that was missed.</p></div>
<ul class=shares>{items}</ul></div></section>
<section class=tint><div class=wrap><h2>{len(examples)} examples</h2>
<p>Drawn at random by <a href="about.html#choice">the same rule</a>: 4 schemes with a
listed pattern, and 4 payments without one.</p>
{cards(examples, "missed")}</div></section>"""
    note = (
        f"{o['missed']} of {o['laundering']} laundering payments got past the model. See "
        "which kinds, and why. Synthetic data."
    )
    return layout("Missed laundering", note, "missed.html", body, "missed.html", "ink")


def about_page(data: dict, test: dict, leading: int) -> str:
    o, both = data["overview"], test["results"]["both days"]
    graph, plain = both["LightGBM + graph"]["all"], both["LightGBM, tabular"]["all"]
    network = both["GINE (reverse + ego)"]["all"]["pr_auc"]["mean"]
    blend = both["Blend"]["all"]["pr_auc"]["mean"]
    chance = graph["base_rate"]["mean"]
    share = 100 * o["alerts_laundering"] / o["alerts"]
    body = f"""<section class="blue opening"><div class=wrap>
<h1>Tested once, on two days it had never seen</h1>
<div class=scores>
<p class=big><b>{graph["pr_auc"]["mean"]:.3f}</b> <span>PR-AUC with graph features: who paid
whom in the 48 hours before</span></p>
<p class="big less"><b>{plain["pr_auc"]["mean"]:.3f}</b> <span>PR-AUC without graph features</span></p>
</div>
<p class=lead>PR-AUC says how well a model puts laundering ahead of normal payments: 1 is
perfect, and a random order would score about {chance:.3f} here.</p>
</div></section>
<section><div class="wrap side"><h2>{graph["precision@100"]["mean"]:.1%} of its top 100 alerts
per day were labelled laundering</h2>
<div><p>At 500 alerts per day it was {graph["precision@500"]["mean"]:.1%}, and the model
found {graph["recall@500"]["mean"]:.1%} of all laundering.</p>
<p>The model is made of gradient-boosted trees (LightGBM). It was trained on 1-6 September
2022 and tested on 9-10 September, by a plan written beforehand. All of these are averages
of three training runs. The demo uses the first run: {share:.1f}% of its {o["alerts"]:,}
alerts are labelled laundering.</p>
<p>A graph neural network scored {network:.3f}, so the lead over it was not clear. A blend of
both scored {blend:.3f}, but the plan did not allow a new choice after the test.</p>
<p class=links><a class="button solid" href="{REPORTS}/test_plan.md">Read the test plan</a>
<a class="button hollow" href="{REPORTS}/test_results.md">See all results</a></p>
</div></div></section>
<section class=tint><div class="wrap side"><h2>Limits</h2>
<ul><li>The data is synthetic. Results in a real bank could be very different.</li>
<li>The payment format is the strongest reason in every flagged case. In this data most
laundering uses ACH, which looks like a simulator setting.</li>
<li>The test covers two days only.</li>
<li>Labels come from the simulator. In real life nobody has such an answer key.</li>
<li>Summaries were written once by a language model. A program checked every account,
amount, date and count, but it cannot tell whether a true number is used wrongly.</li>
</ul></div></section>
<section id=choice><div class="wrap side"><h2>How the cases were chosen</h2>
<div><p><a href="{REPORTS}/case_rule.md">The rule</a> was fixed before anyone looked at a
case, and none was swapped afterwards.</p>
<ul><li>8 cases with the highest rank, 6 drawn at random from the rest, and the 6
highest-ranked false alarms still left.</li>
<li>So the share of false alarms among the 20 is not the model's error rate. Over all
{o["cases"]} cases, {o["cases_false"]} contain no labelled laundering. The top {leading}
all do.</li>
<li>Missed laundering: 4 schemes with a listed pattern and 4 payments without one, drawn
at random.</li></ul></div></div></section>
<section id=data class=tint><div class="wrap side"><h2>Data and licence</h2>
<div><p>The payments come from IBM
<a href="{DATASET}">Transactions for Anti Money Laundering</a> (AMLworld), the HI-Small
files, by Erik Altman and others
(<a href="https://arxiv.org/abs/2306.16424">paper</a>).</p>
<p><b>This is not the original data. It was changed:</b> a small selection of payments was
grouped into cases, numbered and given letters. Amounts in US dollars, ranks, reasons,
graphs, titles and summaries were added.</p>
<p>The sample is published under the same licence as the source, the
<a href="{LICENCE}">Community Data License Agreement - Sharing - Version 1.0</a>. The files
are <a href="{REPO}/tree/main/demo/data">on GitHub</a>.</p></div></div></section>"""
    note = (
        f"Tested once on unseen days: {graph['pr_auc']['mean']:.3f} PR-AUC with graph "
        f"features, {plain['pr_auc']['mean']:.3f} without. The limits, the rule and the "
        "synthetic data behind this demo."
    )
    return layout("About", note, "about.html", body, "about.html")
