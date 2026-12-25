"""Build the demo as a static site in docs/, ready for GitHub Pages.

Usage: python -m src.cases.site

Everything comes from files in this repo, so it needs no dataset, no model and no key.
docs/style.css and docs/app.js are written by hand. All HTML files are generated.
"""

# ruff: noqa: E501  (long lines of page text)
import json
from html import escape

from src.cases import site_graph
from src.cases.summarise import key_of
from src.cases.words import SETTING, focus, letters, reason, title
from src.config import ROOT, load_config

DOCS = ROOT / "docs"
REPO = "https://github.com/BhaswarDeepRout/aml-graph-detection"
DATASET = (
    "https://www.kaggle.com/datasets/ealtman2019/"
    "ibm-transactions-for-anti-money-laundering-aml"
)
LICENCE = "LICENSE-CDLA-Sharing-1.0.txt"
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
NAMES = {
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


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def layout(name: str, body: str, here: str, up: str = "", note: str = "") -> str:
    """The parts every page shares. `up` leads from the page to the main folder."""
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
<meta name="description" content="{escape(note or name)} Synthetic data only.">
<title>{escape(name)} | AML graph detection</title>
<link rel="stylesheet" href="{up}style.css">
<noscript><style>[data-answer]{{display:revert!important}}.ask{{display:none}}</style></noscript>
<script src="{up}app.js" defer></script>
</head>
<body>
<a class="skip" href="#main">Skip to the content</a>
<p class="banner"><strong>Synthetic data.</strong> A simulator made every account and
payment. Being flagged is a lead for a person to review, nothing more.</p>
<header><nav aria-label="Main"><ul>{menu}</ul></nav></header>
<main id="main" tabindex="-1">
{body}
</main>
<footer><p>Sample data from IBM AMLworld (HI-Small), selected and changed, under
<a href="{up}{LICENCE}">CDLA-Sharing-1.0</a>.
<a href="{up}about.html#data">What was changed</a>.
<a href="{REPO}">Code on GitHub</a>.</p></footer>
</body>
</html>
"""


def account_cell(key: str, letter: dict[str, str]) -> str:
    """The letter with the full number below it. Accounts outside the case have none."""
    bank, number = key.split("_")
    name = f"<b class=chip>{letter[key]}</b>" if key in letter else "Other"
    return f'{name} <span class="number">{number}<br>bank {bank}</span>'


def payment_table(payments: list, letter: dict, labels: set, caption: str) -> str:
    """A table that turns into cards on a phone. Roles keep it a table for readers."""
    heads = ("No.", "Sender", "Receiver", "Amount", "Time and format")
    head = "".join(f"<th role=columnheader scope=col>{h}</th>" for h in heads)
    rows = []
    for i, p in enumerate(payments, 1):
        got = ""
        if p["received"] != p["paid"]:
            got = f"<br>received as {escape(p['received'])}"
        if p["id"] in labels:
            tag = "<span class='tag yes' data-answer hidden>Labelled laundering</span>"
        elif p["role"] == "flagged":
            tag = "<span class='tag no' data-answer hidden>Not labelled</span>"
        else:
            tag = ""
        cells = (
            f"{i} {tag}",
            account_cell(p["from"], letter),
            account_cell(p["to"], letter),
            f"<b>{escape(p['paid'])}</b><br><span class=quiet>about ${p['usd']:,.0f}"
            f"{got}</span>",
            f"{p['time']}<br><span class=quiet>{p['format']}</span>",
        )
        rows.append(
            "<tr role=row>"
            + "".join(
                f'<td role=cell data-name="{h}"><div>{c}</div></td>'
                for h, c in zip(heads, cells, strict=True)
            )
            + "</tr>"
        )
    return (
        f"<table role=table><caption>{caption}</caption>"
        f"<thead role=rowgroup><tr role=row>{head}</tr></thead>"
        f"<tbody role=rowgroup>{''.join(rows)}</tbody></table>"
    )


def bars(reasons: list[dict], case: dict) -> str:
    longest = max(abs(r["effect"]) for r in case["reasons"])
    items = []
    for r in reasons:
        tag = " <span class='tag setting'>Simulator setting</span>"
        share = max(2, round(100 * abs(r["effect"]) / longest))
        items.append(
            f"<li><span>{escape(reason(r, case))}{tag if r['simulator_quirk'] else ''}"
            f"</span><span class=bar aria-hidden=true>"
            f'<i style="width:{share}%"></i></span></li>'
        )
    return f"<ul class=reasons>{''.join(items)}</ul>"


def reasons_part(case: dict, missed: bool) -> str:
    raised = [r for r in case["reasons"] if r["effect"] > 0]
    lowered = [r for r in case["reasons"] if r["effect"] < 0]
    if missed:
        text = (
            "<h2>Why the model missed it</h2><p>These facts added less to the score than "
            "they do in the average alert. The longer the bar, the more was missing.</p>"
            f"{bars(lowered, case)}"
        )
    else:
        text = (
            "<h2>Why the model flagged it</h2><p>The longer the bar, the more that fact "
            "moved the model's score.</p>"
            f"<h3>Raised the score</h3>{bars(raised, case)}"
        )
        if lowered:
            text += (
                f"<h3>Lowered the score</h3><div class=low>{bars(lowered, case)}</div>"
            )
    if any(r["simulator_quirk"] for r in case["reasons"]):
        text += f"<p class=note><b>What is a simulator setting?</b> {SETTING}</p>"
    return f"<section>{text}</section>"


def graph_part(case: dict, letter: dict, missed: bool) -> str:
    word = "Missed payment" if missed else "Flagged payment"
    keys = "".join(
        f"<li><b class=chip>{name}</b> <span class=number>{key.split('_')[1]}<br>"
        f"bank {key.split('_')[0]}</span></li>"
        for key, name in letter.items()
    )
    several = any(n["strong"] > 1 for n in site_graph.edges(case).values())
    thick = " Thicker: several payments." if several else ""
    return f"""<section><h2>How the money moved</h2>
<div class="flow{" missed" if missed else ""}"><figure>{site_graph.draw(case, letter)}
<figcaption><span class="key strong"></span>{word}.{thick}
<span class="key"></span>Other payment, for context.
<span class="key dot"></span>Other account.</figcaption></figure>
<div><h3>Accounts</h3><ul class=accounts>{keys}</ul></div></div></section>"""


def payments_part(case: dict, letter: dict, labels: set, missed: bool) -> str:
    own = focus(case)
    other = [p for p in case["payments"] if p["role"] == "context"]
    word = "Missed payments" if missed else "Flagged payments"
    text = f"<section><h2>{word}</h2>{payment_table(own, letter, labels, word)}"
    if other:
        left = case["context_left_out"]
        more = f" {left:,} more are not shown." if left else ""
        count = plural(len(other), "other payment")
        text += (
            f"<details><summary>{count} of these accounts, for context</summary>"
            f"<p>From the 48 hours before the first {word.lower()[:-1]} to the last one."
            f"{more}</p>"
            f"{payment_table(other, letter, labels, 'Other payments')}</details>"
        )
    return text + "</section>"


def answer_part(case: dict, labels: set, total: int) -> str:
    """The question first. The answer stays hidden until a visitor has decided."""
    own = focus(case)
    yes = [i for i, p in enumerate(own, 1) if p["id"] in labels]
    no = [i for i in range(1, len(own) + 1) if i not in yes]
    around = sum(p["role"] == "context" and p["id"] in labels for p in case["payments"])
    if not yes:
        fact = (
            "The flagged payment is not labelled laundering."
            if len(own) == 1
            else f"None of the {len(own)} flagged payments is labelled laundering."
        )
        fact += " This was a false alarm."
    elif not no:
        fact = (
            "The flagged payment is labelled laundering."
            if len(own) == 1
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
    return f"""<section class=decide data-laundering="{int(bool(yes))}">
<div class=ask><h2 id=ask>What would you do?</h2>
<p>Escalate it to a colleague for a closer look, or dismiss it as normal activity?</p>
<div class=buttons role=group aria-labelledby=ask>
<button type=button data-choice=escalate>Escalate</button>
<button type=button data-choice=dismiss>Dismiss</button></div></div>
<div class=answer data-answer hidden tabindex="-1"><h2>The answer</h2>
<p class=verdict></p>
<p>{fact} The labels come from the simulator and are now marked on the payments above.</p>
<p>The model ranked this case {case["priority"]:,} of {total:,}.
{GROUPS[case["shown_because"]]}</p>
<button type=button class=again>Decide again</button></div></section>"""


def case_facts(case: dict) -> str:
    n, days = len(focus(case)), sorted({case["first"][:10], case["last"][:10]})
    return (
        f"{plural(n, 'payment')}, {len(case['accounts'])} accounts, about "
        f"${case['total_usd']:,.0f} in total, {' and '.join(days)}"
    )


def side(cases: list, number: int, folder: str) -> str:
    """All cases next to the open one, or below it on a small screen."""
    items = "".join(
        f'<li><a href="{i:02}.html" data-case="{i:02}"'
        f"{' aria-current=page' if i == number else ''}>"
        f"<b>{i}</b> <span>{escape(title(c))}</span></a></li>"
        for i, c in enumerate(cases, 1)
    )
    name = "All flagged cases" if folder == "cases" else "All missed examples"
    return f"<nav class=side aria-label='{name}'><h2>{name}</h2><ol>{items}</ol></nav>"


def pager(number: int, count: int, word: str) -> str:
    before = f'<a href="{number - 1:02}.html">Previous {word}</a>' if number > 1 else ""
    after = f'<a href="{number + 1:02}.html">Next {word}</a>' if number < count else ""
    return f"<p class=pager><span>{before}</span><span>{after}</span></p>"


def case_page(cases: list, number: int, text: str | None, labels: set, total: int):
    case = cases[number - 1]
    letter = letters(case)
    summary = (
        f"<p>{escape(text)}</p><p class=quiet>Written by a language model. Every "
        "account, amount and date in it was checked against this case.</p>"
        if text
        else "<p>No summary passed the check for this case.</p>"
    )
    body = f"""<div class=split><article>
<p class=quiet>Case {number} of {len(cases)}</p>
<h1>{escape(title(case))} <span class="tag flag">Flagged for review</span></h1>
<p>{case_facts(case)}</p>
<section><h2>Summary</h2>{summary}</section>
{graph_part(case, letter, False)}
{reasons_part(case, False)}
{payments_part(case, letter, labels, False)}
{answer_part(case, labels, total)}
{pager(number, len(cases), "case")}</article>
{side(cases, number, "cases")}</div>"""
    return layout(title(case), body, "cases.html", "../", case_facts(case) + ".")


def missed_page(cases: list, number: int, budget: int) -> str:
    case = cases[number - 1]
    letter, own = letters(case), focus(case)
    ranks = [p["day_rank"] for p in own]
    place = (
        f"The missed payment ranked {ranks[0]:,} that day."
        if len(ranks) == 1
        else f"The missed payments ranked between {min(ranks):,} and {max(ranks):,} on their day."
    )
    if case["pattern"]:
        kind = (
            f"Part of a <b>{case['pattern']}</b> scheme. {PATTERNS[case['pattern']]} "
        )
        found = case["found_in_same_scheme"]
        kind += (
            f"The model did flag {plural(found, 'other payment')} of this scheme."
            if found
            else "The model flagged no payment of this scheme."
        )
    else:
        kind = "Not part of any pattern the simulator lists."
    # The labels are no secret here, so nothing is hidden or asked.
    body = f"""<div class=split><article>
<p class=quiet>Missed example {number} of {len(cases)}</p>
<h1>{escape(title(case))} <span class="tag miss">Missed by the model</span></h1>
<p>{case_facts(case)}</p>
<p>{kind} {place} Only the top {budget} of each day become alerts.</p>
{graph_part(case, letter, True)}
{reasons_part(case, True)}
{payments_part(case, letter, set(), True)}
{pager(number, len(cases), "example")}</article>
{side(cases, number, "missed")}</div>"""
    return layout(title(case), body, "missed.html", "../", case_facts(case) + ".")


def cards(cases: list, folder: str) -> str:
    items = "".join(
        f'<li><a href="{folder}/{i:02}.html" data-case="{i:02}">'
        f"<b>{escape(title(c))}</b><span class=quiet>{case_facts(c)}</span></a></li>"
        for i, c in enumerate(cases, 1)
    )
    return f"<ol class='cards {folder}'>{items}</ol>"


def start_page(o: dict, leading: int, shown: int, examples: int) -> str:
    return f"""<div class=intro>
<h1>What a money laundering detector flags, and what it misses</h1>
<p class=lead>A model looked for laundering in two days of bank payments. This demo lets
you review what it flagged, decide for yourself, and see where it went wrong. The banks,
accounts and payments are all synthetic: a simulator made them, so nobody here is real.</p>
<dl class=stats>
<div><dt>payments checked</dt><dd>{o["payments"]:,}</dd></div>
<div><dt>alerts raised, 500 per day</dt><dd>{o["alerts"]:,}</dd></div>
<div><dt>top-ranked cases: every one contains labelled laundering</dt><dd>{leading}</dd></div>
<div><dt>of {o["cases"]} cases contain no labelled laundering</dt><dd>{o["cases_false"]}</dd></div>
</dl>
<p>Alerts that share an account form one case. The model is right at the top of its list
and often wrong further down. These numbers come from synthetic data, so they say nothing
about how it would do in a real bank.</p></div>
<div class=doors>
<a href="cases.html"><b>Flagged cases</b><span>Review {shown} cases. Escalate or dismiss each
one, then see the answer.</span></a>
<a href="missed.html" class=missed><b>Missed laundering</b><span>{o["missed"]} of
{o["laundering"]} laundering payments got past the model. See {examples} examples.</span></a>
</div>"""


def cases_page(cases: list, o: dict, leading: int) -> str:
    body = f"""<h1>Flagged cases</h1>
<p>{len(cases)} of the model's {o["cases"]} cases, chosen by
<a href="about.html#choice">a rule written beforehand</a>. Some are false alarms. Open one,
decide, and see whether the simulator's labels agree with you.</p>
<p class=quiet>The order is mixed and the model's rank stays hidden until you decide. The
top {leading} cases all contain laundering, so a rank would give the answer away.</p>
<p class=progress role=status></p>
{cards(cases, "cases")}"""
    return layout("Flagged cases", body, "cases.html")


def missed_overview(examples: list, o: dict) -> str:
    rows = sorted(
        o["by_pattern"].items(), key=lambda e: -e[1]["missed"] / e[1]["laundering"]
    )
    items = "".join(
        f"<li><span><b>{NAMES.get(name, name.capitalize())}</b> "
        f"<span class=quiet>{PATTERNS[name]}</span></span>"
        f"<span>{n['missed']} of {n['laundering']} missed</span>"
        f"<span class=bar aria-hidden=true>"
        f'<i style="width:{100 * n["missed"] / n["laundering"]:.0f}%"></i></span></li>'
        for name, n in rows
    )
    without = sum(o["by_pattern"][n]["missed"] for n in NAMES)
    body = f"""<h1>Missed laundering</h1>
<p class=lead>The model missed {o["missed"]} of {o["laundering"]} laundering payments at 500
alerts per day. {without} of the missed ones belong to no listed pattern, and the model
finds almost none of those.</p>
<section class=missed><h2>Missed by pattern</h2>
<p>The longer the bar, the larger the share that was missed.</p>
<ul class=shares>{items}</ul></section>
<h2>{len(examples)} examples</h2>
<p>Drawn at random by <a href="about.html#choice">the same rule</a>: 4 schemes with a
listed pattern, and 4 payments without one.</p>
{cards(examples, "missed")}"""
    return layout("Missed laundering", body, "missed.html")


def about_page(data: dict, test: dict, leading: int) -> str:
    o, reports = data["overview"], f"{REPO}/blob/main/reports"
    final = test["results"]["both days"]["LightGBM + graph"]["all"]
    score = {m: final[m]["mean"] for m in final}
    share = 100 * o["alerts_laundering"] / o["alerts"]
    body = f"""<h1>About this demo</h1>
<section><h2>The model</h2>
<p>Gradient-boosted trees (LightGBM) with facts about each payment and about who paid whom
in the 48 hours before. It was trained on 1-6 September and tested once, on 9-10 September
2022, by <a href="{reports}/test_plan.md">a plan written beforehand</a>.</p>
<ul>
<li>At 100 alerts per day, {score["precision@100"]:.1%} of its alerts were labelled
laundering. At 500 per day it was {score["precision@500"]:.1%}, and it found
{score["recall@500"]:.1%} of all laundering. These are averages of three training runs.</li>
<li>The demo uses the first of those runs: {share:.1f}% of its {o["alerts"]:,} alerts are
labelled laundering.</li>
<li><a href="{reports}/test_results.md">Full test results</a>, including the graph neural
network it was compared with.</li></ul></section>
<section id=choice><h2>How the cases were chosen</h2>
<p><a href="{reports}/case_rule.md">The rule</a> was fixed before anyone looked at a case,
and none was swapped afterwards.</p>
<ul><li>8 cases with the highest rank, 6 drawn at random from the rest, and the 6
highest-ranked false alarms still left.</li>
<li>So the share of false alarms among the 20 is not the model's error rate. Over all
{o["cases"]} cases, {o["cases_false"]} contain no labelled laundering. The top {leading}
all do.</li>
<li>Missed laundering: 4 schemes with a listed pattern and 4 payments without one, drawn
at random.</li></ul></section>
<section><h2>Limits</h2>
<ul><li>The data is synthetic. Results in a real bank could be very different.</li>
<li>The payment format is the strongest reason in every flagged case. In this data most
laundering uses ACH, which looks like a simulator setting.</li>
<li>The test covers two days only.</li>
<li>Labels come from the simulator. In real life nobody has such an answer key.</li>
<li>Summaries were written once by a language model. A program checked every account,
amount, date and count, but it cannot tell whether a true number is used wrongly.</li>
</ul></section>
<section id=data><h2>Data and licence</h2>
<p>The payments come from IBM
<a href="{DATASET}">Transactions for Anti Money Laundering</a> (AMLworld), the HI-Small
files, by Erik Altman and others
(<a href="https://arxiv.org/abs/2306.16424">paper</a>).</p>
<p><b>This is not the original data. It was changed:</b> a small selection of payments was
grouped into cases, numbered and given letters. Amounts in US dollars, ranks, reasons,
graphs, titles and summaries were added.</p>
<p>The sample is published under the same licence as the source, the
<a href="{LICENCE}">Community Data License Agreement - Sharing - Version 1.0</a>. The files
are <a href="{REPO}/tree/main/demo/data">on GitHub</a>.</p></section>"""
    return layout("About", body, "about.html")


def build() -> dict[str, str]:
    """{path in docs/: content} of every generated file."""
    folder = ROOT / load_config("cases")["demo"]

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    data, summaries = read(folder / "cases.json"), read(folder / "summaries.json")
    labels, test = (
        read(folder / "labels.json"),
        read(ROOT / "reports/test_results.json"),
    )
    o, leading = data["overview"], labels["leading_cases_with_laundering"]
    # A mixed order that says nothing about the label: the order of the summaries.
    cases, missed = sorted(data["cases"], key=key_of), data["missed"]
    budget = load_config("cases")["alerts_per_day"]

    start = start_page(o, leading, len(cases), len(missed))
    note = "Review alerts from a money laundering detector and see what it missed."
    files = {
        "index.html": layout("Start", start, "index.html", note=note),
        "cases.html": cases_page(cases, o, leading),
        "missed.html": missed_overview(missed, o),
        "about.html": about_page(data, test, leading),
        LICENCE: (folder / LICENCE).read_text(encoding="utf-8"),
        ".nojekyll": "",
    }
    for i, case in enumerate(cases, 1):
        text = summaries[key_of(case)]["text"]
        marked = set(labels["laundering"][case["id"]])
        files[f"cases/{i:02}.html"] = case_page(cases, i, text, marked, o["cases"])
    for i in range(1, len(missed) + 1):
        files[f"missed/{i:02}.html"] = missed_page(missed, i, budget)
    return files


def main() -> None:
    files = build()
    for name, content in files.items():
        path = DOCS / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(files)} files to docs/")


if __name__ == "__main__":
    main()
