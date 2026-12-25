"""The demo site: titles, plain reasons, clear graphs, contrast, and complete pages."""

import json
import re

import numpy as np
import pytest

from src.cases import site, site_graph
from src.cases.check import ACCUSING
from src.cases.words import focus, letters, reason, title
from src.config import ROOT

DATA = json.loads((ROOT / "demo/data/cases.json").read_text(encoding="utf-8"))
LABELS = json.loads((ROOT / "demo/data/labels.json").read_text(encoding="utf-8"))
SHOWN = DATA["cases"] + DATA["missed"]


@pytest.fixture(scope="module")
def pages():
    return site.build()


def case_of(pairs):
    accounts = dict.fromkeys(x for p in pairs for x in p)
    times = {a: sum(a in p for p in pairs) for a in accounts}
    return {
        "accounts": [{"id": a, "payments": n} for a, n in times.items()],
        "payments": [
            {"role": "flagged", "from": a, "to": b, "usd": 1234.4, "format": "ACH"}
            for a, b in pairs
        ],
    }


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ([("a", "b")], "One account paid another about $1,234"),
        ([("a", "b"), ("a", "b")], "One account paid another 2 times"),
        ([("a", "b"), ("b", "a")], "Two accounts paid each other"),
        ([("a", x) for x in "bcdefghij"], "One account paid 9 others"),
        ([("a", "c"), ("b", "c")], "Two accounts paid the same account"),
        ([(x, "z") for x in "abcd"], "4 accounts paid the same account"),
        ([("a", "b"), ("c", "d")], "2 separate payments between 4 accounts"),
        (
            [("a", "b"), ("b", "c"), ("c", "d")],
            "Money passed along a chain of 4 accounts",
        ),
        (
            [("a", "b"), ("b", "a"), ("a", "c"), ("c", "b")],
            "3 accounts sent money back and forth",
        ),
        (
            [("a", "b"), ("a", "c"), ("d", "b"), ("d", "c")],
            "4 payments among 4 accounts",
        ),
    ],
)
def test_titles_come_from_the_structure(pairs, expected):
    assert title(case_of(pairs)) == expected


def test_letters_start_with_the_busiest_account_and_the_sender():
    assert letters(case_of([("x", "z"), ("y", "z")])) == {"z": "A", "x": "B", "y": "C"}
    assert letters(case_of([("x", "y")])) == {"x": "A", "y": "B"}


def test_plain_reasons_keep_every_number():
    words = {"once": "1", "twice": "2", "nobody": "0", "no": "0", "nothing": "0"}
    words |= {"not": "0", "hour": "hour"}

    def numbers(text):
        text = text.lower().replace("at most once", "0 1").replace("24 hours", "")
        text = text.replace("48 hours", "").replace("the hour before", "")
        found = re.findall(r"[a-z]+|\d[\d,:]*", text.replace("$", ""))
        return sorted({words.get(w, w) for w in found if w in words or w[0].isdigit()})

    for case in SHOWN:
        for saved in case["reasons"]:
            if saved["fact"] == "is_self_transfer":
                continue
            assert numbers(reason(saved, case)) == numbers(saved["text"]), saved["text"]


def test_no_arrow_touches_the_letter_of_another_account():
    for case in SHOWN:
        found = site_graph.solve(case)
        spots = found["spots"]
        for (a, b), curve in found["curves"].items():
            t = np.linspace(0, 1, 300)[:, None]
            line = curve if a == b else site_graph.bezier(spots[a], curve, spots[b], t)
            for other in found["main"] - {a, b}:
                assert site_graph.distance(line, spots[other]) > site_graph.BIG


def test_the_labels_match_the_counts_in_the_cases():
    for case in DATA["cases"]:
        marked = set(LABELS["laundering"][case["id"]])
        count = sum(p["id"] in marked for p in focus(case))
        assert count == case["outcome"]["laundering"]
    for case in DATA["missed"]:
        marked = set(LABELS["laundering"][case["id"]])
        assert {p["id"] for p in focus(case)} <= marked


def test_docs_is_what_the_script_builds(pages):
    for name, content in pages.items():
        assert (site.DOCS / name).read_text(encoding="utf-8") == content, name
    built = {p.relative_to(site.DOCS).as_posix() for p in site.DOCS.rglob("*.html")}
    assert built == {name for name in pages if name.endswith(".html")}


def test_every_page_says_synthetic_accuses_nobody_and_links_to_real_files(pages):
    for name, html in pages.items():
        if not name.endswith(".html"):
            continue
        assert "<strong>Synthetic data.</strong>" in html
        text = re.sub(r"<[^>]+>", " ", html.split("<body>")[1])
        # The subject itself may be named. Nobody may be called guilty of it.
        words = {m[0].lower() for m in re.finditer(ACCUSING, text, re.I)}
        assert words <= {"laundering"}, (name, words)
        for link in re.findall(r'(?:href|src)="([^"#]+)', html):
            if not link.startswith("http"):
                assert (site.DOCS / name).parent.joinpath(link).resolve().exists(), link


def test_nothing_gives_the_answer_away_before_a_choice(pages):
    for name, html in pages.items():
        if not name.startswith("cases"):
            continue
        for tag in re.findall(r"<[^>]*data-answer[^>]*>", html.split("<body>")[1]):
            assert "hidden" in tag
        visible = re.sub(r"<div class=answer.*?</section>", "", html, flags=re.S)
        visible = re.sub(
            r"<span class='tag \w+' data-answer hidden>.*?</span>", "", visible
        )
        assert "ranked this case" not in visible and "false alarm:" not in visible
        assert not re.search(r"case_\d\d", html)


def luminance(colour: str) -> float:
    parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts
    ]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    dark, light = sorted((luminance(a), luminance(b)))
    return (light + 0.05) / (dark + 0.05)


def test_contrast_in_light_and_dark_mode():
    css = (site.DOCS / "style.css").read_text(encoding="utf-8")
    light, dark = [
        dict(re.findall(r"--([\w-]+): (#\w{6});", block))
        for block in re.findall(r":root \{(.*?)\}", css, re.S)
    ]
    assert light.keys() == dark.keys()
    for mode in (light, dark):
        for text in ("ink", "quiet", "link", "flag", "miss"):
            for back in ("page", "card"):
                assert contrast(mode[text], mode[back]) >= 4.5, (text, back)
        assert contrast(mode["banner-ink"], mode["banner"]) >= 4.5
        assert contrast(mode["button-ink"], mode["button"]) >= 4.5
        # Lines and bars are not text, so they need less.
        assert contrast(mode["faint"], mode["card"]) >= 3
        assert contrast(mode["flag"], mode["track"]) >= 3
        assert contrast(mode["miss"], mode["track"]) >= 3
        assert contrast(mode["quiet"], mode["track"]) >= 3
