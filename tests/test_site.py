"""The demo site: titles, plain reasons, clear graphs, contrast, and complete pages."""

import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from PIL import Image

from src.cases import flow, pages, site
from src.cases.check import ACCUSING
from src.cases.words import focus, letters, reason, title
from src.config import ROOT

DATA = json.loads((ROOT / "demo/data/cases.json").read_text(encoding="utf-8"))
LABELS = json.loads((ROOT / "demo/data/labels.json").read_text(encoding="utf-8"))
SHOWN = DATA["cases"] + DATA["missed"]
RANKING = json.loads((ROOT / "demo/data/ranking.json").read_text(encoding="utf-8"))
CSS = (site.DOCS / "site.css").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def built():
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


def test_the_labels_match_the_counts_in_the_cases():
    for case in DATA["cases"]:
        marked = set(LABELS["laundering"][case["id"]])
        count = sum(p["id"] in marked for p in focus(case))
        assert count == case["outcome"]["laundering"]
    for case in DATA["missed"]:
        marked = set(LABELS["laundering"][case["id"]])
        assert {p["id"] for p in focus(case)} <= marked


def test_docs_is_what_the_script_builds(built):
    for name, content in built.items():
        assert (site.DOCS / name).read_text(encoding="utf-8") == content, name
    found = {p.relative_to(site.DOCS).as_posix() for p in site.DOCS.rglob("*.html")}
    assert found == {name for name in built if name.endswith(".html")}


def test_every_page_says_synthetic_accuses_nobody_and_links_to_real_files(built):
    for name, html in built.items():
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


def test_nothing_gives_the_answer_away_before_a_choice(built):
    for name, html in built.items():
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


def test_the_ranking_matches_the_totals():
    marks, o = RANKING["cases"], DATA["overview"]
    assert (len(marks), marks.count("0")) == (o["cases"], o["cases_false"])
    assert marks.index("0") == LABELS["leading_cases_with_laundering"] == 46


def touching(job) -> list:
    """Arrows of one drawing that touch another account, or another arrow's number."""
    case, size = job
    found, bad = flow.solve(case, size), []
    own = [i for i, line in enumerate(found["lines"]) if line["kind"] != "context"]
    for i, (line, curve) in enumerate(
        zip(found["lines"], found["curves"], strict=True)
    ):
        for node, spot in found["spots"].items():
            if node not in (line["from"], line["to"]) and node in found["main"]:
                if flow.nearest(curve["points"], spot) <= size.account:
                    bad.append((case["id"], line, node))
        for k, number in zip(own, found["numbers"], strict=False):
            far = np.abs(curve["points"] - number).max(axis=1)
            if k != i and far.min() <= size.number / 2:
                bad.append((case["id"], line, "number", k))
            # A number never hides the head of its own arrow.
            if k == i and line["from"] != line["to"]:
                far = np.hypot(*(number - found["spots"][line["to"]]))
                if far < size.account + size.number * 0.71 + size.head:
                    bad.append((case["id"], line, "head"))
    return bad


def test_no_arrow_touches_another_account_or_number():
    jobs = [(case, size) for case in SHOWN for size in pages.shapes(case)]
    jobs.append((max(SHOWN, key=lambda c: len(c["accounts"])), pages.HERO))
    with ProcessPoolExecutor(6) as pool:
        assert not [x for bad in pool.map(touching, jobs) for x in bad]


def graphs(html: str) -> list[str]:
    found = re.findall(r'<svg class="flow (?:wide|narrow)".*?</svg>', html, re.S)
    assert len(found) == 2
    return found


def test_each_flagged_payment_has_its_own_arrow_label_and_number(built):
    for i, case in enumerate(site.in_mixed_order(DATA["cases"]), 1):
        marked, own = set(LABELS["laundering"][case["id"]]), focus(case)
        expected = ["yes" if p["id"] in marked else "no" for p in own]
        numbers = [str(k) for k in range(1, len(own) + 1)] if len(own) <= 9 else []
        for svg in graphs(built[f"cases/{i:02}.html"]):
            assert re.findall(r'data-label="(\w+)"', svg) == expected
            assert svg.count('class="arrow flagged"') == len(own)
            assert re.findall(r"class=count [^>]*>(\d+)<", svg) == numbers
    for i, case in enumerate(DATA["missed"], 1):
        for svg in graphs(built[f"missed/{i:02}.html"]):
            assert svg.count('class="arrow missed"') == len(focus(case))
            assert "data-label" not in svg and "flagged" not in svg


def points_of(path: str, steps: int = 200) -> np.ndarray:
    """Points along a drawn line: a curve, or the many short lines of a loop."""
    numbers = np.array(re.findall(r"-?[\d.]+", path), dtype=float).reshape(-1, 2)
    if "Q" not in path:
        return numbers
    return flow.bezier(*numbers, np.linspace(0, 1, steps)[:, None])


def covered_arrowheads(svg: str) -> int:
    """Arrowheads that another arrow runs through, read from the finished drawing."""
    lines = [points_of(p) for p in re.findall(r'class=line d="([^"]+)"', svg)]
    heads = [points_of(p) for p in re.findall(r'class=head d="([^"]+)"', svg)]
    assert len(lines) == len(heads) > 0
    covered = 0
    for i, head in enumerate(heads):
        middle, half = head.mean(axis=0), np.hypot(*(head[1] - head[2])) / 2
        others = [flow.nearest(x, middle) for k, x in enumerate(lines) if k != i]
        others += [flow.nearest(x, middle) for k, x in enumerate(heads) if k != i]
        # Half a head's width plus half of a line.
        covered += any(far < half + 1 for far in others)
    return covered


def test_every_arrowhead_in_the_lists_is_visible(built):
    for page in ("cases.html", "missed.html"):
        small = re.findall(r'<svg class="flow small".*?</svg>', built[page], re.S)
        found = {i: covered_arrowheads(svg) for i, svg in enumerate(small, 1)}
        assert not any(found.values()), (page, found)


def test_the_arrowhead_test_notices_a_covered_one():
    head = '<path class=head d="M50 0L40 4L40 -4Z"/>'
    line = '<path class=line d="M0 0Q20 0 42 0"/>'
    far = '<path class=line d="M0 50Q20 50 42 50"/>'
    far += '<path class=head d="M50 50L40 54L40 46Z"/>'
    close = (
        '<path class=line d="M0 9Q25 5 42 2"/><path class=head d="M50 1L41 6L40 -2Z"/>'
    )
    assert covered_arrowheads(line + head + far) == 0
    assert covered_arrowheads(line + head + close) == 2


def test_small_drawings_never_hint_at_the_answer(built):
    small = re.findall(r'<svg class="flow small".*?</svg>', built["cases.html"], re.S)
    assert len(small) == len(DATA["cases"])
    for svg in small:
        assert "data-label" not in svg
        assert set(re.findall(r'class="arrow (\w+)"', svg)) == {"flagged"}


def test_every_case_page_has_the_right_order(built):
    for i in range(1, len(DATA["cases"]) + 1):
        html = built[f"cases/{i:02}.html"]
        parts = ["<h1>", "<figure id=graph>", "Why the model flagged it"]
        parts += ["<h2>Flagged payments", "<h2>Summary", 'class="bar ink"']
        places = [html.index(part) for part in parts]
        assert places == sorted(places)
        # Without JavaScript a link shows the answer.
        assert re.search(r"<noscript>.*href=\"#answer\".*</noscript>", html, re.S)


def test_the_test_result_comes_first_on_the_about_page(built):
    text = built["about.html"]
    parts = ["<b>0.470</b>", "<b>0.257</b>", "PR-AUC says", "98.2%", "test_plan.md"]
    parts += ["test_results.md", "<h2>Limits</h2>"]
    places = [text.index(part) for part in parts]
    assert places == sorted(places)


def test_every_page_can_be_shared(built):
    titles = set()
    for name, html in built.items():
        if not name.endswith(".html"):
            continue
        titles.add(re.search(r"<title>(.+?)</title>", html)[1])
        for tag in ('name="description"', "og:title", "og:description", "og:image"):
            assert re.search(rf'{tag}"? content="[^"]{{10,}}"', html), (name, tag)
        assert f'content="{pages.SITE}preview.png"' in html
        assert ">AML Graph Detection</a>" in html and "Built by" in html
    assert len(titles) == 32
    picture = Image.open(site.DOCS / "preview.png").convert("RGB")
    blue = re.search(r"--blue: (#\w{6});", CSS)[1]
    assert picture.size == (1200, 630)
    assert "#{:02X}{:02X}{:02X}".format(*picture.getpixel((5, 5))) == blue


def test_the_blue_is_set_in_one_place_and_the_old_files_are_gone():
    assert CSS.count("#1B329C") == 1
    for path in [*site.DOCS.rglob("*"), *(ROOT / "src").rglob("*.py")]:
        if path.suffix in (".html", ".css", ".js", ".py"):
            text = path.read_text(encoding="utf-8")
            assert "2747D9" not in text.upper(), path
            assert path.name == "site.css" or "1B329C" not in text.upper(), path
    assert not (site.DOCS / "style.css").exists()
    assert not (site.DOCS / "app.js").exists()


def rules(css: str) -> list[tuple[str, str]]:
    """(selector, declarations) of every rule, also those inside @media."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return [(a.strip(), b) for a, b in re.findall(r"([^{}]+)\{([^{}]*)\}", css)]


def test_amber_only_ever_means_a_flagged_payment():
    for selector, text in rules(CSS):
        if "var(--amber)" in text:
            assert re.search(r"flag|\.key\.hollow", selector), selector
            assert not re.search(r"(?<![\w-])color: var\(--amber\)", text), selector
    assert CSS.count("#F6B21B") == 1


def test_the_look_stays_plain():
    for word in ("gradient", "shadow", "filter", "blur", "@import", "http"):
        assert word not in CSS
    # Movement only where nobody asked for less of it, and only once.
    calm = re.search(r"no-preference\) \{(.*?)\n\}", CSS, re.S)[1]
    assert CSS.count("animation:") == calm.count("animation:") == 2
    assert "infinite" not in CSS


def test_contrast_in_light_and_dark_mode():
    light, dark = [
        dict(re.findall(r"--([\w-]+): ([^;]+);", block))
        for block in re.findall(r":root \{(.*?)\n\s*\}", CSS, re.S)
    ]
    # In dark mode, links and marks are a lighter blue than the bands.
    assert light["link"] == light["bar"] == "var(--blue)"
    assert dark["link"] != dark["bar"] != light["blue"]
    for colours in (light, light | dark):
        mode = {
            name: colours["blue"] if value == "var(--blue)" else value
            for name, value in colours.items()
        }
        for back in ("page", "tint"):
            for text in ("text", "quiet", "link"):
                assert contrast(mode[text], mode[back]) >= 4.5, (text, back)
            for mark in ("bar", "low", "mark"):
                assert contrast(mode[mark], mode[back]) >= 3, (mark, back)
        assert contrast(mode["bar"], mode["page"]) >= 4.5  # the label tag
        for back in ("blue", "ink"):
            assert contrast(mode["white"], mode[back]) >= 4.5
            assert contrast(mode["band-quiet"], mode[back]) >= 3
        # Amber numbers on blue are text.
        assert contrast(mode["amber"], mode["blue"]) >= 4.5
        assert contrast("#14171F", mode["amber"]) >= 4.5
