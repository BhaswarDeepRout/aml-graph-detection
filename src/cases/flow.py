"""The money-flow graphs of the site: white accounts, and one arrow per payment.

Every flagged or missed payment gets an arrow of its own, so the answer can be shown
payment by payment. Other payments between the same two accounts share one thin arrow.
Many layouts are tried. One is only used if no arrow touches another account, or the
number on another arrow.
"""

import math
from collections import Counter
from dataclasses import dataclass
from html import escape

import networkx as nx
import numpy as np

from src.cases.words import focus

STEPS = np.linspace(0, 1, 41)[:, None]
# How far an arrow may bend away from a straight line, straight first. The step depends
# on the size of accounts and numbers, so that arrows next to each other stay apart.
BENDS = (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5)
# Where on its arrow a number may sit, the middle first.
PLACES = (0.5, 0.42, 0.58, 0.35, 0.65, 0.28, 0.72)


@dataclass(frozen=True)
class Size:
    width: float
    height: float
    account: float  # radius of an account of the case
    other: float  # radius of any other account
    head: float = 11.0  # length of an arrowhead
    gap: float = 34.0  # free space between two accounts
    clear: float = 4.0  # free space between an arrow and an account it passes
    number: float = 0.0  # side of the square with a payment's number, 0 for none
    # Degrees between arrows that join the same two accounts. With a value, every
    # arrowhead must also stay clear of all other arrows. Used for the small drawings.
    spread: float = 0.0


def arrows(case: dict) -> list[dict]:
    """Payments as arrows. Those the case is about come first, in time order."""
    own = [
        {"from": p["from"], "to": p["to"], "id": p["id"], "kind": p["role"]}
        for p in focus(case)
    ]
    drawn = {(a["from"], a["to"]) for a in own}
    rest = {
        (p["from"], p["to"]): None
        for p in case["payments"]
        if p["role"] == "context" and (p["from"], p["to"]) not in drawn
    }
    return own + [{"from": a, "to": b, "id": "", "kind": "context"} for a, b in rest]


def bezier(a, control, b, t=STEPS):
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * control + t**2 * b


def control_point(a, b, offset: float):
    across = np.array([a[1] - b[1], b[0] - a[0]])
    return (a + b) / 2 + offset * across / max(np.hypot(*across), 1e-9)


def loop(center, angle: float, radius: float):
    """A payment to the same account: a circle that starts and ends at its edge."""
    out = np.array([math.cos(angle), math.sin(angle)])
    small = radius * 0.8
    turn = 2 * math.pi * STEPS + angle + math.pi
    ring = small * np.hstack([np.cos(turn), np.sin(turn)])
    return center + (radius + small * 0.7) * out + ring


def nearest(points, center) -> float:
    return float(np.sqrt(((points - center) ** 2).sum(axis=1)).min())


def place(nodes: list, lines: list, main: set, size: Size, seed: int) -> dict:
    """One layout, moved apart until no two accounts are too close."""
    if len(nodes) == 2:
        first, second = lines[0]["from"], lines[0]["to"]
        middle, width = size.height / 2, size.width
        return {
            first: np.array([width * 0.2, middle]),
            second: np.array([width * 0.8, middle]),
        }
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from((a["from"], a["to"]) for a in lines if a["from"] != a["to"])
    spots = nx.spring_layout(graph, seed=seed, k=2.2 / math.sqrt(len(nodes)))
    xy = np.array([spots[n] for n in nodes])
    if (np.ptp(xy[:, 0]) < np.ptp(xy[:, 1])) == (size.width > size.height):
        xy = xy[:, ::-1]
    radius = np.array([size.account if n in main else size.other for n in nodes])
    edge = size.account + 10
    box = np.array([size.width - 2 * edge, size.height - 2 * edge])
    span = np.ptp(xy, axis=0)
    xy = (xy - xy.min(axis=0)) / np.where(span > 0, span, 1) * box + edge
    is_main = np.array([n in main for n in nodes])
    both = is_main[:, None] & is_main[None, :]
    need = (
        radius[:, None]
        + radius[None, :]
        + np.where(both, size.gap, min(size.gap / 2, 24))
    )
    np.fill_diagonal(need, 0)
    for _ in range(250):
        apart = xy[:, None] - xy[None, :]
        far = np.sqrt((apart**2).sum(axis=2)) + np.eye(len(nodes)) + 1e-9
        push = np.maximum(need - far, 0)
        if push.max() < 0.5:
            break
        xy = xy + (apart / far[..., None] * push[..., None]).sum(axis=1) * 0.35
        xy = np.clip(xy, edge, box + edge)
    return {n: xy[i] for i, n in enumerate(nodes)}


def crossings(lines: list, spots: dict) -> int:
    """How many pairs of arrows cross, if all were straight."""
    a = np.array([spots[x["from"]] for x in lines])
    b = np.array([spots[x["to"]] for x in lines])

    def side(p, q, r):
        u, v = q - p, r - p
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    p, q, r, s = a[:, None], b[:, None], a[None, :], b[None, :]
    first = side(p, q, r) * side(p, q, s) < -1e-6
    second = side(r, s, p) * side(r, s, q) < -1e-6
    return int((first & second).sum() // 2)


def fan(n: int) -> list[float]:
    """Bends for n arrows side by side, evenly spread around the straight line. A few
    more follow, for when one of these is blocked."""
    first = (n - 1) / 2
    return sorted((k - first for k in range(-1, n + 1)), key=abs)


def route(lines: list, spots: dict, main: set, size: Size):
    """One curve per arrow, how many touch an account, and how much they bend."""
    curves, touching, bending, taken = {}, 0, 0.0, set()
    count = Counter(tuple(sorted((x["from"], x["to"]))) for x in lines)
    order = range(len(lines))
    if size.spread:
        # Loops come last, so they can turn to where no other arrow is.
        order = sorted(order, key=lambda i: lines[i]["from"] == lines[i]["to"])
    for index in order:
        a, b = lines[index]["from"], lines[index]["to"]
        pair = tuple(sorted((a, b)))
        others = [n for n in spots if n not in (a, b)]
        if a == b:
            options = [
                ((a, k), None, loop(spots[a], k * math.pi / 6, size.account))
                for k in range(12)
            ]
        else:
            # The same bend seen from the other end has the opposite sign.
            sign = 1 if a < b else -1
            options = []
            step = max(24, 1.8 * size.account, 2.3 * size.number)
            half = np.hypot(*(spots[a] - spots[b])) / 2
            for bend in fan(count[pair]) if size.spread else BENDS:
                offset = bend * step
                if size.spread:
                    offset = half * math.tan(math.radians(bend * size.spread))
                control = control_point(spots[a], spots[b], offset)
                points = bezier(spots[a], control, spots[b])
                options.append(((*pair, sign * bend), control, points))
        best = None
        for i, (name, control, points) in enumerate(options):
            if name in taken:
                continue
            hits = sum(
                nearest(points, spots[n])
                < (size.account if n in main else size.other) + size.clear
                for n in others
            )
            low, high = points.min(axis=0), points.max(axis=0)
            outside = low.min() < 3 or high[0] > size.width - 3
            hits += int(outside or high[1] > size.height - 3)
            crowded = 0
            if a == b and size.spread:
                far = points[8:-2]
                near = (nearest(far, p) for c in curves.values() for p in c["points"])
                crowded = sum(x < size.head for x in near)
            if best is None or (hits, crowded, i) < best[0]:
                best = ((hits, crowded, i), name, control, points)
        taken.add(best[1])
        touching += best[0][0]
        bending += best[0][2]
        curves[index] = {"control": best[2], "points": best[3]}
    return [curves[i] for i in range(len(lines))], touching, bending


def solve(case: dict, size: Size) -> dict:
    """The tidiest of the layouts in which no arrow touches another account."""
    lines = arrows(case)
    main = {a["id"] for a in case["accounts"]}
    nodes = sorted({x for a in lines for x in (a["from"], a["to"])})
    best = None
    for seed in range(300):
        spots = place(nodes, lines, main, size, seed)
        crossed = crossings(lines, spots)
        # Skip layouts that cannot become the tidiest one.
        if best and best[0][0] == 0 and 3 * crossed >= best[0][1]:
            continue
        curves, touching, bending = route(lines, spots, main, size)
        places = []
        if size.number and not touching:
            places, touching = number_spots(lines, curves, spots, main, size)
        if size.spread and not touching:
            touching = covered_heads(lines, curves, spots, size)
        score = (touching, 3 * crossed + bending)
        if best is None or score < best[0]:
            best = (score, spots, curves, places)
        if seed >= 60 and best[0][0] == 0:
            break
    if best[0][0]:
        raise SystemExit(f"{case['id']}: no layout in which nothing touches")
    return {
        "lines": lines,
        "spots": best[1],
        "curves": best[2],
        "numbers": best[3],
        "main": main,
    }


def cut(a, control, b, start: float, end: float):
    """The curve without its ends, so that it stops at the edge of both accounts."""
    fine = np.linspace(0, 1, 401)[:, None]
    points = bezier(a, control, b, fine)
    first = np.argmax(np.hypot(*(points - a).T) >= start)
    last = len(fine) - 1 - np.argmax(np.hypot(*(points - b).T)[::-1] >= end)
    last = max(last, first + 1)
    t, u = float(fine[first, 0]), float(fine[last, 0])
    middle = (1 - t) * (1 - u) * a + (t * (1 - u) + u * (1 - t)) * control + t * u * b
    return points[first], middle, points[last]


def number_spots(lines: list, curves: list, spots: dict, main: set, size: Size):
    """A place for each number, and how many are touched by something else."""
    half, places, touched = size.number / 2, [], 0
    # From the middle of the square to its corner, and a little air.
    reach = half * math.sqrt(2) + 1.5
    for i, line in enumerate(lines):
        if line["kind"] == "context":
            continue
        best = None
        for j, t in enumerate(PLACES):
            here = curves[i]["points"][round(t * (len(STEPS) - 1))]
            hits = sum(
                nearest(c["points"], here) < reach
                for k, c in enumerate(curves)
                if k != i
            )
            hits += sum(np.hypot(*(here - p)) < 2 * reach for p in places)
            # At its own two accounts, the arrowhead and some of the line stay visible.
            room = {line["from"]: 7.0, line["to"]: size.head + 4}
            if line["from"] == line["to"]:
                room = {}
            hits += sum(
                np.hypot(*(here - spots[n]))
                < (size.account if n in main else size.other) + reach + room.get(n, 0)
                for n in spots
            )
            if best is None or (hits, j) < best[0]:
                best = ((hits, j), here)
        places.append(best[1])
        touched += best[0][0]
    return places, touched


def covered_heads(lines: list, curves: list, spots: dict, size: Size) -> int:
    """How many arrowheads are touched by another arrow. All accounts are big ones."""
    middles, drawn = [], []
    for line, curve in zip(lines, curves, strict=True):
        points = curve["points"]
        if line["from"] == line["to"]:
            points = points[3:-3]
            middles.append(points[-1])
        else:
            to_end = np.hypot(*(points - spots[line["to"]]).T)
            to_start = np.hypot(*(points - spots[line["from"]]).T)
            points = points[(to_end > size.account + 2) & (to_start > size.account + 2)]
            aim = size.account + 2 + size.head / 2
            middles.append(curve["points"][np.abs(to_end - aim).argmin()])
        drawn.append(points)
    return sum(
        nearest(drawn[j], middle) < size.head * 0.5 + 3
        or np.hypot(*(middles[j] - middle)) < size.head
        for i, middle in enumerate(middles)
        for j in range(len(lines))
        if i != j
    )


def spot(p) -> str:
    return f"{p[0]:.1f} {p[1]:.1f}"


def head(tip, back, length: float) -> str:
    along = (tip - back) / max(np.hypot(*(tip - back)), 1e-9)
    side = np.array([-along[1], along[0]]) * length * 0.48
    base = tip - length * along
    return f"M{spot(tip)}L{spot(base + side)}L{spot(base - side)}Z"


def draw(
    case: dict,
    size: Size,
    letter: dict[str, str] | None = None,
    labels: set | None = None,
    name: str = "",
    kind: str = "",
) -> str:
    """The graph as SVG text. Colours and movement come from the style sheet.

    With `labels`, each of the case's payments says whether it is labelled laundering.
    Once a visitor has decided, the style sheet draws the others as outlines: the line
    gets wider and `core`, in the colour of the background, covers its middle.
    """
    found = solve(case, size)
    spots, main = found["spots"], found["main"]
    parts, own = [], 0
    # Only lines that draw themselves need a length of 1.
    unit = " pathLength=1" if kind == "trail" else ""
    for line, curve in zip(found["lines"], found["curves"], strict=True):
        a, b = line["from"], line["to"]
        strong = line["kind"] != "context"
        length = size.head if strong else size.head * 0.7
        if a == b:
            points = curve["points"][3:-6]
            path = "M" + "L".join(spot(p) for p in points)
            tip, back = curve["points"][-4], curve["points"][-7]
        else:
            stop = (size.account if b in main else size.other) + 2
            begin = (size.account if a in main else size.other) + 2
            ends = spots[a], curve["control"], spots[b]
            start, middle, back = cut(*ends, begin, stop + length * 0.8)
            tip = cut(*ends, begin, stop)[2]
            path = f"M{spot(start)}Q{spot(middle)} {spot(back)}"
        extra = core = badge = ""
        if strong:
            extra = f' style="--i:{own}"'
            if found["numbers"]:
                x, y = found["numbers"][own]
                side = size.number
                badge = (
                    f'<rect class=badge x="{x - side / 2:.1f}" y="{y - side / 2:.1f}" '
                    f'width="{side:g}" height="{side:g}"/>'
                    f'<text class=count x="{x:.1f}" y="{y:.1f}" dy=".36em" '
                    f'font-size="{side * 0.72:.1f}">{own + 1}</text>'
                )
            own += 1
            if labels is not None:
                core = f'<path class=core d="{path}"/>'
                extra += f' data-label="{"yes" if line["id"] in labels else "no"}"'
        parts.append(
            (
                strong,
                f'<g class="arrow {line["kind"]}"{extra}>'
                f'<path class=line{unit} d="{path}"/>'
                f'<path class=head d="{head(tip, back, length)}"/>{core}{badge}</g>',
            )
        )
    text = "".join(p for _, p in sorted(parts, key=lambda x: x[0]))
    for node in sorted(spots, key=lambda n: n in main):
        x, y = spots[node]
        known = node in main
        radius = size.account if known else size.other
        text += (
            f'<circle class={"account" if known else "other"} cx="{x:.1f}" '
            f'cy="{y:.1f}" r="{radius:g}"/>'
        )
        if known and letter:
            text += (
                f'<text class=letter x="{x:.1f}" y="{y:.1f}" dy=".36em" '
                f'font-size="{size.account * 1.1:.0f}">{letter[node]}</text>'
            )
    return (
        f'<svg class="flow {kind}" viewBox="0 0 {size.width:g} {size.height:g}" '
        f'role=img aria-label="{escape(name)}">{text}</svg>'
    )
