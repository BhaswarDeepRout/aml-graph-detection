"""The money-flow graphs of the site: white accounts, and one arrow per payment.

Every flagged or missed payment gets an arrow of its own, so the answer can be shown
payment by payment. Other payments between the same two accounts share one thin arrow.
Many layouts are tried. One is only used if no arrow touches another account.
"""

import math
from dataclasses import dataclass
from html import escape

import networkx as nx
import numpy as np

from src.cases.words import focus

STEPS = np.linspace(0, 1, 41)[:, None]
# How far an arrow may bend away from a straight line, straight first. In steps of
# about two account sizes, so that arrows next to each other stay apart.
BENDS = (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5)


@dataclass(frozen=True)
class Size:
    width: float
    height: float
    account: float  # radius of an account of the case
    other: float  # radius of any other account
    head: float = 11.0  # length of an arrowhead
    gap: float = 34.0  # free space between two accounts
    clear: float = 4.0  # free space between an arrow and an account it passes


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


def route(lines: list, spots: dict, main: set, size: Size):
    """One curve per arrow, how many touch an account, and how much they bend."""
    curves, touching, bending, taken = [], 0, 0.0, set()
    for line in lines:
        a, b = line["from"], line["to"]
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
            for bend in BENDS:
                offset = bend * max(24, 1.8 * size.account)
                control = control_point(spots[a], spots[b], offset)
                points = bezier(spots[a], control, spots[b])
                options.append(((min(a, b), max(a, b), sign * bend), control, points))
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
            if best is None or (hits, i) < best[0]:
                best = ((hits, i), name, control, points)
        taken.add(best[1])
        touching += best[0][0]
        bending += best[0][1]
        curves.append({"control": best[2], "points": best[3]})
    return curves, touching, bending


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
        score = (touching, 3 * crossed + bending)
        if best is None or score < best[0]:
            best = (score, spots, curves)
        if seed >= 60 and best[0][0] == 0:
            break
    if best[0][0]:
        raise SystemExit(f"{case['id']}: no layout without an arrow across an account")
    return {"lines": lines, "spots": best[1], "curves": best[2], "main": main}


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
    The style sheet only uses that once a visitor has decided.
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
        extra = ""
        if strong:
            extra = f' style="--i:{own}"'
            own += 1
            if labels is not None:
                extra += f' data-label="{"yes" if line["id"] in labels else "no"}"'
        parts.append(
            (
                strong,
                f'<g class="arrow {line["kind"]}"{extra}>'
                f'<path class=line{unit} d="{path}"/>'
                f'<path class=head d="{head(tip, back, length)}"/></g>',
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
