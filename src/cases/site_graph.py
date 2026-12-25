"""Draw a case for the site: lettered accounts, and arrows that never cross a letter.

Letters sit inside the account circles. Many layouts are tried, and every arrow may bend
in several ways. A drawing is only used if each arrow stays clear of every circle that
is not its own start or end.
"""

import math
from html import escape

import networkx as nx
import numpy as np

from src.cases.graph import edges
from src.cases.words import focus

BIG, SMALL = 13.0, 3.5  # radius of a lettered account and of any other account
CLEAR = 3.0  # free space an arrow keeps from a circle
HEAD = 8.0  # length of an arrowhead
WIDTH, EDGE = 400.0, 22.0
BENDS = (0.14, 0.26, -0.26, 0.4, -0.4, 0.6, -0.6)
STEPS = np.linspace(0, 1, 41)[:, None]


def bezier(a, control, b, t=STEPS):
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * control + t**2 * b


def bend(a, b, amount: float):
    """Control point of the curve from a to b. The amount is a share of the length."""
    across = np.array([a[1] - b[1], b[0] - a[0]])
    return (a + b) / 2 + amount * across


def loop(center, angle: float):
    """A payment to the same account: a circle that touches its edge."""
    out = np.array([math.cos(angle), math.sin(angle)])
    turn = 2 * math.pi * STEPS + angle + math.pi
    return center + (BIG + 9) * out + 9 * np.hstack([np.cos(turn), np.sin(turn)])


def distance(points, center) -> float:
    return float(np.sqrt(((points - center) ** 2).sum(axis=1)).min())


def place(nodes: list, pairs: list, main: set, height: float, seed: int) -> dict:
    """One layout, moved apart until no two circles are too close."""
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(p for p in pairs if p[0] != p[1])
    spots = nx.spring_layout(graph, seed=seed, k=2.2 / math.sqrt(len(nodes)))
    xy = np.array([spots[n] for n in nodes])
    if seed % 2:
        xy = xy[:, ::-1]
    size = np.array([BIG if n in main else SMALL for n in nodes])
    box = np.array([WIDTH - 2 * EDGE, height - 2 * EDGE])
    span = np.ptp(xy, axis=0)
    xy = (xy - xy.min(axis=0)) / np.where(span > 0, span, 1) * box + EDGE
    need = 1.5 * (size[:, None] + size[None, :]) + 18
    np.fill_diagonal(need, 0)
    for _ in range(200):
        apart = xy[:, None] - xy[None, :]
        far = np.sqrt((apart**2).sum(axis=2)) + np.eye(len(nodes)) + 1e-9
        push = np.maximum(need - far, 0)
        if push.max() < 0.5:
            break
        xy = xy + (apart / far[..., None] * push[..., None]).sum(axis=1) * 0.35
        xy = np.clip(xy, EDGE, box + EDGE)
    return {n: xy[i] for i, n in enumerate(nodes)}


def route(spots: dict, pairs: list, main: set) -> tuple[dict, int, float]:
    """A curve per arrow, the number that touch a circle, and how untidy it looks."""
    curves, touching, untidy = {}, 0, 0.0
    for a, b in pairs:
        others = [n for n in spots if n not in (a, b)]
        if a == b:
            options = [loop(spots[a], k * math.pi / 6) for k in range(12)]
        else:
            controls = [bend(spots[a], spots[b], amount) for amount in BENDS]
            options = [bezier(spots[a], c, spots[b]) for c in controls]
        best = None
        for i, points in enumerate(options):
            hits = sum(
                distance(points, spots[n]) < (BIG if n in main else SMALL) + CLEAR
                for n in others
            )
            outside = points.min() < 2 or points[:, 0].max() > WIDTH - 2
            score = (hits + outside, i)
            if best is None or score < best[0]:
                best = (score, points if a == b else controls[i])
        touching += best[0][0]
        untidy += best[0][1] + np.hypot(*(spots[a] - spots[b])) / WIDTH
        curves[a, b] = best[1]
    return curves, touching, untidy


def solve(case: dict) -> dict:
    """The tidiest of the layouts in which no arrow touches another account."""
    pairs = sorted(edges(case))
    main = {a["id"] for a in case["accounts"]}
    nodes = sorted({n for pair in pairs for n in pair})
    height = 260.0 if len(nodes) <= 12 else 340.0 if len(main) <= 12 else 560.0
    best = None
    for seed in range(400):
        spots = place(nodes, pairs, main, height, seed)
        curves, touching, untidy = route(spots, pairs, main)
        if best is None or (touching, untidy) < best[0]:
            best = ((touching, untidy), spots, curves)
        # Enough good ones to choose from.
        if seed >= 40 and best[0][0] == 0:
            break
    if best[0][0]:
        raise SystemExit(f"{case['id']}: no layout without an arrow across an account")
    return {"spots": best[1], "curves": best[2], "main": main, "height": height}


def cut(a, control, b, start: float, end: float):
    """The curve without its first and last part, so it stops at the circles."""
    fine = np.linspace(0, 1, 401)[:, None]
    points = bezier(a, control, b, fine)
    first = np.argmax(np.hypot(*(points - a).T) >= start)
    last = len(fine) - 1 - np.argmax(np.hypot(*(points - b).T)[::-1] >= end)
    t0, t1 = float(fine[first, 0]), float(fine[max(last, first + 1), 0])
    new_control = (
        (1 - t0) * (1 - t1) * a
        + (t0 * (1 - t1) + t1 * (1 - t0)) * control
        + t0 * t1 * b
    )
    return points[first], new_control, points[max(last, first + 1)]


def spot(p) -> str:
    return f"{p[0]:.1f} {p[1]:.1f}"


def head(tip, back) -> str:
    """An arrowhead that points from `back` to `tip`."""
    along = (tip - back) / max(np.hypot(*(tip - back)), 1e-9)
    side = np.array([-along[1], along[0]])
    base = tip - HEAD * along
    return f"M{spot(tip)}L{spot(base + 3.6 * side)}L{spot(base - 3.6 * side)}Z"


def draw(case: dict, letter: dict[str, str]) -> str:
    """The graph as SVG text. Colours come from the style sheet."""
    found, lines = solve(case), edges(case)
    spots, main = found["spots"], found["main"]
    parts = []
    # Payments for context first, so the case's own payments lie on top.
    for (a, b), n in sorted(lines.items(), key=lambda e: (e[1]["strong"] > 0, e[0])):
        kind = "strong" if n["strong"] else "context"
        kind += " several" if n["strong"] > 1 else ""
        curve = found["curves"][a, b]
        if a == b:
            line = "M" + "L".join(spot(p) for p in curve[2:-4])
            tip, back = curve[-2], curve[-5]
        else:
            size = BIG if b in main else SMALL
            begin = (BIG if a in main else SMALL) + 1
            start, control, back = cut(
                spots[a], curve, spots[b], begin, size + 1 + HEAD * 0.8
            )
            _, _, tip = cut(spots[a], curve, spots[b], begin, size + 1)
            line = f"M{spot(start)}Q{spot(control)} {spot(back)}"
        parts.append(
            f'<path class="line {kind}" d="{line}"/>'
            f'<path class="head {kind}" d="{head(tip, back)}"/>'
        )
    for node in sorted(spots, key=lambda n: n in main):
        x, y = spots[node]
        if node in main:
            parts.append(
                f'<circle class="account" cx="{x:.1f}" cy="{y:.1f}" r="{BIG:.0f}"/>'
                f'<text class="letter" x="{x:.1f}" y="{y:.1f}" dy=".35em">'
                f"{letter[node]}</text>"
            )
        else:
            parts.append(
                f'<circle class="other" cx="{x:.1f}" cy="{y:.1f}" r="{SMALL}"/>'
            )
    says = "; ".join(
        f"{letter[a]} paid {letter[b] if a != b else 'itself'}"
        for a, b in dict.fromkeys((p["from"], p["to"]) for p in focus(case))
    )
    return (
        f'<svg viewBox="0 0 {WIDTH:.0f} {found["height"]:.0f}" role="img" '
        f'aria-label="Money-flow graph. {escape(says)}.">{"".join(parts)}</svg>'
    )
