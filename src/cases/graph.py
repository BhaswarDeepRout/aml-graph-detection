"""Draw a case as a small money-flow graph: accounts are dots, payments are arrows."""

from pathlib import Path

import matplotlib
import networkx as nx

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, MUTED, SURFACE = "#1f2328", "#6e7781", "#ffffff"
STRONG = {"flagged": "#c2410c", "missed": "#1d4ed8"}


def edges(case: dict) -> dict[tuple, dict]:
    """Payments between the same two accounts are drawn as one arrow."""
    found = {}
    for p in case["payments"]:
        edge = found.setdefault((p["from"], p["to"]), {"strong": 0, "context": 0})
        edge["context" if p["role"] == "context" else "strong"] += 1
    return found


def positions(pairs) -> dict:
    """The same layout every time: no random start."""
    graph = nx.Graph()
    graph.add_edges_from(pairs)
    place, left = {}, 0.0
    # Parts that are not connected are laid out one by one, side by side.
    for part in sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(c))):
        nodes = graph.subgraph(sorted(part))
        size = max(1.0, len(part) ** 0.5)
        spots = nx.kamada_kawai_layout(nodes) if len(part) > 1 else {min(part): (0, 0)}
        for node, (x, y) in spots.items():
            place[node] = (left + size * (x + 1), size * y)
        left += 2 * size + 1
    return place


def label_side(node, place: dict, pairs) -> tuple[float, float]:
    """Where to write a label: on the side away from the account's payments."""
    x, y = place[node]
    toward = [0.0, 0.0]
    for a, b in pairs:
        if node in (a, b) and a != b:
            u, v = place[b if node == a else a]
            far = max(((u - x) ** 2 + (v - y) ** 2) ** 0.5, 1e-9)
            toward[0] += (u - x) / far
            toward[1] += (v - y) / far
    length = (toward[0] ** 2 + toward[1] ** 2) ** 0.5
    if length < 0.2:
        return 0.0, 1.0
    return -toward[0] / length, -toward[1] / length


def draw(case: dict, path: Path) -> None:
    role = (
        "flagged" if any(p["role"] == "flagged" for p in case["payments"]) else "missed"
    )
    lines, main = edges(case), {a["id"] for a in case["accounts"]}
    place = positions(lines)
    plt.rcParams.update({"svg.hashsalt": "case", "svg.fonttype": "none"})
    size = (8, 5) if len(main) <= 10 else (11, 7.5)
    fig, ax = plt.subplots(figsize=size, facecolor=SURFACE)
    for (a, b), n in sorted(lines.items(), key=lambda e: e[1]["strong"]):
        strong = n["strong"] > 0
        style = {
            "arrowstyle": "-|>",
            "color": STRONG[role] if strong else "#c4cad0",
            "lw": min(1.6 + 0.5 * (n["strong"] - 1), 4) if strong else 0.8,
            "shrinkA": 7,
            "shrinkB": 7,
            "connectionstyle": "arc3,rad=0.12",
        }
        if a == b:
            style |= {"connectionstyle": "arc3,rad=1.6", "shrinkA": 2, "shrinkB": 2}
            x, y = place[a]
            ends = ((x - 0.05, y), (x + 0.05, y))
        else:
            ends = (place[a], place[b])
        ax.annotate("", ends[1], ends[0], arrowprops=style, zorder=2 if strong else 1)
    for node, (x, y) in place.items():
        known = node in main
        ax.scatter(
            x,
            y,
            s=90 if known else 22,
            color=INK if known else SURFACE,
            edgecolor=SURFACE if known else MUTED,
            linewidth=1.2,
            zorder=3,
        )
        if known:
            right, up = label_side(node, place, lines)
            ax.annotate(
                node.split("_")[1],
                (x, y),
                xytext=(10 * right, 10 * up),
                textcoords="offset points",
                ha="left" if right > 0.4 else "right" if right < -0.4 else "center",
                va="bottom" if up > 0.4 else "top" if up < -0.4 else "center",
                fontsize=8,
                color=INK,
                zorder=1.5,
            )
    word = "Flagged for review" if role == "flagged" else "Missed by the model"
    handles = [
        Line2D([], [], color=STRONG[role], lw=2, label=word),
        Line2D([], [], color="#c4cad0", lw=1, label="Other payments, for context"),
        Line2D([], [], color=INK, marker="o", lw=0, label="Account in this case"),
        Line2D(
            [], [], color=MUTED, marker="o", mfc=SURFACE, lw=0, label="Other account"
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncols=4,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
    )
    ax.set_title("Synthetic data", loc="right", fontsize=8, color=MUTED)
    ax.margins(0.08)
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
