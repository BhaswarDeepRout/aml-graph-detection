"""Learning curves and best epochs of the GNN runs."""

import matplotlib.pyplot as plt
import numpy as np

COLOURS = {
    "raw": "#257de0",
    "no_quirks": "#f47230",
    "no_messages": "#00b894",
    "reverse": "#f47230",
    "reverse_ego": "#00b894",
}
INK, MUTED = "#191919", "#666666"


def pr_auc(run: dict) -> list[float]:
    """Validation PR-AUC on all payments after each epoch."""
    return [e["metrics"]["all"]["pr_auc"] for e in run["epochs"]]


def best_epochs(by_fold: dict) -> dict:
    """{fold: best epoch of each run}. Shown only, never used to pick a result."""
    return {
        fold: [int(np.argmax(pr_auc(run))) + 1 for run in runs]
        for fold, runs in by_fold.items()
    }


def still_improving(by_fold: dict) -> bool:
    """True if more than half of the runs were best in one of the last two epochs."""
    late = [
        best >= len(run["epochs"]) - 1
        for fold, runs in by_fold.items()
        for best, run in zip(best_epochs(by_fold)[fold], runs, strict=True)
    ]
    return sum(late) > len(late) / 2


def draw_curves(runs: dict, titles: dict, baseline: dict, path) -> None:
    """Validation PR-AUC (top) and training loss (bottom), one column per fold.

    Line: mean over the seeds. Band: lowest to highest seed.
    """
    folds = list(baseline)
    fig, axes = plt.subplots(2, len(folds), figsize=(10, 7), sharex=True, sharey="row")
    rows = {
        "Validation PR-AUC, all payments": pr_auc,
        "Training loss": lambda run: [e["loss"] for e in run["epochs"]],
    }
    for (title, values), row in zip(rows.items(), axes, strict=True):
        for fold, ax in zip(folds, row, strict=True):
            for name in titles:
                colour = COLOURS[name]
                curves = np.array([values(run) for run in runs[name][fold]])
                epochs = np.arange(1, curves.shape[1] + 1)
                low, high = curves.min(axis=0), curves.max(axis=0)
                ax.fill_between(epochs, low, high, color=colour, alpha=0.15, lw=0)
                mean = curves.mean(axis=0)
                ax.plot(epochs, mean, color=colour, lw=2, label=titles[name])
            ax.set_title(f"Fold {fold}: {title}", loc="left", color=INK, fontsize=10)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#cccccc")
            ax.grid(axis="y", color="#eeeeee", lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=MUTED)
    numbers = ", ".join(f"{x:.3f} on {fold}" for fold, x in baseline.items())
    label = f"LightGBM + graph ({numbers})"
    for fold, ax in zip(folds, axes[0], strict=True):
        dashes = (0, (4, 3))
        ax.axhline(baseline[fold], color=MUTED, lw=1.5, ls=dashes, label=label)
    for row in axes:  # last, so the limits fit both folds and the dashed line
        row[0].set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel("Epoch", color=MUTED)
        ax.set_xticks(epochs[::2])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncols=4,
        frameon=False,
        labelcolor=INK,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2)
    fig.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)
