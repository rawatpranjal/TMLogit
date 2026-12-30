"""Draw the three figures in the project overview."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

INK, MUTED = "#112e47", "#486076"
BLUE, TEAL, ORANGE = "#126293", "#007a69", "#c14a13"
GRID = "#dce6ed"


def architecture(out):
    fig = Figure(figsize=(12, 3.25), dpi=170)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1200), ylim=(325, 0))
    ax.axis("off")

    def box(x, y, title, first, second, color=BLUE):
        tint = "#ecf5fc" if color == BLUE else "#e5f6f1"
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                250,
                126,
                boxstyle="round,pad=0,rounding_size=13",
                facecolor=tint,
                edgecolor="none",
            )
        )
        for dy, text in [(34, title), (73, first), (101, second)]:
            ax.text(
                x + 125,
                y + dy,
                text,
                ha="center",
                va="center",
                fontsize=15 if dy == 34 else 13.5,
                weight="bold" if dy == 34 else "normal",
                color=color if dy == 34 else INK,
            )

    def arrow(x, y, x2, y2):
        ax.annotate(
            "",
            (x2, y2),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=MUTED,
                lw=1.8,
                mutation_scale=15,
                shrinkA=0,
                shrinkB=0,
            ),
        )

    box(12, 10, "History", "128 ordered events", "2 category queries")
    box(316, 10, "Transformer", "2 attention heads", "Residual network")
    box(620, 10, "Tastes", "2 fixed slopes or", "a distribution")
    box(12, 189, "Shopping trips", "8 menus", "4 shoes per menu", TEAL)
    box(620, 189, "Choice rule", "Logit, nested or", "cross-nested logit", TEAL)
    arrow(269, 73, 309, 73)
    arrow(573, 73, 613, 73)
    arrow(745, 142, 745, 182)
    arrow(269, 252, 613, 252)
    ax.text(441, 234, "Price and 2 attributes", ha="center", fontsize=13.5, color=MUTED)
    arrow(877, 252, 917, 252)
    ax.add_patch(
        FancyBboxPatch(
            (924, 10),
            264,
            305,
            boxstyle="round,pad=0,rounding_size=13",
            facecolor=INK,
            edgecolor="none",
        )
    )
    for y, title, a, b in [
        (55, "Per trip", "4 choice", "probabilities"),
        (207, "Per shopper", "Likelihood of the", "8 observed choices"),
    ]:
        ax.text(
            1056, y, title, color="#99e6d8", ha="center", fontsize=15, weight="bold"
        )
        for s, text in enumerate([a, b]):
            ax.text(
                1056, y + 38 + s * 28, text, ha="center", color="white", fontsize=13.5
            )
    ax.plot([950, 1162], [162, 162], lw=1, color="#42617b")
    fig.savefig(out / "architecture.png")


def recovery(points, out):
    """Expected utility for all options in the normal mixture recovery study."""
    fig = Figure(figsize=(12, 4.5), dpi=170)
    ax = fig.add_axes((0.083, 0.17, 0.48, 0.78))
    actual, fitted = points[-1]
    limit = np.ceil(max(abs(actual).max(), abs(fitted).max()))
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=12, pad=6)
    ax.scatter(actual, fitted, color=BLUE, alpha=0.14, s=6, linewidths=0)
    ax.plot([-limit, limit], [-limit, limit], lw=1.8, ls=(0, (4, 3)), color=ORANGE)
    ax.set_xlabel("True expected utility", color=INK, fontsize=14, labelpad=8)
    ax.set_ylabel("Estimated expected utility", color=INK, fontsize=14, labelpad=8)
    fig.text(
        0.635, 0.86, "Root mean square error", color=INK, fontsize=16, weight="bold"
    )
    for j, (term, (truth, estimate)) in enumerate(
        zip(
            ["Price", "Attribute 1", "Attribute 2", "Total utility"],
            points,
            strict=True,
        )
    ):
        y = 0.69 - j * 0.16
        error = np.sqrt(np.mean((truth - estimate) ** 2))
        style = dict(
            color=INK if j == 3 else MUTED,
            fontsize=14,
            weight="bold" if j == 3 else "normal",
        )
        fig.text(0.635, y, term, **style)
        fig.text(0.95, y, f"{error:.4f}", ha="right", **style)
    fig.savefig(out / "recovery.png")


def attention(report, out):
    """Attention is shared by the pair because event categories and ranks match."""
    fig = Figure(figsize=(12, 4.1), dpi=170)
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.18, right=0.79, top=0.84, bottom=0.18, hspace=0.22)
    for xpos, label in [
        (0.48, "Attention on each event"),
        (0.899, "Target ranked first"),
    ]:
        fig.text(xpos, 0.915, label, ha="center", color=INK, fontsize=14, weight="bold")
    for j, ax in enumerate(axes):
        weights = report["weights"][j]
        t = report["target_events"][j]
        color = [BLUE, TEAL][j]
        ax.set(
            xlim=(0, 129),
            ylim=(0, 0.62),
            xticks=[1, 16, 32, 48, 64, 80, 96, 112, 128],
            yticks=[0, 0.25, 0.5],
            yticklabels=["0%", "25%", "50%"],
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, labelsize=11, pad=5)
        ax.bar(range(1, 129), weights, color=color, width=0.85)
        ax.bar(t, weights[t - 1], color=ORANGE, width=0.85)
        ax.text(
            -0.156,
            0.70,
            f"Head {j + 1}",
            ha="center",
            transform=ax.transAxes,
            color=color,
            fontsize=15,
            weight="bold",
        )
        ax.text(
            -0.156,
            0.16,
            f"Category {report['queries'][j]}\n" + ["2nd latest", "3rd latest"][j],
            transform=ax.transAxes,
            ha="center",
            fontsize=12,
            color=MUTED,
        )
        ax.text(
            1.18,
            0.56,
            f"{report['top_hits'][j] / report['people']:.1%}",
            transform=ax.transAxes,
            ha="center",
            fontsize=18,
            weight="bold",
            color=color,
        )
        ax.text(
            1.18,
            0.26,
            f"of {report['people']:,} histories",
            transform=ax.transAxes,
            ha="center",
            fontsize=12,
            color=MUTED,
        )
        ax.text(
            t + 2,
            weights[t - 1] - 0.015,
            f"Event {t}   {weights[t - 1]:.1%}",
            color=ORANGE,
            fontsize=14,
            ha="left",
            va="center",
            weight="bold",
        )
    axes[1].set_xlabel(
        "Event number, oldest to newest", labelpad=8, fontsize=13, color=INK
    )
    fig.savefig(out / "attention.png")
