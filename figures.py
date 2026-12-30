"""Plot recovery results and the two shoppers' event histories."""

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from evaluation import moments, unpack
from simulation import truth
from tables import NAMES
from utility import terms

COLORS = {
    "logit": "#14689a",
    "nested": "#007867",
    "cross": "#7146a1",
    "normal": "#14689a",
    "class": "#007867",
    "mixture": "#7146a1",
}
COLUMNS = {
    "moments": ("Mean of β₁", "Mean of β₂", "Variance of β₁", "Variance of β₂"),
    "utility": ("Price", "Attribute 1", "Attribute 2", "Total"),
}


def recovery_points(family, x, draws, predictions):
    """Pair every conditional moment and expected utility term before aggregation."""

    def values(distribution):
        expected, _ = terms(x, distribution, draws["k"], draws["z"])
        return {
            "moments": moments(distribution)[:, :4].T,
            "utility": [
                expected[key].ravel() for key in ("price", "x1", "x2", "total")
            ],
        }

    actual = values(truth(family, x))
    fitted = values(unpack(predictions))
    return {k: list(zip(actual[k], fitted[k], strict=True)) for k in COLUMNS}


def panel(ax, actual, fitted, color, utility):
    # Use the same limits on both axes, including every point in the panel.
    lo, hi = min(actual.min(), fitted.min()), max(actual.max(), fitted.max())
    pad = 0.07 * (hi - lo) or 0.1
    limits = (lo - pad, hi + pad)
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
    ticks = ticks[(ticks >= limits[0]) & (ticks <= limits[1])]
    ax.set(xticks=ticks, yticks=ticks, xlim=limits, ylim=limits, aspect="equal")
    ax.tick_params(labelsize=10, colors="#455769", length=0, pad=5)
    ax.spines[:].set_color("#cbd4dd")
    ax.set_axisbelow(True)
    ax.grid(color="#e7edf2", linewidth=0.8)
    ax.scatter(
        actual,
        fitted,
        color=color,
        s=5 if utility else 13,
        alpha=0.10 if utility else 0.28,
        linewidths=0,
    )
    ax.plot(limits, limits, color="#d76520", linewidth=1.3, linestyle=(0, (4, 3)))


def plot_recovery(rows, out, columns=COLUMNS):
    """Write one row per model, including when a model script runs on its own."""
    n = len(rows)
    height = 2.85 * n + 0.95
    for name, titles in columns.items():
        fig = Figure(figsize=(12, height), dpi=170)
        axes = fig.subplots(n, len(titles), squeeze=False)
        fig.subplots_adjust(
            left=0.112,
            right=0.978,
            top=1 - 0.57 / height,
            bottom=0.81 / height,
            wspace=0.28,
            hspace=0.25,
        )
        for row, (family, points) in zip(axes, rows.items(), strict=True):
            color = COLORS[family]
            for ax, (actual, fitted) in zip(row, points[name], strict=True):
                panel(ax, actual, fitted, color, name != "moments")
            row[0].set_ylabel(NAMES[family], color=color, fontsize=11, weight="bold")
            row[0].yaxis.set_label_coords(-0.28, 0.5)
        for ax, title in zip(axes[0], titles, strict=True):
            ax.set_title(title, fontsize=13, weight="bold", color="#1b3249", pad=12)
        fig.supylabel("Recovered", x=0.013, color="#1b3249", weight="bold", fontsize=13)
        fig.supxlabel(
            "True", y=0.125 / height, color="#1b3249", weight="bold", fontsize=13
        )
        fig.savefig(out / f"{name}.png")


def plot_histories(history, out):
    """Show every event value, marking only the positions where the two rows differ."""
    fig = Figure(figsize=(12, 1.95), dpi=170)
    ax = fig.add_axes((0.13, 0.24, 0.85, 0.73))
    n = len(history["values"][0])
    ax.set(xlim=(0, n + 1), ylim=(-0.52, 1.95))
    ax.axis("off")
    colors = ("#c8dfea", "#155782")
    accent = "#bd4b0e"
    for i, row in enumerate(history["values"]):
        ax.bar(
            range(1, n + 1),
            0.72,
            width=0.88,
            bottom=0.64 - i,
            color=[colors[int(v)] for v in row],
        )
        ax.text(
            -1.4,
            1 - i,
            f"Shopper {i + 1}",
            ha="right",
            va="center",
            color="#1b3249",
            weight="bold",
            fontsize=13,
        )
    for j in history["event_numbers"]:
        ax.add_patch(
            Rectangle(
                (j - 0.69, -0.44),
                1.38,
                1.88,
                fill=False,
                edgecolor=accent,
                linewidth=1.6,
            )
        )
        ax.text(j, 1.55, str(j), ha="center", color=accent, weight="bold", fontsize=12)
    for x, label, align in [(0, "Oldest", "left"), (n + 1, "Most recent", "right")]:
        ax.text(x, -1.09, label, ha=align, color="#455769", fontsize=12)
    handles = [Patch(color=c, label=f"Value {v}") for v, c in enumerate(colors)]
    handles.append(
        Patch(fill=False, edgecolor=accent, linewidth=1.6, label="Different value")
    )
    ax.legend(
        handles=handles,
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
        handlelength=1,
        fontsize=12,
        labelcolor="#1b3249",
    )
    fig.savefig(out / "histories.png")
