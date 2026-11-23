import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BLUE, BLUE_LIGHT, INK, INK_2, GRID = "#2a78d6", "#86b6ef", "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COLOR = {"ours": BLUE, "ict": INK_2, "base": "#a9a8a2"}
MODEL_NAME = {"ours": "Ours", "ict": "ICT", "base": "Base"}
# Nudge end-of-line labels apart where lines finish within a few points of each other
LABEL_NUDGE = {("ours", "paper"): 0.006, ("ours", "ours"): -0.006, ("ict", "ours"): 0.004,
               ("base", "paper"): -0.002, ("base", "ours"): -0.012}
FIGSIZE = (8, 4.6)
DPI = 200
END_LABEL_X = 4.12  # just right of the last point (4 questions), in the margin
BAR_WIDTH = 0.2  # four bars per subset fit in one unit
BAR_LABEL_GAP = 0.6  # percentage points between a bar (or its whisker) and its value label
SUBTITLE_PAD = 24  # leaves room for the legend between title and plot

STYLE = {"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
         "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
         "axes.spines.right": False, "axes.spines.left": False}


def apply_style() -> None:
    """Set matplotlib's defaults to the report's muted, spine-free style."""
    plt.rcParams.update(STYLE)


def new_figure() -> tuple[plt.Figure, plt.Axes]:
    """Create a figure in the report's size with horizontal grid lines, returning it and its axes."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    return fig, ax


def add_titles(fig: plt.Figure, ax: plt.Axes, title: str, subtitle: str, pad: float | None = None) -> None:
    """Add a bold left-aligned headline above a smaller subtitle."""
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    ax.set_title(subtitle, loc="left", fontsize=9.5, color=INK_2, pad=pad)


def fig2(df: pd.DataFrame, out: Path) -> None:
    """Plot target accuracy per question asked, our replication (solid) against the paper's Fig 2 (dashed), to out."""
    fig, ax = new_figure()
    for model, group in df.groupby("model", sort=False):
        # Draw the paper and replication lines in the model's colour
        color = MODEL_COLOR[model]
        ax.plot(group.n_selected, group.paper_accuracy, color=color, lw=1.6, ls=(0, (5, 3)), alpha=0.75,
                marker="o", ms=3)
        ax.plot(group.n_selected, group.accuracy, color=color, lw=2.2, marker="o", ms=5)

        # Label both lines at their last point
        last = group.iloc[-1]
        for source, value in (("paper", last.paper_accuracy), ("ours", last.accuracy)):
            label = f"{MODEL_NAME[model]}{' (paper)' if source == 'paper' else ''} {value:.1%}"
            ax.text(END_LABEL_X, value + LABEL_NUDGE.get((model, source), 0), label, va="center",
                    color=BLUE if model == "ours" else INK_2,
                    fontweight="bold" if (model, source) == ("ours", "ours") else "normal")

    # Set the axes, titles and layout, then save
    ax.set_xticks(range(5))
    ax.set_xlim(-0.1, 4)
    ax.set_ylim(0.45, 0.83)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Questions asked")
    ax.tick_params(length=0)
    add_titles(fig, ax, "Meta-trained model matches the paper: 78.7% vs about 79% after 4 questions",
               "Target accuracy on Twenty Questions. Solid: our replication. Dashed: paper, read off its Fig 2.")
    fig.subplots_adjust(left=0.07, right=0.8, top=0.84, bottom=0.12)
    fig.savefig(out, dpi=DPI)


def fig4(df: pd.DataFrame, out: Path) -> None:
    """Plot grouped bars of EIG and MCTS gain over random per target subset, ours against the paper's Fig 4, to out."""
    subsets = list(dict.fromkeys(df.targets))
    bars = [("info_gain", "paper", "EIG, paper", BLUE_LIGHT), ("info_gain", "ours", "EIG, ours", BLUE),
            ("mcts", "paper", "MCTS, paper", "#c3c2b7"), ("mcts", "ours", "MCTS, ours", INK_2)]
    fig, ax = new_figure()
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=INK_2, lw=0.8)

    for bar_index, (method, source, name, color) in enumerate(bars):
        # Draw one bar per subset, offset within each subset's group
        rows = df[df.method == method].set_index("targets").loc[subsets]
        offset = (bar_index - 1.5) * BAR_WIDTH
        positions = [i + offset for i in range(len(subsets))]
        values = rows.paper_gain_pct if source == "paper" else rows.gain_pct
        ax.bar(positions, values, BAR_WIDTH * 0.9, color=color, label=name)

        # Add seed-spread whiskers to our bars, and a value label above each bar
        if source == "ours":
            ax.errorbar(positions, values, yerr=rows.sd_seeds, fmt="none", ecolor=INK, elinewidth=1, capsize=0)
        tops = values + (0 if source == "paper" else rows.sd_seeds)
        for position, value, top in zip(positions, values, tops):
            label = f"~{value:g}" if source == "paper" else f"{value:.1f}"
            ax.text(position, top + BAR_LABEL_GAP, label, ha="center", fontsize=9, color=INK)

    # Set the axes, legend, titles and layout, then save
    ax.set_xticks(range(len(subsets)), [f"{subset.capitalize()} targets" for subset in subsets])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_ylim(-3, 33)
    ax.tick_params(length=0)
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), fontsize=9)
    add_titles(fig, ax, "Gain over random grows with rarity, but is half the paper's on hard targets",
               "% accuracy gain over random selection after 4 questions, meta-trained model. "
               "Whiskers: ±1 sd across seeds.", pad=SUBTITLE_PAD)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.1)
    fig.savefig(out, dpi=DPI)


def main() -> None:
    """Draw the replication report's figures from compare_paper.py's CSVs, saving them next to the CSVs."""
    apply_style()
    replication_dir = Path(sys.argv[1])
    fig2(pd.read_csv(replication_dir / "fig2.csv"), replication_dir / "fig2.png")
    fig4(pd.read_csv(replication_dir / "fig4.csv"), replication_dir / "fig4.png")


if __name__ == "__main__":
    main()
