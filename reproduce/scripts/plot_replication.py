"""Figures for replication/REPORT.md from compare_paper.py's CSVs. Usage: python scripts/plot_replication.py replication"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BLUE, BLUE_LIGHT, INK, INK_2, GRID = "#2a78d6", "#86b6ef", "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COLOR = {"ours": BLUE, "ict": INK_2, "base": "#a9a8a2"}
MODEL_NAME = {"ours": "Ours", "ict": "ICT", "base": "Base"}
# keeps the end-of-line labels apart where lines finish within a few points of each other
LABEL_NUDGE = {("ours", "paper"): 0.006, ("ours", "ours"): -0.006, ("ict", "ours"): 0.004,
               ("base", "paper"): -0.002, ("base", "ours"): -0.012}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})


def fig2(df, out):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.grid(axis="y", color=GRID, lw=0.8)
    for model, g in df.groupby("model", sort=False):
        c = MODEL_COLOR[model]
        ax.plot(g.n_selected, g.paper_accuracy, color=c, lw=1.6, ls=(0, (5, 3)), alpha=0.75, marker="o", ms=3)
        ax.plot(g.n_selected, g.accuracy, color=c, lw=2.2, marker="o", ms=5)
        last = g.iloc[-1]
        for src, val in (("paper", last.paper_accuracy), ("ours", last.accuracy)):
            label = f"{MODEL_NAME[model]}{' (paper)' if src == 'paper' else ''} {val:.1%}"
            ax.text(4.12, val + LABEL_NUDGE.get((model, src), 0), label, va="center",
                    color=BLUE if model == "ours" else INK_2,
                    fontweight="bold" if (model, src) == ("ours", "ours") else "normal")
    ax.set_xticks(range(5))
    ax.set_xlim(-0.1, 4)
    ax.set_ylim(0.45, 0.83)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Questions asked")
    ax.tick_params(length=0)
    fig.suptitle("Meta-trained model matches the paper: 78.7% vs about 79% after 4 questions",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    ax.set_title("Target accuracy on Twenty Questions. Solid: our replication. Dashed: paper, read off its Fig 2.",
                 loc="left", fontsize=9.5, color=INK_2)
    fig.subplots_adjust(left=0.07, right=0.8, top=0.84, bottom=0.12)
    fig.savefig(out, dpi=200)


def fig4(df, out):
    subsets = list(dict.fromkeys(df.targets))
    bars = [("info_gain", "paper", "EIG, paper", BLUE_LIGHT), ("info_gain", "ours", "EIG, ours", BLUE),
            ("mcts", "paper", "MCTS, paper", "#c3c2b7"), ("mcts", "ours", "MCTS, ours", INK_2)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=INK_2, lw=0.8)
    w = 0.2
    for j, (method, src, name, color) in enumerate(bars):
        rows = df[df.method == method].set_index("targets").loc[subsets]
        xs = [i + (j - 1.5) * w for i in range(len(subsets))]
        vals = rows.paper_gain_pct if src == "paper" else rows.gain_pct
        ax.bar(xs, vals, w * 0.9, color=color, label=name)
        if src == "ours":
            ax.errorbar(xs, vals, yerr=rows.sd_seeds, fmt="none", ecolor=INK, elinewidth=1, capsize=0)
        tops = vals + (0 if src == "paper" else rows.sd_seeds)
        for x, v, t in zip(xs, vals, tops):
            ax.text(x, t + 0.6, f"~{v:g}" if src == "paper" else f"{v:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(subsets)), [f"{s.capitalize()} targets" for s in subsets])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_ylim(-3, 33)
    ax.tick_params(length=0)
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), fontsize=9)
    fig.suptitle("Gain over random grows with rarity, but is half the paper's on hard targets",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    ax.set_title("% accuracy gain over random selection after 4 questions, meta-trained model. "
                 "Whiskers: ±1 sd across seeds.", loc="left", fontsize=9.5, color=INK_2, pad=24)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.1)
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    fig2(pd.read_csv(d / "fig2.csv"), d / "fig2.png")
    fig4(pd.read_csv(d / "fig4.csv"), d / "fig4.png")
