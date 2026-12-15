"""Build Supplementary Figure 2 from the four archived seed-level HIS7 tables."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, RED, GREY, LIGHT = "#163A54", "#0A7F79", "#C14F26", "#627588", "#C9D7DF"
STYLE = {
    "font.size": 8, "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
    "axes.edgecolor": "#A7B7BD", "axes.linewidth": .65, "text.color": "#162F40",
    "axes.labelcolor": "#344C5A", "xtick.color": "#3B5263", "ytick.color": "#3B5263",
    "xtick.major.size": 0, "ytick.major.size": 0, "font.family": "DejaVu Sans",
    "svg.fonttype": "none", "pdf.fonttype": 42, "axes.axisbelow": True,
}


def heading(ax, letter, title, detail):
    ax.text(-.145, 1.115, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")
    ax.text(0, 1.13, title, transform=ax.transAxes, fontsize=9.4, weight="bold", va="bottom")
    ax.text(0, 1.025, detail, transform=ax.transAxes, fontsize=7.7, color=GREY, va="bottom")


def key(ax, labels, colors, positions, height, marker):
    for x, label, color in zip(positions, labels, colors):
        ax.scatter(x, height, color=color, marker=marker, s=24, clip_on=False, transform=ax.transAxes)
        ax.text(x+.035, height, label, transform=ax.transAxes, fontsize=7.5, va="center")


def render(source, output):
    initial = pd.read_csv(source / "initial_by_seed.csv").query("n==500")
    accuracy = pd.read_csv(source / "test_by_seed.csv").query("n==500 & empty==True")
    accuracy = accuracy.groupby("arm").mean(numeric_only=True)
    allocation = pd.read_csv(source / "allocation_by_seed.csv")
    negative = pd.read_csv(source / "reset_by_seed_and_group.csv").query('group=="only_0"')
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 6.05))
    figure.subplots_adjust(left=.08, right=.973, top=.9, bottom=.115, hspace=.68, wspace=.52)

    ax = axes[0, 0]
    heading(ax, "a", "A default prediction emerges during training",
            "Mean probability of class 1 during initial training, N = 500")
    epochs = [0, 4, 7, 10, 14, 21, 28]
    for group, color, line, marker, label, z in [
        ("empty", NAVY, "-", "o", "Initial empty-block inputs", 2),
        ("origin", RED, "--", "s", "All-zero input", 3),
    ]:
        means = 100 * initial[[f"{group}_{n}_p1" for n in epochs]].mean()
        ax.plot(epochs, means, c=color, ls=line, marker=marker, lw=1.7, markersize=5.1 if z==2 else 3.1,
                markeredgewidth=.6, markerfacecolor=color if z==2 else "white", label=label, zorder=z)
        end = means.iloc[-1]
        ax.text(28.85, end + (2.5 if z==2 else -3.4), f"{end:.2f}%", color=color,
                va="center", fontsize=7.5, fontweight="bold")
    ax.set(xlim=(-.5, 34.7), xticks=[0, 7, 14, 21, 28], ylim=(44, 104), yticks=[50, 60, 70, 80, 90, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="y", lw=.5, color="#DCE5EA")
    ax.set_xlabel("Training epoch", labelpad=4)
    ax.legend(loc="upper left", handlelength=2.6, fontsize=7.6, frameon=False, borderaxespad=.1)

    ax = axes[0, 1]
    heading(ax, "b", "How many labels reach each empty block?", "100 block observations per row, with 48 queries per fit")
    for row, (budget, policy) in enumerate([(300, "G_U"), (500, "G_U"), (500, "L_U"), (500, "L_A")]):
        subset = allocation[(allocation.n==budget) & (allocation.pol==policy)]
        counts = subset[["one_class1", "one_class0", "multi"]].sum()
        if counts.sum() != 100:
            raise ValueError("Expected 100 block observations per seed-aggregated policy row.")
        left = 0
        for count, color in zip(counts, [NAVY, RED, LIGHT]):
            if count:
                ax.barh(row, count, left=left, height=.56, color=color)
                ax.text(left+count*.5, row, str(count), va="center", ha="center",
                        color="white" if color!=LIGHT else NAVY, weight="bold")
                left += count
    ax.set_yticks(np.arange(4), ["300    G / U", "500    G / U", "500    L / U", "500    L / A"])
    ax.set(xlim=(0,100), xticks=[], ylim=(3.5,-.5))
    ax.spines["bottom"].set_visible(False)
    key(ax, ["One positive","One negative","At least two"], [NAVY, RED, LIGHT], [.02,.36,.695], -.14, "s")

    ax = axes[1, 0]
    heading(ax, "c", "Confidence and accuracy diverge", "Initially empty blocks, N = 500")
    for row, (_, group) in enumerate((100 * accuracy.loc[["baseline","G_U","L_U","L_A"]]).iterrows()):
        ax.plot([group.acc, group.conf], [row,row], c="#B4C7D1", lw=1.8, zorder=1)
        for field, color, dx, align in [("acc", TEAL, -1.6, "right"), ("conf", NAVY, 1.6, "left")]:
            value = group[field]
            ax.scatter(value, row, c=color, marker="o", s=25, zorder=2)
            ax.text(value+dx, row, f"{value:.2f}", color=color, va="center", ha=align, fontsize=7.5)
    ax.set(xticks=[50,60,70,80,90,100], xlim=(48,109), ylim=(3.5,-.5))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", lw=.5, color="#DCE5EA")
    ax.set_yticks(np.arange(4), ["Initial","G / U","L / U","L / A"])
    key(ax, ["Accuracy","Mean confidence"], [TEAL, NAVY], [.12,.51], -.205, "o")

    ax = axes[1, 1]
    heading(ax, "d", "One negative label can reverse a block", "Negative predictions in 20 block observations, N = 500")
    if negative.blocks.sum() != 20:
        raise ValueError("Expected 20 negative-singleton block observations.")
    comparisons = ["pos","pos_after_indicators","pos_after_summary","pos_after"]
    for row, (field,color) in enumerate(zip(comparisons, [RED, GREY, TEAL, NAVY])):
        reversal = 100 * (1 - np.average(negative[field], weights=negative.blocks))
        ax.barh(row, reversal, color=color, height=.54)
        ax.text(reversal+1.5, row, f"{reversal:.2f}%", va="center", fontsize=7.5, color=color, weight="bold")
    ax.set_yticks(np.arange(4), ["Full refit","Reset sparse","Reset shared","Reset both"])
    ax.set(xticks=[0,25,50,75,100], xlim=(0,121), ylim=(3.5,-.5))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", lw=.5, color="#DCE5EA")
    ax.set_xlabel("First-layer weights restored to decay-only values", labelpad=5, fontsize=7.6)
    figure.text(.03, .012, "G / L, global or local gate.   U / A, uniform or actual counts.   "
                "Each setting uses five rotations per seed across ten seeds.   Post hoc analysis of HIS7.",
                fontsize=7.35, color=GREY)

    output.mkdir(exist_ok=True, parents=True)
    figure.savefig(output / "Supplementary_Fig2.pdf", metadata={"CreationDate": None})
    figure.savefig(output / "Supplementary_Fig2.png", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/his7_mechanism")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reproduction/figures")
    args = parser.parse_args()
    with mpl.rc_context(STYLE):
        render(args.source_dir, args.output_dir)
