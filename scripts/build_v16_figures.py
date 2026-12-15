#!/usr/bin/env python3
"""Apply the v16 display-only figure corrections to existing numerical results.

No model, cohort, endpoint, uncertainty estimate or input data is changed.
Run after the existing figure builders, using their output as --input-dir.
Only PDF and PNG figures are written; numerical tables are left untouched.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import numpy as np
import pandas as pd

import build_v10_figures_and_tables as support
import build_v14_figures as geometry
import build_v15_formation_displays as formation
import rebuild_figures as legacy

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
MAGENTA = "#CC79A7"
LIGHT_BLUE = "#56B4E9"
FULL_GREY = "#666666"
BINARY_GREY = "#999999"
FIGURES = ("Fig1", "Fig3", "Fig4", "Fig6", "ED_Fig1", "ED_Fig2", "ED_Fig6")


@contextmanager
def replace_attr(obj, name, value):
    previous = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, previous)


def save(fig, output, stem):
    """Keep complete labels in both renderer outputs, including long titles."""
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=300,
                    bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def recolor_errorbar(container, color, marker=None, linestyle=None):
    line, caps, bars = container.lines
    if line is not None:
        line.set_color(color)
        line.set_markerfacecolor(color)
        line.set_markeredgecolor(color)
        if marker is not None:
            line.set_marker(marker)
        if linestyle is not None:
            line.set_linestyle(linestyle)
    for cap in caps:
        cap.set_color(color)
        cap.set_markeredgecolor(color)
    for bar in bars:
        bar.set_color(color)


def build_fig1(output, inputs):
    # Manuscript order: recipes, visual experiment, analytic transport, factorial, matched cohorts.
    new_slots = [3, 2, 4, 5, 0, 1, 6, 7]
    # The long rotated label previously touched the panel letter g.
    original_panel = geometry.panel

    def panel(ax, letter, title):
        position = new_slots[ord(letter) - ord("a")]
        original_panel(ax, chr(ord("a") + position), title)
        if letter == "g":
            ax.set_ylabel("Cumulative weight (%)")

    with plt.rc_context({"legend.frameon": True}), \
            replace_attr(geometry, "panel", panel), \
            replace_attr(geometry, "table", lambda *args, **kwargs: None):
        formation.make_main_figure(output, inputs / "data/v15/matched_formation", panel_order=new_slots)


def build_fig4(output, inputs):
    """Lay out the existing Fig4 summaries without squeezing the text columns."""
    # Reuse the original builder's full-precision aggregates.  Display CSVs are
    # rounded on export and must not introduce even tiny coordinate changes.
    master = legacy.corrected_source("stage2_pre_outcome_regime_master_summary.csv", ROOT)
    master["short_environment"] = master.environment.map(legacy.ENV_LABELS)
    development = master[master.split_role.eq("Development")].copy()
    holdout = master[master.split_role.eq("Blind_Holdout")].copy()
    comparisons = pd.read_csv(inputs / "data/v13/monitor/monitor_complete_family_differences.csv")
    transfer = pd.read_csv(ROOT / "data/v9/transfer_source/stage3_bounded_cross_protein_transfer.csv")
    replay = pd.read_csv(inputs / "data/v7/gamma_selection_strategy_summary.csv").set_index("policy")
    scope = pd.read_csv(inputs / "data/v13/monitor/monitor_scope_summary.csv")
    monitoring = scope[scope.split.eq("held_out")].set_index("method")

    fig = plt.figure(figsize=(7.2, 6.15))
    # Independent row positions give the lower panels room for cohort names.
    a = fig.add_axes([0.105, 0.635, 0.370, 0.295])
    b = fig.add_axes([0.615, 0.635, 0.355, 0.295])
    c = fig.add_axes([0.205, 0.170, 0.275, 0.275])
    d = fig.add_axes([0.735, 0.170, 0.235, 0.275])

    def panel(ax, letter, title, x=-0.14):
        ax.set_title(title, loc="left", fontsize=8.5, pad=10)
        ax.text(x, 1.06, letter, transform=ax.transAxes, weight="bold",
                fontsize=11, va="bottom")

    for ax, frame, marker in [(a, development, "o"), (b, holdout, "D")]:
        ax.axhspan(-0.05, 0.05, color="#EEEEEE", zorder=0)
        ax.axvline(1, color="#777777", linestyle="--", linewidth=0.8)
        ax.axhline(0, color="#777777", linewidth=0.6)
        for row in frame.itertuples():
            color = BLUE if row.symmetric_concordant else ORANGE
            ax.errorbar(row.pre_composite_idx, row.delta_J_phcm_minus_q10,
                        yerr=[[row.delta_J_phcm_minus_q10-row.ci95_lo],
                              [row.ci95_hi-row.delta_J_phcm_minus_q10]],
                        fmt=marker, color=color, capsize=2, markersize=4)
        ax.set(xscale="log", xlabel=r"Frozen diagnostic $\Gamma_{\rm comp}$",
               ylabel=r"$J_{\rm PHCM}-J_{\rm raw\ Q10}$")
    a.set_xlim(0.60, 2.28)
    b.set_xlim(0.56, 3.50)
    for ax, ticks in [(a, [0.6, 1, 2]), (b, [0.6, 1, 2, 3])]:
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        ax.xaxis.set_minor_formatter(NullFormatter())
    a.legend(handles=[Line2D([0], [0], marker="o", linestyle="none", color=BLUE,
                             label="Direction agrees"),
                      Line2D([0], [0], marker="o", linestyle="none", color=ORANGE,
                             label="Direction disagrees")],
             fontsize=6.6, loc="lower right", frameon=True,
             facecolor="white", edgecolor="none", framealpha=0.95)
    panel(a, "a", "Nine development environments")
    panel(b, "b", "Eight frozen holdout\nenvironments")

    gains = comparisons.pivot(index="task_family", columns="method",
                              values="gamma_minus_comparator_J")
    cells = [[str(name).replace("spatial vision", "Vision"),
              f"{row['phcm_global']:+.3f}", f"{row['q10_raw']:+.3f}"]
             for name, row in gains.iterrows()]
    table = b.table(cellText=cells, colLabels=["Family", "Global", "Q10"],
                    cellLoc="right", colLoc="right",
                    bbox=[0.34, 0.30, 0.66, 0.31], colWidths=[0.40, 0.30, 0.30])
    table.auto_set_font_size(False)
    table.set_fontsize(6.6)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0)
        cell.set_facecolor("#F0F0F0" if row == 0 else "white")
        cell.PAD = 0.08
        if column == 0:
            cell.set_text_props(ha="left")
    b.text(0.34, 0.63, r"Choice gain $\Delta J$", transform=b.transAxes,
           fontsize=6.7, ha="left", va="bottom",
           bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    b.text(0.99, 0.025,
           r"Mean $J$: $\Gamma$ choice " + f"{replay.loc['Gamma_choice', 'mean_J']:.3f}\n"
           + f"Global {monitoring.loc['phcm_global', 'mean_J']:.3f}; strat. {monitoring.loc['phcm_stratified', 'mean_J']:.3f}\n"
           + f"Q10 {monitoring.loc['q10_raw', 'mean_J']:.3f}; ATC-NE {monitoring.loc['atc_ne', 'mean_J']:.3f}",
           transform=b.transAxes, ha="right", va="bottom", fontsize=6.2,
           bbox=dict(facecolor="white", alpha=1, edgecolor="none", pad=0.5))

    y = np.arange(len(holdout))
    for offset, column, label, color, marker in [
        (-0.18, "phcm_1scalar_timely", "PHCM recall", BLUE, "o"),
        (-0.06, "q10drop_1scalar_timely", "Q10 recall", ORANGE, "o"),
        (0.06, "phcm_1scalar_fa", "PHCM false alarm", BLUE, "x"),
        (0.18, "q10drop_1scalar_fa", "Q10 false alarm", ORANGE, "x"),
    ]:
        c.scatter(holdout[column]*100, y+offset, label=label,
                  color=color, marker=marker, s=20)
    c.set_yticks(y, holdout.short_environment.tolist(), fontsize=6.5)
    c.invert_yaxis()
    c.set(xlabel="Recall / false-alarm rate (%)", xlim=(-3, 104))
    c.legend(ncol=2, fontsize=6.3, loc="upper left", bbox_to_anchor=(-0.04, -0.27),
             columnspacing=1.1, handletextpad=0.5, frameon=False,
             title="Stratified PHCM and raw Q10", title_fontsize=6.3)
    panel(c, "c", "Held-out warning operating\ncharacteristics", x=-0.16)

    models = ["Standalone_2D_TailQuant_f3", "Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4",
              "Const_0.50_Baseline"]
    for i, (model, label, marker, color) in enumerate(zip(
            models, ["Tail: two inputs", "Tail + OT: four inputs", "Constant 0.5"],
            ["o", "o", "s"], [BLUE, ORANGE, GREEN])):
        rows = transfer[transfer.model.eq(model)].groupby("task").rmse.agg(["mean", "std"]).reindex(legacy.TASKS)
        d.errorbar(rows["mean"], np.arange(4)+(i-1)*0.19,
                    xerr=rows["std"], fmt=marker, color=color,
                    label=label, capsize=2, markersize=3.6)
    d.set_yticks(range(4), legacy.TASK_LABELS, fontsize=6.5)
    d.invert_yaxis()
    d.set_xlabel("Next-shell screening RMSE")
    d.legend(fontsize=6.3, loc="upper right", bbox_to_anchor=(1.03, -0.27),
             frameon=False)
    panel(d, "d", "Next-shell screening-risk\ntransfer", x=-0.18)
    save(fig, output, "Fig4")


def build_fig6(output, inputs):
    def corrected_save(fig, fig_dir, stem):
        # The same RF policy has one colour across panels c--e and ED6.
        ax = fig.axes[2]
        colors = [GREEN, LIGHT_BLUE, BLUE, FULL_GREY, BINARY_GREY, MAGENTA, ORANGE]
        markers = ["o", "o", "^", "D", "s", "o", "o"]
        for container, color, marker in zip(ax.containers, colors, markers):
            recolor_errorbar(container, color, marker)
        points = [artist for artist in ax.collections if isinstance(artist, PathCollection)]
        for artist, color in zip(points, colors):
            artist.set_facecolor(color)
            artist.set_edgecolor(color)
        save(fig, output, stem)

    # Geometry's existing postprocessor supplies the unchanged HIS7 panels b/f.
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.frameon": True}), \
            replace_attr(support, "save_fig", corrected_save), \
            replace_attr(geometry, "table", lambda *args, **kwargs: None):
        geometry.build_fig6(inputs)


def build_extended(output, inputs):
    legacy.configure_output(output)
    legacy.OUTPUT = inputs

    def corrected_save(fig, stem):
        if stem == "Fig3":
            # Keep the negative ATC mean and its complete SD visible between keys.
            ax = fig.axes[2]
            handles, labels = ax.get_legend_handles_labels()
            ax.get_legend().remove()
            left = ax.legend(handles[:3], labels[:3], loc="lower left",
                             fontsize=6.3, frameon=False, handlelength=1.3,
                             handletextpad=0.4, borderaxespad=0.3)
            ax.add_artist(left)
            right = ax.legend(handles[3:], labels[3:], loc="lower right", fontsize=6.3,
                              bbox_to_anchor=(1.28, 0), frameon=False,
                              handlelength=1.3, handletextpad=0.4, borderaxespad=0.3)
            # Use the clear inter-panel margin without shrinking the plotting axes.
            right.set_in_layout(False)
        elif stem == "ED_Fig1":
            for ax in fig.axes[:3]:
                ax.set_xticks([0, 1], ["CE", "SN+cos\n+LS"])
            for ax in fig.axes[3:]:
                ax.set_xticks(range(4), ["LN\nCE", "LN\nLS", "SN\nCE", "SN\nLS"])
        elif stem == "ED_Fig2":
            for index in [1, 2, 4, 5]:
                fig.axes[index].set_xticks(range(4), ["CE", "Focal", "LS", "SN+LS"])
            for ax in fig.axes[3:]:
                ax.set_ylabel("Early error (%) / rise (pp)")
            # Reserve headroom for the two-row key above the pixel-space CIs.
            fig.axes[4].set_ylim(0, 29)
        save(fig, output, stem)

    with replace_attr(legacy, "out_table", lambda frame, name: frame), \
            replace_attr(legacy, "save", corrected_save):
        legacy.fig3()
        legacy.ed1()
        legacy.ed2()

    def corrected_support_save(fig, fig_dir, stem):
        ax = fig.axes[5]
        for container, color, marker, style in zip(
                ax.containers, [FULL_GREY, GREEN, BLUE, BINARY_GREY],
                ["D", "o", "^", "s"], ["-", "-", "-", "--"]):
            recolor_errorbar(container, color, marker, style)
        ax.legend(fontsize=5.9, frameon=False, loc="upper left")
        save(fig, output, stem)

    with plt.rc_context({"font.size": 7.2, "axes.labelsize": 7.2,
                         "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
                         "legend.frameon": False}), \
            replace_attr(support, "save_fig", corrected_support_save):
        support.build_ed_fig6(output / "figures", inputs / "data/v11")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=ROOT,
                        help="Existing reproduction output, or the checked-in numerical results.")
    args = parser.parse_args(argv)
    output, inputs = args.output_dir.resolve(), args.input_dir.resolve()
    (output / "figures").mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "legend.frameon": False}):
        build_fig1(output, inputs)
        build_fig4(output, inputs)
        build_fig6(output, inputs)
        build_extended(output, inputs)
    print("Applied display-only v16 corrections to: " + ", ".join(FIGURES))


if __name__ == "__main__":
    main()
