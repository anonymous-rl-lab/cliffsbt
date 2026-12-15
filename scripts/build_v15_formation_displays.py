#!/usr/bin/env python3
"""Build matched-formation displays from complete frozen-cohort observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v15/matched_formation"
COLORS = {"narrow": "#0072B2", "broad": "#D55E00"}


def label(ax, letter, title):
    ax.set_title(title, loc="left", fontsize=9, pad=10)
    ax.text(-.12, 1.04, letter, transform=ax.transAxes, weight="bold", fontsize=12, va="bottom")


def ecdf(values, weights, grid):
    order = np.argsort(values, kind="stable")
    x, w = values[order], weights[order]
    c = np.r_[0., np.cumsum(w)]
    return c[np.searchsorted(x, grid, side="right")]


def distribution_rows():
    records = []
    grid = np.linspace(0., 4., 321)
    for path in sorted((DATA / "cohorts").glob("seed*.npz")):
        seed = int(path.stem.replace("seed", ""))
        with np.load(path) as z:
            for variable, key in [("distance", "distance"), ("velocity", "inward_velocity")]:
                values = z[key]
                common_mean = float(z["narrow"] @ values)
                for cohort in ["narrow", "broad"]:
                    y = ecdf(values / common_mean, z[cohort], grid)
                    records.extend(dict(seed=seed, variable=variable, cohort=cohort,
                                        normalized_value=float(x), cumulative_mass=float(p))
                                   for x, p in zip(grid, y))
    return pd.DataFrame(records)


def make_figure(output, derived):
    dist = distribution_rows()
    curves = pd.read_csv(derived / "risk_curves.csv")
    metrics = pd.read_csv(derived / "seed_metrics.csv")
    if metrics.seed.nunique() != 5 or len(metrics) != 10:
        raise ValueError("The complete five-seed, two-cohort experiment is required.")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), layout="constrained")
    for ax, variable, letter, title in [(axes[0, 0], "distance", "a", "Matched centres, different distance spread"),
                                         (axes[0, 1], "velocity", "b", "Matched projected local probe velocity")]:
        for cohort in ["narrow", "broad"]:
            z = dist[(dist.variable == variable) & (dist.cohort == cohort)]
            for _, row in z.groupby("seed"):
                ax.plot(row.normalized_value, 100 * row.cumulative_mass,
                        color=COLORS[cohort], alpha=.14, linewidth=.7)
            average = z.groupby("normalized_value").cumulative_mass.mean()
            ax.plot(average.index, 100 * average.values, color=COLORS[cohort],
                    linewidth=1.8, label=cohort.capitalize())
        ax.set(xlim=(0, 3.5), ylim=(0, 101), ylabel="Weighted cumulative mass (%)",
               xlabel=("Distance / matched mean" if variable == "distance" else "Projected velocity / matched mean"))
        ax.grid(alpha=.15)
        label(ax, letter, title)
        if variable == "distance": ax.legend(loc="lower right", frameon=False)
    ax = axes[1, 0]
    for cohort in ["narrow", "broad"]:
        z = curves[curves.cohort == cohort]
        for _, row in z.groupby("seed"):
            ax.plot(row.time, row.actual_risk * 100, color=COLORS[cohort], alpha=.14, lw=.6)
        average = z.groupby("time")[["actual_risk", "predicted_local_risk"]].mean()
        ax.plot(average.index, 100 * average.actual_risk, color=COLORS[cohort], lw=1.8)
        ax.plot(average.index, 100 * average.predicted_local_risk, color=COLORS[cohort], lw=1.3, ls="--")
    for level in [10, 50]: ax.axhline(level, color=".6", ls=":", lw=.6, zorder=0)
    ax.set(xlabel="Physical schedule time (windows)", ylabel="Instantaneous error (%)", xlim=(0, 24), ylim=(0, 101))
    ax.legend(handles=[Line2D([0], [0], color=".25", lw=1.7, label="Actual physical path"),
                       Line2D([0], [0], color=".25", lw=1.3, ls="--", label="Initial local prediction")],
              loc="lower right", frameon=False)
    ax.grid(alpha=.12)
    label(ax, "c", "Measured risk and frozen initial prediction")
    ax = axes[1, 1]
    for _, z in metrics.groupby("seed"):
        z = z.set_index("cohort")
        for j, kind in enumerate(["predicted", "actual"]):
            vals = np.array([z.loc[c, kind + "_width10_50"] for c in ["narrow", "broad"]], dtype=float)
            xpos = np.array([0., 1.]) + 2.6 * j
            ax.plot(xpos, vals, color=".6", lw=.8, alpha=.7)
            for x, y, c in zip(xpos, vals, ["narrow", "broad"]):
                if np.isfinite(y): ax.scatter(x, y, c=COLORS[c], s=22, marker="o" if kind == "actual" else "x", zorder=3)
    ax.set_xticks([0, 1, 2.6, 3.6], ["Narrow", "Broad", "Narrow", "Broad"])
    ax.set(xlim=(-.5, 4.1), ylabel=r"Risk-rise width $t_{50}-t_{10}$ (windows)")
    ax.text(.5, -.20, "Initial prediction", ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
    ax.text(3.1, -.20, "Actual physical path", ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
    ax.grid(axis="y", alpha=.15)
    label(ax, "d", "Complete paired model-seed comparisons")
    for ext in ["pdf", "png"]:
        fig.savefig(output / "figures" / f"Supplementary_Fig1.{ext}", bbox_inches="tight", dpi=260)
    plt.close(fig)
    dist.to_csv(output / "tables/Supplementary_Fig1_matched_distributions.csv", index=False, float_format="%.12g")
    curves.to_csv(output / "tables/Supplementary_Fig1_risk_curves.csv", index=False, float_format="%.12g")
    metrics.to_csv(output / "tables/Supplementary_Fig1_seed_metrics.csv", index=False, float_format="%.12g")


def make_main_figure(output, derived, panel_order=None):
    from build_v14_figures import build_fig1, panel, table
    dist = distribution_rows()
    metrics = pd.read_csv(derived / "seed_metrics.csv")
    summary = json.loads((derived / "analysis_summary.json").read_text())
    def add_matched_panels(fig, axes):
        ax = axes[3, 0]
        for cohort in ["narrow", "broad"]:
            z = dist[(dist.variable == "distance") & (dist.cohort == cohort)]
            for _, points in z.groupby("seed"):
                ax.plot(points.normalized_value, 100 * points.cumulative_mass,
                        color=COLORS[cohort], alpha=.14, lw=.7)
            avg = z.groupby("normalized_value").cumulative_mass.mean()
            ax.plot(avg.index, 100 * avg.values, color=COLORS[cohort], lw=1.7, label=cohort.capitalize())
        ax.set(xlabel="Distance / matched mean", ylabel="Weighted cumulative mass (%)",
               xlim=(0,3.5), ylim=(0,101))
        ax.legend(loc="lower right",fontsize=6.2); ax.grid(alpha=.15)
        panel(ax, "g", "RF: concentration at matched centres")
        ax = axes[3, 1]
        for _, z in metrics.groupby("seed"):
            z = z.set_index("cohort")
            values = [z.loc[c, "actual_width10_50"] for c in ["narrow", "broad"]]
            ax.plot([0,1], values, color=".6", lw=.9, alpha=.7)
            for x, value, cohort in zip([0,1], values, ["narrow", "broad"]):
                if np.isfinite(value): ax.scatter(x, value, color=COLORS[cohort], s=20, zorder=3)
        means = metrics.groupby("cohort").actual_width10_50.mean()
        for x, c in enumerate(["narrow", "broad"]):
            ax.scatter(x, means[c], marker="D", s=34, c="black", zorder=4)
        result = summary["primary_paired_test"]
        if result is not None:
            note = (f"Broad − narrow: {result['mean_broad_minus_narrow']:.3f} windows"
                    f"\n95% CI [{result['ci95_low']:.3f}, {result['ci95_high']:.3f}]")
            ax.text(.04,.97,note,transform=ax.transAxes,ha="left",va="top",fontsize=6.2)
        ax.set_xticks([0,1],["Narrow","Broad"])
        ax.set(xlim=(-.4,1.4),ylim=(4.8,10.5),ylabel="10–50% rise width (windows)")
        ax.grid(axis="y",alpha=.15)
        panel(ax, "h", "RF: subsequent physical risk shape")
    build_fig1(output, postprocess=add_matched_panels, panel_order=panel_order)
    table(metrics, output, "Fig1_matched_formation_seed_metrics")
    table(pd.read_csv(DATA / "anchor_cohort_summary.csv"), output, "Fig1_matched_formation_anchor_summary")


def fmt(value, digits=3):
    return "--" if pd.isna(value) else f"{value:.{digits}f}"


def make_table(output, derived):
    anchors = pd.read_csv(DATA / "anchor_cohort_summary.csv")
    quality = {r["seed"]: r for r in json.loads((DATA / "anchor_matching_diagnostics.json").read_text())}
    metrics = pd.read_csv(derived / "seed_metrics.csv")
    summary = json.loads((derived / "analysis_summary.json").read_text())
    lines = [r"\begin{table}[!htbp]\centering",
             r"\caption{\textbf{Matched initial geometry and subsequent physical risk.} "
             r"A fixed four-class RF classifier follows the prescribed amplifier, phase-noise and AWGN schedule. "
             r"Five model seeds use the same 2,048 anchor waveforms. For each model, correctly classified anchors with positive projected local probe velocity form the eligible panel. "
             r"Two class-balanced weight vectors change the distance spread while matching the distance centre and local velocity summaries. "
             r"Weights and predictions are fixed using only the initial state and $\pm0.05$-window probes, before evaluating the physical path.}\label{tab:s48}",
             r"\textbf{a. Initial matching}\par\smallskip",
             r"\begin{tabular}{lrrrrrr}\toprule",
             r"Model seed & Eligible anchors & Common mean distance & Common median distance & Narrow distance s.d. & Broad distance s.d. & Velocity KS \\",
             r"\midrule"]
    for seed, frame in anchors.groupby("seed"):
        z = frame.set_index("cohort"); n, b = z.loc["narrow"], z.loc["broad"]
        lines.append(f"{seed} & {int(n.n_eligible)} & {n.distance_mean:.3f} & {n.distance_median:.3f} & "
                     f"{n.distance_sd:.3f} & {b.distance_sd:.3f} & {quality[seed]['velocity_ks']:.4f} " + r"\\")
    lines.extend([r"\bottomrule\end{tabular}",
                  r"\smallskip\par\raggedright Distances and projected velocities use the 48 standardized features. "
                  r"Each cohort gives each class mass $0.25$. The projected velocity mean and second moment are matched within five velocity bins per class. "
                  r"The KS statistic compares the weighted velocity distributions. Effective sample sizes are reported with the complete weights in Source Data.",
                  r"\end{table}\clearpage", r"\begin{table}[!htbp]\ContinuedFloat\centering",
                  r"\caption[]{\textbf{Matched initial geometry and subsequent physical risk (continued).} "
                  r"Actual instantaneous errors are evaluated at $t=0,0.1,\ldots,24$ using the original nonlinear signal transformations and frozen models. "
                  r"Predictions are the initial local approximation $\sum_i w_i\mathbf{1}\{d_i-v_i t\le0\}$.}",
                  r"\textbf{b. Arrival and transition width}\par\smallskip",
                  r"\begin{tabular}{llrrrrr}\toprule",
                  r"Model seed & Cohort & Predicted $t_{25}$ & Actual $t_{25}$ & Predicted width & Actual width & Curve MAE (pp) \\",
                  r"\midrule"])
    for _, r in metrics.sort_values(["seed", "cohort"], ascending=[True, False]).iterrows():
        lines.append(f"{int(r.seed)} & {r.cohort.capitalize()} & {fmt(r.predicted_t25)} & {fmt(r.actual_t25)} & "
                     f"{fmt(r.predicted_width10_50)} & {fmt(r.actual_width10_50)} & {fmt(r.risk_curve_mae * 100)} " + r"\\")
    lines.extend([r"\bottomrule\end{tabular}",
                  r"\smallskip\par\raggedright Width is $t_{50}-t_{10}$ in physical-schedule windows. "
                  r"Observed crossings use linear interpolation on the specified grid. A dash marks a threshold not reached by 24 windows. "
                  r"Curve MAE averages the absolute prediction error over the complete grid. "
                  r"The primary contrast is the paired broad-minus-narrow actual width across the five model seeds; "
                  r"arrival and curve-approximation analyses are secondary descriptions. The complete distance shapes and future nonlinear responses can differ between weighted cohorts.",
                  r"\end{table}"])
    path = output / "si/sections/tables/v15_tab48_matched_formation.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--derived-dir", type=Path)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    derived = args.derived_dir.resolve() if args.derived_dir else output / "data/v15/matched_formation"
    for part in ["figures", "tables"]: (output / part).mkdir(parents=True, exist_ok=True)
    make_figure(output, derived)
    make_main_figure(output, derived)
    make_table(output, derived)
    sources = {"Fig1": ["data/v15/matched_formation/protocol_freeze.json",
                        "data/v15/matched_formation/anchor_cohort_summary.csv",
                        "data/v15/matched_formation/seed_metrics.csv"],
               "Supplementary_Fig1": ["data/v15/matched_formation/protocol_freeze.json",
                                      "data/v15/matched_formation/anchor_cohort_summary.csv",
                                      "data/v15/matched_formation/risk_curves.csv",
                                      "data/v15/matched_formation/seed_metrics.csv"]}
    (output / "tables/v15_figure_provenance.json").write_text(json.dumps(sources, indent=2) + "\n")
    print("Built complete matched-formation figure and supplementary table.")


if __name__ == "__main__": main()
