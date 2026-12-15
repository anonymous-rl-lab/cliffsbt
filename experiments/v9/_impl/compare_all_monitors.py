#!/usr/bin/env python3
"""Summarize every recorded raw-softmax monitor without fitting a new rule.

The Gamma selector retains the two prespecified inputs and constants. Missing
method/environment cells remain missing; subset methods are paired to Gamma on
their observed subset only. Family intervals are descriptive, not population
transfer guarantees. No model fitting or outcome-driven policy selection occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from derive_v13_warning import corrected_source, bootstrap_fixed_missingness

INPUTS = [
    ("stage2_controlled_2x2_phcm_vs_tail.csv", "cell", "Controlled_2x2__"),
    ("stage2_rf_eulerian_warning.csv", "regime", "TorchSig_RF__"),
    ("stage2_avgfp_raw_softmax_regime_warning.csv", "benchmark", ""),
    ("stage2_blind_holdout_confirmation.csv", "environment", ""),
]
METHODS = [
    ("phcm_global", "Global PHCM", "1Scalar_Unstratified_OT_PHCM", 0.0),
    ("phcm_stratified", "Stratified PHCM", "1Scalar_Stratified_OT_PHCM", 0.0),
    ("q10_raw", "Raw Q10 motion", "1Scalar_L3_Q10Drop", 0.0),
    ("q10_normalized", "Normalized Q10 motion", "1Scalar_ScaleNorm_Q10Drop", 0.0),
    ("q15_class_normalized", "Class-normalized Q15 motion", "1Scalar_ClassStrat_ScaleNorm_Q15Drop", 0.0),
    ("atc_ne", "ATC-NE", "ATC_NE_Direct", 0.0),
    ("atc_mc", "ATC-MC", "ATC_MC_Direct", 0.0),
    ("doc", "DoC", "DoC_Direct", 0.0),
    ("fdp_ecusum", "FDP/e-CUSUM adaptation", "Amoukou_NeurIPS24_Faithful_FDP_eCUSUM", 0.0),
    ("bh_soft", "BH soft-betting adaptation", "Amoukou_Inspired_BH_Betting_Adaptation", 0.0),
    ("ons_proxy", "ONS proxy-loss adaptation", "Unlabeled_ProxyLoss_ONS_Adaptation", 0.0),
    ("ons_labels", "ONS with 15% target labels", "Labeled_Online_ONS_15pct_Query", 0.15),
]
ENV_LABELS = [
    ("D1", "Low jitter; symmetric shear", "Controlled"),
    ("D2", "Low jitter; single-class shear", "Controlled"),
    ("D3", "High jitter; symmetric shear", "Controlled"),
    ("D4", "High jitter; single-class shear", "Controlled"),
    ("D5", "RF homogeneous drift", "RF"),
    ("D6", "RF subpopulation shear", "RF"),
    ("D7", "RF selective PA + jitter", "RF"),
    ("D8", "avGFP uniform", "avGFP"),
    ("D9", "avGFP pocket + jitter", "avGFP"),
    ("H1", "cgreGFP uniform", "cgreGFP"),
    ("H2", "cgreGFP pocket + jitter", "cgreGFP"),
    ("H3", "AAV2 uniform", "AAV2"),
    ("H4", "AAV2 pocket + jitter", "AAV2"),
    ("H5", "RF AWGN rise", "RF"),
    ("H6", "RF phase + fading", "RF"),
    ("H7", "Vision spatial blur", "Vision"),
    ("H8", "Vision contrast + occlusion", "Vision"),
]
ALIASES = {
    "Scalar_1Ch_OT_PHCM": "1Scalar_Stratified_OT_PHCM",
    "Scalar_1Ch_Unstratified_OT_PHCM": "1Scalar_Unstratified_OT_PHCM",
    "Scalar_1Ch_ClassStrat_ScaleNorm_Q15Drop": "1Scalar_ClassStrat_ScaleNorm_Q15Drop",
    "Scalar_1Ch_ScaleNorm_Q10Drop": "1Scalar_ScaleNorm_Q10Drop",
    "Scalar_1Ch_L3_Q10Drop": "1Scalar_L3_Q10Drop",
    "Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation": "Amoukou_NeurIPS24_Faithful_FDP_eCUSUM",
}
METRICS = ["youden_J", "timely_rate", "fa_rate"]


def interval(x):
    a = np.asarray(x, dtype=float)
    assert len(a) >= 2 and np.isfinite(a).all()
    mean = float(a.mean())
    sd = float(a.std(ddof=1))
    half = float(t.ppf(0.975, len(a) - 1) * sd / np.sqrt(len(a)))
    return {"mean": mean, "sd": sd, "n": len(a),
            "ci95_low": mean - half, "ci95_high": mean + half}


def write_csv(frame, out, name):
    frame.to_csv(out / name, index=False, float_format="%.12g", lineterminator='\n')


def tex_escape(s):
    return str(s).replace("&", r"\&").replace("%", r"\%")


def write_tables(out, summary, contrasts, family, comparison_grid):
    full = summary[(summary.split == "held_out") & summary.complete_scope].copy()
    order = ["gamma_frozen", "phcm_global", "phcm_stratified", "q10_normalized",
             "q10_raw", "q15_class_normalized", "atc_ne", "doc", "fdp_ecusum"]
    full = full.set_index("method").loc[order].reset_index()
    cmap = contrasts.set_index("method")
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}",
        r"\begin{longtable}{p{49mm}rrrr}",
        r"\caption{Complete-coverage fixed monitors and the frozen two-monitor diagnostic. "
        r"All methods in panel a use zero target labels during deployment and cover the same eight held-out environments "
        r"with five model seeds per environment. In H5, two seeds have no realised confirmation controls; their recall is retained but false-alarm rate and $J$ are undefined. Means use three estimable H5 seeds and five in each other held-out environment (38/40 $J$ records). Each environment has equal weight. "
        r"The diagnostic selects stratified PHCM when $\max(\Gamma_{\rm int}/1.25,\Gamma_{\rm strat}/1.75)\ge1$ "
        r"and raw Q10 motion otherwise. Its constants and choice set are unchanged. "
        r"Warning thresholds use the environment-specific labelled calibration paths. "
        r"The last column is the diagnostic-minus-comparator difference with a descriptive 95\% Student interval "
        r"over four paired task-family means (AAV2, cgreGFP, RF and spatial vision; $df=3$). "
        r"These intervals do not establish population-wide transfer.}\label{tab:s36}\\",
        r"\toprule",
        r"\textbf{a.} Strategy & Mean $J$ & Timely & FA & $\Delta J$ [95\% interval]\\",
        r"\midrule\endfirsthead",
        r"\toprule Strategy & Mean $J$ & Timely & FA & $\Delta J$ [95\% interval]\\\midrule\endhead",
    ]
    for _, row in full.iterrows():
        if row.method == "gamma_frozen":
            delta = "---"
        else:
            c = cmap.loc[row.method]
            delta = f"{c.family_mean:+.3f} [{c.family_ci95_low:+.3f}, {c.family_ci95_high:+.3f}]"
        lines.append(f"{tex_escape(row.method_label)} & {row.mean_J:.3f} & {row.mean_timely:.3f} & {row.mean_FA:.3f} & {delta} " + r"\\")
    lines += [r"\bottomrule\end{longtable}}", ""]
    (out / "monitor_complete_comparisons.tex").write_text("\n".join(lines), encoding='utf-8', newline='\n')

    partial = summary[(summary.split == "held_out") & ~summary.complete_scope]
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}",
        r"\addtocounter{table}{-1}\renewcommand{\theHtable}{\arabic{table}b}",
        r"\begin{longtable}{p{45mm}rrrr}",
        r"\caption[]{Complete-coverage fixed monitors and the frozen two-monitor diagnostic (continued). "
        r"\textbf{b,} Methods available on only a subset of held-out environments. "
        r"The diagnostic is recomputed on exactly each comparator's recorded environment--seed subset. "
        r"Missing cells are not filled. ONS with queried labels has a 15\% deployment-label budget; "
        r"all other listed methods use none. These subset means cannot be ranked against eight-environment means.}\\",
        r"\toprule Method & Env. & Target labels & Mean $J$ & Matched diagnostic $J$\\\midrule\endfirsthead",
        r"\toprule Method & Env. & Target labels & Mean $J$ & Matched diagnostic $J$\\\midrule\endhead",
    ]
    for _, r in partial.iterrows():
        lines.append(f"{tex_escape(r.method_label)} & {r.n_environments:d}/8 & {100*r.deployment_label_fraction:.0f}\\% & {r.mean_J:.3f} & {r.matched_gamma_mean_J:.3f} " + r"\\")
    lines += [r"\bottomrule\end{longtable}}", ""]
    (out / "monitor_partial_comparisons.tex").write_text("\n".join(lines), encoding='utf-8', newline='\n')

    piv = comparison_grid.pivot(index="environment_id", columns="method", values="mean_J")
    important = ["phcm_global", "phcm_stratified", "q10_raw", "atc_ne", "atc_mc"]
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}",
        r"\addtocounter{table}{-1}\renewcommand{\theHtable}{\arabic{table}c}",
        r"\begin{longtable}{p{47mm}rrrrr}",
        r"\caption[]{Complete-coverage fixed monitors and the frozen two-monitor diagnostic (continued). "
        r"\textbf{c,} Selected mechanistically informative comparisons; entries average estimable $J$ seeds. The per-environment event, control and valid-seed denominators are in Table~\ref{tab:s16} and Source Data. "
        r"All 17 environments and every recorded method remain in the source table. "
        r"D1--D9 denote development and H1--H8 held-out environments, as in Supplementary Table~\ref{tab:s16}. "
        r"A dash denotes an unevaluated method--environment pair.}\\",
        r"\toprule Environment & Global PHCM & Strat. PHCM & Raw Q10 & ATC-NE & ATC-MC\\\midrule\endfirsthead",
        r"\toprule Environment & Global PHCM & Strat. PHCM & Raw Q10 & ATC-NE & ATC-MC\\\midrule\endhead",
    ]
    selected = ["D1", "D2", "D3", "D4", "D8", "D9", "H1", "H2", "H5", "H6", "H8"]
    labels = {a: b for a, b, c in ENV_LABELS}
    for eid in selected:
        entries = ["---" if pd.isna(piv.loc[eid, m]) else f"{piv.loc[eid,m]:.3f}" for m in important]
        lines.append(eid + ": " + labels[eid] + " & " + " & ".join(entries) + r"\\")
    lines += [r"\bottomrule\end{longtable}}", ""]
    (out / "monitor_mechanism_comparisons.tex").write_text("\n".join(lines), encoding='utf-8', newline='\n')


def make_figure(out, summary, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["phcm_global", "phcm_stratified", "q10_normalized", "q10_raw", "atc_ne", "doc"]
    data = contrasts.set_index("method").loc[labels].reset_index()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.8, 2.75))
    y = np.arange(len(data))
    m = data.family_mean.to_numpy()
    ax.errorbar(m, y, xerr=np.vstack([m-data.family_ci95_low, data.family_ci95_high-m]),
                fmt="o", color="#236BA6", ecolor="#607D8B", capsize=3, ms=5, lw=1.2)
    ax.axvline(0, color="#777777", lw=0.8)
    ax.set_yticks(y, data.method_label.tolist())
    ax.invert_yaxis()
    ax.set_xlabel("Frozen two-monitor rule minus fixed comparator (Youden's J)")
    ax.set_title("Eight held-out environments; four paired task families", loc="left", pad=9)
    ax.grid(axis="x", alpha=.18)
    fig.tight_layout()
    fig.savefig(out / "monitor_complete_contrasts.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "monitor_complete_contrasts.png", dpi=230, bbox_inches="tight")
    plt.close(fig)


def build(source_data, out):
    out.mkdir(parents=True, exist_ok=True)
    base = source_data / "data" / "v5"
    master = pd.read_csv(base / "stage2_pre_outcome_regime_master_summary.csv")
    master = master[~master.environment.str.contains("CURE")].reset_index(drop=True)
    assert len(master) == 17
    metadata = {}
    for (_, row), (eid, label, fam) in zip(master.iterrows(), ENV_LABELS):
        metadata[row.environment] = {
            "environment_id": eid, "environment_label": label, "task_family": fam,
            "split": "development" if eid.startswith("D") else "held_out",
        }
    methods = {key: (mid, label, labels) for mid, label, key, labels in METHODS}
    parts = []
    hashes = {}
    for filename, field, prefix in INPUTS:
        path = base / filename
        raw = corrected_source(filename, source_data)
        raw["environment"] = prefix + raw[field]
        raw["monitor_recorded"] = raw.monitor
        raw["monitor"] = raw.monitor.replace(ALIASES)
        raw["source_file"] = filename
        hashes["data/v5/" + filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert set(raw.environment).issubset(metadata)
        assert set(raw.monitor).issubset(methods)
        for col in ["environment_id", "environment_label", "task_family", "split"]:
            raw[col] = raw.environment.map(lambda s: metadata[s][col])
        raw["method"] = raw.monitor.map(lambda k: methods[k][0])
        raw["method_label"] = raw.monitor.map(lambda k: methods[k][1])
        raw["deployment_label_fraction"] = raw.monitor.map(lambda k: methods[k][2])
        parts.append(raw)
    raw = pd.concat(parts, ignore_index=True)
    assert len(raw) == 880
    assert not raw.duplicated(["environment", "seed", "method"]).any()
    assert np.allclose(raw.youden_J, raw.timely_rate - raw.fa_rate, atol=1e-10, equal_nan=True)
    assert raw.groupby(["environment", "method"]).size().eq(5).all()
    cols = ["environment_id", "environment", "environment_label", "split", "task_family", "seed",
            "method", "method_label", "deployment_label_fraction", "youden_J", "timely_rate", "fa_rate",
            "pre_gamma_int", "pre_gamma_strat", "pre_composite_idx", "monitor_recorded", "source_file",
            "n_event", "n_control", "n_valid", "denominator_evidence"]
    write_csv(raw[cols], out, "monitor_all_seed_records.csv")

    # Rectangular missingness-aware table: 17 environments x 12 methods.
    grid = []
    for environment, meta in metadata.items():
        for mid, label, key, budget in METHODS:
            g = raw[(raw.environment == environment) & (raw.method == mid)]
            row = {"environment": environment, **meta, "method": mid, "method_label": label,
                   "deployment_label_fraction": budget, "available": bool(len(g)), "n_seeds": len(g),
                   "n_event": int(g.n_event.sum()), "n_control": int(g.n_control.sum()),
                   "n_valid": int(g.youden_J.notna().sum())}
            for field, tag in [("youden_J", "J"), ("timely_rate", "timely"), ("fa_rate", "FA")]:
                row["mean_" + tag] = float(g[field].mean()) if len(g) else np.nan
                row["sd_" + tag] = float(g[field].std(ddof=1)) if len(g) else np.nan
            grid.append(row)
    grid = pd.DataFrame(grid)
    assert len(grid) == 204 and grid.available.sum() == 176
    write_csv(grid, out, "monitor_environment_summary.csv")

    # The diagnostic is applied only to the already fixed holdout choice set.
    h = raw[raw.split == "held_out"].copy()
    a = h[h.method == "phcm_stratified"].set_index(["environment", "seed"])
    b = h[h.method == "q10_raw"].set_index(["environment", "seed"]).reindex(a.index)
    gamma = a[["environment_id", "environment_label", "split", "task_family", "pre_gamma_int",
               "pre_gamma_strat", "pre_composite_idx", "n_event", "n_control", "n_valid"]].copy()
    gamma["gamma_recomputed"] = np.maximum(gamma.pre_gamma_int / 1.25, gamma.pre_gamma_strat / 1.75)
    branch = gamma.gamma_recomputed.ge(1)
    assert np.array_equal(branch, gamma.pre_composite_idx.ge(1))
    gamma["selected_method"] = np.where(branch, "phcm_stratified", "q10_raw")
    for field in METRICS:
        gamma[field] = np.where(branch, a[field], b[field])
    gamma["method"] = "gamma_frozen"
    gamma["method_label"] = "Frozen two-monitor diagnostic"
    gamma["deployment_label_fraction"] = 0.0
    gamma = gamma.reset_index()
    write_csv(gamma, out, "monitor_gamma_seed_records.csv")
    assert len(gamma) == 40
    # Match existing replay exactly; this is an unchanged policy, not re-optimization.
    old_path = source_data / "data/v7/gamma_selection_seed_rows.csv"
    if old_path.exists():
        old = pd.read_csv(old_path).set_index(["environment", "seed"])
        new = gamma.set_index(["environment", "seed"]).reindex(old.index)
        valid = new.youden_J.notna()
        assert np.allclose(old.loc[valid, 'Gamma_choice_J'], new.loc[valid, 'youden_J'], atol=1e-10)

    joined = h.merge(gamma[["environment", "seed", "youden_J", "timely_rate", "fa_rate"]],
                     on=["environment", "seed"], suffixes=("", "_gamma"), validate="many_to_one")
    joined["delta_J_gamma_minus_method"] = joined.youden_J_gamma - joined.youden_J
    write_csv(joined[["environment_id", "environment", "task_family", "seed", "method", "method_label",
                      "deployment_label_fraction", "youden_J", "youden_J_gamma", "delta_J_gamma_minus_method"]],
              out, "monitor_holdout_paired_rows.csv")

    summary = []
    family = []
    for split, scope_size in [("development", 9), ("held_out", 8), ("all_17", 17)]:
        scope = raw if split == "all_17" else raw[raw.split == split]
        if split == "held_out":
            scope = pd.concat([scope, gamma], ignore_index=True)
        for mid, g in scope.groupby("method", sort=False):
            nenv = int(g.environment.nunique())
            row = {"split": split, "method": mid, "method_label": g.method_label.iloc[0],
                   "deployment_label_fraction": float(g.deployment_label_fraction.iloc[0]),
                   "n_environments": nenv, "scope_environments": scope_size,
                   "complete_scope": nenv == scope_size, "n_seed_environment_rows": len(g),
                   "n_valid_J": int(g.youden_J.notna().sum()),
                   "n_task_families": int(g.task_family.nunique()),
                   "environment_ids": ";".join(sorted(g.environment_id.unique()))}
            # Mean over environments; five seeds per recorded pair.
            e = g.groupby("environment")[METRICS].mean()
            row.update(mean_J=float(e.youden_J.mean()), mean_timely=float(e.timely_rate.mean()), mean_FA=float(e.fa_rate.mean()))
            row["matched_gamma_mean_J"] = np.nan
            row["matched_delta_J"] = np.nan
            if split == "held_out":
                if mid == "gamma_frozen":
                    row["matched_gamma_mean_J"] = row["mean_J"]
                    row["matched_delta_J"] = 0.0
                else:
                    j = joined[joined.method == mid]
                    row["matched_gamma_mean_J"] = float(j.groupby("environment").youden_J_gamma.mean().mean())
                    row["matched_delta_J"] = float(j.groupby("environment").delta_J_gamma_minus_method.mean().mean())
                for fam, fg in g.groupby("task_family"):
                    e = fg.groupby("environment")[METRICS].mean()
                    family.append({"method": mid, "method_label": g.method_label.iloc[0], "task_family": fam,
                                   "n_environments": fg.environment.nunique(), "n_seed_environment_rows": len(fg),
                                   "mean_J": e.youden_J.mean(), "mean_timely": e.timely_rate.mean(), "mean_FA": e.fa_rate.mean()})
            summary.append(row)
    summary = pd.DataFrame(summary)
    family = pd.DataFrame(family)
    write_csv(summary, out, "monitor_scope_summary.csv")
    write_csv(family, out, "monitor_holdout_family_summary.csv")

    # Every fully covered fixed rule is kept, not only the weaker two comparators.
    complete = summary[(summary.split == "held_out") & summary.complete_scope & (summary.method != "gamma_frozen")]
    contrasts = []
    family_differences = []
    rng = np.random.default_rng(20261214)
    for mid in complete.method:
        j = joined[joined.method == mid]
        values = j.groupby(["task_family", "environment"]).delta_J_gamma_minus_method.mean().groupby("task_family").mean()
        assert len(j) == 40 and len(values) == 4
        row = {"method": mid, "method_label": j.method_label.iloc[0], "n_environments": 8,
               "n_seed_environment_pairs": 40, "n_valid_pairs": int(j.delta_J_gamma_minus_method.notna().sum()), "n_task_families": 4,
               **{"family_"+k: v for k, v in interval(values).items()}}
        # Conditional resampling keeps both environments paired within each family.
        boot = bootstrap_fixed_missingness(j, ['delta_J_gamma_minus_method'], rng)[:,0]
        for fam, fg in j.groupby("task_family"):
            u = fg.groupby("environment").delta_J_gamma_minus_method.mean().to_numpy()
            assert len(u) == 2
            family_differences.append({"method": mid, "method_label": j.method_label.iloc[0],
                                       "task_family": fam, "gamma_minus_comparator_J": float(u.mean())})
        row["fixed_environment_seed_bootstrap_low"], row["fixed_environment_seed_bootstrap_high"] = map(float, np.quantile(boot, [0.025, 0.975]))
        contrasts.append(row)
    contrasts = pd.DataFrame(contrasts)
    assert len(contrasts) == 8
    write_csv(contrasts, out, "monitor_complete_family_contrasts.csv")
    write_csv(pd.DataFrame(family_differences), out, "monitor_complete_family_differences.csv")

    ranks = grid[grid.available].copy()
    ranks["within_environment_J_rank"] = ranks.groupby("environment").mean_J.rank(ascending=False, method="min")
    write_csv(ranks, out, "monitor_within_environment_rankings.csv")
    write_tables(out, summary, contrasts, family, grid)
    make_figure(out, summary, contrasts)
    meta = {
        "analysis": "Complete recorded-monitor comparison; unchanged frozen two-monitor replay",
        "inputs_sha256": hashes,
        "raw_rows": len(raw), "environments": 17, "fixed_methods": len(METHODS),
        "method_environment_pairs_available": int(grid.available.sum()),
        "method_environment_pairs_unevaluated": int((~grid.available).sum()),
        "fixed_methods_covering_all_eight_holdouts": complete.method.tolist(),
        "rule": "Stratified PHCM if max(gamma_int/1.25,gamma_strat/1.75)>=1; raw Q10 otherwise",
        "unchanged_rule_verified_on_estimable_v7_rows": bool(old_path.exists()),
        "calibration": "Each warning operating threshold uses labelled environment-specific calibration cliff/control paths; diagnostic uses calibration probabilities, not confirmation outcomes.",
        "uncertainty": "Four equal-environment paired task-family means, Student t, df=3. Conditional bootstrap resamples seed clusters within each observed estimability pattern, keeping paired environments together where observed and equal environment weights.",
        "multiplicity": "All eight complete-coverage contrasts are reported; no new confirmatory p/q claims. This is secondary analysis of existing results.",
        "missingness": "Absent event/control denominators yield NaN rates and NaN J, without discarding available recall. Environment J means use only estimable seeds; equal environment weights remain. Unevaluated method cells remain missing. Counts and denominator evidence are exported for every seed and environment.",
        "label_budget": "ONS with queried labels obtains 15% of target labels each window; all other methods use zero deployment target labels. Source and calibration labels are described separately.",
        "method_names": "Internal historical source keys are mapped to public adaptation names; no published guarantee is attributed to task adaptations.",
        "outputs": sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "monitor_comparison_manifest.json"),
    }
    (out / "monitor_comparison_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding='utf-8', newline='\n')
    print(summary[summary.split == "held_out"][["method_label", "n_environments", "mean_J", "matched_gamma_mean_J"]].to_string(index=False))
    print(contrasts[["method_label", "family_mean", "family_ci95_low", "family_ci95_high"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True, help="Source_Data root containing data/v5")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.source_data.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
