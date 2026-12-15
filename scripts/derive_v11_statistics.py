#!/usr/bin/env python3
"""Derive seed-level statistics for Generalization Cliffs from supplied records.

No model training is performed.  Rotations and query-budget conditions are
averaged within a seed before paired comparisons.  The budget-by-support
interactions are secondary, post hoc analyses of the fixed-total HIS7 records.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from derive_v13_warning import corrected_calibration

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "v10"
HIS_POLICIES = ["Global_Count_Blind", "Global_Count_CellUnif", "Local_Support_Oracle", "Local_Support_UnsupK5"]
RF_POLICIES = ["Global_Count_Gate", "Local_Support_Oracle", "Local_Support_Unsup50"]
RF_CONFIRM_POLICIES = ["Support_only", "Unsup_KMeans66_Support_only", "Unsup_Waveform50_Support_only", "Full", "Binary_empty", "TypiClust_shared", "Fixed_mix"]
OUTPUT_FILES = [
    "rf_fixed192_seed_means.csv", "rf_fixed192_contrasts.csv", "rf_fixed192_budget_contrasts.csv",
    "rf_confirmation_seed_means.csv", "rf_confirmation_summary.csv", "rf_confirmation_contrasts.csv",
    "his7_protocol_definitions.csv", "his7_fixed_total_seed_means.csv", "his7_fixed_total_summary.csv",
    "his7_fixed_total_contrasts.csv", "his7_budget_interactions.csv",
    "closed_loop_summary.csv", "closed_loop_contrasts.csv", "closed_loop_trajectories.csv",
    "holdout_calibration_environment_means.csv", "holdout_calibration_summary.csv",
    "holdout_calibration_family_contrasts.csv", "holdout_calibration_route_seed_rows.csv", "cohort_transition_summary.csv", "derived_summary.json",
]


def paired_summary(values) -> dict:
    """Two-sided one-sample t interval/test on paired seed-level differences."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("At least two finite paired differences are required")
    n = len(a)
    mean, sd = float(a.mean()), float(a.std(ddof=1))
    radius = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    is_identity = bool(np.max(np.abs(a)) < 1e-12)
    p = 1.0 if is_identity else float(stats.ttest_1samp(a, 0.0).pvalue)
    return {
        "n_units": n, "mean_gain_pp": mean, "sd_gain_pp": sd,
        "ci95_low": mean - radius, "ci95_high": mean + radius,
        "nominal_p": p, "wins": int((a > 1e-10).sum()),
        "ties": int((np.abs(a) <= 1e-10).sum()), "losses": int((a < -1e-10).sum()),
        "identity": is_identity,
    }


def _literal_with_repetition(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _literal_with_repetition(node.left) * _literal_with_repetition(node.right)
    if isinstance(node, ast.List):
        return [_literal_with_repetition(x) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_literal_with_repetition(x) for x in node.elts)
    return ast.literal_eval(node)


def his7_design() -> pd.DataFrame:
    """Read fixed-total allocations from their training entry point, without executing it."""
    tree = ast.parse((REPO / "scripts/run_v10_upgrades.py").read_text())
    fun = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_his7_spatial_mechanism")
    assign = next(n for n in fun.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "protocols" for t in n.targets))
    rows = []
    for protocol, total, configs in _literal_with_repetition(assign.value):
        for order, (label, minimum, empty, allocation) in enumerate(configs):
            counts = [sum(x) for x in allocation]
            if sum(counts) != total or any(pos != neg for pos, neg in allocation):
                raise ValueError("HIS7 allocation no longer has the stated fixed total and class balance")
            rows.append(dict(protocol=protocol, n_total_initial=total, config_label=label,
                             config_order=order, n_empty_blocks=empty, min_block_labels=minimum,
                             allocation="(" + ",".join(map(str, counts)) + ")"))
    return pd.DataFrame(rows)


def derive(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_files = []

    def read(name):
        p = DATA / name
        source_files.append(p)
        return pd.read_csv(p)

    def save(frame, filename):
        frame.to_csv(output_dir / filename, index=False, float_format="%.12g")

    rf = read("v10_iso192_spatial_support_mechanism_rows.csv")
    if len(rf) != 240 or rf.duplicated(["seed", "n_low", "budget", "policy"]).any():
        raise ValueError("Unexpected RF fixed-192 design")
    rkeys = ["seed", "n_low", "n_high", "config_label", "policy"]
    rseed = rf.groupby(rkeys, as_index=False, sort=True)[["test_err_pct", "g_shear", "low_station_query_share_pct"]].mean()
    save(rseed, "rf_fixed192_seed_means.csv")
    rcontrasts = []
    for nl in sorted(rf.n_low.unique()):
        sub = rseed[rseed.n_low == nl].pivot(index="seed", columns="policy", values="test_err_pct")
        for target in RF_POLICIES[1:]:
            rcontrasts.append(dict(n_low=int(nl), n_high=24-int(nl), config_label=f"({nl}, {24-nl})",
                                   comparator=RF_POLICIES[0], target=target,
                                   comparator_mean=float(sub[RF_POLICIES[0]].mean()), comparator_sd=float(sub[RF_POLICIES[0]].std(ddof=1)),
                                   target_mean=float(sub[target].mean()), target_sd=float(sub[target].std(ddof=1)),
                                   **paired_summary(sub[RF_POLICIES[0]] - sub[target])))
    rcontrasts = pd.DataFrame(rcontrasts)
    save(rcontrasts, "rf_fixed192_contrasts.csv")
    budget_contrasts = []
    for budget in sorted(rf.budget.unique()):
        sub = rf[(rf.n_low == 0) & (rf.budget == budget)].pivot(index="seed", columns="policy", values="test_err_pct")
        for target in RF_POLICIES[1:]:
            budget_contrasts.append(dict(budget=int(budget), target=target, comparator=RF_POLICIES[0],
                                        **paired_summary(sub[RF_POLICIES[0]] - sub[target])))
    save(pd.DataFrame(budget_contrasts), "rf_fixed192_budget_contrasts.csv")

    rf_confirm = read("v10_rf_unsupervised_cells_all_rows.csv")
    rcs = rf_confirm.groupby(["seed", "policy"], as_index=False)["test_err_pct"].mean()
    save(rcs, "rf_confirmation_seed_means.csv")
    rcp = rcs.pivot(index="seed", columns="policy", values="test_err_pct")
    rcsummary = []
    for policy in RF_CONFIRM_POLICIES:
        ari = rf_confirm.loc[rf_confirm.policy == policy, "unsup_ari"].dropna()
        rcsummary.append(dict(policy=policy, n_seeds=len(rcp), mean_error_pct=float(rcp[policy].mean()),
                              sd_error_pct=float(rcp[policy].std(ddof=1)),
                              ari_mean=float(ari.mean()) if len(ari) else np.nan))
    save(pd.DataFrame(rcsummary), "rf_confirmation_summary.csv")
    rccontrasts = []
    for comparator in ["Fixed_mix", "TypiClust_shared"]:
        for target in RF_CONFIRM_POLICIES[:3]:
            rccontrasts.append(dict(comparator=comparator, target=target,
                                    **paired_summary(rcp[comparator] - rcp[target])))
    save(pd.DataFrame(rccontrasts), "rf_confirmation_contrasts.csv")

    his = read("v10_1_his7_fixed_total_spatial_support_rows.csv")
    design = his7_design()
    save(design, "his7_protocol_definitions.csv")
    hkeys = ["protocol", "config_label", "seed", "policy"]
    if len(his) != 2000 or his.duplicated(hkeys + ["rotation"]).any() or not his.groupby(hkeys).size().eq(5).all():
        raise ValueError("Expected 2,000 HIS7 rows and five rotations for each seed, configuration and policy")
    hseed = his.groupby(hkeys, as_index=False, sort=False)[["test_err_pct", "top80_functional_hits", "g_shear"]].mean()
    hseed = hseed.merge(design, on=["protocol", "config_label"], how="left", validate="many_to_one")
    save(hseed, "his7_fixed_total_seed_means.csv")
    hsum, hcontrasts = [], []
    for conf in design.itertuples():
        sub = hseed[(hseed.protocol == conf.protocol) & (hseed.config_label == conf.config_label)]
        piv = sub.pivot(index="seed", columns="policy", values="test_err_pct")
        if len(piv) != 10 or piv.isna().any().any():
            raise ValueError("Each HIS7 comparison requires all ten matched seeds")
        for policy in HIS_POLICIES:
            hsum.append(dict(protocol=conf.protocol, config_label=conf.config_label, config_order=conf.config_order,
                             n_empty_blocks=conf.n_empty_blocks, policy=policy, n_seeds=len(piv),
                             mean_error_pct=float(piv[policy].mean()), sd_error_pct=float(piv[policy].std(ddof=1)),
                             mean_top80_hits=float(sub[sub.policy == policy].top80_functional_hits.mean())))
        for comparator in HIS_POLICIES[:2]:
            for target in HIS_POLICIES[2:]:
                hcontrasts.append(dict(protocol=conf.protocol, config_label=conf.config_label, config_order=conf.config_order,
                                       n_empty_blocks=conf.n_empty_blocks, comparator=comparator, target=target,
                                       comparator_mean=float(piv[comparator].mean()), target_mean=float(piv[target].mean()),
                                       **paired_summary(piv[comparator] - piv[target])))
    hsum, hcontrasts = pd.DataFrame(hsum), pd.DataFrame(hcontrasts)
    save(hsum, "his7_fixed_total_summary.csv")
    save(hcontrasts, "his7_fixed_total_contrasts.csv")
    interactions = []
    for empty in [4, 3, 2]:
        gain = {}
        for protocol in ["Iso300", "Iso500"]:
            sub = hseed[(hseed.protocol == protocol) & (hseed.n_empty_blocks == empty)]
            piv = sub.pivot(index="seed", columns="policy", values="test_err_pct")
            gain[protocol] = piv.Global_Count_CellUnif - piv.Local_Support_Oracle
        interactions.append(dict(n_empty_blocks=empty, gain_iso300_pp=float(gain["Iso300"].mean()),
                                 gain_iso500_pp=float(gain["Iso500"].mean()), analysis="post_hoc_paired_budget_interaction",
                                 **paired_summary(gain["Iso500"] - gain["Iso300"])))
    interactions = pd.DataFrame(interactions)
    save(interactions, "his7_budget_interactions.csv")

    closed = read("v10_closed_loop_phcm_acquisition_rows.csv")
    if closed.duplicated(["seed", "policy"]).any():
        raise ValueError("Closed-loop rows must be unique at seed-policy level")
    closed_summary, trajectories = [], []
    for policy, sub in closed.groupby("policy", sort=False):
        paths = np.stack(sub.trajectory_json.map(json.loads).to_list())
        if paths.shape != (5, 20):
            raise ValueError("Expected five 20-window paths per closed-loop policy")
        # Source trajectory_json is rounded to three decimal places.  Validate its
        # index convention, but use unrounded supplied scalar summaries for inference.
        if not np.allclose(paths[:, 5:20].mean(1), sub.mission_mean_err_w5_19_pct, atol=0.00051):
            raise ValueError("Closed-loop mission metric does not match one-based windows 6--20")
        closed_summary.append(dict(policy=policy, n_seeds=len(sub),
            mean_error_w6_20_pct=float(sub.mission_mean_err_w5_19_pct.mean()),
            sd_error_w6_20_pct=float(sub.mission_mean_err_w5_19_pct.std(ddof=1)),
            mean_error_w11_20_pct=float(sub.cliff_phase_err_w10_19_pct.mean()),
            mean_individual_peak_pct=float(sub.peak_err_pct.mean()),
            n_seeds_above_20pct=int(sub.cliff_breached_20pct.sum()),
            mean_alarm_lead_windows=float(sub.phcm_lead_windows.mean()),
            calm_false_alarm_count=int(sub.calm_false_alarm.sum())))
        for window in range(20):
            trajectories.append(dict(policy=policy, window=window+1,
                                     mean_error_pct=float(paths[:, window].mean()),
                                     sd_error_pct=float(paths[:, window].std(ddof=1))))
    save(pd.DataFrame(closed_summary), "closed_loop_summary.csv")
    save(pd.DataFrame(trajectories), "closed_loop_trajectories.csv")
    cpiv = closed.pivot(index="seed", columns="policy", values="mission_mean_err_w5_19_pct")
    cc = []
    for target in ["PHCM_Triggered__Unsup50_Support_Only", "PHCM_Triggered__Oracle_Support_Only"]:
        for comparator in [p for p in cpiv.columns if p not in ["PHCM_Triggered__Unsup50_Support_Only", "PHCM_Triggered__Oracle_Support_Only"]]:
            cc.append(dict(comparator=comparator, target=target, endpoint="mean_error_windows_6_to_20", **paired_summary(cpiv[comparator]-cpiv[target])))
    save(pd.DataFrame(cc), "closed_loop_contrasts.csv")

    read("v10_holdout8_zero_cliff_and_supervised_cal_rows.csv")  # Retain source hash.
    holdout = corrected_calibration(REPO)
    hi = ["task_family", "environment", "seed"]
    env_rows, route_rows = [], []
    strategy_columns = ["Frozen_route", "Global_branch_variant", "Global_PHCM", "Stratified_PHCM", "Q10", "ATC_NE"]
    for calibration, metric, gamma_col in [
        ("labelled_paths", "cnf_J_labelled", "gamma_comp_all"),
        ("control_only", "cnf_J_zero_cliff", "gamma_comp_ctrl_only"),
    ]:
        piv = holdout.pivot(index=hi, columns="monitor", values=metric)
        assert holdout.groupby(hi)[gamma_col].nunique().eq(1).all()
        gamma = holdout.groupby(hi)[gamma_col].first().reindex(piv.index)
        raw = pd.DataFrame({
            "Frozen_route": np.where(gamma >= 1.0, piv["1Scalar_Stratified_OT_PHCM"], piv["1Scalar_L3_Q10Drop"]),
            "Global_branch_variant": np.where(gamma >= 1.0, piv["1Scalar_Unstratified_OT_PHCM"], piv["1Scalar_L3_Q10Drop"]),
            "Global_PHCM": piv["1Scalar_Unstratified_OT_PHCM"],
            "Stratified_PHCM": piv["1Scalar_Stratified_OT_PHCM"],
            "Q10": piv["1Scalar_L3_Q10Drop"],
            "ATC_NE": piv["ATC_NE_Direct"],
        }, index=piv.index)
        raw["gamma_field"] = gamma_col
        raw["gamma_value"] = gamma
        raw["selected_frozen_monitor"] = np.where(gamma >= 1.0, "1Scalar_Stratified_OT_PHCM", "1Scalar_L3_Q10Drop")
        raw["selected_global_variant_monitor"] = np.where(gamma >= 1.0, "1Scalar_Unstratified_OT_PHCM", "1Scalar_L3_Q10Drop")
        den = holdout.groupby(hi)[["n_event", "n_control", "n_valid"]].first().reindex(raw.index)
        raw = raw.join(den)
        raw["calibration"] = calibration
        route_rows.append(raw.reset_index())
        for (family, env_name), group in raw.groupby(["task_family", "environment"]):
            means = group[strategy_columns].mean().to_dict()
            env_rows.append(dict(calibration=calibration, task_family=family, environment=env_name,
                n_seeds=len(group), n_event=int(group.n_event.sum()), n_control=int(group.n_control.sum()),
                n_valid=int(group.n_valid.sum()), **means))
    env = pd.DataFrame(env_rows)
    save(pd.concat(route_rows, ignore_index=True), "holdout_calibration_route_seed_rows.csv")
    save(env, "holdout_calibration_environment_means.csv")
    calsummary = env.groupby("calibration")[strategy_columns].mean().reset_index().melt(id_vars="calibration", var_name="method", value_name="mean_youden_J")
    save(calsummary, "holdout_calibration_summary.csv")
    famcontrasts = []
    for calibration, sub in env.groupby("calibration", sort=False):
        fam = sub.groupby("task_family")[strategy_columns].mean()
        for comparator in ["Q10", "Global_PHCM", "Stratified_PHCM"]:
            diff = fam.Frozen_route - fam[comparator]
            sm = paired_summary(diff)
            # These values are Youden J differences, not percentage points.
            sm = {k.replace("_gain_pp", "_difference_J"): v for k, v in sm.items()}
            famcontrasts.append(dict(calibration=calibration, comparator=comparator, target="Frozen_route", unit="task_family", **sm))
    save(pd.DataFrame(famcontrasts), "holdout_calibration_family_contrasts.csv")

    cohort = read("v10_prop_s1_5_five_term_decomposition.csv")
    save(cohort.groupby("regime", as_index=False).mean(numeric_only=True).drop(columns="seed"), "cohort_transition_summary.csv")
    hashes = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    summary = {
        "title": "Generalization Cliffs", "version": "v11",
        "source_sha256": hashes,
        "outputs": OUTPUT_FILES,
        "inferential_units": {
            "RF_fixed_192": "5 training seeds; average four query budgets within each seed",
            "RF_confirmation": "5 training seeds; average 20 support-budget design cells within each seed",
            "HIS7_fixed_total": "10 training seeds; average all five cyclic block rotations within each seed",
            "closed_loop": "5 training seeds; mean error over one-based deployment windows 6--20",
            "holdout_calibration": "4 task-family means; two equally weighted environments per family; J uses three valid H5 seeds and five per other held-out environment",
        },
        "intervals": "Two-sided 95% Student t intervals on paired differences, with n-1 degrees of freedom",
        "testing": "New fixed-total contrasts and budget interactions report nominal two-sided p values; budget interactions are post hoc secondary analyses",
        "uniform_identity": "Known-cell local support and the uniform-count policy are identical at uniform occupancy; this is a policy identity, not an independent efficacy test",
        "partition_scope": {
            "RF_66D": "48 waveform features, 16 station one-hot features, two operating coordinates",
            "RF_50D": "48 waveform features plus two operating coordinates; station one-hot features masked for partitioning only",
            "HIS7_K5": "Clustered block-encoded descriptors plus model features; not a zero-block-metadata test",
        },
        "closed_loop_trajectory_precision": "Trajectory JSON is rounded to 0.001 percentage points; unrounded supplied scalar means drive inference",
        "warning_calibration_scope": "Retained v10 control-only metrics and gamma_comp_ctrl_only are reanalysed. All labelled recall/FPR values match v5. Denominator transfer is conditional on the stated shared-confirmation-pool design; original control-only path identities are unavailable to verify that alignment independently. No control-only training/calibration rerun is claimed.",
        "cohort_diagnostics": "Supplied cohort-transition summary terms are diagnostic summaries, not causal contributions or an independent validation of latent paired-panel assumptions",
        "key_results": {
            "RF_half_empty": rcontrasts[(rcontrasts.n_low == 0) & (rcontrasts.target == "Local_Support_Oracle")].iloc[0].to_dict(),
            "HIS7_Iso500_two_empty": hcontrasts[(hcontrasts.protocol == "Iso500") & (hcontrasts.n_empty_blocks == 2) & (hcontrasts.comparator == "Global_Count_CellUnif") & (hcontrasts.target == "Local_Support_Oracle")].iloc[0].to_dict(),
            "HIS7_two_empty_budget_interaction": interactions[interactions.n_empty_blocks == 2].iloc[0].to_dict(),
        },
    }
    (output_dir / "derived_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO / "data/v11", help="Directory receiving derived CSV and JSON files")
    args = parser.parse_args(argv)
    summary = derive(args.output_dir.expanduser().resolve())
    print(f"Derived {len(summary['outputs'])} v11 statistics files in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
