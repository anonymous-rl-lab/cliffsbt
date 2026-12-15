#!/usr/bin/env python3
"""Derive baseline-to-update gains and repair timing from retained v10 records.

This entry performs no training. HIS7 has ten paired seed units after averaging
five rotations. The RF B=32 comparison has five paired seeds. Closed-loop window
counts are descriptive; its uncertainty is computed from five supplied scalar
mission-error differences, not from the 75 correlated seed-window observations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = {
    "his7": "data/v10/v10_1_his7_fixed_total_spatial_support_rows.csv",
    "rf192": "data/v10/v10_iso192_spatial_support_mechanism_rows.csv",
    "closedloop": "data/v10/v10_closed_loop_phcm_acquisition_rows.csv",
    "his7_protocol": "scripts/run_v10_upgrades.py",
}
HIS_POLICIES = {
    "Global_Count_Blind": "pooled_count",
    "Global_Count_CellUnif": "uniform_prior",
    "Local_Support_Oracle": "local_support",
    "Local_Support_UnsupK5": "block_feature_k5",
}
RF_POLICIES = {
    "Global_Count_Gate": "count",
    "Local_Support_Oracle": "known_cell",
    "Local_Support_Unsup50": "masked_partition",
}
PHCM_POLICY = "PHCM_Triggered__Unsup50_Support_Only"
REACTIVE_POLICY = "Reactive_PostCliff_Trigger__Unsup50_Support"
OUTPUT_FILES = [
    "his7_two_empty_net_gain_seed_means.csv",
    "his7_two_empty_net_gain_summary.csv",
    "his7_two_empty_net_gain_paired_changes.csv",
    "his7_two_empty_net_gain_contrasts.csv",
    "rf192_b32_half_empty_policy_seed_rows.csv",
    "rf192_b32_half_empty_policy_summary.csv",
    "rf192_b32_half_empty_paired_changes.csv",
    "rf192_b32_half_empty_contrasts.csv",
    "closedloop_timing_seed_pairs.csv",
    "closedloop_mission_window_differences.csv",
    "closedloop_window_difference_summary.csv",
    "closedloop_timing_summary.csv",
    "source_provenance.csv",
    "derived_summary.json",
]


def paired_summary(values) -> dict:
    """Nominal two-sided t interval/test for a vector of paired seed differences."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Expected at least two finite paired seed differences")
    n = len(a)
    mean, sd = float(a.mean()), float(a.std(ddof=1))
    radius = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    identity = bool(np.max(np.abs(a)) <= 1e-12)
    p = 1.0 if identity else (0.0 if sd == 0 else float(stats.ttest_1samp(a, 0).pvalue))
    return {
        "n_seeds": n, "mean_pp": mean, "sd_pp": sd,
        "ci95_low": mean - radius, "ci95_high": mean + radius,
        "nominal_two_sided_p": p,
        "positive_seeds": int((a > 1e-12).sum()),
        "negative_seeds": int((a < -1e-12).sum()),
        "zero_seeds": int((np.abs(a) <= 1e-12).sum()),
    }


def _write(frame: pd.DataFrame, output: Path, name: str) -> None:
    frame.to_csv(output / name, index=False, lineterminator="\n")


def _policy_summary(group: pd.DataFrame) -> dict:
    gain = paired_summary(group.net_gain_pp)
    return {
        "n_seeds": gain["n_seeds"],
        "baseline_mean_pct": float(group.base_err_pct.mean()),
        "baseline_sd_pct": float(group.base_err_pct.std(ddof=1)),
        "after_mean_pct": float(group.test_err_pct.mean()),
        "after_sd_pct": float(group.test_err_pct.std(ddof=1)),
        **{f"net_gain_{key}": value for key, value in gain.items() if key != "n_seeds"},
    }


def derive_his7(raw: pd.DataFrame, output: Path) -> dict:
    h = raw.loc[raw.n_empty_blocks == 2].copy()
    keys = ["protocol", "seed", "rotation", "policy"]
    if h.duplicated(keys).any():
        raise ValueError("HIS7 rows must be unique within protocol, seed, rotation and policy")
    if set(h.policy) != set(HIS_POLICIES) or set(h.protocol) != {"Iso300", "Iso500"}:
        raise ValueError("HIS7 requires both initial totals and all four policies")
    rotation_sets = h.groupby(["protocol", "seed", "policy"]).rotation.agg(set)
    if not all(values == set(range(5)) for values in rotation_sets):
        raise ValueError("HIS7 requires all five rotations in every seed and policy")
    seed_sets = h.groupby(["protocol", "policy"]).seed.agg(set).tolist()
    if any(len(values) != 10 or values != seed_sets[0] for values in seed_sets):
        raise ValueError("HIS7 requires the same ten seeds for every paired condition")
    baseline_spread = h.groupby(["protocol", "seed", "rotation"]).base_err_pct.agg(
        lambda x: float(x.max() - x.min()))
    if (baseline_spread > 1e-12).any():
        raise ValueError("Policies must share their within-rotation pre-acquisition baseline")
    if not ((h.protocol == "Iso300") == (h.n_total_initial == 300)).all() or not (
        h.n_total_initial.isin([300, 500]).all()
    ):
        raise ValueError("HIS7 protocol and initial-label total disagree")

    seed = h.groupby(["protocol", "n_total_initial", "seed", "policy"], as_index=False).agg(
        n_rotations=("rotation", "nunique"), base_err_pct=("base_err_pct", "mean"),
        test_err_pct=("test_err_pct", "mean"), g_shear=("g_shear", "mean"))
    seed["net_gain_pp"] = seed.base_err_pct - seed.test_err_pct
    _write(seed, output, "his7_two_empty_net_gain_seed_means.csv")
    summaries = []
    for (protocol, total, policy), group in seed.groupby(["protocol", "n_total_initial", "policy"]):
        summaries.append({"protocol": protocol, "n_total_initial": int(total), "policy": policy,
                          "rotations_per_seed": 5, **_policy_summary(group)})
    _write(pd.DataFrame(summaries), output, "his7_two_empty_net_gain_summary.csv")

    wide = seed.pivot(index="seed", columns=["policy", "protocol"],
                      values=["base_err_pct", "test_err_pct", "net_gain_pp"])
    paired = pd.DataFrame(index=wide.index)
    for protocol in ("Iso300", "Iso500"):
        paired[f"baseline_{protocol.lower()}_pct"] = wide[("base_err_pct", "Global_Count_CellUnif", protocol)]
    paired["baseline_change_500_minus_300_pp"] = paired.baseline_iso500_pct - paired.baseline_iso300_pct
    contrasts = ["baseline_change_500_minus_300_pp"]
    for policy, label in HIS_POLICIES.items():
        for protocol in ("Iso300", "Iso500"):
            paired[f"{label}_{protocol.lower()}_after_pct"] = wide[("test_err_pct", policy, protocol)]
            paired[f"{label}_{protocol.lower()}_net_gain_pp"] = wide[("net_gain_pp", policy, protocol)]
        key = f"{label}_net_gain_change_500_minus_300_pp"
        paired[key] = wide[("net_gain_pp", policy, "Iso500")] - wide[("net_gain_pp", policy, "Iso300")]
        contrasts.append(key)
    for protocol in ("Iso300", "Iso500"):
        key = f"local_minus_uniform_net_gain_{protocol.lower()}_pp"
        paired[key] = wide[("net_gain_pp", "Local_Support_Oracle", protocol)] - wide[("net_gain_pp", "Global_Count_CellUnif", protocol)]
        contrasts.append(key)
    interaction = "local_minus_uniform_net_gain_interaction_500_minus_300_pp"
    paired[interaction] = paired.local_minus_uniform_net_gain_iso500_pp - paired.local_minus_uniform_net_gain_iso300_pp
    contrasts.append(interaction)
    _write(paired.reset_index(), output, "his7_two_empty_net_gain_paired_changes.csv")
    contrast_rows = [{"contrast": key, **paired_summary(paired[key])} for key in contrasts]
    _write(pd.DataFrame(contrast_rows), output, "his7_two_empty_net_gain_contrasts.csv")
    return {"policy_summary": summaries, "contrasts": contrast_rows}


def derive_rf32(raw: pd.DataFrame, output: Path) -> dict:
    r = raw.loc[(raw.n_low == 0) & (raw.n_high == 24) & (raw.budget == 32)].copy()
    if r.duplicated(["seed", "policy"]).any() or set(r.policy) != set(RF_POLICIES):
        raise ValueError("RF B=32 requires one row per seed and each of the three policies")
    seed_sets = r.groupby("policy").seed.agg(set).tolist()
    if any(len(values) != 5 or values != seed_sets[0] for values in seed_sets):
        raise ValueError("RF B=32 requires the same five seeds for every policy")
    if (r.groupby("seed").base_err_pct.agg(lambda x: x.max() - x.min()) > 1e-12).any():
        raise ValueError("RF policies must share the initial baseline within each seed")
    r["net_gain_pp"] = r.base_err_pct - r.test_err_pct
    r = r.sort_values(["seed", "policy"]).reset_index(drop=True)
    _write(r, output, "rf192_b32_half_empty_policy_seed_rows.csv")
    summaries = []
    for policy, group in r.groupby("policy"):
        summaries.append({"policy": policy, "budget": 32, "n_total_initial": 192,
                          **_policy_summary(group),
                          "empty_station_query_share_mean_pct": float(group.low_station_query_share_pct.mean()),
                          "empty_station_query_share_sd_pct": float(group.low_station_query_share_pct.std(ddof=1))})
    _write(pd.DataFrame(summaries), output, "rf192_b32_half_empty_policy_summary.csv")
    wide = r.pivot(index="seed", columns="policy", values=["test_err_pct", "low_station_query_share_pct"])
    paired = pd.DataFrame(index=wide.index)
    for policy, label in RF_POLICIES.items():
        paired[f"{label}_after_pct"] = wide[("test_err_pct", policy)]
        paired[f"{label}_empty_station_query_share_pct"] = wide[("low_station_query_share_pct", policy)]
    contrasts = []
    for policy, label in list(RF_POLICIES.items())[1:]:
        error_key = f"count_minus_{label}_error_pp"
        share_key = f"{label}_minus_count_empty_station_query_share_pp"
        paired[error_key] = wide[("test_err_pct", "Global_Count_Gate")] - wide[("test_err_pct", policy)]
        paired[share_key] = wide[("low_station_query_share_pct", policy)] - wide[("low_station_query_share_pct", "Global_Count_Gate")]
        contrasts.extend([{"contrast": key, **paired_summary(paired[key])} for key in (error_key, share_key)])
    _write(paired.reset_index(), output, "rf192_b32_half_empty_paired_changes.csv")
    _write(pd.DataFrame(contrasts), output, "rf192_b32_half_empty_contrasts.csv")
    return {"policy_summary": summaries, "contrasts": contrasts}


def derive_closedloop(raw: pd.DataFrame, output: Path) -> dict:
    policies = {"No_Repair", PHCM_POLICY, REACTIVE_POLICY}
    c = raw.loc[raw.policy.isin(policies)].copy()
    if c.duplicated(["seed", "policy"]).any() or set(c.policy) != policies:
        raise ValueError("Closed-loop comparison requires one row for each paired policy and seed")
    seed_sets = c.groupby("policy").seed.agg(set).tolist()
    if any(len(values) != 5 or values != seed_sets[0] for values in seed_sets):
        raise ValueError("Closed-loop comparison requires the same five seeds")
    seed_rows, window_rows = [], []
    for seed_value, group in c.groupby("seed"):
        by_policy = group.set_index("policy")
        for field in ("t_cliff", "t_phcm_trigger", "phcm_lead_windows"):
            if group[field].nunique() != 1:
                raise ValueError("Reference cliff and PHCM timing must agree across paired policies")
        reference = by_policy.loc["No_Repair"]
        t_cliff = int(reference.t_cliff)
        t_phcm = int(reference.t_phcm_trigger)
        lead = int(reference.phcm_lead_windows)
        if lead != t_cliff - t_phcm:
            raise ValueError("Stored lead must equal reference cliff index minus PHCM trigger index")
        paths = {policy: np.asarray(json.loads(by_policy.loc[policy, "trajectory_json"]), dtype=float)
                 for policy in policies}
        for policy, path in paths.items():
            if path.shape != (20,) or not np.isfinite(path).all():
                raise ValueError("Expected a finite 20-window closed-loop trajectory")
            scalar = float(by_policy.loc[policy, "mission_mean_err_w5_19_pct"])
            if abs(path[5:20].mean() - scalar) > 0.00051:
                raise ValueError("Mission scalar must use array indices 5--19 (windows 6--20)")
        first_departures = {}
        for policy in (PHCM_POLICY, REACTIVE_POLICY):
            changed = np.flatnonzero(np.abs(paths[policy] - paths["No_Repair"]) > 1e-12)
            if not len(changed):
                raise ValueError("Expected both recorded repair paths to depart from no repair")
            first_departures[policy] = int(changed[0])
        delta = paths[REACTIVE_POLICY] - paths[PHCM_POLICY]
        mission_delta = delta[5:20]
        exact_gain = float(by_policy.loc[REACTIVE_POLICY, "mission_mean_err_w5_19_pct"]
                           - by_policy.loc[PHCM_POLICY, "mission_mean_err_w5_19_pct"])
        seed_rows.append({
            "seed": int(seed_value), "reference_cliff_index0": t_cliff,
            "reference_cliff_window1": t_cliff + 1,
            "phcm_trigger_index0": t_phcm, "phcm_trigger_window1": t_phcm + 1,
            "reference_cliff_minus_phcm_trigger_windows": lead,
            "phcm_first_departure_from_no_repair_index0": first_departures[PHCM_POLICY],
            "reactive_first_departure_from_no_repair_index0": first_departures[REACTIVE_POLICY],
            "reactive_minus_phcm_first_departure_windows": first_departures[REACTIVE_POLICY] - first_departures[PHCM_POLICY],
            "phcm_mission_mean_pct": float(by_policy.loc[PHCM_POLICY, "mission_mean_err_w5_19_pct"]),
            "reactive_mission_mean_pct": float(by_policy.loc[REACTIVE_POLICY, "mission_mean_err_w5_19_pct"]),
            "reactive_minus_phcm_mission_mean_pp": exact_gain,
            "rounded_trajectory_mean_difference_pp": float(mission_delta.mean()),
            "phcm_better_windows": int((mission_delta > 1e-12).sum()),
            "reactive_better_windows": int((mission_delta < -1e-12).sum()),
            "equal_windows": int((np.abs(mission_delta) <= 1e-12).sum()),
        })
        for index in range(5, 20):
            phcm_active = index >= first_departures[PHCM_POLICY]
            reactive_active = index >= first_departures[REACTIVE_POLICY]
            if phcm_active and reactive_active:
                timing_phase = "after_both_first_departures"
            elif phcm_active:
                timing_phase = "after_phcm_only_first_departure"
            elif reactive_active:
                timing_phase = "after_reactive_only_first_departure"
            else:
                timing_phase = "before_either_first_departure"
            difference = float(delta[index])
            relation = "phcm_lower" if difference > 1e-12 else "reactive_lower" if difference < -1e-12 else "equal"
            window_rows.append({
                "seed": int(seed_value), "window_index0": index, "window1": index + 1,
                "no_repair_error_pct": float(paths["No_Repair"][index]),
                "phcm_error_pct": float(paths[PHCM_POLICY][index]),
                "reactive_error_pct": float(paths[REACTIVE_POLICY][index]),
                "reactive_minus_phcm_error_pp": difference,
                "relation": relation, "timing_phase": timing_phase,
            })
    seed_frame = pd.DataFrame(seed_rows)
    windows = pd.DataFrame(window_rows)
    _write(seed_frame, output, "closedloop_timing_seed_pairs.csv")
    _write(windows, output, "closedloop_mission_window_differences.csv")
    distribution = windows.groupby(["timing_phase", "relation"], as_index=False).agg(
        n_seed_windows=("seed", "size"), n_distinct_seeds=("seed", "nunique"),
        rounded_difference_sum_pp=("reactive_minus_phcm_error_pp", "sum"))
    distribution["share_of_75_seed_windows_pct"] = 100 * distribution.n_seed_windows / len(windows)
    _write(distribution, output, "closedloop_window_difference_summary.csv")
    summary = {
        "contrast": "reactive_minus_phcm_masked_support_mission_error_pp",
        **paired_summary(seed_frame.reactive_minus_phcm_mission_mean_pp),
        "n_mission_seed_windows": len(windows),
        "n_phcm_lower_windows": int((windows.relation == "phcm_lower").sum()),
        "n_reactive_lower_windows": int((windows.relation == "reactive_lower").sum()),
        "n_equal_windows": int((windows.relation == "equal").sum()),
        "mean_reference_cliff_minus_phcm_trigger_windows": float(seed_frame.reference_cliff_minus_phcm_trigger_windows.mean()),
        "n_phcm_earlier_seeds": int((seed_frame.reference_cliff_minus_phcm_trigger_windows > 0).sum()),
        "n_phcm_later_seeds": int((seed_frame.reference_cliff_minus_phcm_trigger_windows < 0).sum()),
    }
    _write(pd.DataFrame([summary]), output, "closedloop_timing_summary.csv")
    return {"seed_pairs": seed_rows, "summary": summary,
            "window_distribution": distribution.to_dict(orient="records")}


def derive(output: Path) -> dict:
    output = output.expanduser().resolve()
    protected = [ROOT / "data" / f"v{version}" for version in range(5, 13)]
    if output in [ROOT, ROOT / "data"] or any(path == output or path in output.parents for path in protected):
        raise ValueError("Use a separate derived-output directory, preserving retained source records")
    output.mkdir(parents=True, exist_ok=True)
    hashes = {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
              for relative in SOURCE_FILES.values()}
    frames = {key: pd.read_csv(ROOT / SOURCE_FILES[key]) for key in ("his7", "rf192", "closedloop")}
    his7 = derive_his7(frames["his7"], output)
    rf32 = derive_rf32(frames["rf192"], output)
    closedloop = derive_closedloop(frames["closedloop"], output)
    provenance = [{"source_key": key, "relative_path": relative, "sha256": hashes[relative],
                   "row_count": len(frames[key]) if key in frames else None,
                   "role": "retained_raw_results" if key in frames else "retained_HIS7_protocol_definition"}
                  for key, relative in SOURCE_FILES.items()]
    _write(pd.DataFrame(provenance), output, "source_provenance.csv")
    metadata = {
        "manuscript_version": "v13", "analysis": "support gains and repair timing",
        "model_training_executed": False,
        "analysis_status": "Post hoc derivation from retained v10 raw result records",
        "source_sha256": hashes,
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "HIS7_filter": "Two empty blocks; 300 and 500 initial labels; all four policies; 48 queried labels in the retained protocol",
        "HIS7_unit": "Five rotations averaged within protocol x seed x policy, then ten paired seed means",
        "HIS7_net_gain_sign": "Positive means pre-acquisition baseline error minus post-acquisition error",
        "HIS7_interaction_sign": "Local-minus-uniform net-gain advantage at 500 minus the same advantage at 300 labels",
        "RF_filter": "192 initial labels; eight empty stations and eight with 24 labels; query budget 32; all three policies",
        "RF_unit": "Five paired seeds at B=32, without averaging other query budgets",
        "RF_query_share_unit": "Percent of the 32 queried examples assigned to initially empty stations",
        "closedloop_unit": "Five seed differences in supplied unrounded mission means; one-based windows 6--20",
        "closedloop_recorded_timing": "Raw t_cliff and t_phcm_trigger are zero-based reference indices; their difference is the stored PHCM lead. The file has no separate reactive-trigger timestamp.",
        "closedloop_observed_timing": "First departures from the no-repair trajectory are computed independently for each policy. They describe observed error paths, not a newly measured intervention timestamp.",
        "closedloop_trajectory_precision": "Per-window error JSON is rounded to 0.001 percentage points; equality counts use these stored values. Unrounded supplied scalar mission means determine paired inference.",
        "statistics": "Sample SD; two-sided 95% Student t intervals and nominal paired tests on seed differences; window counts are descriptive and not additional independent replicates",
        "HIS7": his7, "RF_B32": rf32, "closedloop": closedloop,
        "outputs": OUTPUT_FILES,
        "output_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                          for name in OUTPUT_FILES if name != "derived_summary.json"},
    }
    if hashes != {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
                  for relative in SOURCE_FILES.values()}:
        raise RuntimeError("A retained source changed while deriving the summaries")
    (output / "derived_summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metadata


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reproduction/data/v13/support")
    args = parser.parse_args(argv)
    derive(args.output_dir)
    print(f"Derived {len(OUTPUT_FILES)} v13 support files in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
