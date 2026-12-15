#!/usr/bin/env python3
"""Print the principal decision comparisons from the archived v18 observations.

Run from any directory. Reads the repository alongside this script. Intermediate
geometry calculations use a temporary directory. Output is JSON on stdout.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from derive_v13_geometry_arrival import arrival_data, arrival_metric_row
from derive_v13_warning import corrected_source, finite_interval
from derive_v15_matched_formation import derive as derive_geometry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def geometry():
    with TemporaryDirectory() as temp:
        fit = derive_geometry(DATA / "v15/matched_formation", Path(temp))
    groups = fit["group_means"]
    arrival = arrival_metric_row(arrival_data(ROOT), "all", "24-window cap")
    return {
        "measured_10_to_50_width_windows": {g: v["actual_width10_50"] for g, v in groups.items()},
        "paired_broad_minus_narrow_windows": fit["primary_paired_test"],
        "25pct_arrival_capped_at_24": {key: arrival[key] for key in
            ("n_model_schedule_evaluations", "n_right_censored", "mae", "zero_fit_r2")},
    }


def warning():
    # This shared derivation restores the event/control denominators before
    # computing J. Each of the eight environments receives equal weight.
    master = corrected_source("stage2_pre_outcome_regime_master_summary.csv", ROOT)
    held = master.loc[master.split_role == "Blind_Holdout"].set_index("environment")
    chosen = held.pre_composite_idx >= 1
    improvement = held.phcm_1scalar_J - held.q10drop_1scalar_J
    routed = held.phcm_1scalar_J.where(chosen, held.q10drop_1scalar_J)
    return {
        "environments": len(held),
        "correct_on_stratified_advantage_above_0.05_J": int((chosen == (improvement > .05)).sum()),
        "switched_to_stratified": int(chosen.sum()),
        "improved_among_switched": int((improvement[chosen] > 0).sum()),
        "mean_J_frozen_rule": float(routed.mean()),
        "gain_J_over_lower_decile_paired_by_environment": finite_interval(routed - held.q10drop_1scalar_J),
    }


def rf_update():
    source = pd.read_csv(DATA / "v10/v10_closed_loop_phcm_acquisition_rows.csv")
    errors = source.pivot(index="seed", columns="policy", values="mission_mean_err_w5_19_pct")
    alarms = source.pivot(index="seed", columns="policy", values="t_phcm_trigger")
    local = "PHCM_Triggered__Unsup50_Support_Only"
    total = "PHCM_Triggered__Global_Count_Gate"
    reactive = "Reactive_PostCliff_Trigger__Unsup50_Support"
    if not alarms[local].equals(alarms[total]):
        raise ValueError("Alarm windows differ for the fixed-alarm comparison.")
    return {
        "metric": "archived mean error in one-based windows 6–20; positive gain is lower error",
        "fixed_alarm_and_96_label_budget_gain_pp": finite_interval(errors[total] - errors[local]),
        "same_selection_earlier_trigger_gain_pp": finite_interval(errors[reactive] - errors[local]),
    }


def his7_update():
    # Input cases specify the same holdout and candidate indices for all arms.
    # Average five rotations within each seed before averaging seeds.
    directory = DATA / "v14/his7_factorial"
    plan = json.loads((directory / "protocol.json").read_text())
    with np.load(DATA / "v9/inputs/his7/benchmark_arrays.npz") as archive:
        groups, labels = archive["cells_all"], archive["y_bin"]
    observations = []
    singles = negative_singles = switched = test_in_negative_singles = 0
    for seed in plan["seeds"]:
        for rotation in plan["rotations"]:
            with np.load(directory / "cases" / f"N500_seed{seed}_rot{rotation}.npz") as case:
                test = case["test_indices"]
                empty_groups = np.flatnonzero(case["actual_prior_counts"] == 0)
                empty = np.isin(groups[test], empty_groups)
                before = case["baseline_test_probabilities"]
                after = case["G_U_test_probabilities"].argmax(axis=1)
                chosen = case["candidate_indices"][case["G_U_selected_candidate_positions"]]
                row = {"seed": seed, "initial_positive_probability_pct": 100 * before[empty, 1].mean(dtype=float)}
                for group in empty_groups:
                    query = chosen[groups[chosen] == group]
                    if len(query) == 1:
                        singles += 1
                        if labels[query[0]] == 0:
                            negative_singles += 1
                            block = groups[test] == group
                            switched += int(((before.argmax(axis=1)[block] == 1) & (after[block] == 0)).sum())
                            test_in_negative_singles += int(block.sum())
                for arm in ("G_U", "L_U", "G_A", "L_A"):
                    wrong = case[f"{arm}_test_probabilities"].argmax(axis=1) != labels[test]
                    row[arm] = 100 * wrong.mean()
                    if arm in ("G_U", "L_A"):
                        row[f"{arm}_empty"] = 100 * wrong[empty].mean()
                        row[f"{arm}_supported"] = 100 * wrong[~empty].mean()
                observations.append(row)
    means = pd.DataFrame(observations).groupby("seed").mean().mean()
    initial = pd.read_csv(DATA / "his7_mechanism/initial_by_seed.csv").query("n == 500")
    budget_grid = pd.read_csv(DATA / "v10/v10_1_his7_fixed_total_spatial_support_rows.csv")
    grid = budget_grid.loc[budget_grid.n_empty_blocks == 2].copy()
    grid["gain"] = grid.base_err_pct - grid.test_err_pct
    gain = grid.groupby(["n_total_initial", "policy", "seed"]).gain.mean().groupby(level=[0, 1]).mean()
    return {
        "two_empty_blocks_at_500_labels": {
            "pre_update_empty_block_positive_probability_pct": means["initial_positive_probability_pct"],
            "zero_input_positive_probability_pct_from_seed_table": 100 * initial.origin_28_p1.mean(),
            "block_observations": len(observations) * 2,
            "singleton_block_observations": singles, "negative_singletons": negative_singles,
            "positive_to_negative_test_predictions": switched, "test_predictions_in_negative_singletons": test_in_negative_singles,
            "positive_to_negative_pct_in_negative_singletons": 100 * switched / test_in_negative_singles,
            "post_update_error_pct": {arm: means[arm] for arm in ("G_U", "L_U", "G_A", "L_A")},
            "GU_minus_LA_error_pp": {group: means["G_U" + suffix] - means["L_A" + suffix]
                                    for group, suffix in (("all", ""), ("initially_empty", "_empty"), ("supported", "_supported"))},
        },
        "earlier_allocation_grid_gain_over_initial_model_pp": {
            str(n): {arm: gain[n, arm] for arm in ("Global_Count_CellUnif", "Local_Support_Oracle")}
            for n in (300, 500)},
    }


if __name__ == "__main__":
    report = {"formation_Figs_1_2": geometry(), "warning_Fig_4b": warning(),
              "HIS7_Fig_6b_f_and_Supp_Fig_2": his7_update(), "RF_Fig_6e": rf_update()}
    print(json.dumps(report, indent=2, allow_nan=False))
