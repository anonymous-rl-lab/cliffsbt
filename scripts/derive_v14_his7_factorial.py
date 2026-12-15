#!/usr/bin/env python3
"""Derive all planned HIS7 factorial contrasts from complete matched records.

This is a result-level workflow; the neighbouring run_v14_his7_factorial.py
performs the actual model training and selection. No cells or contrasts are
filtered according to effect direction or statistical significance.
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
DEFAULT_DATA = ROOT / "data/v14/his7_factorial"
POLICY_ORDER = ["G_U", "L_U", "G_A", "L_A"]
POLICY_LABELS = {
    "G_U": "Global gate; uniform prior",
    "L_U": "Local gate; uniform prior",
    "G_A": "Global gate; actual prior",
    "L_A": "Local gate; actual prior",
}
CONTRASTS = {
    "gate_at_uniform": {"G_U": 1, "L_U": -1},
    "gate_at_actual": {"G_A": 1, "L_A": -1},
    "prior_at_global_gate": {"G_U": 1, "G_A": -1},
    "prior_at_local_gate": {"L_U": 1, "L_A": -1},
    "interaction": {"G_U": 1, "L_U": -1, "G_A": -1, "L_A": 1},
}
CONTRAST_LABELS = {
    "gate_at_uniform": "Local gate, uniform prior",
    "gate_at_actual": "Local gate, actual prior",
    "prior_at_global_gate": "Actual prior, global gate",
    "prior_at_local_gate": "Actual prior, local gate",
    "interaction": "Gate by prior interaction",
}


def paired_summary(values) -> dict:
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Paired inference requires at least two finite seed effects.")
    n, mean, sd = len(x), float(np.mean(x)), float(np.std(x, ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    p = float(stats.ttest_1samp(x, 0).pvalue) if sd > 1e-14 else (1.0 if abs(mean) < 1e-14 else 0.0)
    return {"n_seeds": n, "mean_pp": mean, "sd_pp": sd, "ci95_low": mean - half, "ci95_high": mean + half, "nominal_two_sided_p": p, "positive_seeds": int(np.sum(x > 1e-12)), "negative_seeds": int(np.sum(x < -1e-12)), "zero_seeds": int(np.sum(np.abs(x) <= 1e-12))}


def family_adjustments(p_values) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p_values, dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("P values must be finite and in [0,1].")
    order = np.argsort(p, kind="stable")
    m = len(p)
    q_sorted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    h_sorted = np.maximum.accumulate(p[order] * np.arange(m, 0, -1))
    q, h = np.empty(m), np.empty(m)
    q[order], h[order] = np.clip(q_sorted, 0, 1), np.clip(h_sorted, 0, 1)
    return q, h


def write_table_fragments(out_dir: Path, policies: pd.DataFrame, primary: pd.DataFrame) -> None:
    table = [r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.06\linewidth}>{\raggedright\arraybackslash}p{0.27\linewidth}>{\raggedleft\arraybackslash}X>{\raggedleft\arraybackslash}X>{\raggedleft\arraybackslash}X@{}}", r"\toprule", r"$N_0$ & Gate and occupancy prior & Before query (\%) & After query (\%) & Update benefit [95\% CI], pp \\", r"\midrule"]
    for _, row in policies.iterrows():
        table.append(f"{int(row.n_total_initial)} & {POLICY_LABELS[row.policy]} & {row.baseline_mean_pct:.3f} $\\pm$ {row.baseline_sd_pct:.3f} & {row.after_mean_pct:.3f} $\\pm$ {row.after_sd_pct:.3f} & {row.net_gain_mean_pp:+.3f} [{row.net_gain_ci95_low:+.3f}, {row.net_gain_ci95_high:+.3f}] " + r"\\")
    table.extend([r"\bottomrule", r"\end{tabularx}"])
    (out_dir / "table_policy_results.tex").write_text("\n".join(table) + "\n")
    effects = [r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.06\linewidth}>{\raggedright\arraybackslash}p{0.28\linewidth}>{\raggedleft\arraybackslash}X>{\raggedleft\arraybackslash}X>{\raggedleft\arraybackslash}X@{}}", r"\toprule", r"$N_0$ & Component contrast & Error reduction [95\% CI], pp & Nominal $p$ & Holm $p$ \\", r"\midrule"]
    for _, row in primary.iterrows():
        effects.append(f"{int(row.n_total_initial)} & {CONTRAST_LABELS[row.contrast]} & {row.mean_pp:+.3f} [{row.ci95_low:+.3f}, {row.ci95_high:+.3f}] & {row.nominal_two_sided_p:.3g} & {row.holm_p_10:.3g} " + r"\\")
    effects.extend([r"\bottomrule", r"\end{tabularx}"])
    (out_dir / "table_primary_contrasts.tex").write_text("\n".join(effects) + "\n")


def derive(data_dir: Path, out_dir: Path) -> dict:
    rows = pd.read_csv(data_dir / "factorial_rows.csv")
    plan = json.loads((data_dir / "protocol.json").read_text())
    expected_index = pd.MultiIndex.from_product([plan["initial_totals"], plan["seeds"], plan["rotations"], POLICY_ORDER], names=["n_total_initial", "seed", "rotation", "policy"])
    actual = pd.MultiIndex.from_frame(rows[expected_index.names])
    if len(rows) != len(expected_index) or actual.has_duplicates or set(actual) != set(expected_index):
        raise ValueError("The frozen 2 x 10 x 5 x 4 design is incomplete or duplicated.")
    if rows.groupby(["n_total_initial", "seed", "rotation"]).base_err_pct.nunique().max() != 1:
        raise ValueError("The baseline must be shared across four policies.")
    if not np.allclose(rows.update_gain_pp, rows.base_err_pct - rows.test_err_pct, rtol=0, atol=1e-10):
        raise ValueError("Update benefit does not equal before minus after error.")
    out_dir.mkdir(parents=True, exist_ok=True)

    numeric = ["base_err_pct", "test_err_pct", "update_gain_pp", "g_shear", "top80_functional_hits", "empty_block_query_pct", "query_mean_margin", "query_mean_boundary_score", "query_functional_count", "query_blocks_covered", "query_empty_blocks_covered"]
    seeds = rows.groupby(["n_total_initial", "seed", "policy"], as_index=False)[numeric].mean()
    seeds["rotations_per_seed"] = 5
    seeds.to_csv(out_dir / "seed_means.csv", index=False)
    policy_summaries, update_effects = [], []
    for n_total in plan["initial_totals"]:
        for policy in POLICY_ORDER:
            s = seeds[(seeds.n_total_initial == n_total) & (seeds.policy == policy)].sort_values("seed")
            summary = paired_summary(s.update_gain_pp)
            policy_summaries.append({"n_total_initial": n_total, "policy": policy, "policy_label": POLICY_LABELS[policy], "n_seeds": len(s), "baseline_mean_pct": s.base_err_pct.mean(), "baseline_sd_pct": s.base_err_pct.std(ddof=1), "after_mean_pct": s.test_err_pct.mean(), "after_sd_pct": s.test_err_pct.std(ddof=1), "after_ci95_low": paired_summary(s.test_err_pct)["ci95_low"], "after_ci95_high": paired_summary(s.test_err_pct)["ci95_high"], "net_gain_mean_pp": summary["mean_pp"], "net_gain_ci95_low": summary["ci95_low"], "net_gain_ci95_high": summary["ci95_high"], "g_shear_mean": s.g_shear.mean(), "empty_block_query_pct_mean": s.empty_block_query_pct.mean(), "empty_block_query_pct_sd": s.empty_block_query_pct.std(ddof=1), "selected_margin_mean": s.query_mean_margin.mean(), "selected_functional_count_mean": s.query_functional_count.mean(), "update_positive_seeds": summary["positive_seeds"], "update_negative_seeds": summary["negative_seeds"]})
            update_effects.append({"n_total_initial": n_total, "policy": policy, **summary})
    policy_summary = pd.DataFrame(policy_summaries)
    policy_summary.to_csv(out_dir / "policy_summary.csv", index=False)
    update_summary = pd.DataFrame(update_effects)
    update_summary["bh_q_8"], update_summary["holm_p_8"] = family_adjustments(update_summary.nominal_two_sided_p)
    update_summary.to_csv(out_dir / "update_benefit_contrasts.csv", index=False)

    effect_rows, effects, joint = [], [], []
    for n_total in plan["initial_totals"]:
        matrix = seeds[seeds.n_total_initial == n_total].pivot(index="seed", columns="policy", values="test_err_pct").loc[plan["seeds"]]
        for contrast, weights in CONTRASTS.items():
            d = sum(matrix[k].to_numpy() * v for k, v in weights.items())
            effects.append({"n_total_initial": n_total, "contrast": contrast, "contrast_label": CONTRAST_LABELS[contrast], **paired_summary(d)})
            effect_rows.extend({"n_total_initial": n_total, "seed": seed, "contrast": contrast, "difference_pp": float(value)} for seed, value in zip(plan["seeds"], d))
        joint.append({"n_total_initial": n_total, "contrast": "G_U_minus_L_A", "status": "descriptive repeated diagonal comparison", **paired_summary(matrix.G_U - matrix.L_A)})
    primary = pd.DataFrame(effects)
    primary["bh_q_10"], primary["holm_p_10"] = family_adjustments(primary.nominal_two_sided_p)
    primary.to_csv(out_dir / "primary_component_contrasts.csv", index=False)
    pd.DataFrame(effect_rows).to_csv(out_dir / "primary_component_seed_differences.csv", index=False)
    pd.DataFrame(joint).to_csv(out_dir / "joint_policy_contrasts.csv", index=False)

    reference = pd.read_csv(ROOT / "data/v10/v10_1_his7_fixed_total_spatial_support_rows.csv")
    reference = reference[reference.n_empty_blocks == 2].copy()
    reference["factorial_policy"] = reference.policy.map({"Global_Count_CellUnif": "G_U", "Local_Support_Oracle": "L_A"})
    comparisons = rows[rows.policy.isin(["G_U", "L_A"])].merge(reference[reference.factorial_policy.notna()], left_on=["n_total_initial", "seed", "rotation", "policy"], right_on=["n_total_initial", "seed", "rotation", "factorial_policy"], suffixes=("_v14", "_earlier"), validate="one_to_one")
    diagonal_columns = ["n_total_initial", "seed", "rotation", "policy_v14"]
    diagonal = comparisons[diagonal_columns].copy().rename(columns={"policy_v14": "policy"})
    for name in ["base_err_pct", "test_err_pct", "top80_functional_hits"]:
        diagonal[f"{name}_v14"] = comparisons[f"{name}_v14"]
        diagonal[f"{name}_earlier"] = comparisons[f"{name}_earlier"]
        diagonal[f"{name}_difference"] = comparisons[f"{name}_v14"] - comparisons[f"{name}_earlier"]
    diagonal.to_csv(out_dir / "earlier_diagonal_comparison.csv", index=False)

    overlap, ties, regional = [], [], []
    with np.load(ROOT / plan["input"], allow_pickle=False) as data:
        y, cells = data["y_bin"], data["cells_all"]
    edge_pairs = [("G_U", "L_U"), ("G_A", "L_A"), ("G_U", "G_A"), ("L_U", "L_A"), ("G_U", "L_A")]
    for n_total in plan["initial_totals"]:
        for seed in plan["seeds"]:
            for rot in plan["rotations"]:
                with np.load(data_dir / "cases" / f"N{n_total}_seed{seed}_rot{rot}.npz", allow_pickle=False) as z:
                    te = z["test_indices"]
                    prior = z["actual_prior_counts"]
                    is_empty = prior[cells[te]] == 0
                    base_labels = z["baseline_test_probabilities"].argmax(1)
                    for policy in POLICY_ORDER:
                        p_test = z[f"{policy}_test_probabilities"]
                        score = p_test[:, 1]
                        order = np.argsort(-score)
                        cutoff = float(score[order[79]])
                        ties.append({"n_total_initial": n_total, "seed": seed, "rotation": rot, "policy": policy, "top80_cutoff": cutoff, "n_strictly_above_cutoff": int(np.sum(score > cutoff)), "n_tied_at_cutoff": int(np.sum(score == cutoff)), "tie_sensitive_cutoff": bool(np.sum(score == cutoff) > 1)})
                        for region, mask in [("initially_empty_blocks", is_empty), ("initially_supported_blocks", ~is_empty)]:
                            before = float(np.mean(base_labels[mask] != y[te[mask]]) * 100)
                            after = float(np.mean(p_test[mask].argmax(1) != y[te[mask]]) * 100)
                            regional.append({"n_total_initial": n_total, "seed": seed, "rotation": rot, "policy": policy, "region": region, "n_test": int(np.sum(mask)), "before_err_pct": before, "after_err_pct": after, "update_gain_pp": before - after})
                    for a, b in edge_pairs:
                        sa, sb = set(z[f"{a}_selected_candidate_positions"]), set(z[f"{b}_selected_candidate_positions"])
                        overlap.append({"n_total_initial": n_total, "seed": seed, "rotation": rot, "policy_a": a, "policy_b": b, "shared_queries": len(sa & sb), "jaccard": len(sa & sb) / len(sa | sb)})
    tie_frame = pd.DataFrame(ties)
    tie_frame.to_csv(out_dir / "top80_tie_diagnostic.csv", index=False)
    pd.DataFrame(overlap).to_csv(out_dir / "selection_overlap_rows.csv", index=False)
    regional_frame = pd.DataFrame(regional)
    regional_frame.to_csv(out_dir / "regional_error_rows.csv", index=False)
    region_seed = regional_frame.groupby(["n_total_initial", "seed", "policy", "region"], as_index=False)[["before_err_pct", "after_err_pct", "update_gain_pp"]].mean()
    region_seed.to_csv(out_dir / "regional_error_seed_means.csv", index=False)
    region_summaries = []
    for (n_total, policy, region), s in region_seed.groupby(["n_total_initial", "policy", "region"], sort=True):
        net = paired_summary(s.update_gain_pp)
        region_summaries.append({"n_total_initial": n_total, "policy": policy, "region": region, "n_seeds": len(s), "before_mean_pct": s.before_err_pct.mean(), "after_mean_pct": s.after_err_pct.mean(), "update_gain_mean_pp": net["mean_pp"], "update_gain_ci95_low": net["ci95_low"], "update_gain_ci95_high": net["ci95_high"], "status": "post hoc descriptive regional diagnostic"})
    pd.DataFrame(region_summaries).to_csv(out_dir / "regional_error_summary.csv", index=False)
    write_table_fragments(out_dir, policy_summary, primary)

    summary = {"complete_design": {"matched_cases": 100, "policy_rows": 400, "query_records": 19200, "seeds": 10, "rotations_per_seed": 5, "initial_totals": [300, 500], "query_budget": 48}, "primary_test_family_size": 10, "secondary_update_test_family_size": 8, "diagonal_reproduction": {"rows_compared": len(diagonal), "max_abs_baseline_error_difference_pp": float(diagonal.base_err_pct_difference.abs().max()), "max_abs_post_error_difference_pp": float(diagonal.test_err_pct_difference.abs().max()), "post_error_rows_equal_at_1e_9": int(np.sum(diagonal.test_err_pct_difference.abs() < 1e-9)), "top80_rows_differing": int(np.sum(diagonal.top80_functional_hits_difference != 0))}, "top80_note": "The primary endpoint is classification error. Top-80 hits are retained as secondary descriptive records, but saturated probabilities create cutoff ties and ranking sensitivity. No mechanistic conclusion is based on them.", "tie_sensitive_top80_rows": int(tie_frame.tie_sensitive_cutoff.sum()), "analysis_status": "Conditional mechanistic follow-up using previously studied seeds and assay. All planned contrasts and outcomes are retained.", "effect_signs": "Positive simple contrasts mean lower error after replacing the named global/uniform component with its local/actual counterpart. Positive interaction means the gate benefit is larger under a uniform than an actual occupancy prior.", "inputs": {"protocol_sha256": hashlib.sha256((data_dir / "protocol.json").read_bytes()).hexdigest(), "factorial_rows_sha256": hashlib.sha256((data_dir / "factorial_rows.csv").read_bytes()).hexdigest()}}
    (out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(derive(args.data_dir, args.output_dir or args.data_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
