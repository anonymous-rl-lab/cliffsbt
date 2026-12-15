#!/usr/bin/env python3
"""Reanalyse absolute budget responses and RF query composition from result records.

No model is trained. HIS7 rotations and RF query budgets are averaged within
each seed before paired comparisons. The added contrasts are post hoc and use
nominal two-sided tests; they do not inherit a previous study's BH adjustment.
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
    "rf": "data/v10/v10_iso192_spatial_support_mechanism_rows.csv",
}
POLICY_LABELS = {
    "Global_Count_CellUnif": "uniform_prior",
    "Local_Support_Oracle": "local_support",
    "Global_Count_Blind": "pooled_count",
    "Local_Support_UnsupK5": "block_feature_k5",
}
OUTPUT_FILES = [
    "his7_two_empty_policy_seed_means.csv", "his7_two_empty_policy_summary.csv",
    "his7_two_empty_paired_changes.csv", "his7_two_empty_change_summary.csv",
    "rf192_half_empty_policy_seed_means.csv", "rf192_half_empty_summary.csv",
    "rf192_half_empty_paired_changes.csv", "rf192_half_empty_contrast_summary.csv",
    "derived_summary.json",
]


def paired_summary(values) -> dict:
    """Describe one vector of paired seed differences, with a nominal t test."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Expected at least two finite paired seed differences")
    n = len(a)
    mean, sd = float(a.mean()), float(a.std(ddof=1))
    half_width = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    identity = bool(np.max(np.abs(a)) < 1e-12)
    p = 1.0 if identity else float(stats.ttest_1samp(a, 0).pvalue)
    return {"n_seeds": n, "mean_pp": mean, "sd_pp": sd,
            "ci95_low": mean - half_width, "ci95_high": mean + half_width,
            "nominal_two_sided_p": p,
            "positive_seeds": int((a > 1e-12).sum()),
            "negative_seeds": int((a < -1e-12).sum()),
            "zero_seeds": int((np.abs(a) <= 1e-12).sum()), "identity": identity}


def _write_csv(frame: pd.DataFrame, output: Path, name: str) -> None:
    frame.to_csv(output / name, index=False, lineterminator="\n")


def derive(output: Path) -> dict:
    output = output.expanduser().resolve()
    protected = [ROOT, ROOT / "data", ROOT / "data/v10", ROOT / "data/v11"]
    if output in protected or any(path in output.parents for path in protected[2:]):
        raise ValueError("Choose a separate output directory, preserving original records")
    output.mkdir(parents=True, exist_ok=True)

    # Two empty blocks, unchanged test/candidate construction, five rotations.
    h = pd.read_csv(ROOT / SOURCE_FILES["his7"])
    h = h[h.n_empty_blocks == 2].copy()
    counts = h.groupby(["protocol", "seed", "policy"]).rotation.agg(["count", "nunique"])
    if not ((counts["count"] == 5).all() and (counts["nunique"] == 5).all()):
        raise ValueError("HIS7 comparisons require all five rotations in every seed/policy")
    if set(h.policy) != set(POLICY_LABELS) or set(h.protocol) != {"Iso300", "Iso500"}:
        raise ValueError("Unexpected HIS7 policy/protocol set")
    hseed = h.groupby(["protocol", "seed", "policy"], as_index=False)[["test_err_pct", "g_shear"]].mean()
    if not (hseed.groupby(["protocol", "policy"]).seed.nunique() == 10).all():
        raise ValueError("HIS7 comparison requires ten model seeds")
    _write_csv(hseed, output, "his7_two_empty_policy_seed_means.csv")
    hpolicy = hseed.groupby(["protocol", "policy"], as_index=False).agg(
        n_seeds=("seed", "nunique"), mean_error_pct=("test_err_pct", "mean"),
        sd_error_pct=("test_err_pct", "std"), mean_gate=("g_shear", "mean"))
    _write_csv(hpolicy, output, "his7_two_empty_policy_summary.csv")
    wide = hseed.pivot(index="seed", columns=["policy", "protocol"], values="test_err_pct")
    rows = pd.DataFrame(index=wide.index)
    for policy, label in POLICY_LABELS.items():
        for protocol in ("Iso300", "Iso500"):
            rows[f"{label}_{protocol.lower()}_error_pct"] = wide[(policy, protocol)]
        rows[f"{label}_error_change_500_minus_300_pp"] = wide[(policy, "Iso500")] - wide[(policy, "Iso300")]
    for protocol in ("Iso300", "Iso500"):
        rows[f"local_gain_{protocol.lower()}_pp"] = (
            wide[("Global_Count_CellUnif", protocol)] - wide[("Local_Support_Oracle", protocol)])
    rows["gain_interaction_500_minus_300_pp"] = rows.local_gain_iso500_pp - rows.local_gain_iso300_pp
    _write_csv(rows.reset_index(), output, "his7_two_empty_paired_changes.csv")
    hsummary = []
    contrast_names = [f"{label}_error_change_500_minus_300_pp" for label in POLICY_LABELS.values()] + [
        "local_gain_iso300_pp", "local_gain_iso500_pp", "gain_interaction_500_minus_300_pp"]
    for name in contrast_names:
        hsummary.append({"contrast": name, **paired_summary(rows[name])})
    _write_csv(pd.DataFrame(hsummary), output, "his7_two_empty_change_summary.csv")

    # Fixed initial count 192, with eight empty and eight 24-label stations.
    r = pd.read_csv(ROOT / SOURCE_FILES["rf"])
    r = r[(r.n_low == 0) & (r.n_high == 24)].copy()
    budget_counts = r.groupby(["seed", "policy"]).budget.agg(["count", "nunique"])
    if not ((budget_counts["count"] == 4).all() and (budget_counts["nunique"] == 4).all()):
        raise ValueError("RF comparisons require all four budgets in every seed/policy")
    if sorted(r.budget.unique().tolist()) != [32, 64, 128, 256]:
        raise ValueError("Unexpected RF query budgets")
    columns = ["test_err_pct", "g_shear", "low_station_query_share_pct",
               "base_err_pct", "base_err_low_stations_pct", "base_err_high_stations_pct",
               "mean_boundary_score_low", "mean_boundary_score_high"]
    rseed = r.groupby(["seed", "policy"], as_index=False)[columns].mean()
    if not (rseed.groupby("policy").seed.nunique() == 5).all():
        raise ValueError("RF comparisons require five model seeds")
    _write_csv(rseed, output, "rf192_half_empty_policy_seed_means.csv")
    rsummary = []
    for policy, group in rseed.groupby("policy"):
        record = {"policy": policy, "n_seeds": len(group)}
        for col in columns:
            record[col + "_mean"] = float(group[col].mean())
            record[col + "_sd"] = float(group[col].std(ddof=1))
        rsummary.append(record)
    _write_csv(pd.DataFrame(rsummary), output, "rf192_half_empty_summary.csv")
    rw = rseed.pivot(index="seed", columns="policy", values=["test_err_pct", "low_station_query_share_pct"])
    rpaired = pd.DataFrame(index=rw.index)
    rcontrasts = []
    for policy, label in [("Local_Support_Oracle", "known_cell"),
                          ("Local_Support_Unsup50", "masked_partition")]:
        qkey = f"{label}_minus_count_query_share_pp"
        ekey = f"count_minus_{label}_error_pp"
        rpaired[qkey] = (rw[("low_station_query_share_pct", policy)]
                        - rw[("low_station_query_share_pct", "Global_Count_Gate")])
        rpaired[ekey] = (rw[("test_err_pct", "Global_Count_Gate")]
                        - rw[("test_err_pct", policy)])
        for key in (qkey, ekey):
            rcontrasts.append({"contrast": key, **paired_summary(rpaired[key])})
    _write_csv(rpaired.reset_index(), output, "rf192_half_empty_paired_changes.csv")
    _write_csv(pd.DataFrame(rcontrasts), output, "rf192_half_empty_contrast_summary.csv")

    metadata = {
        "title": "Generalization Cliffs", "manuscript_version": "v12",
        "software_version": "1.2.0+v12", "model_training_executed": False,
        "analysis_status": "Post hoc reanalysis of existing fixed-total experimental records",
        "source_sha256": {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
                          for rel in SOURCE_FILES.values()},
        "HIS7_filter": "n_empty_blocks == 2; both protocols; ten seeds; five rotations; four policies",
        "HIS7_aggregation": "Average five rotations within protocol x seed x policy, then pair Iso500 with Iso300 by seed",
        "HIS7_error_change_sign": "Positive means post-query error is higher at 500 than at 300 initial labels",
        "HIS7_gain_sign": "Positive means uniform-prior error minus known-block local-support error",
        "RF_filter": "n_low == 0 and n_high == 24; all five seeds and query budgets 32, 64, 128, 256",
        "RF_aggregation": "Average budgets within seed x policy, then summarize five seed means",
        "RF_query_share_unit": "Percent of acquired examples from the eight initially empty stations, not percent of stations covered",
        "statistics": "Sample SD and two-sided 95% Student t intervals/tests on seed differences; nominal and post hoc, without a new multiplicity-control claim",
        "mechanistic_scope": "Local counts enter both the gate and occupancy reward; query composition does not isolate a causal mediator",
        "HIS7_contrasts": hsummary, "RF_contrasts": rcontrasts, "outputs": OUTPUT_FILES,
    }
    (output / "derived_summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reproduction/data/v12")
    args = parser.parse_args(argv)
    derive(args.output_dir)
    print(f"Derived {len(OUTPUT_FILES)} v12 statistics files in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
