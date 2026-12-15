#!/usr/bin/env python3
"""Audit recipe summaries and horizon-capped RF arrivals from supplied records.

No fitting, retraining, time rescaling, or alteration of the v5 inputs is done.
The PA-heavy trajectory replay is supplied review evidence, not a new replicate.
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
HORIZON = 24.0
THRESHOLD = 0.25
WAVEFORMS_PER_WINDOW = 180
RECIPE_SOURCE = "data/v5/foundational_waveform_natural_recipes.csv"
ARRIVAL_SOURCE = "data/v5/physical_rf_local_moment_arrival.csv"
PA_SOURCE = "data/v13/review_inputs/review_pa.csv"
PROVENANCE_SOURCE = "data/v13/review_inputs/provenance.json"
RECIPE_GEOMETRY_FIELDS = ("mu_d0", "d_med", "geom_cv", "logit_cv", "jac_norm_cv")
DYNAMIC_ENDPOINTS = (
    ("early_err_w5", 100.0, "percentage points"),
    ("max_2step_jump", 100.0, "percentage points"),
    ("collapse_dur_10_90", 1.0, "protocol evaluation windows"),
)


def recipe_audit(root: Path = ROOT):
    d = pd.read_csv(root / RECIPE_SOURCE)
    if d.duplicated(["seed", "recipe"]).any():
        raise ValueError("Recipe records must be unique within seed and recipe.")
    audit = d[["seed", "recipe", *RECIPE_GEOMETRY_FIELDS]].copy()
    audit["absolute_mean_median_gap"] = (audit.mu_d0 - audit.d_med).abs()
    audit["sd_implied_by_same_sample_mean_cv"] = audit.mu_d0 * audit.geom_cv
    audit["incompatible_same_distribution_interpretation"] = (
        audit.absolute_mean_median_gap > audit.sd_implied_by_same_sample_mean_cv + 1e-6
    )
    audit["distance_sample_provenance"] = "unresolved; individual samples and original statistic generator unavailable"
    grouped = audit.groupby("recipe", sort=True)
    summary = grouped.incompatible_same_distribution_interpretation.agg(
        n_incompatible="sum", n_seed_rows="count"
    ).reset_index()
    summary["n_compatible_with_necessary_bound_only"] = summary.n_seed_rows - summary.n_incompatible
    summary["supports_joint_distance_interpretation"] = False

    ce = d[d.recipe.eq("2_Standard_CE")].set_index("seed").sort_index()
    sn = d[d.recipe.eq("5_SN_CosineETF_LS0.20")].set_index("seed").sort_index()
    if not ce.index.equals(sn.index) or len(ce) != 10:
        raise ValueError("The dynamic contrast requires the same ten paired recipe seeds.")
    pairs, comparisons = [], []
    for endpoint, scale, units in DYNAMIC_ENDPOINTS:
        delta = (sn[endpoint] - ce[endpoint]) * scale
        n = len(delta)
        half = stats.t.ppf(0.975, n - 1) * delta.std(ddof=1) / np.sqrt(n)
        for seed in ce.index:
            pairs.append({
                "seed": int(seed), "endpoint": endpoint,
                "contrast": "SN_ETF_LS_minus_CE", "unit": units,
                "CE": float(ce.loc[seed, endpoint] * scale),
                "SN_ETF_LS": float(sn.loc[seed, endpoint] * scale),
                "paired_difference": float(delta.loc[seed]),
            })
        comparisons.append({
            "endpoint": endpoint, "contrast": "SN_ETF_LS_minus_CE", "unit": units,
            "n_paired_seeds": n, "CE_mean": float(ce[endpoint].mean() * scale),
            "SN_ETF_LS_mean": float(sn[endpoint].mean() * scale),
            "mean_difference": float(delta.mean()), "ci95_low": float(delta.mean() - half),
            "ci95_high": float(delta.mean() + half),
            "n_negative": int((delta < -1e-9).sum()), "n_tied": int((delta.abs() <= 1e-9).sum()),
            "n_positive": int((delta > 1e-9).sum()),
            "nominal_paired_t_p": float(stats.ttest_rel(sn[endpoint], ce[endpoint]).pvalue),
            "interval_method": "paired Student t interval across ten training seeds; df=9",
            "analysis_status": "post hoc dynamic-endpoint reanalysis; no new independent experiment",
        })
    return audit, summary, pd.DataFrame(pairs), pd.DataFrame(comparisons)


def pa_replay(root: Path = ROOT):
    replay = pd.read_csv(root / PA_SOURCE)
    if len(replay) != 5 or replay.duplicated(["sched", "seed"]).any():
        raise ValueError("The PA replay must contain five unique model-schedule records.")
    records, trajectories = [], []
    for row in replay.itertuples(index=False):
        risk = np.asarray([getattr(row, f"t{t}") for t in range(25)], dtype=float)
        counts = np.rint(risk * WAVEFORMS_PER_WINDOW).astype(int)
        if not np.allclose(counts / WAVEFORMS_PER_WINDOW, risk, atol=1e-12, rtol=0):
            raise ValueError("A PA replay risk does not correspond to integer errors among 180 waveforms.")
        where = np.flatnonzero(risk >= THRESHOLD)
        event = bool(len(where))
        if event:
            t = int(where[0])
            arrival = 0.0 if t == 0 else float((t - 1) + (THRESHOLD - risk[t - 1]) / (risk[t] - risk[t - 1]))
        else:
            arrival = HORIZON
        if not np.isclose(arrival, row.t_obs, atol=1e-10, rtol=0):
            raise ValueError("PA replay crossing disagrees with its supplied endpoint.")
        supplied_event = str(row.crossed).lower() in ("true", "1")
        if event != supplied_event or not np.isclose(risk.max(), row.max_error, atol=1e-12, rtol=0):
            raise ValueError("PA replay event/max-risk summary disagrees with the supplied trajectory.")
        records.append({
            "sched": row.sched, "seed": int(row.seed), "replay_crossed": event,
            "replay_t_obs_capped": arrival, "max_error_count": int(counts.max()),
            "n_waveforms_per_window": WAVEFORMS_PER_WINDOW, "max_observed_risk": float(risk.max()),
            "end_observed_risk": float(risk[-1]),
        })
        for t, (r, count) in enumerate(zip(risk, counts)):
            trajectories.append({"sched": row.sched, "seed": int(row.seed), "window": t,
                                 "n_errors": int(count), "n_waveforms": WAVEFORMS_PER_WINDOW,
                                 "risk": float(r), "threshold_risk": THRESHOLD})
    return pd.DataFrame(records), pd.DataFrame(trajectories)


def arrival_data(root: Path = ROOT):
    raw = pd.read_csv(root / ARRIVAL_SOURCE)
    if raw.duplicated(["sched", "seed"]).any() or len(raw) != 30:
        raise ValueError("Arrival source must contain 30 unique model-schedule records.")
    if not raw.t_pred_fp.between(0, HORIZON).all() or not raw.t_obs.between(0, HORIZON).all():
        raise ValueError("Stored prediction and observation must use the supplied [0,24] horizon.")
    d = raw.rename(columns={"t_pred_fp": "t_pred_source_rounded",
                            "t_obs": "t_obs_or_horizon_source_rounded", "err": "err_source_rounded"})
    replay, _ = pa_replay(root)
    d = d.merge(replay, on=["sched", "seed"], how="left", validate="one_to_one")
    has_replay = d.replay_t_obs_capped.notna()
    if has_replay.sum() != 5 or not np.allclose(
            d.loc[has_replay, "t_obs_or_horizon_source_rounded"],
            d.loc[has_replay, "replay_t_obs_capped"], atol=0.00051, rtol=0):
        raise ValueError("PA replay does not match all five original rounded observation endpoints.")
    d["crossed_within_horizon"] = d.t_obs_or_horizon_source_rounded < HORIZON
    d.loc[has_replay, "crossed_within_horizon"] = d.loc[has_replay, "replay_crossed"].astype(bool)
    at_horizon_without_replay = (d.t_obs_or_horizon_source_rounded == HORIZON) & ~has_replay
    if at_horizon_without_replay.any():
        raise ValueError("An observation at the horizon needs trajectory evidence to distinguish crossing from censoring.")
    d["right_censored"] = ~d.crossed_within_horizon
    d["horizon_windows"] = HORIZON
    d["threshold_risk"] = THRESHOLD
    d["t_pred_capped"] = d.t_pred_source_rounded.clip(lower=0, upper=HORIZON)
    d["t_obs_capped"] = d.t_obs_or_horizon_source_rounded
    d["observed_crossing_time"] = d.t_obs_capped.where(d.crossed_within_horizon)
    d["abs_capped_arrival_error"] = (d.t_pred_capped - d.t_obs_capped).abs()
    d["trusted"] = d.t0_gate_trusted.astype(str).str.lower().isin(["true", "1"])
    d["event_evidence"] = np.where(has_replay, "25-window PA-heavy risk replay; original endpoint agreement checked",
                                    "original endpoint below 24; supplied generator assigns 24 to non-crossings")
    d["primary_estimand"] = "arrival endpoint capped at 24 windows on both sides"
    return d


def arrival_metric_row(d: pd.DataFrame, label: str, analysis: str):
    err = d.t_pred_capped - d.t_obs_capped
    sse = float(np.square(err).sum())
    sst = float(np.square(d.t_obs_capped - d.t_obs_capped.mean()).sum())
    return {"set": label, "analysis": analysis, "n_model_schedule_evaluations": len(d),
            "n_independent_training_seeds": int(d.seed.nunique()),
            "n_observed_crossings": int(d.crossed_within_horizon.sum()),
            "n_right_censored": int(d.right_censored.sum()), "horizon_windows": HORIZON,
            "mae": float(err.abs().mean()), "MSE": sse / len(d), "SSE": sse,
            "SST_within_set": sst, "zero_fit_r2": 1 - sse / sst,
            "pearson_r": float(np.corrcoef(d.t_obs_capped, d.t_pred_capped)[0, 1]),
            "mean_observed_capped_arrival": float(d.t_obs_capped.mean())}


def arrival_summaries(d: pd.DataFrame):
    primary = "primary: both arrival endpoints capped at 24 windows"
    sensitivity = "sensitivity: observed crossings only; conditions on an observed event"
    return pd.DataFrame([
        arrival_metric_row(d, "All schedules (capped)", primary),
        arrival_metric_row(d[d.trusted], "Gate-passing schedules (capped)", primary),
        arrival_metric_row(d[d.crossed_within_horizon], "Observed crossings only", sensitivity),
        arrival_metric_row(d[d.trusted & d.crossed_within_horizon], "Gate-passing observed crossings", sensitivity),
    ])


def arrival_schedule_summary(d: pd.DataFrame):
    rows = []
    for schedule, g in d.groupby("sched", sort=False):
        rows.append({"schedule": schedule, "n_model_schedule_evaluations": len(g),
                     "n_independent_training_seeds": int(g.seed.nunique()),
                     "n_observed_crossings": int(g.crossed_within_horizon.sum()),
                     "n_right_censored": int(g.right_censored.sum()), "horizon_windows": HORIZON,
                     "predicted_capped_mean": float(g.t_pred_capped.mean()),
                     "predicted_capped_sd": float(g.t_pred_capped.std(ddof=1)),
                     "observed_capped_mean": float(g.t_obs_capped.mean()),
                     "observed_capped_sd": float(g.t_obs_capped.std(ddof=1)),
                     "capped_mae": float(g.abs_capped_arrival_error.mean()),
                     "gate_pass": int(g.trusted.sum())})
    return pd.DataFrame(rows)


def build(output_dir: Path, root: Path = ROOT):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit, geometry_summary, pairs, comparisons = recipe_audit(root)
    d = arrival_data(root)
    _, trajectory = pa_replay(root)
    outputs = {
        "recipe_distance_compatibility_by_seed.csv": audit,
        "recipe_distance_compatibility_by_recipe.csv": geometry_summary,
        "recipe_dynamic_paired_rows.csv": pairs,
        "recipe_dynamic_paired_summary.csv": comparisons,
        "physical_arrival_censoring_rows.csv": d,
        "physical_arrival_metrics.csv": arrival_summaries(d),
        "physical_arrival_schedule_summary.csv": arrival_schedule_summary(d),
        "physical_arrival_pa_trajectory_rows.csv": trajectory,
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / name, index=False, float_format="%.12g", lineterminator="\n")
    inputs = [RECIPE_SOURCE, ARRIVAL_SOURCE, PA_SOURCE, PROVENANCE_SOURCE]
    meta = {
        "analysis_status": "deterministic reanalysis of supplied source records; no training",
        "inputs": [{"path": name, "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
                   for name in inputs],
        "geometry": {"n_seed_rows": len(audit), "n_incompatible": int(audit.incompatible_same_distribution_interpretation.sum()),
                     "necessary_bound": "abs(mean-median) <= standard deviation = mean * CV for the same positive-distance distribution",
                     "root_cause": "unresolved: individual distances and original recipe statistic generator were not recovered",
                     "interpretation": "The test rejects the joint same-distribution interpretation. Passing rows do not validate the missing sample definitions. No corrected distance values are imputed. Recipe geometry columns are preserved in source data and this audit, but excluded from current recipe mechanism claims and plots."},
        "arrival": {"horizon_windows": HORIZON, "threshold_risk": THRESHOLD,
                    "n_model_schedule_evaluations": len(d), "n_independent_training_seeds": int(d.seed.nunique()),
                    "n_observed_crossings": int(d.crossed_within_horizon.sum()), "n_right_censored": int(d.right_censored.sum()),
                    "primary_estimand": "T_24=min(T,24) and predicted T_24 on the same horizon; non-crossing observation at 24 is right censored for the uncapped T",
                    "prediction_algorithm": "0 if initial predicted risk >= 0.25; 24 if predicted risk at 24 < 0.25; otherwise brentq on [0,24]. This does not establish root uniqueness or exact stochastic first passage.",
                    "observation_algorithm": "first sampled window with empirical risk >= 0.25, linearly interpolated from the preceding window; otherwise right-censored at 24",
                    "sensitivity": "29 observed crossings only, and the 24 gate-passing members of that subset; conditional summaries, not an estimate of unobserved crossing times",
                    "rounding": "Metrics use the source endpoint times rounded to 0.001 window. Original err was rounded separately and is retained only as source provenance.",
                    "PA_evidence": "Same-model PA-heavy review replay; all five interpolated/capped endpoints match the original records to 0.00051 window. Seed 2404 has maximum 42/180 < 0.25 across all 25 windows."},
        "outputs": sorted(outputs),
    }
    (output_dir / "geometry_arrival_audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reproduction/data/v13")
    args = parser.parse_args(argv)
    meta = build(args.output_dir.resolve())
    print(json.dumps({"geometry_rows": meta["geometry"]["n_seed_rows"],
                      "geometry_incompatible": meta["geometry"]["n_incompatible"],
                      "arrival_crossed": meta["arrival"]["n_observed_crossings"],
                      "arrival_censored": meta["arrival"]["n_right_censored"]}, indent=2))


if __name__ == "__main__":
    main()
