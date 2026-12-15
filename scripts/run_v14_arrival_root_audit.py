#!/usr/bin/env python3
"""Audit first crossings of the original physical-RF local-moment predictor.

The --run mode executes the hash-checked original five-seed, six-schedule
generator after inserting one observational callback. Sampling, training,
class pooling, variance floors and the original endpoint/brentq rule are left
unchanged. The callback saves the *actual* arrays used by that rule. The
--audit-cache mode repeats only the numerical curve audit from those arrays.

Root counts are numerical observations on a fixed dense grid, refined by
brentq; they are not a proof of global monotonicity for arbitrary parameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

SOURCE = REPO / "experiments/reproduction/_impl/run_physical_rf_local_moment_arrival.py"
SOURCE_SHA256 = "f450fc6c0b230f922beccfc039ddd6b91255e1b4eacbad0a70212b8cc4033660"
REFERENCE = REPO / "data/v5/physical_rf_local_moment_arrival.csv"
THRESHOLD = 0.25
GRID_STEP = 0.001


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def risk_curve(t: np.ndarray, m0: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """The original predictor, including its t=0 branch and 1e-6 offset."""
    t = np.asarray(t, dtype=float)
    answer = np.empty(len(t), dtype=float)
    for start in range(0, len(t), 2048):
        tt = t[start:start + 2048]
        z = -(m0[:, None] + mu[:, None] * tt) / np.sqrt(var[:, None] * tt + 1e-6)
        answer[start:start + len(tt)] = ndtr(z).mean(axis=0)
    answer[t <= 1e-8] = np.mean(m0 <= 0)
    return answer


def audit_one(path: Path, output: Path) -> dict:
    with np.load(path, allow_pickle=False) as arrays:
        a = {key: arrays[key] for key in arrays.files}
    m0, mu, var = a["m0_single"], a["mu_m"], a["var_m"]
    assert m0.shape == mu.shape == var.shape == (240,)
    assert np.all(var >= 1e-5)
    # Include the original t<=1e-8 branch boundary and a log-spaced near-zero
    # grid, followed by uniform 0.001-window spacing through the 24-window cap.
    grid = np.unique(np.concatenate((
        [0.0, 1e-8, np.nextafter(1e-8, np.inf)],
        np.geomspace(1e-8, GRID_STEP, 501),
        np.linspace(GRID_STEP, 24.0, 24000),
    )))
    risks = risk_curve(grid, m0, mu, var)
    residual = risks - THRESHOLD

    def objective(t: float) -> float:
        return float(risk_curve(np.array([t]), m0, mu, var)[0] - THRESHOLD)

    roots = []
    for i in np.flatnonzero(residual[:-1] * residual[1:] < 0):
        roots.append(float(brentq(objective, grid[i], grid[i + 1], xtol=1e-12)))
    roots.extend(float(x) for x in grid[residual == 0])
    roots = sorted(roots)
    distinct = []
    for x in roots:
        if not distinct or x - distinct[-1] > 1e-7:
            distinct.append(x)
    roots = distinct
    reached = bool(np.any(risks >= THRESHOLD))
    first = 0.0 if risks[0] >= THRESHOLD else (roots[0] if roots else None)
    original = float(a["t_pred_original"])
    branch = (
        "initial_at_or_above_threshold" if risks[0] >= THRESHOLD
        else "endpoint_below_threshold_cap" if risks[-1] < THRESHOLD
        else "brentq_endpoint_bracket"
    )
    if branch == "brentq_endpoint_bracket":
        first_match = bool(first is not None and abs(original - first) < 1e-7)
    else:
        first_match = None
    directions = []
    for root in roots:
        before, after = max(0.0, root - 1e-5), min(24.0, root + 1e-5)
        directions.append("up" if objective(after) >= objective(before) else "down")
    # Store every curve, including non-monotone ones and any failures.
    np.savez_compressed(output / "curves" / path.name,
                        time=grid, predicted_risk=risks,
                        detected_roots=np.asarray(roots))
    row = {
        "seed": int(a["seed"]), "sched": str(a["sched"]),
        "n_anchors": len(m0), "variance_rate_floor": 1e-5,
        "time_grid_points": len(grid), "regular_grid_step": GRID_STEP,
        "predicted_risk_t0": float(risks[0]),
        "predicted_risk_t24": float(risks[-1]),
        "maximum_predicted_risk": float(risks.max()),
        "minimum_grid_risk_increment": float(np.diff(risks).min()),
        "grid_nondecreasing_tol_1e9": bool(np.all(np.diff(risks) >= -1e-9)),
        "detected_root_count": len(roots),
        "detected_roots_json": json.dumps(roots),
        "crossing_directions_json": json.dumps(directions),
        "first_25pct_reach": first,
        "original_prediction_full_precision": original,
        "original_selection_branch": branch,
        "brentq_selected_first_detected_root": first_match,
        "endpoint_rule_missed_earlier_crossing": bool(risks[-1] < THRESHOLD and reached),
        "observed_arrival_full_precision": float(a["t_obs_original"]),
        "observed_any_crossing": bool(np.max(a["observed_risks"]) >= THRESHOLD),
        "input_cache_sha256": digest(path),
    }
    print(f"{row['seed']} {row['sched']}: roots={len(roots)}, "
          f"first={first}, original={original:.9g}, branch={branch}", flush=True)
    return row


def compare_reference(output: Path) -> dict:
    source = pd.read_csv(REFERENCE)
    rerun = pd.read_csv(output / "original_outputs/physical_rf_local_moment_arrival.csv")
    merged = source.merge(rerun, on=["seed", "sched"], suffixes=("_source", "_rerun"), validate="one_to_one")
    numeric = ["t_pred_fp", "t_obs", "err", "theta_wrap_t0", "xi_ito_t0"]
    rows, maxima = [], {}
    for field in numeric:
        delta = merged[field + "_rerun"] - merged[field + "_source"]
        maxima[field] = float(delta.abs().max())
    for _, r in merged.iterrows():
        rec = {"seed": r["seed"], "sched": r["sched"]}
        for field in numeric:
            rec[field + "_source"] = r[field + "_source"]
            rec[field + "_rerun"] = r[field + "_rerun"]
            rec[field + "_difference"] = r[field + "_rerun"] - r[field + "_source"]
        rec["gate_agrees"] = bool(r["t0_gate_trusted_source"] == r["t0_gate_trusted_rerun"])
        rows.append(rec)
    pd.DataFrame(rows).to_csv(output / "source_record_comparison.csv", index=False)
    return {"source_path": str(REFERENCE.relative_to(REPO)), "source_sha256": digest(REFERENCE),
            "records_compared": len(merged),
            "source_numeric_decimal_places": 3,
            "max_abs_differences_at_source_precision": maxima,
            "all_numeric_fields_equal_at_source_precision": all(x == 0 for x in maxima.values()),
            "all_gates_equal": all(x["gate_agrees"] for x in rows)}


def run_instrumented(output: Path) -> None:
    if digest(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("The original generator hash differs; inspect the change before instrumenting it.")
    source = SOURCE.read_text()
    anchor = "            ito_rows.append({"
    if source.count(anchor) != 1:
        raise RuntimeError("The expected single observational insertion point is absent.")
    # This hook follows all original calculations and precedes only row storage.
    # It uses no random-number generators and does not modify model or arrays.
    insertion = (
        "            _capture_actual_inputs(sd_i, snm, dth, y_anc, m0_single, "
        "mu_m, var_m, t_pred, t_obs, rc)\n"
    )
    instrumented = source.replace(anchor, insertion + anchor)

    def capture(seed, schedule, dtheta, classes, m0, mu, var, t_pred, t_obs, risks):
        name = f"seed{seed}_{schedule}.npz"
        path = output / "inputs" / name
        np.savez_compressed(path, seed=np.array(seed), sched=np.array(schedule),
                            dtheta=dtheta, anchor_class=classes, m0_single=m0,
                            mu_m=mu, var_m=var, t_pred_original=np.array(t_pred),
                            t_obs_original=np.array(t_obs), observed_risks=risks)
        print(f"Captured original predictor inputs: {seed} {schedule}", flush=True)

    namespace = {"__name__": "_v14_original_arrival_observed", "__file__": str(SOURCE),
                 "_capture_actual_inputs": capture}
    exec(compile(instrumented, str(SOURCE), "exec"), namespace)
    namespace["run"](SimpleNamespace(output_dir=output / "original_outputs"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="Execute the original training and simulation, then audit all 30 curves.")
    mode.add_argument("--audit-cache", action="store_true", help="Audit already generated input arrays; no model training.")
    parser.add_argument("--output-dir", type=Path, default=REPO / "outputs/arrival_root_audit")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    for part in ("inputs", "curves", "original_outputs"):
        (output / part).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.run:
        run_instrumented(output)
    paths = sorted((output / "inputs").glob("seed*_Pwr_*.npz"))
    if len(paths) != 30:
        raise RuntimeError(f"Expected the fixed 5 x 6 design (30 records), found {len(paths)}.")
    rows = [audit_one(p, output) for p in paths]
    if {r["seed"] for r in rows} != {2401, 2402, 2403, 2404, 2405}:
        raise RuntimeError("The cached seeds do not match the original five-seed design.")
    if len({(r["seed"], r["sched"]) for r in rows}) != 30:
        raise RuntimeError("Duplicate seed/schedule combinations found.")
    table = pd.DataFrame(rows)
    table.to_csv(output / "arrival_root_audit_rows.csv", index=False, float_format="%.12g")
    original_brentq = table[table.original_selection_branch == "brentq_endpoint_bracket"]
    summary = {
        "protocol": "Original five model seeds and six physical schedules; observation-only callback after original calculations.",
        "scope": "Numerical audit of the original local-moment prediction curves; no independent replicate or general monotonicity theorem.",
        "source_generator": str(SOURCE.relative_to(REPO)),
        "source_generator_sha256": digest(SOURCE),
        "audit_script_sha256": digest(Path(__file__)),
        "mode": "original_generator_training_and_audit" if args.run else "cached_array_audit_only",
        "source_record_comparison": compare_reference(output),
        "n_curves": len(rows), "independently_trained_model_seeds": 5,
        "seed_list": [2401, 2402, 2403, 2404, 2405],
        "threshold": THRESHOLD, "horizon": 24,
        "regular_grid_step": GRID_STEP, "near_zero_log_grid_points": 501,
        "root_count_frequencies": {str(k): int(v) for k, v in table.detected_root_count.value_counts().sort_index().items()},
        "original_brentq_calls": len(original_brentq),
        "brentq_first_detected_root_matches": int(original_brentq.brentq_selected_first_detected_root.sum()),
        "endpoint_missed_earlier_crossing_count": int(table.endpoint_rule_missed_earlier_crossing.sum()),
        "grid_nondecreasing_count": int(table.grid_nondecreasing_tol_1e9.sum()),
        "observed_crossing_count": int(table.observed_any_crossing.sum()),
        "runtime_seconds": round(time.monotonic() - started, 3),
        "python": platform.python_version(), "numpy": np.__version__,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
