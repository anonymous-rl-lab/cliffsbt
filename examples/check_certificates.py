#!/usr/bin/env python3
"""Run the twelve fixed S1 checks using the installed package.

Usage:
    python examples/check_certificates.py --output run_outputs/certificates.json

No training or downloads. The cases check algebra and implementation; they
are not application results or a confidence-coverage study. Omitting --output
prints the full JSON result and does not write a file.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from bt_monitor import certificates as cc


def binary_probabilities(signed_margin: np.ndarray) -> np.ndarray:
    m = np.asarray(signed_margin, dtype=np.float64)
    if np.any(np.abs(m) > 1.0):
        raise ValueError("Signed probability margin outside [-1,1].")
    return np.column_stack(((1.0 + m) / 2.0, (1.0 - m) / 2.0))


def labelled_case(name: str, m0: np.ndarray, m1: np.ndarray, m2: np.ndarray) -> dict:
    labels = np.zeros(len(m0), dtype=int)
    audit = cc.labelled_panel_diagnostic(
        binary_probabilities(m0), binary_probabilities(m1),
        binary_probabilities(m2), labels,
    )
    err = audit["actual_absolute_error"]
    ub = audit["empirical_panel_certificate"]["conditional_bound"]
    assert err <= ub + 2e-12, (name, err, ub)
    assert err <= audit["posthoc_bound"] + 2e-12
    return {"case": name, "passed": True, **audit}


def run_fixed_cases() -> dict:
    rows: list[dict] = []

    # Historical error -> currently correct -> remains correct. A current-only
    # folding correction would miss this false crossing signal.
    rows.append(labelled_case(
        "historical_recovery",
        np.full(4, -0.20), np.full(4, 0.08), np.full(4, 0.36),
    ))
    assert math.isclose(rows[-1]["actual_absolute_error"], 1.0)

    # Concentrated observed margin: the empirical tube covers all mass without
    # inventing a finite empirical density.
    h = 2.0 ** -20
    rows.append(labelled_case(
        "concentrated_kinematic_remainder",
        np.full(8, h), np.full(8, h), np.full(8, -h),
    ))
    assert math.isclose(rows[-1]["actual_absolute_error"], 1.0)

    # In K>=3 the observed top-2 proxy is not the absolute true margin.
    p0 = np.tile([0.6, 0.3, 0.1], (4, 1))
    p1 = np.tile([0.4, 0.35, 0.25], (4, 1))
    p2 = np.tile([0.15, 0.2, 0.65], (4, 1))
    y = np.full(4, 2, dtype=int)
    audit = cc.labelled_panel_diagnostic(p0, p1, p2, y)
    assert np.allclose(cc.top2_margin(p0), 0.3)
    assert np.allclose(cc.signed_probability_margin(p0, y), -0.5)
    assert audit["actual_absolute_error"] <= audit["empirical_panel_certificate"]["conditional_bound"] + 2e-12
    rows.append({
        "case": "multiclass_folding_and_recovery", "passed": True,
        "top2_previous": 0.3, "true_margin_previous": -0.5, **audit,
    })

    # Fixed midpoint realization of the previously identified rare-block
    # continuous crossover construction. This is a finite-panel check.
    n = 512
    p = 1.0 / 32.0
    k = int(n * p / 2.0)
    d = 2.0 ** -30
    a = 0.125
    u = (np.arange(k) + 0.5) * d / k
    rest = 0.75 + 0.1 * (np.arange(n - 2 * k) + 0.5) / (n - 2 * k)
    m1 = np.concatenate((a + u, a + 2.0 * d + u, rest))
    m0 = np.concatenate((2.0 * a + 5.0 * d + 3.0 * u,
                         2.0 * a + d + 3.0 * u, rest))
    rows.append(labelled_case("rare_block_nonzero_L1_crossover", m0, m1, 2.0 * m1 - m0))
    assert math.isclose(rows[-1]["actual_delta_R"], 0.015625, abs_tol=1e-12)

    # Unequal-size integration: compare exact rational-rank intervals with an
    # independently expanded common-multiple representation.
    u0 = np.array([0.20, 0.80])
    u1 = np.array([0.05, 0.25, 0.65])
    exact = cc.canonical_step(u0, u1)
    expanded = cc.canonical_step(np.repeat(u0, 3), np.repeat(u1, 2))
    assert math.isclose(exact.phcm, expanded.phcm, abs_tol=1e-14)
    assert math.isclose(exact.icm, expanded.icm, abs_tol=1e-14)
    assert math.isclose(float(np.dot(exact.weights, exact.q_prev)), u0.mean(), abs_tol=1e-14)
    assert math.isclose(float(np.dot(exact.weights, exact.q_curr)), u1.mean(), abs_tol=1e-14)
    rows.append({
        "case": "exact_unequal_size_quantile_integral", "passed": True,
        "canonical": exact.summary(), "expanded_phcm": expanded.phcm,
        "weights": exact.weights.tolist(),
    })

    # The open band excludes both zero and delta, including atoms there.
    gated = cc.canonical_step([0.1, 0.2, 0.3], [0.0, 0.35, 1.0], delta=0.35)
    assert gated.band_mass == 0.0 and gated.phcm == 0.0 and gated.icm == 0.0
    rows.append({"case": "open_band_endpoint_atoms", "passed": True, **gated.summary()})

    # Test the left-limit, not the right-side value at a tube step.
    st = cc.canonical_step([0.1, 0.2], [0.1, 0.2])
    tube = cc.empirical_tube_infimum(st, eta_bound=0.02, horizon_times_sigma=0.005)
    assert math.isclose(tube["bound"], 0.005 / 0.08, abs_tol=1e-14)
    assert tube["optimizer_kind"] == "left step limit"
    rows.append({"case": "empirical_markov_left_limit", "passed": True, **tube})

    # The constrained analytic formula must retain its radius, even when L=0.
    zero_l = cc.constrained_small_ball_tube(
        small_ball_L=0.0, radius=0.1, remainder_abs_ub=0.02, total_l1_error=0.001,
    )
    assert math.isclose(zero_l["bound"], 0.0125, abs_tol=1e-14)
    interior = cc.constrained_small_ball_tube(
        small_ball_L=2.0, radius=1.0, remainder_abs_ub=0.005, total_l1_error=0.004,
    )
    assert math.isclose(interior["bound"], 0.02 + 2.0 * math.sqrt(0.016), abs_tol=1e-14)
    endpoint = cc.constrained_small_ball_tube(
        small_ball_L=2.0, radius=0.02, remainder_abs_ub=0.005, total_l1_error=0.004,
    )
    assert math.isclose(endpoint["bound"], 0.08 + 0.004 / 0.015, abs_tol=1e-14)
    outside = cc.constrained_small_ball_tube(
        small_ball_L=2.0, radius=0.005, remainder_abs_ub=0.005, total_l1_error=0.004,
    )
    assert outside["bound"] == 1.0
    rows.append({
        "case": "constrained_population_tube_branches", "passed": True,
        "zero_L": zero_l, "interior": interior, "radius_endpoint": endpoint,
        "insufficient_radius": outside,
    })

    # Missing assumptions never become zero-valued caps.
    missing = cc.finite_panel_certificate([0.2, 0.3], [0.1, 0.2])
    assert not missing["is_certified"] and missing["conditional_bound"] is None
    no_pop = cc.population_plugin_certificate([0.2, 0.3], [0.1, 0.2])
    assert not no_pop["is_certified"] and no_pop["conditional_bound"] is None
    wrong_panel = cc.finite_panel_certificate(
        [0.1, 0.2], [0.1, 0.2, 0.3],
        prev_error_rate_ub=0, curr_error_rate_ub=0, crossover_l1_ub=0,
        out_of_band_jump_ub=0, remainder_abs_ub=0,
        same_latent_panel=True, assume_empirical_caps_valid=True,
    )
    assert not wrong_panel["is_certified"]
    shape_rejected = False
    try:
        cc.canonical_step([[0.8, 0.2]], [[0.7, 0.3]])
    except ValueError:
        shape_rejected = True
    assert shape_rejected
    rows.append({
        "case": "missing_caps_scope_and_shape_guards", "passed": True,
        "panel_missing": missing["missing_assumptions"],
        "population_missing": no_pop["missing_assumptions"],
        "unequal_panel_missing": wrong_panel["missing_assumptions"],
        "two_dimensional_input_rejected": shape_rejected,
    })

    # Fixed-time IID-panel transfer has a separately attested sampling scope.
    panel = cc.finite_panel_certificate(
        np.full(128, 0.8), np.full(128, 0.8),
        prev_error_rate_ub=0, curr_error_rate_ub=0, crossover_l1_ub=0,
        out_of_band_jump_ub=0, remainder_abs_ub=0,
        same_latent_panel=True, assume_empirical_caps_valid=True,
    )
    denied = cc.iid_panel_population_transfer(panel)
    assert not denied["is_certified"]
    transferred = cc.iid_panel_population_transfer(
        panel, iid_trajectories=True, fixed_time_and_horizon=True,
    )
    expected_slack = 2.0 * math.sqrt(math.log(40.0) / 256.0)
    assert math.isclose(transferred["hoeffding_slack"], expected_slack, abs_tol=1e-14)
    rows.append({
        "case": "fixed_time_iid_panel_transfer", "passed": True,
        "without_attestation": denied, "with_declared_conditions": transferred,
    })

    # One reproducible IID draw from a population with KNOWN conditions:
    # q_prev=q_curr=q_future~Uniform(.25,.30) on true latent trajectories.
    # Unpaired batches independently observe the same marginal; sigma=eta=0,
    # all errors and fast jumps are zero, and L=0 is valid for radius=.24.
    # This checks implementation against a known target, not coverage.
    rng = np.random.default_rng(20261214)
    pop_prev = rng.uniform(0.25, 0.30, 4096)
    pop_curr = rng.uniform(0.25, 0.30, 3072)
    pop = cc.population_plugin_certificate(
        pop_prev, pop_curr,
        prev_population_error_ub=0, curr_population_error_ub=0,
        population_crossover_l1_ub=0, population_out_of_band_jump_ub=0,
        population_remainder_abs_ub=0,
        projected_small_ball_L=0, projected_small_ball_radius=0.24,
        iid_within_each_batch=True, assume_population_conditions_valid=True,
        fixed_model_time_and_horizon=True,
    )
    assert abs(pop["observable"]["phcm"]) <= pop["conditional_bound"]
    assert pop["conditional_bound"] < 1.0
    rows.append({
        "case": "known_population_single_draw_unequal_batches", "passed": True,
        "role": "implementation check; not a confidence-coverage experiment",
        "true_population_delta_R": 0.0, "certificate": pop,
    })

    # Use the shipped compatibility optimizer; exact enumeration supplies an
    # independent optimal surrogate value and makes the positive offset visible.
    from bt_monitor import phase_space as legacy
    x = np.array([[0.0], [0.15], [0.45], [0.65], [0.85], [1.0]])
    xb = np.array([[0.05], [0.75]])
    cells = np.array([0, 0, 0, 1, 1, 1])
    counts = np.array([3.0, 1.0])
    shear = np.array([0.1, 0.2, 0.7, 0.9, 0.5, 0.3])
    sim, base = legacy._build_facility_similarity_matrix(x, xb)
    def objective(indices) -> float:
        return legacy.evaluate_submodular_objective(
            indices, sim, base, cells, counts, shear, 0.5,
        )
    chosen = legacy.lambda_adaptive_facility_select(
        x, xb, cells, counts, shear, budget=2, fixed_gshear=0.5,
    )
    f0 = objective([])
    fg = objective(chosen)
    optimum = max(objective(s) for s in combinations(range(len(x)), 2))
    assert f0 > 0.0
    assert fg - f0 >= (1.0 - math.exp(-1.0)) * (optimum - f0) - 1e-12
    # The legacy population field is intentionally disabled in the compatibility API.
    old = legacy.phcm_prospective_risk_certificate(
        np.full(4, 0.2), np.full(4, 0.2),
        prev_error_rate_ub=0, curr_error_rate_ub=0, sigma_cross_l1_ub=0,
        out_of_band_jump_ub=0, eta_max_ub=0, projected_density_ub=1,
    )
    assert old.population_high_prob_upper_bound is None
    rows.append({
        "case": "normalized_surrogate_and_legacy_scope", "passed": True,
        "selected": chosen.tolist(), "F_empty": f0, "F_greedy": fg,
        "F_optimum": optimum, "greedy_increment": fg - f0,
        "optimal_increment": optimum - f0,
        "legacy_population_field": old.population_high_prob_upper_bound,
    })

    output = {
        "reference_version": cc.__version__,
        "purpose": "fixed algebraic and implementation checks aligned to Supplementary Note 1",
        "number_of_case_groups": len(rows),
        "passed_case_groups": sum(bool(row["passed"]) for row in rows),
        "training_executed": False,
        "population_coverage_claimed_from_tests": False,
        "new_application_results": False,
        "cases": rows,
    }
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write full JSON to this path")
    args = parser.parse_args(argv)
    output = run_fixed_cases()
    text = json.dumps(output, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(json.dumps({
            "passed": output["passed_case_groups"],
            "total": output["number_of_case_groups"],
            "output": str(args.output),
            "training_executed": False,
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
