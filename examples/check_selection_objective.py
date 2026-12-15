#!/usr/bin/env python3
"""Reproduce the v13 formula-to-code check for the logarithmic selector.

Seven fixed configurations enumerate all subsets of seven candidates. The
check compares the normalized formula and its marginal gains with the shipped
evaluator, checks diminishing returns, and compares each of three greedy gains
with exhaustive alternatives. It trains no model and changes no input data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bt_monitor import phase_space as ps


def check_selection_objective() -> dict:
    """Run exactly the seven fixed configurations used in the v13 revision."""
    x = np.array([[0.00, 0.00], [0.15, 0.20], [0.42, -0.10], [0.62, 0.15],
                  [0.88, -0.17], [1.10, 0.25], [1.35, -0.05]])
    existing = np.array([[0.08, 0.04], [0.95, 0.10]])
    cells = np.array([0, 0, 1, 1, 1, 2, 2])
    counts = np.array([0., 3., 7.])
    base_scores = np.array([0.03, 0.30, 0.70, 0.90, 0.40, 0.80, 0.10])
    n_candidates, n_cells = len(x), len(counts)
    configurations = [
        (0.0, .55, .65, base_scores, existing),
        (0.37, .55, .65, base_scores, existing),
        (1.0, .55, .65, base_scores, existing),
        (0.50, .40, .50, base_scores, existing),
        (0.50, .70, .80, base_scores, existing),
        (0.50, .55, .65, np.zeros(n_candidates), existing),
        (0.50, .55, .65, base_scores, np.empty((0, 2))),
    ]
    tolerance = 2e-14
    max_value_error = max_marginal_error = max_greedy_gap = 0.0
    max_diminishing_violation = 0.0
    subset_checks = marginal_checks = diminishing_checks = 0
    ratios = []

    for gate, alpha_v, alpha_s, scores, xb in configurations:
        n_star, gamma = 3.0, 0.5
        kernel, baseline = ps._build_facility_similarity_matrix(x, xb)
        omega = (scores ** 2 / (scores @ scores) if scores @ scores > 1e-12
                 else np.full(n_candidates, 1 / n_candidates))
        facility_weights = (1 - gate) * alpha_v / n_candidates + gate * alpha_s * omega
        void_weight = (1 - gate) * (1 - alpha_v) / n_cells
        shear_weight = gate * (1 - alpha_s) / n_cells
        offset = float(facility_weights @ baseline + void_weight * np.log1p(counts / n_star).sum())
        objective_values = {}
        states = {}

        for mask in range(1 << n_candidates):
            selected = [j for j in range(n_candidates) if mask >> j & 1]
            coverage = (np.maximum(baseline, kernel[:, selected].max(axis=1))
                        if selected else baseline.copy())
            cell_add = np.bincount(cells[selected], minlength=n_cells)
            score_sum = np.bincount(cells[selected], weights=scores[selected], minlength=n_cells)
            formula = float(
                facility_weights @ (coverage - baseline)
                + void_weight * np.log1p(cell_add / (n_star + counts)).sum()
                + shear_weight * np.log1p(gamma * score_sum).sum())
            actual = ps.evaluate_submodular_objective(
                selected, kernel, baseline, cells, counts, scores, gate,
                n_star=n_star, gamma_shear=gamma,
                alpha_void_fac=alpha_v, alpha_shear_fac=alpha_s)
            error = abs(actual - offset - formula)
            max_value_error = max(max_value_error, error)
            assert error < tolerance
            objective_values[mask] = actual
            states[mask] = (coverage, cell_add, score_sum)
            subset_checks += 1

        for mask in objective_values:
            coverage, cell_add, score_sum = states[mask]
            for j in range(n_candidates):
                if mask >> j & 1:
                    continue
                cell = cells[j]
                marginal = float(
                    facility_weights @ np.maximum(0.0, kernel[:, j] - coverage)
                    + void_weight * math.log1p(1 / (n_star + counts[cell] + cell_add[cell]))
                    + shear_weight * math.log1p(gamma * scores[j] / (1 + gamma * score_sum[cell])))
                delta = objective_values[mask | 1 << j] - objective_values[mask]
                max_marginal_error = max(max_marginal_error, abs(delta - marginal))
                assert delta >= -tolerance
                assert abs(delta - marginal) < tolerance
                marginal_checks += 1
                remaining = ((1 << n_candidates) - 1) ^ mask ^ (1 << j)
                extra = remaining
                while True:
                    larger = mask | extra
                    later = objective_values[larger | 1 << j] - objective_values[larger]
                    max_diminishing_violation = max(max_diminishing_violation, later - delta)
                    assert later <= delta + tolerance
                    diminishing_checks += 1
                    if extra == 0:
                        break
                    extra = (extra - 1) & remaining

        chosen = ps.lambda_adaptive_facility_select(
            x, xb, cells, counts, scores, budget=3, n_star=n_star,
            gamma_shear=gamma, alpha_void_fac=alpha_v,
            alpha_shear_fac=alpha_s, fixed_gshear=gate)
        mask = 0
        for j in chosen:
            best = max(objective_values[mask | 1 << k] - objective_values[mask]
                       for k in range(n_candidates) if not (mask >> k & 1))
            actual_gain = objective_values[mask | 1 << int(j)] - objective_values[mask]
            max_greedy_gap = max(max_greedy_gap, best - actual_gain)
            assert actual_gain >= best - tolerance
            mask |= 1 << int(j)
        optimum = max(objective_values[k] - objective_values[0]
                      for k in objective_values if k.bit_count() <= 3)
        achieved = objective_values[mask] - objective_values[0]
        assert achieved >= (1 - math.exp(-1)) * optimum - tolerance
        ratios.append(achieved / optimum if optimum else 1.0)

    # Retain the finite tie example included in the original revision check.
    probabilities = np.array([[.5, .5, 0.], [.5, .5, 0.], [.1, .45, .45], [.1, .7, .2]])
    labels = np.array([0, 1, 0, 1])
    margins = ps.signed_probability_margin(probabilities, labels)
    classification_error = float(np.mean(np.argmax(probabilities, axis=1) != labels))
    margin_risk = float(np.mean(margins <= 0))
    correct_tie_mass = float(np.mean((margins == 0) & (np.argmax(probabilities, axis=1) == labels)))
    assert margin_risk == classification_error + correct_tie_mass

    return {
        "configs": len(configurations), "subset_formula_checks": subset_checks,
        "marginal_formula_checks": marginal_checks,
        "diminishing_return_checks": diminishing_checks,
        "max_normalized_formula_abs_error": max_value_error,
        "max_marginal_abs_error": max_marginal_error,
        "max_diminishing_return_violation": max_diminishing_violation,
        "max_greedy_gain_gap": max_greedy_gap,
        "minimum_greedy_to_exact_optimum_ratio": min(ratios),
        "tie_case": {"classification_error": classification_error,
                     "tie_conservative_margin_risk": margin_risk,
                     "correct_tie_mass": correct_tie_mass},
        "training_performed": False,
        "absolute_check_tolerance": tolerance,
        "source_sha256": {
            "src/bt_monitor/phase_space.py": hashlib.sha256(
                (ROOT / "src/bt_monitor/phase_space.py").read_bytes()).hexdigest(),
            "examples/check_selection_objective.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/v13/selection_objective_check.json")
    args = parser.parse_args(argv)
    result = check_selection_objective()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
