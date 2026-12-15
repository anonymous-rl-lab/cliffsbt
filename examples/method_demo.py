"""Exercise the actual monitor, selector and scoped certificate APIs.

Run after installing this repository:
    python examples/method_demo.py

Inputs are a tiny constructed example. No model is fitted and no data are
downloaded. The declared certificate assumptions below are known only because
the example stipulates the latent paths; they are not inferred from the scores.
"""
from __future__ import annotations

import json

import numpy as np

from bt_monitor import (
    __version__,
    canonical_step,
    class_stratified_monge_ot_phcm,
    finite_panel_certificate,
    lambda_adaptive_facility_select,
    monge_1d_ot_step,
)


def _probabilities(margins: np.ndarray) -> np.ndarray:
    p = np.column_stack(((1.0 + margins) / 2.0, (1.0 - margins) / 2.0))
    p[3:] = p[3:, ::-1]
    return p


def run_demo() -> dict:
    previous = np.array([0.30, 0.28, 0.26, 0.60, 0.65, 0.70])
    current = np.array([0.20, 0.18, 0.16, 0.55, 0.60, 0.65])
    p_previous, p_current = _probabilities(previous), _probabilities(current)
    finite_knot = monge_1d_ot_step(previous, current, num_quantiles=32, horizon=1.0)
    stratified = class_stratified_monge_ot_phcm(
        p_previous, p_current, num_quantiles=32, horizon=1.0
    )
    canonical = canonical_step(previous, current, horizon=1.0)

    # With only observed margins, no certificate is activated.
    unknown = finite_panel_certificate(previous, current, horizon=1.0)

    # Stipulate: the same six correct identities follow the exactly linear
    # signed-margin paths q_future=2*q_current-q_previous>0; ranking is stable.
    # Thus all five empirical caps are zero in this constructed example.
    assert np.all(2.0 * current - previous > 0.0)
    conditional = finite_panel_certificate(
        previous, current, horizon=1.0,
        prev_error_rate_ub=0.0, curr_error_rate_ub=0.0,
        crossover_l1_ub=0.0, out_of_band_jump_ub=0.0, remainder_abs_ub=0.0,
        same_latent_panel=True, assume_empirical_caps_valid=True,
    )

    candidates = np.array([[0.0], [0.15], [0.45], [0.65], [0.85], [1.0]])
    existing = np.array([[0.05], [0.75]])
    cells = np.array([0, 0, 0, 1, 1, 1])
    prior_counts = np.array([3.0, 1.0])
    candidate_shear = np.array([0.1, 0.2, 0.7, 0.9, 0.5, 0.3])
    selected = lambda_adaptive_facility_select(
        candidates, existing, cells, prior_counts, candidate_shear,
        budget=2, fixed_gshear=0.5,
    )
    return {
        "package_version": __version__,
        "purpose": "constructed method example; not an application benchmark",
        "training_executed": False,
        "monitor": {
            "finite_knot_phcm": finite_knot.phcm_ot,
            "stratified_positive_pooled_phcm": stratified,
            "canonical_exact_global": canonical.summary(),
            "scope": "score outputs alone do not certify a true risk forecast",
        },
        "certificate_without_caps": {
            "is_certified": unknown["is_certified"],
            "conditional_bound": unknown["conditional_bound"],
            "missing_assumptions": unknown["missing_assumptions"],
        },
        "certificate_under_stipulated_panel_paths": conditional,
        "support_selection": {
            "selected_indices": selected.tolist(),
            "selected_positions": candidates[selected, 0].tolist(),
            "budget": 2,
            "scope": "fixed-surrogate selection; no downstream risk guarantee",
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, allow_nan=False))
