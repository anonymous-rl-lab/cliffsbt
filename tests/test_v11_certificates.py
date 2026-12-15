"""Centred risk-change bounds and declared-input certificate-table checks.

These checks are analytic/regression checks, not a coverage experiment.
"""
from __future__ import annotations

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

from bt_monitor.certificates import population_plugin_certificate


ROOT = Path(__file__).resolve().parents[1]


def test_discrepancy_radius_is_centred_on_observed_phcm():
    """A valid all-crossing law distinguishes radius from risk-change upper bound.

    The joint law has U uniform on [0,1], signed margins .35+.01U,
    .10+.01U and -.15+.01U. H=1 gives zero trajectory remainder and
    crossover, no prior/current errors and no out-of-band jumps. The
    projected margin lies in [-.15,-.14], outside the small-ball radius .1.
    Independent samples from the first two marginals are observed below.
    """
    rng = np.random.default_rng(20261214)
    n = 8192
    prev = 0.35 + 0.01 * rng.uniform(size=n)
    curr = 0.10 + 0.01 * rng.uniform(size=n)
    cert = population_plugin_certificate(
        prev, curr, horizon=1, delta=0.35,
        prev_population_error_ub=0, curr_population_error_ub=0,
        population_crossover_l1_ub=0, population_out_of_band_jump_ub=0,
        population_remainder_abs_ub=0,
        projected_small_ball_L=1, projected_small_ball_radius=0.1,
        alpha_prev=0.025, alpha_curr=0.025, alpha_caps=0,
        iid_within_each_batch=True, assume_population_conditions_valid=True,
        fixed_model_time_and_horizon=True,
    )
    true_risk_change = 1.0
    assert cert["observable"]["phcm"] == 1.0
    assert cert["observable"]["ramp_gap"] == 0.0
    # This radius is smaller than the risk rise; adding the centre is essential.
    assert 0.0 < cert["conditional_bound"] < true_risk_change
    assert abs(true_risk_change - cert["observable"]["phcm"]) <= cert["conditional_bound"]
    assert cert["risk_change_lower"] <= true_risk_change <= cert["risk_change_upper"]
    assert cert["risk_change_upper"] == 1.0


def test_certificate_table_matches_all_declared_parameters():
    runner = runpy.run_path(str(ROOT / "scripts" / "run_v10_upgrades.py"))
    expected = runner["certificate_scaling_table"]()
    observed = pd.read_csv(ROOT / "data" / "v10" / "v10_three_tier_certificate_tightness.csv")
    assert len(expected) == 36
    assert list(expected.columns) == list(observed.columns)
    for column in expected:
        np.testing.assert_allclose(
            observed[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            rtol=0, atol=1e-10,
            err_msg=f"Certificate source-data column {column} differs from its declared-input generator.",
        )
    metadata = json.loads((ROOT / "data" / "v10" / "certificate_parameters.json").read_text())
    assert metadata == runner["CERTIFICATE_PARAMETERS"]
    assert metadata["crossover_l1_cap"] == 0.004
    assert metadata["remainder_cap"] == 0.008
    assert metadata["small_ball_radius"] == 0.35

