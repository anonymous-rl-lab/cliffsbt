"""The twelve fixed v6 reference groups, shared with the standalone checker.

These are finite algebraic checks, not statistical coverage experiments.
The checker performs its substantive assertions before returning each record.
"""
from __future__ import annotations

from pathlib import Path
import runpy

import pytest


CASE_NAMES = [
    "historical_recovery",
    "concentrated_kinematic_remainder",
    "multiclass_folding_and_recovery",
    "rare_block_nonzero_L1_crossover",
    "exact_unequal_size_quantile_integral",
    "open_band_endpoint_atoms",
    "empirical_markov_left_limit",
    "constrained_population_tube_branches",
    "missing_caps_scope_and_shape_guards",
    "fixed_time_iid_panel_transfer",
    "known_population_single_draw_unequal_batches",
    "normalized_surrogate_and_legacy_scope",
]


@pytest.fixture(scope="module")
def fixed_results() -> dict:
    path = Path(__file__).resolve().parents[1] / "examples" / "check_certificates.py"
    checker = runpy.run_path(str(path))
    output = checker["run_fixed_cases"]()
    assert output["number_of_case_groups"] == 12
    assert output["passed_case_groups"] == 12
    assert output["training_executed"] is False
    assert output["population_coverage_claimed_from_tests"] is False
    return {row["case"]: row for row in output["cases"]}


@pytest.mark.canonical
@pytest.mark.parametrize("case_name", CASE_NAMES)
def test_fixed_canonical_case(case_name: str, fixed_results: dict) -> None:
    assert fixed_results[case_name]["passed"] is True
