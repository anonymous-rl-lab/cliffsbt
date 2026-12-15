"""Small behavior regressions for the retained monitor and support selector."""
from __future__ import annotations

import importlib.metadata

import numpy as np
import pytest

import bt_monitor as sbt


def _probabilities(margins: np.ndarray) -> np.ndarray:
    return np.column_stack(((1.0 + margins) / 2.0, (1.0 - margins) / 2.0))


def test_distribution_version_and_strict_exports() -> None:
    assert sbt.__version__ == importlib.metadata.version("bt-monitor")
    assert sbt.certificates.__version__ == sbt.__version__
    for name in [
        "CanonicalStep", "canonical_step", "finite_panel_certificate",
        "population_plugin_certificate", "iid_panel_population_transfer",
        "exact_empirical_quantile_coupling", "labelled_panel_diagnostic",
    ]:
        assert getattr(sbt, name) is getattr(sbt.certificates, name)


def test_signed_ramp_and_band_gate() -> None:
    previous = np.array([0.3, 0.1, 0.8, 0.2])
    current = np.array([0.1, 0.2, 0.7, 0.0])
    phcm, icm = sbt.compute_phcm_from_quantiles(previous, current, horizon=1.0)
    assert phcm == pytest.approx((1.0 - 0.5) / 4.0)
    assert icm == pytest.approx(1.0 / 4.0)


def test_monge_margin_and_probability_input_compatibility() -> None:
    previous = np.array([0.1, 0.2, 0.6, 0.8])
    current = np.array([0.05, 0.15, 0.4, 0.75])
    margin = sbt.monge_1d_ot_step(previous, current, horizon=1.0)
    probability = sbt.monge_1d_ot_step(
        _probabilities(previous), _probabilities(current), horizon=1.0
    )
    assert probability.phcm_ot == pytest.approx(margin.phcm_ot)
    np.testing.assert_allclose(probability.velocity_ot, margin.velocity_ot)


def test_positive_pooling_and_ema_remain_explicit_monitor_options() -> None:
    previous = _probabilities(np.full(6, 0.1))
    current = _probabilities(np.full(6, 0.2))
    assert sbt.class_stratified_monge_ot_phcm(previous, current, horizon=1.0) == 0.0
    signed = sbt.class_stratified_monge_ot_phcm(
        previous, current, horizon=1.0, clip_stratum_positive=False
    )
    assert signed == pytest.approx(-0.5)
    ema = sbt.class_stratified_monge_ot_phcm(
        previous, current, horizon=1.0, prev_ema_value=0.8, ema_alpha=0.25
    )
    assert ema == pytest.approx(0.6)


def test_selector_budget_uniqueness_and_input_preservation() -> None:
    x = np.array([[0.0], [0.15], [0.45], [0.65], [0.85], [1.0]])
    existing = np.array([[0.05], [0.75]])
    cells = np.array([0, 0, 0, 1, 1, 1])
    counts = np.array([3.0, 1.0])
    shear = np.array([0.1, 0.2, 0.7, 0.9, 0.5, 0.3])
    copies = [v.copy() for v in (x, existing, cells, counts, shear)]
    chosen = sbt.lambda_adaptive_facility_select(
        x, existing, cells, counts, shear, budget=2, fixed_gshear=0.5
    )
    assert len(chosen) == len(np.unique(chosen)) == 2
    assert np.all((chosen >= 0) & (chosen < len(x)))
    for actual, before in zip((x, existing, cells, counts, shear), copies):
        np.testing.assert_array_equal(actual, before)
    empty = sbt.lambda_adaptive_facility_select(
        x, existing, cells, counts, shear, budget=0, fixed_gshear=0.5
    )
    assert len(empty) == 0
