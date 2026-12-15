"""Numerical endpoints and sampling assumptions in Supplementary Note 1."""
import json

import numpy as np
import pytest

from bt_monitor import certificates as c


def finite_panel(previous, current, **changes):
    caps = dict(prev_error_rate_ub=0, curr_error_rate_ub=0, crossover_l1_ub=0,
                out_of_band_jump_ub=0, remainder_abs_ub=0,
                same_latent_panel=True, assume_empirical_caps_valid=True)
    return c.finite_panel_certificate(previous, current, **(caps | changes))


def population(previous, current, **changes):
    caps = dict(prev_population_error_ub=0, curr_population_error_ub=0,
                population_crossover_l1_ub=0, population_out_of_band_jump_ub=0,
                population_remainder_abs_ub=0, projected_small_ball_L=0,
                projected_small_ball_radius=0.1, iid_within_each_batch=True,
                assume_population_conditions_valid=True, fixed_model_time_and_horizon=True)
    return c.population_plugin_certificate(previous, current, **(caps | changes))


@pytest.mark.parametrize("size", [1, 3, 100, 4095])
def test_future_tie_is_in_closed_tube(size):
    previous = np.tile([0.45, 0.275, 0.275], (size, 1))
    future = np.tile([0.4, 0.4, 0.2], (size, 1))
    audit = c.labelled_panel_diagnostic(previous, previous, future,
                                        np.zeros(size, dtype=int), horizon=3)
    assert audit["actual_delta_R"] == 1.0
    assert audit["posthoc_bound"] == 1.0
    assert audit["empirical_panel_certificate"]["risk_change_upper"] == 1.0


def test_nearby_distinct_atoms_remain_outside_a_zero_crossover_tube():
    atom = float(0.45 - 0.275)
    below = float(np.nextafter(atom, 0.0))
    step = c.canonical_step([atom, atom], [atom, atom], horizon=3)
    assert c.empirical_tube_infimum(step, eta_bound=atom, horizon_times_sigma=0)["bound"] == 1.0
    assert c.empirical_tube_infimum(step, eta_bound=below, horizon_times_sigma=0)["bound"] == 0.0


@pytest.mark.parametrize("size", [12, 14])
def test_unpaired_scope_cannot_support_paired_transfer(size):
    unpaired = population(np.full(12, 0.2), np.full(size, 0.2))
    assert unpaired["is_certified"]
    transferred = c.iid_panel_population_transfer(unpaired, iid_trajectories=True,
                                                   fixed_time_and_horizon=True)
    assert not transferred["is_certified"]
    assert transferred["risk_change_upper"] is None


def test_serialized_finite_panel_can_transfer_and_population_transfer_cannot_be_reused():
    panel = json.loads(json.dumps(finite_panel([0.2], [0.2])))
    options = dict(iid_trajectories=np.bool_(True), fixed_time_and_horizon=True)
    transferred = c.iid_panel_population_transfer(panel, **options)
    assert transferred["is_certified"]
    assert not c.iid_panel_population_transfer(transferred, **options)["is_certified"]
    panel["observable"]["n_prev"] = 2
    assert not c.iid_panel_population_transfer(panel, **options)["is_certified"]


@pytest.mark.parametrize("flag", ["same_latent_panel", "assume_empirical_caps_valid"])
def test_panel_attestations_require_booleans(flag):
    with pytest.raises(TypeError, match=flag):
        finite_panel([0.2], [0.2], **{flag: "False"})


@pytest.mark.parametrize("flag", ["iid_trajectories", "fixed_time_and_horizon"])
def test_transfer_attestations_require_booleans(flag):
    with pytest.raises(TypeError, match=flag):
        c.iid_panel_population_transfer(finite_panel([0.2], [0.2]), **{flag: 1})


@pytest.mark.parametrize("flag", ["iid_within_each_batch", "assume_population_conditions_valid",
                                  "fixed_model_time_and_horizon"])
def test_population_attestations_require_booleans(flag):
    with pytest.raises(TypeError, match=flag):
        population([0.2], [0.2], **{flag: "False"})


def test_hard_crossing_at_zero_and_on_adjacent_floats():
    # H=3 places .1875 - 3*(.25-.1875) exactly at the decision boundary.
    centre = 0.1875
    near = [np.nextafter(centre, 0.0), centre, np.nextafter(centre, 1.0)]
    step = c.canonical_step([0.25] * 3, near, horizon=3)
    assert list(np.sign(step.projected_margin)) == [-1, 0, 1]
    assert step.icm == 2 / 3
