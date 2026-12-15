"""Exact canonical reference for Supplementary Note 1 of Generalization Cliffs.

No classifier is trained and no population assumption is estimated here.
The functions distinguish:
  * a conditional bound for one equal-weight, latent paired empirical panel;
  * a fixed-time IID-panel Hoeffding transfer;
  * a conditional population plug-in bound from unpaired marginal batches.

All probability margins lie in [0, 1]. A 2-D probability matrix must first be
converted with top2_margin; arrays are never silently flattened. Quantile
integration is over exact empirical generalized inverses, including unequal
batch sizes. Fast finite-knot, stratified, positive-pooled and EMA monitors
are outside this module's intrinsic guarantee.

An is_certified=True return is CONDITIONAL on explicitly attested assumptions
and supplied caps. It does not mean that this software verified those caps.
The conditional_bound is a discrepancy radius about the observed PHCM, not
an upper bound on risk change by itself. risk_change_lower and
risk_change_upper include this centre and the range [-1, 1] of risk change.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from fractions import Fraction
from typing import Any

import numpy as np

__version__ = "1.6.1+v18.1"

__all__ = [
    "CanonicalStep",
    "canonical_step",
    "constrained_small_ball_tube",
    "empirical_tube_infimum",
    "exact_empirical_quantile_coupling",
    "finite_panel_certificate",
    "iid_panel_population_transfer",
    "labelled_panel_diagnostic",
    "population_plugin_certificate",
    "signed_probability_margin",
    "top2_margin",
]


def _margins(values: Any, name: str) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional margin array.")
    if not np.all(np.isfinite(out)) or np.any(out < 0.0) or np.any(out > 1.0):
        raise ValueError(f"{name} must contain finite probability margins in [0, 1].")
    return out


def _nonnegative(value: float, name: str) -> float:
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return out


def _probability(value: float, name: str) -> float:
    out = _nonnegative(value, name)
    if out > 1.0:
        raise ValueError(f"{name} must lie in [0, 1].")
    return out


def _alpha(value: float, name: str) -> float:
    out = float(value)
    if not 0.0 < out < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1.")
    return out


_PANEL_SCOPE = "conditional finite empirical panel; S1.6"


def _attested(value: bool, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean.")
    return bool(value)


def _project(previous: np.ndarray, current: np.ndarray, h: float) -> np.ndarray:
    """Evaluate curr + H*(curr-prev) with a consistent, correctly rounded sign.

    Enclose each intermediate in extended precision. When both ends round to
    the same binary64 value, the result is unambiguous. Resolve ambiguous
    rounding or cancellation exactly on the supplied binary64 inputs.
    """
    projected = current.copy()
    moving = np.flatnonzero(previous != current)
    if h == 0 or not moving.size:
        return projected
    curr = current[moving].astype(np.longdouble)
    diff = curr - previous[moving].astype(np.longdouble)
    lo = np.nextafter(diff, -np.inf)
    hi = np.nextafter(diff, np.inf)
    lo = np.nextafter(np.longdouble(h) * lo, -np.inf)
    hi = np.nextafter(np.longdouble(h) * hi, np.inf)
    lo = np.nextafter(curr + lo, -np.inf).astype(np.float64)
    hi = np.nextafter(curr + hi, np.inf).astype(np.float64)
    projected[moving] = lo
    ambiguous = (lo != hi) | (lo == 0) | ~np.isfinite(lo)
    horizon = Fraction(h)
    for i in moving[ambiguous]:
        c = Fraction(float(current[i]))
        exact = c + horizon * (c - Fraction(float(previous[i])))
        z = float(exact)
        if z == 0 and exact:
            z = math.nextafter(0.0, math.inf if exact > 0 else -math.inf)
        projected[i] = z
    return projected


def top2_margin(probabilities: Any) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or len(p) == 0 or p.shape[1] < 2:
        raise ValueError("probabilities must be a nonempty N by K array, K >= 2.")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("probabilities must be finite and lie in [0, 1].")
    if not np.allclose(p.sum(axis=1), 1.0, rtol=0.0, atol=1e-7):
        raise ValueError("probability rows must sum to 1.")
    hi = np.partition(p, -2, axis=1)[:, -2:]
    return hi.max(axis=1) - hi.min(axis=1)


def signed_probability_margin(probabilities: Any, labels: Any) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    top2_margin(p)  # shape, range and normalization checks
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != len(p) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be a one-dimensional integer array of length N.")
    if np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError("label index outside probability columns.")
    rival = p.copy()
    rival[np.arange(len(p)), y] = -np.inf
    return p[np.arange(len(p)), y] - rival.max(axis=1)


def exact_empirical_quantile_coupling(
    margins_prev: Any, margins_curr: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact common rank-interval weights and empirical quantile values.

    No interpolation and no fixed knot grid are used. At most n_prev+n_curr-1
    nonzero rank intervals are returned. Integer cross-products determine
    coincident rank endpoints before converting interval lengths to float.
    """
    prev = np.sort(_margins(margins_prev, "margins_prev"), kind="mergesort")
    curr = np.sort(_margins(margins_curr, "margins_curr"), kind="mergesort")
    n0, n1 = len(prev), len(curr)
    i = j = 0
    last_num, last_den = 0, 1
    weights: list[float] = []
    q0: list[float] = []
    q1: list[float] = []
    while i < n0 and j < n1:
        cmp_left = (i + 1) * n1
        cmp_right = (j + 1) * n0
        if cmp_left <= cmp_right:
            num, den = i + 1, n0
        else:
            num, den = j + 1, n1
        width_num = num * last_den - last_num * den
        if width_num <= 0:
            raise ArithmeticError("Non-positive empirical rank interval.")
        weights.append(width_num / (den * last_den))
        q0.append(float(prev[i]))
        q1.append(float(curr[j]))
        last_num, last_den = num, den
        if cmp_left <= cmp_right:
            i += 1
        if cmp_right <= cmp_left:
            j += 1
    w = np.asarray(weights, dtype=np.float64)
    if not math.isclose(float(w.sum()), 1.0, rel_tol=0.0, abs_tol=2e-14):
        raise ArithmeticError("Empirical rank interval weights do not sum to one.")
    return w, np.asarray(q0), np.asarray(q1)


@dataclass(frozen=True)
class CanonicalStep:
    weights: np.ndarray
    q_prev: np.ndarray
    q_curr: np.ndarray
    projected_margin: np.ndarray
    in_band: np.ndarray
    phcm: float
    icm: float
    band_mass: float
    ramp_gap: float
    n_prev: int
    n_curr: int

    def summary(self) -> dict[str, Any]:
        return {
            "phcm": self.phcm,
            "icm": self.icm,
            "band_mass": self.band_mass,
            "ramp_gap": self.ramp_gap,
            "n_prev": self.n_prev,
            "n_curr": self.n_curr,
            "rank_intervals": len(self.weights),
            "quantile_representation": "exact empirical generalized inverses",
            "numerical_quantile_cdf_error": 0.0,
        }


def canonical_step(
    margins_prev: Any,
    margins_curr: Any,
    *,
    horizon: float = 1.0,
    delta: float = 0.35,
    ramp_epsilon: float = 1e-4,
) -> CanonicalStep:
    p = _margins(margins_prev, "margins_prev")
    c = _margins(margins_curr, "margins_curr")
    h = _nonnegative(horizon, "horizon")
    d = _probability(delta, "delta")
    eps = float(ramp_epsilon)
    if d <= 0.0 or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("delta and ramp_epsilon must be positive.")
    w, q0, q1 = exact_empirical_quantile_coupling(p, c)
    band = (q1 > 0.0) & (q1 < d)
    z = _project(q0, q1, h)
    ramp = np.clip(h * (q0 - q1) / np.maximum(q1, eps), -1.0, 1.0)
    if len(p) == len(c):
        # A paired panel gives each observation mass 1/N. Count atoms
        # directly so a full closed tube has exactly unit mass.
        phcm = float(np.mean(band * ramp))
        icm = float(np.mean(band & (z <= 0.0)))
        band_mass = float(np.mean(band))
    else:
        phcm = max(-1.0, min(1.0, math.fsum(w * band * ramp)))
        icm = min(1.0, math.fsum(w[band & (z <= 0.0)]))
        band_mass = min(1.0, math.fsum(w[band]))
    return CanonicalStep(
        w, q0, q1, z, band, phcm, icm,
        band_mass, abs(phcm - icm), len(p), len(c)
    )


def empirical_tube_infimum(
    step: CanonicalStep, *, eta_bound: float, horizon_times_sigma: float
) -> dict[str, Any]:
    """Exact finite-step Markov infimum from Proposition S1.6.

    At a positive threshold d=|Z|-eta, the candidate is the LEFT limit
    tube(|Z|-) + H*sigma/d. The infimum need not be attained; using the
    limit is valid because the bound holds for every positive tau.
    """
    eta = _nonnegative(eta_bound, "eta_bound")
    hs = _nonnegative(horizon_times_sigma, "horizon_times_sigma")
    a = np.abs(step.projected_margin[step.in_band])
    w = step.weights[step.in_band]
    if not len(a):
        return {"bound": 0.0, "optimizer_kind": "empty band", "tau": None}
    if hs == 0.0:
        return {
            "bound": (int(np.count_nonzero(a <= eta)) / step.n_curr
                      if step.n_prev == step.n_curr else min(1.0, math.fsum(w[a <= eta]))),
            "optimizer_kind": "tau to zero",
            "tau": 0.0,
        }
    # An outward-rounded left endpoint is conservative for the infimum of
    # the closed tube at positive crossover. Zero crossover above compares
    # the rounded margin directly with the representable closed threshold.
    a = np.nextafter(a, 0.0)
    order = np.argsort(a, kind="mergesort")
    a, w = a[order], w[order]
    prefix = np.concatenate(([0.0], np.cumsum(w)))
    best = step.band_mass
    chosen: float | None = None
    for value in np.unique(a[a > eta]):
        before = int(np.searchsorted(a, value, side="left"))
        tau = float(value - eta)
        left_mass = before / step.n_curr if step.n_prev == step.n_curr else float(prefix[before])
        candidate = left_mass + hs / tau
        if candidate < best:
            best, chosen = candidate, tau
    return {
        "bound": float(min(step.band_mass, max(0.0, best))),
        "optimizer_kind": "left step limit" if chosen is not None else "tau to infinity",
        "tau": chosen,
    }


def _base_result(step: CanonicalStep, scope: str) -> dict[str, Any]:
    return {
        "guarantee_scope": scope,
        "is_certified": False,
        "conditional_bound": None,
        "bound_target": "absolute discrepancy |Delta R - empirical PHCM|",
        "risk_change_lower": None,
        "risk_change_upper": None,
        "unconditional_error_bound": 2.0,
        "assumptions_verified_by_software": False,
        "cap_provenance": "caller supplied; validity is an explicit condition",
        "observable": step.summary(),
        "missing_assumptions": [],
    }


def _attach_risk_change_interval(result: dict[str, Any], phcm: float) -> None:
    """Convert a certified discrepancy radius into a risk-change interval."""
    if not result.get("is_certified", False):
        return
    radius = float(result["conditional_bound"])
    result["bound_target"] = "absolute discrepancy |Delta R - empirical PHCM|"
    result["risk_change_lower"] = max(-1.0, float(phcm) - radius)
    result["risk_change_upper"] = min(1.0, float(phcm) + radius)


def finite_panel_certificate(
    margins_prev: Any,
    margins_curr: Any,
    *,
    horizon: float = 1.0,
    delta: float = 0.35,
    ramp_epsilon: float = 1e-4,
    prev_error_rate_ub: float | None = None,
    curr_error_rate_ub: float | None = None,
    crossover_l1_ub: float | None = None,
    out_of_band_jump_ub: float | None = None,
    remainder_abs_ub: float | None = None,
    same_latent_panel: bool = False,
    assume_empirical_caps_valid: bool = False,
) -> dict[str, Any]:
    """Conditional finite-panel bound, not a population-density certificate.

    Inputs are observed marginal arrays. The crossover cap must nevertheless
    bound the same latent panel's genuine-pairing discrepancy in current-rank
    order. Array order is NOT used as evidence that such a cap is valid.
    Unequal panel sizes are deliberately unsupported by this panel API.
    """
    step = canonical_step(
        margins_prev, margins_curr, horizon=horizon, delta=delta,
        ramp_epsilon=ramp_epsilon
    )
    out = _base_result(step, _PANEL_SCOPE)
    caps = {
        "prev_error_rate_ub": prev_error_rate_ub,
        "curr_error_rate_ub": curr_error_rate_ub,
        "crossover_l1_ub": crossover_l1_ub,
        "out_of_band_jump_ub": out_of_band_jump_ub,
        "remainder_abs_ub": remainder_abs_ub,
    }
    missing = [name for name, value in caps.items() if value is None]
    if not _attested(same_latent_panel, "same_latent_panel"):
        missing.append("same_latent_panel")
    if not _attested(assume_empirical_caps_valid, "assume_empirical_caps_valid"):
        missing.append("valid empirical-panel caps")
    if step.n_prev != step.n_curr:
        missing.append("equal-size latent panel")
    out["missing_assumptions"] = missing
    if missing:
        return out
    rp = _probability(prev_error_rate_ub, "prev_error_rate_ub")
    rc = _probability(curr_error_rate_ub, "curr_error_rate_ub")
    jump = _probability(out_of_band_jump_ub, "out_of_band_jump_ub")
    sig = _nonnegative(crossover_l1_ub, "crossover_l1_ub")
    eta = _nonnegative(remainder_abs_ub, "remainder_abs_ub")
    tube = empirical_tube_infimum(
        step, eta_bound=eta, horizon_times_sigma=float(horizon) * sig
    )
    out.update({
        "is_certified": True,
        "conditional_bound": min(2.0, step.ramp_gap + rp + 2.0 * rc + jump + tube["bound"]),
        "folding_bound": rp + 2.0 * rc,
        "out_of_band_jump_bound": jump,
        "tube": tube,
        "confidence": None,
        "confidence_scope": "deterministic conditional on valid empirical caps",
    })
    _attach_risk_change_interval(out, step.phcm)
    return out


def iid_panel_population_transfer(
    panel_certificate: dict[str, Any],
    *,
    alpha_risk: float = 0.05,
    alpha_caps: float = 0.0,
    iid_trajectories: bool = False,
    fixed_time_and_horizon: bool = False,
) -> dict[str, Any]:
    """S1.7: Hoeffding for D_i = E_future - E_current in [-1,1].

    This is NOT a DKW transfer and NOT a claim about arbitrary unpaired
    batches or repeated, adaptively stopped certification.
    """
    ar = _alpha(alpha_risk, "alpha_risk")
    ac = _probability(alpha_caps, "alpha_caps")
    if ar + ac >= 1.0:
        raise ValueError("Combined failure probability must be below one.")
    missing = []
    observable = panel_certificate.get("observable", {})
    n = observable.get("n_curr")
    n_prev = observable.get("n_prev")
    valid_sizes = all(isinstance(size, (int, np.integer))
                      and not isinstance(size, (bool, np.bool_))
                      and size > 0 for size in (n, n_prev))
    if (not _attested(panel_certificate.get("is_certified", False), "is_certified")
            or panel_certificate.get("guarantee_scope") != _PANEL_SCOPE
            or not valid_sizes or n != n_prev):
        missing.append("valid finite empirical-panel certificate")
    if not _attested(iid_trajectories, "iid_trajectories"):
        missing.append("IID identity trajectories")
    if not _attested(fixed_time_and_horizon, "fixed_time_and_horizon"):
        missing.append("fixed evaluation time and horizon")
    result = {
        "guarantee_scope": "same IID panel, fixed-time population transfer; S1.7",
        "is_certified": not missing,
        "missing_assumptions": missing,
        "conditional_bound": None,
        "bound_target": "absolute discrepancy |Delta R - empirical PHCM|",
        "risk_change_lower": None,
        "risk_change_upper": None,
        "assumptions_verified_by_software": False,
    }
    if missing:
        return result
    n = int(n)
    radius = _nonnegative(panel_certificate["conditional_bound"], "panel conditional_bound")
    centre = float(observable["phcm"])
    if radius > 2.0 or not -1.0 <= centre <= 1.0:
        raise ValueError("Invalid finite-panel radius or PHCM centre.")
    slack = 2.0 * math.sqrt(math.log(2.0 / ar) / (2.0 * n))
    result.update({
        "conditional_bound": min(2.0, radius + slack),
        "hoeffding_slack": slack,
        "confidence_lower_bound": 1.0 - ar - ac,
        "effective_sampling_unit": "independent latent trajectory",
        "n_trajectories": n,
    })
    _attach_risk_change_interval(result, centre)
    return result


def constrained_small_ball_tube(
    *, small_ball_L: float, radius: float, remainder_abs_ub: float,
    total_l1_error: float
) -> dict[str, Any]:
    """Evaluate the constrained analytic infimum in S1.8, including L=0."""
    ell = _nonnegative(small_ball_L, "small_ball_L")
    rad = _nonnegative(radius, "radius")
    eta = _nonnegative(remainder_abs_ub, "remainder_abs_ub")
    a = _nonnegative(total_l1_error, "total_l1_error")
    if rad <= eta:
        return {"bound": 1.0, "tau": None, "optimizer_kind": "insufficient radius; trivial bound"}
    remaining = rad - eta
    if a == 0.0:
        return {"bound": min(1.0, 2.0 * ell * eta), "tau": 0.0, "optimizer_kind": "tau to zero"}
    if ell == 0.0:
        tau = remaining
        return {"bound": min(1.0, a / tau), "tau": tau, "optimizer_kind": "finite-radius endpoint, L=0"}
    unconstrained = math.sqrt(a / (2.0 * ell))
    tau = min(unconstrained, remaining)
    val = 2.0 * ell * (eta + tau) + a / tau
    return {
        "bound": min(1.0, val),
        "tau": tau,
        "optimizer_kind": "interior square-root" if unconstrained <= remaining else "finite-radius endpoint",
        "unconstrained_tau": unconstrained,
    }


def population_plugin_certificate(
    margins_prev: Any,
    margins_curr: Any,
    *,
    horizon: float = 1.0,
    delta: float = 0.35,
    ramp_epsilon: float = 1e-4,
    prev_population_error_ub: float | None = None,
    curr_population_error_ub: float | None = None,
    population_crossover_l1_ub: float | None = None,
    population_out_of_band_jump_ub: float | None = None,
    population_remainder_abs_ub: float | None = None,
    projected_small_ball_L: float | None = None,
    projected_small_ball_radius: float | None = None,
    alpha_prev: float = 0.025,
    alpha_curr: float = 0.025,
    alpha_caps: float = 0.0,
    iid_within_each_batch: bool = False,
    assume_population_conditions_valid: bool = False,
    fixed_model_time_and_horizon: bool = False,
) -> dict[str, Any]:
    """S1.8 population plug-in bound for exact global empirical quantiles.

    L is for P(0<Q_t(U)<delta, |(1+H)Q_t(U)-H Q_prev(U)|<=a) <= 2 L a,
    using POPULATION quantiles and a in [0,radius]. No density is estimated.
    All caps refer to the population joint trajectory, not sample values.
    Separate batch sizes are used. There are no finite-knot/interpolation
    errors because the canonical integral is evaluated exactly.
    """
    step = canonical_step(
        margins_prev, margins_curr, horizon=horizon, delta=delta,
        ramp_epsilon=ramp_epsilon
    )
    out = _base_result(step, "conditional population, unpaired marginal batches; S1.8")
    values = {
        "prev_population_error_ub": prev_population_error_ub,
        "curr_population_error_ub": curr_population_error_ub,
        "population_crossover_l1_ub": population_crossover_l1_ub,
        "population_out_of_band_jump_ub": population_out_of_band_jump_ub,
        "population_remainder_abs_ub": population_remainder_abs_ub,
        "projected_small_ball_L": projected_small_ball_L,
        "projected_small_ball_radius": projected_small_ball_radius,
    }
    missing = [key for key, value in values.items() if value is None]
    if not _attested(iid_within_each_batch, "iid_within_each_batch"):
        missing.append("IID sampling within each marginal batch")
    if not _attested(assume_population_conditions_valid, "assume_population_conditions_valid"):
        missing.append("valid population caps and projected small-ball condition")
    if not _attested(fixed_model_time_and_horizon, "fixed_model_time_and_horizon"):
        missing.append("fixed model, time and horizon")
    out["missing_assumptions"] = missing
    if missing:
        return out
    ap = _alpha(alpha_prev, "alpha_prev")
    ac = _alpha(alpha_curr, "alpha_curr")
    af = _probability(alpha_caps, "alpha_caps")
    if ap + ac + af >= 1.0:
        raise ValueError("Combined failure probability must be below one.")
    rp = _probability(prev_population_error_ub, "prev_population_error_ub")
    rc = _probability(curr_population_error_ub, "curr_population_error_ub")
    jump = _probability(population_out_of_band_jump_ub, "population_out_of_band_jump_ub")
    sigma = _nonnegative(population_crossover_l1_ub, "population_crossover_l1_ub")
    eta = _nonnegative(population_remainder_abs_ub, "population_remainder_abs_ub")
    ell = _nonnegative(projected_small_ball_L, "projected_small_ball_L")
    rad = _nonnegative(projected_small_ball_radius, "projected_small_ball_radius")
    ep = min(1.0, math.sqrt(math.log(2.0 / ap) / (2.0 * step.n_prev)))
    ec = min(1.0, math.sqrt(math.log(2.0 / ac) / (2.0 * step.n_curr)))
    h = float(horizon)
    a = h * sigma + (1.0 + h) * ec + h * ep
    tube = constrained_small_ball_tube(
        small_ball_L=ell, radius=rad, remainder_abs_ub=eta, total_l1_error=a
    )
    result_bound = step.ramp_gap + rp + 2.0 * rc + jump + 2.0 * ec + tube["bound"]
    out.update({
        "is_certified": True,
        "conditional_bound": min(2.0, result_bound),
        "confidence_lower_bound": 1.0 - ap - ac - af,
        "dkw_epsilon_prev": ep,
        "dkw_epsilon_curr": ec,
        "numerical_quantile_cdf_error": 0.0,
        "band_gate_slack": 2.0 * ec,
        "combined_l1_error_A": a,
        "tube": tube,
        "folding_bound": rp + 2.0 * rc,
        "out_of_band_jump_bound": jump,
        "cap_provenance": "caller attests population conditions; software does not estimate them",
    })
    _attach_risk_change_interval(out, step.phcm)
    return out


def labelled_panel_diagnostic(
    probs_prev: Any,
    probs_curr: Any,
    probs_future: Any,
    labels: Any,
    *,
    horizon: float = 1.0,
    delta: float = 0.35,
    ramp_epsilon: float = 1e-4,
) -> dict[str, Any]:
    """S1.5/S1.6 labelled audit. All derived caps below are POST-HOC ONLY."""
    m0 = signed_probability_margin(probs_prev, labels)
    m1 = signed_probability_margin(probs_curr, labels)
    m2 = signed_probability_margin(probs_future, labels)
    if not (len(m0) == len(m1) == len(m2)):
        raise ValueError("A paired audit requires equal panel sizes.")
    u0, u1 = top2_margin(probs_prev), top2_margin(probs_curr)
    h = _nonnegative(horizon, "horizon")
    step = canonical_step(u0, u1, horizon=h, delta=delta, ramp_epsilon=ramp_epsilon)
    order = np.argsort(u1, kind="mergesort")
    sig = float(np.mean(np.abs(np.sort(u0, kind="mergesort") - u0[order])))
    # Compare the labelled trajectory and its remainder before rounding.
    # This retrospective check supplies the finite-panel cap, so round the
    # maximum outwards when it is not representable on output.
    horizon_exact = Fraction(h)
    remainder_max = Fraction(0)
    tube_count = 0
    for prev, curr, future in zip(m0, m1, m2):
        curr_exact = Fraction(float(curr))
        projected = curr_exact + horizon_exact * (curr_exact - Fraction(float(prev)))
        remainder = abs(Fraction(float(future)) - projected)
        remainder_max = max(remainder, remainder_max)
        if 0 < curr < delta and abs(projected) <= remainder:
            tube_count += 1
    eta_cap = float(remainder_max)
    if eta_cap < remainder_max:
        eta_cap = math.nextafter(eta_cap, math.inf)
    rp, rc, rf = [float(np.mean(m <= 0.0)) for m in (m0, m1, m2)]
    jump = float(np.mean((m1 >= delta) & (m2 <= 0.0)))
    band_u = (u1 > 0.0) & (u1 < delta)
    paired_p = float(np.mean(band_u * np.clip(h * (u0 - u1) / np.maximum(u1, ramp_epsilon), -1.0, 1.0)))
    paired_i = float(np.mean(band_u & (_project(u0, u1, h) <= 0.0)))
    true_tube = tube_count / len(m0)
    posthoc_bound = abs(paired_p - paired_i) + min(2.0, h * sig / ramp_epsilon) + rp + 2.0 * rc + jump + true_tube
    cert = finite_panel_certificate(
        u0, u1, horizon=h, delta=delta, ramp_epsilon=ramp_epsilon,
        prev_error_rate_ub=rp, curr_error_rate_ub=rc, crossover_l1_ub=sig,
        out_of_band_jump_ub=jump, remainder_abs_ub=eta_cap,
        same_latent_panel=True, assume_empirical_caps_valid=True,
    )
    cert["cap_provenance"] = "derived from labelled future; retrospective verification only"
    return {
        "analysis_role": "post-hoc labelled diagnostic; not deployment evidence",
        "n_identities": len(m0),
        "risk_prev": rp, "risk_curr": rc, "risk_future": rf,
        "actual_delta_R": rf - rc,
        "actual_absolute_error": abs(step.phcm - (rf - rc)),
        "phcm_paired": paired_p, "icm_paired": paired_i,
        "crossover_l1_empirical": sig,
        "remainder_abs_max_empirical": eta_cap,
        "posthoc_true_tube": true_tube,
        "posthoc_bound": min(2.0, posthoc_bound),
        "empirical_panel_certificate": cert,
    }
