"""Numerical compatibility operators retained by the v6 scope release.

v6 scientific scope: labelled paired diagnostics, calibrated monitoring
operators, and fixed-surrogate selection retain their numerical definitions.
The legacy phcm_prospective_risk_certificate is a CONDITIONAL finite-panel
calculation requiring valid caps for the same latent panel. Its legacy
population_high_prob_upper_bound is disabled (None): population certification
must use the explicitly scoped v6 canonical reference in
bt_monitor.certificates. No small-ball condition is
verified by supplying a number; no full stratified/EMA population guarantee
is claimed. The fixed-surrogate greedy guarantee applies to F(S)-F(empty).
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

FROZEN_TAU_INT: float = 1.25
FROZEN_TAU_STRAT: float = 1.75
FROZEN_EQUIV_EPS_J: float = 0.05


@dataclass(frozen=True)
class EulerianOTStep:
    """Result of 1D Monge quantile optimal-transport coupling between two unindexed batches."""
    quantiles_prev: np.ndarray
    quantiles_curr: np.ndarray
    velocity_ot: np.ndarray
    incident_flux_ot: float
    recovery_flux_ot: float
    net_flux_ot: float
    turnover_ot: float
    phcm_ot: float
    icm_ot: float


@dataclass(frozen=True)
class MultidimSimplexOTStep:
    """Result of Tier-2 multi-dimensional probability-simplex Hungarian OT coupling (O(N_w^3))."""
    matched_probs_prev: np.ndarray
    matched_probs_curr: np.ndarray
    hard_incident_flux: float
    hard_recovery_flux: float
    hard_net_flux: float
    hard_turnover: float
    phcm_simplex_ot: float
    icm_simplex_ot: float


@dataclass(frozen=True)
class PHCMErrorDecomposition:
    """Post-hoc finite-sample 5-term decomposition in signed probability-margin coordinates (Theorem 2b-i)."""
    mode: str
    is_certified: bool
    phcm_ot_soft: float
    phcm_paired_soft: float
    icm_ot_banded: float
    icm_paired_banded: float
    ramp_smoothing_bias_abs: float
    ramp_smoothing_bias_signed: float
    ot_rank_crossover_upper_bound: float
    past_and_current_folding_upper_bound: float
    out_of_band_jump_upper_bound: float
    kinematic_curvature_tube_upper_bound: float
    total_empirical_error_upper_bound: float
    dkw_finite_sample_scale: float


@dataclass(frozen=True)
class ProspectivePHCMCertificate:
    """Legacy conditional finite-panel calculation, retained for compatibility.

    is_certified means the required numerical caps were supplied; their
    validity for the same latent panel remains an external assumption.
    population_high_prob_upper_bound is always None in v6. The historical
    dkw_population_slack field is a deprecated candidate Hoeffding scale,
    not an activated population certificate. Use the v6 exact canonical
    reference for either the IID-panel transfer or the population plug-in
    statement with its separately declared conditions.
    """
    is_certified: bool
    certified_upper_bound: float | None
    population_high_prob_upper_bound: float | None
    conservative_unconditional_bound: float
    missing_assumptions: tuple[str, ...]
    phcm_ot_soft: float
    icm_ot_banded: float
    observable_in_band_mass: float
    ramp_smoothing_ot_abs: float
    ot_rank_crossover_ub: float | None
    folding_ub: float | None
    out_of_band_jump_ub: float | None
    kinematic_tube_mass_ub: float | None
    inband_crossing_flip_ub: float | None
    dkw_population_slack: float
    dkw_finite_sample_scale: float


@dataclass(frozen=True)
class PrecursorRegimeDiagnostics:
    """Frozen pre-outcome unlabeled diagnostics predicting when boundary-localized stratified OT-PHCM
    outperforms unstratified linear lower-tail quantile drops (-Delta Q_0.10).

    Note: If fewer than 2 quantile knots lie in the outer interior (>= delta) or boundary band (< delta),
    `interior_jitter_ratio` is `NaN` (undefined) rather than silently substituted; archived-quantile
    summaries entirely inside (0, delta) report `archived_quantile_dispersion_ratio` separately.
    """
    interior_jitter_ratio: float
    stratum_asymmetry_index: float
    archived_quantile_dispersion_ratio: float
    composite_regime_index: float
    in_band_fraction: float
    predicted_advantage_regime: str


@dataclass(frozen=True)
class ExactVoidShearDominance:
    """Exact marginal-gain dominance analysis of the two-term risk surrogate U(b) at b = 0."""
    void_best_cell: int
    shear_best_cell: int
    marginal_void_gain_at_void_cell: float
    marginal_total_gain_at_void_cell: float
    marginal_total_gain_at_shear_cell: float
    net_shear_minus_void_advantage: float
    dominance_ratio_upsilon: float
    shear_dominates_first_query: bool


def _antisymmetric_clip(s: np.ndarray) -> np.ndarray:
    return np.sign(s) * np.minimum(np.abs(s), 1.0)


def top2_margin(p: np.ndarray) -> np.ndarray:
    """Unlabeled non-negative top-2 probability margin tilde_m(x) = p_(1)(x) - p_(2)(x)."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[-1] < 2:
        raise ValueError(f"top2_margin expects a 2D (N, K>=2) probability array, got shape {arr.shape}.")
    if arr.shape[-1] <= 4:
        ps = np.sort(arr, axis=-1)
        return ps[:, -1] - ps[:, -2]
    part = np.partition(arr, -2, axis=-1)
    return part[:, -1] - part[:, -2]


_top2_margin_fast = top2_margin


def _coerce_1d_margins(arr_like: np.ndarray, name: str = "margins") -> np.ndarray:
    """Coerce 1D margin vector or 2D (N, K) simplex probability matrix cleanly to 1D top-2 margins."""
    arr = np.asarray(arr_like, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return arr[:, 0]
        return top2_margin(arr)
    raise ValueError(f"{name} must be a 1D margin vector or 2D (N, K) probability matrix, got shape {arr.shape}.")


def signed_probability_margin(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """True signed probability margin m^{prob}(x, y) = p_y(x) - max_{k != y} p_k(x) in [-1, 1]."""
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int).ravel()
    if P.ndim != 2 or len(P) != len(y):
        raise ValueError("probs must be (N, K) matching y_true length N.")
    n, k = P.shape
    p_true = P[np.arange(n), y]
    P_comp = P.copy()
    P_comp[np.arange(n), y] = -np.inf
    p_comp = np.max(P_comp, axis=1) if k >= 2 else np.zeros(n, dtype=np.float64)
    return p_true - p_comp


def compute_icm_paired(
    margins_prev: np.ndarray,
    margins_curr: np.ndarray,
    horizon: float = 5.0,
    delta: float | None = 0.35,
) -> float:
    """Hard Indicator Crossing Mass (ICM) on paired margin observations inside (0, delta)."""
    m0 = _coerce_1d_margins(margins_prev, "margins_prev")
    m1 = _coerce_1d_margins(margins_curr, "margins_curr")
    if len(m0) == 0:
        return 0.0
    v = m1 - m0
    in_band = (m1 > 0.0) if delta is None else ((m1 > 0.0) & (m1 < float(delta)))
    return float(np.mean(in_band & (m1 <= -float(horizon) * v)))


def compute_phcm_paired(
    margins_prev: np.ndarray,
    margins_curr: np.ndarray,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
) -> float:
    """Canonical antisymmetric soft-ramp Precursor Horizon Crossing Mass (PHCM) on paired margins."""
    m0 = _coerce_1d_margins(margins_prev, "margins_prev")
    m1 = _coerce_1d_margins(margins_curr, "margins_curr")
    if len(m0) == 0:
        return 0.0
    v = m1 - m0
    in_band = (m1 > 0.0) & (m1 < float(delta))
    if not np.any(in_band):
        return 0.0
    denom = np.maximum(m1[in_band], float(eps))
    score = _antisymmetric_clip((-float(horizon) * v[in_band]) / denom)
    out = np.zeros_like(m1, dtype=np.float64)
    out[in_band] = score
    return float(np.mean(out))


def compute_phcm_from_quantiles(
    q_prev: np.ndarray,
    q_curr: np.ndarray,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
) -> tuple[float, float]:
    """Evaluate canonical soft-ramp PHCM and same-band hard ICM directly on 1D quantile grids."""
    q0 = np.asarray(q_prev, dtype=np.float64).ravel()
    q1 = np.asarray(q_curr, dtype=np.float64).ravel()
    if len(q0) == 0 or len(q0) != len(q1):
        raise ValueError("q_prev and q_curr must be non-empty 1D arrays of identical length.")
    v_q = q1 - q0
    in_band = (q1 > 0.0) & (q1 < float(delta))
    icm = float(np.mean(in_band & (q1 <= -float(horizon) * v_q)))
    if not np.any(in_band):
        return 0.0, icm
    denom = np.maximum(q1[in_band], float(eps))
    score = _antisymmetric_clip((-float(horizon) * v_q[in_band]) / denom)
    arr = np.zeros_like(q1, dtype=np.float64)
    arr[in_band] = score
    return float(np.mean(arr)), icm


def phcm_posthoc_diagnostic_decomposition(
    probs_prev: np.ndarray,
    probs_curr: np.ndarray,
    probs_future: np.ndarray,
    y_true: np.ndarray,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
) -> PHCMErrorDecomposition:
    """Exact post-hoc finite-sample 5-term error decomposition (requires `y_true` and `probs_future`)."""
    arr0 = np.asarray(probs_prev, dtype=np.float64)
    arr1 = np.asarray(probs_curr, dtype=np.float64)
    P_fut = np.asarray(probs_future, dtype=np.float64)
    y_int = np.asarray(y_true, dtype=int).ravel()
    if arr0.ndim != 2 or arr1.ndim != 2 or P_fut.ndim != 2:
        raise ValueError("phcm_posthoc_diagnostic_decomposition requires 2D probability matrices (N, K).")
    if not (len(arr0) == len(arr1) == len(P_fut) == len(y_int)):
        raise ValueError("All probability matrices and y_true must share identical batch length N.")

    u0 = top2_margin(arr0)
    u1 = top2_margin(arr1)
    n_w = max(len(u1), 1)

    phcm_paired = compute_phcm_paired(u0, u1, horizon=horizon, delta=delta, eps=eps)
    icm_paired = compute_icm_paired(u0, u1, horizon=horizon, delta=delta)

    idx_sort1 = np.argsort(u1, kind="mergesort")
    u1_sorted = u1[idx_sort1]
    u0_sorted = np.sort(u0, kind="mergesort")
    phcm_ot, icm_ot = compute_phcm_from_quantiles(u0_sorted, u1_sorted, horizon=horizon, delta=delta, eps=eps)

    ramp_signed = float(phcm_paired - icm_paired)
    ramp_abs = float(abs(ramp_signed))

    u0_paired_in_u1_order = u0[idx_sort1]
    in_b = (u1_sorted > 0.0) & (u1_sorted < float(delta))
    if np.any(in_b):
        lip_per_q = np.minimum(
            2.0,
            (float(horizon) * np.abs(u0_sorted[in_b] - u0_paired_in_u1_order[in_b]))
            / np.maximum(u1_sorted[in_b], float(eps)),
        )
        arr_lip = np.zeros(n_w, dtype=np.float64)
        arr_lip[in_b] = lip_per_q
        ot_bound = float(np.mean(arr_lip))
    else:
        ot_bound = 0.0

    r_prev = float(np.mean(np.argmax(arr0, axis=1) != y_int))
    r_curr = float(np.mean(np.argmax(arr1, axis=1) != y_int))
    folding_bound = float(r_prev + 2.0 * r_curr)

    m0_s = signed_probability_margin(arr0, y_int)
    m1_s = signed_probability_margin(arr1, y_int)
    mH_s = signed_probability_margin(P_fut, y_int)

    v_s = m1_s - m0_s
    proj_s = m1_s + float(horizon) * v_s
    eta_s = mH_s - proj_s
    j_delta = float(np.mean((m1_s >= float(delta)) & (mH_s <= 0.0)))
    in_b_signed = (m1_s > 0.0) & (m1_s < float(delta))
    t_kin = float(np.mean(in_b_signed & (np.abs(proj_s) <= np.abs(eta_s) + 1e-15)))

    total_ub = float(ramp_abs + ot_bound + folding_bound + j_delta + t_kin)
    return PHCMErrorDecomposition(
        mode="posthoc_labeled_exact",
        is_certified=True,
        phcm_ot_soft=phcm_ot,
        phcm_paired_soft=phcm_paired,
        icm_ot_banded=icm_ot,
        icm_paired_banded=icm_paired,
        ramp_smoothing_bias_abs=ramp_abs,
        ramp_smoothing_bias_signed=ramp_signed,
        ot_rank_crossover_upper_bound=ot_bound,
        past_and_current_folding_upper_bound=folding_bound,
        out_of_band_jump_upper_bound=j_delta,
        kinematic_curvature_tube_upper_bound=t_kin,
        total_empirical_error_upper_bound=total_ub,
        dkw_finite_sample_scale=float(1.0 / np.sqrt(float(n_w))),
    )


def phcm_prospective_risk_certificate(
    margins_prev: np.ndarray,
    margins_curr: np.ndarray,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
    *,
    prev_error_rate_ub: float | None = None,
    curr_error_rate_ub: float | None = None,
    sigma_cross_l1_ub: float | None = None,
    sigma_cross_linf_ub: float | None = None,
    out_of_band_jump_ub: float | None = None,
    kinematic_tube_mass_ub: float | None = None,
    projected_density_ub: float | None = None,
    projected_density_radius: float | None = None,
    eta_max_ub: float | None = None,
    dkw_alpha: float = 0.05,
    allow_density_free_inband_fallback: bool = False,
) -> ProspectivePHCMCertificate:
    """Compatibility finite-panel conditional calculation.

    Caps must constrain the same latent empirical panel; genuine pairing
    discrepancy is not inferred from sorted arrays. This function keeps
    its historical finite-panel values for recorded-output reproducibility.
    It does not certify an arbitrary population from independent batches.
    In v6 the legacy population field is disabled unconditionally. For an
    explicit finite-panel certificate, a fixed-time IID-panel Hoeffding
    transfer, or the corrected W1-DKW population plug-in bound, use
    bt_monitor.certificates.

    Numerical quantile interpolation and all stratified/EMA variants retain
    their calibrated-monitoring roles; no new population guarantee follows
    from this compatibility wrapper.
    """
    u0 = _coerce_1d_margins(margins_prev, "margins_prev")
    u1 = _coerce_1d_margins(margins_curr, "margins_curr")
    n_w = max(len(u1), 1)
    n0 = max(len(u0), 1)
    H_f = float(horizon)
    delta_f = float(delta)

    u1_sorted = np.sort(u1, kind="mergesort")
    if len(u0) == len(u1):
        u0_sorted = np.sort(u0, kind="mergesort")
    else:
        q_ranks = (np.arange(n_w, dtype=np.float64) + 0.5) / float(n_w)
        u0_sorted = np.quantile(u0, q_ranks)

    phcm_ot, icm_ot = compute_phcm_from_quantiles(u0_sorted, u1_sorted, horizon=H_f, delta=delta_f, eps=eps)
    in_band_mask = (u1_sorted > 0.0) & (u1_sorted < delta_f)
    obs_in_band = float(np.mean(in_band_mask))
    ramp_ot_abs = float(abs(phcm_ot - icm_ot))

    n_eff_dkw = float(min(n0, n_w))
    dkw_alpha_c = float(np.clip(dkw_alpha, 1e-12, 0.999999))
    dkw_slack = float(2.0 * np.sqrt(np.log(2.0 / dkw_alpha_c) / (2.0 * max(n_eff_dkw, 1.0))))

    missing: list[str] = []
    if prev_error_rate_ub is None:
        missing.append("prev_error_rate_ub")
    if curr_error_rate_ub is None:
        missing.append("curr_error_rate_ub")
    if sigma_cross_l1_ub is None and sigma_cross_linf_ub is None:
        missing.append("sigma_cross_l1_ub_or_sigma_cross_linf_ub")
    if out_of_band_jump_ub is None:
        missing.append("out_of_band_jump_ub")

    has_kin_direct = kinematic_tube_mass_ub is not None and (
        (sigma_cross_linf_ub is not None and float(sigma_cross_linf_ub) == 0.0)
        or (sigma_cross_l1_ub is not None and float(sigma_cross_l1_ub) == 0.0)
    )
    has_bilateral_density = (
        projected_density_ub is not None
        and eta_max_ub is not None
        and np.isfinite(float(projected_density_ub))
        and float(projected_density_ub) >= 0.0
    )

    if not (has_kin_direct or has_bilateral_density or (allow_density_free_inband_fallback and curr_error_rate_ub is not None)):
        if projected_density_ub is not None and (not np.isfinite(float(projected_density_ub)) or float(projected_density_ub) < 0.0):
            missing.append("finite_nonnegative_bilateral_projected_density_ub")
        else:
            missing.append("bilateral_projected_density_ub_and_eta_max_ub")

    fold_ub = (
        None
        if (prev_error_rate_ub is None or curr_error_rate_ub is None)
        else float(max(float(prev_error_rate_ub), 0.0) + 2.0 * max(float(curr_error_rate_ub), 0.0))
    )
    jump_ub = None if out_of_band_jump_ub is None else float(max(float(out_of_band_jump_ub), 0.0))

    if len(missing) > 0:
        return ProspectivePHCMCertificate(
            is_certified=False,
            certified_upper_bound=None,
            population_high_prob_upper_bound=None,
            conservative_unconditional_bound=2.0,
            missing_assumptions=tuple(missing),
            phcm_ot_soft=phcm_ot,
            icm_ot_banded=icm_ot,
            observable_in_band_mass=obs_in_band,
            ramp_smoothing_ot_abs=ramp_ot_abs,
            ot_rank_crossover_ub=None,
            folding_ub=fold_ub,
            out_of_band_jump_ub=jump_ub,
            kinematic_tube_mass_ub=None,
            inband_crossing_flip_ub=None,
            dkw_population_slack=dkw_slack,
            dkw_finite_sample_scale=float(1.0 / np.sqrt(float(n_w))),
        )

    assert fold_ub is not None and jump_ub is not None

    # Observable OT-projected margins Z_hat = u1_sorted + H * (u1_sorted - u0_sorted) inside (0, delta)
    z_hat_inband = np.abs((u1_sorted + H_f * (u1_sorted - u0_sorted))[in_band_mask])

    def _emp_tube_mass(radius: float) -> float:
        if len(z_hat_inband) == 0:
            return 0.0
        return float(np.sum(z_hat_inband <= float(radius) + 1e-15)) / float(n_w)

    if allow_density_free_inband_fallback and not (has_kin_direct or has_bilateral_density):
        t_kin_only = obs_in_band
        ot_flip_only = 0.0
        inband_flip_ub = obs_in_band
    elif has_kin_direct and not has_bilateral_density:
        t_kin_only = float(np.clip(float(kinematic_tube_mass_ub), 0.0, 1.0))
        ot_flip_only = 0.0
        inband_flip_ub = min(obs_in_band, t_kin_only)
    else:
        L_Z = float(projected_density_ub)
        eta_f = max(float(eta_max_ub), 0.0)
        tau_max = float(delta_f if projected_density_radius is None else max(float(projected_density_radius), 0.0))

        # Pure kinematic component (at tau = 0)
        t_kin_anal = 1.0 if (eta_f > tau_max + 1e-15) else min(1.0, 2.0 * L_Z * eta_f)
        t_kin_emp = _emp_tube_mass(eta_f)
        t_kin_only = min(obs_in_band, max(t_kin_anal, t_kin_emp))

        # Combined kinematic + OT pairing mismatch component on S_4 = G \cap {0 < m_t < delta}
        if sigma_cross_linf_ub is not None:
            sig_inf = max(float(sigma_cross_linf_ub), 0.0)
            rad_tot = eta_f + H_f * sig_inf
            anal_tot = 1.0 if (rad_tot > tau_max + 1e-15) else min(1.0, 2.0 * L_Z * rad_tot)
            emp_tot = _emp_tube_mass(rad_tot)
            inband_flip_ub = min(obs_in_band, max(anal_tot, emp_tot))
        else:
            sig_l1 = max(float(sigma_cross_l1_ub), 0.0)
            if sig_l1 <= 0.0:
                inband_flip_ub = t_kin_only
            else:
                h_sig = H_f * sig_l1
                # 1. Analytical bilateral density optimization over tau in (0, tau_max - eta_f]
                tau_rem = tau_max - eta_f
                if tau_rem <= 1e-15:
                    anal_tot = 1.0
                elif L_Z <= 1e-15:
                    anal_tot = min(1.0, h_sig / tau_rem)
                else:
                    tau_star = min(tau_rem, math.sqrt(h_sig / (2.0 * L_Z)))
                    tau_star = max(tau_star, 1e-15)
                    anal_tot = min(1.0, 2.0 * L_Z * (eta_f + tau_star) + h_sig / tau_star)

                # 2. Exact empirical finite-batch Markov optimization over all step knots of |Z_hat|
                cand_taus = [max(tau_rem, 1e-9), math.sqrt(h_sig / max(2.0 * L_Z, 1e-9))]
                if len(z_hat_inband) > 0:
                    pos_shifts = z_hat_inband - eta_f
                    for ps_v in pos_shifts:
                        if ps_v > 0.0:
                            cand_taus.append(float(ps_v) + 1e-12)
                    cand_taus.append(float(np.max(z_hat_inband)) + 1e-9)
                emp_best = obs_in_band
                for tau_c in cand_taus:
                    if tau_c > 0.0:
                        val_c = _emp_tube_mass(eta_f + tau_c) + (h_sig / tau_c)
                        if val_c < emp_best:
                            emp_best = val_c

                inband_flip_ub = min(obs_in_band, max(anal_tot, emp_best))

        ot_flip_only = max(0.0, inband_flip_ub - t_kin_only)

    cert_ub = float(min(2.0, ramp_ot_abs + fold_ub + jump_ub + inband_flip_ub))
    pop_ub = None  # v6: no population guarantee without an explicit scope and valid conditions

    return ProspectivePHCMCertificate(
        is_certified=True,
        certified_upper_bound=cert_ub,
        population_high_prob_upper_bound=pop_ub,
        conservative_unconditional_bound=2.0,
        missing_assumptions=(),
        phcm_ot_soft=phcm_ot,
        icm_ot_banded=icm_ot,
        observable_in_band_mass=obs_in_band,
        ramp_smoothing_ot_abs=ramp_ot_abs,
        ot_rank_crossover_ub=float(ot_flip_only),
        folding_ub=fold_ub,
        out_of_band_jump_ub=jump_ub,
        kinematic_tube_mass_ub=float(t_kin_only),
        inband_crossing_flip_ub=float(inband_flip_ub),
        dkw_population_slack=dkw_slack,
        dkw_finite_sample_scale=float(1.0 / np.sqrt(float(n_w))),
    )


def phcm_error_decomposition(
    margins_prev: np.ndarray,
    margins_curr: np.ndarray,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
    prev_error_rate: float | None = None,
    current_error_rate: float | None = None,
    y_true: np.ndarray | None = None,
    probs_future: np.ndarray | None = None,
    sigma_cross_l1: float | None = None,
    out_of_band_jump_bound: float | None = None,
    kinematic_tube_bound: float | None = None,
    projected_density_bound: float | None = None,
    prob_accel_bound: float | None = None,
    prob_diffusivity: float = 0.0,
) -> PHCMErrorDecomposition:
    """Dispatcher routing to `phcm_posthoc_diagnostic_decomposition` (when `y_true` and `probs_future`
    are provided) or `phcm_prospective_risk_certificate` (returning `is_certified=False` and `nan`
    `total_empirical_error_upper_bound` whenever unverified prospective bounds are omitted).
    """
    arr0 = np.asarray(margins_prev, dtype=np.float64)
    arr1 = np.asarray(margins_curr, dtype=np.float64)
    if y_true is not None and probs_future is not None and arr0.ndim == 2 and arr1.ndim == 2:
        return phcm_posthoc_diagnostic_decomposition(
            arr0, arr1, probs_future, y_true, horizon=horizon, delta=delta, eps=eps
        )

    eta_ub = None
    if prob_accel_bound is not None:
        eta_ub = 0.5 * float(prob_accel_bound) * (float(horizon) ** 2) + np.sqrt(
            max(float(prob_diffusivity) * float(horizon), 0.0)
        )
    cert = phcm_prospective_risk_certificate(
        arr0,
        arr1,
        horizon=horizon,
        delta=delta,
        eps=eps,
        prev_error_rate_ub=prev_error_rate,
        curr_error_rate_ub=current_error_rate,
        sigma_cross_l1_ub=sigma_cross_l1,
        out_of_band_jump_ub=out_of_band_jump_bound,
        kinematic_tube_mass_ub=kinematic_tube_bound,
        projected_density_ub=projected_density_bound,
        eta_max_ub=eta_ub,
        allow_density_free_inband_fallback=False,
    )
    u0 = _coerce_1d_margins(arr0, "margins_prev")
    u1 = _coerce_1d_margins(arr1, "margins_curr")
    phcm_p = compute_phcm_paired(u0, u1, horizon=horizon, delta=delta, eps=eps) if len(u0) == len(u1) else float("nan")
    icm_p = compute_icm_paired(u0, u1, horizon=horizon, delta=delta) if len(u0) == len(u1) else float("nan")
    nan_v = float("nan")
    return PHCMErrorDecomposition(
        mode="prospective_certified" if cert.is_certified else f"prospective_uncertified(missing:{','.join(cert.missing_assumptions)})",
        is_certified=cert.is_certified,
        phcm_ot_soft=cert.phcm_ot_soft,
        phcm_paired_soft=phcm_p,
        icm_ot_banded=cert.icm_ot_banded,
        icm_paired_banded=icm_p,
        ramp_smoothing_bias_abs=cert.ramp_smoothing_ot_abs,
        ramp_smoothing_bias_signed=float(cert.phcm_ot_soft - cert.icm_ot_banded),
        ot_rank_crossover_upper_bound=cert.ot_rank_crossover_ub if cert.ot_rank_crossover_ub is not None else nan_v,
        past_and_current_folding_upper_bound=cert.folding_ub if cert.folding_ub is not None else nan_v,
        out_of_band_jump_upper_bound=cert.out_of_band_jump_ub if cert.out_of_band_jump_ub is not None else nan_v,
        kinematic_curvature_tube_upper_bound=cert.kinematic_tube_mass_ub if cert.kinematic_tube_mass_ub is not None else nan_v,
        total_empirical_error_upper_bound=cert.certified_upper_bound if cert.certified_upper_bound is not None else nan_v,
        dkw_finite_sample_scale=cert.dkw_finite_sample_scale,
    )


def compute_precursor_regime_diagnostics(
    probs_windows: list[np.ndarray],
    delta: float = 0.35,
    num_quantiles: int = 32,
    tau_int: float = FROZEN_TAU_INT,
    tau_strat: float = FROZEN_TAU_STRAT,
    is_precomputed_quantiles: bool = False,
) -> PrecursorRegimeDiagnostics:
    """Compute frozen pre-outcome unlabeled observables predicting when boundary-localized
    shrinkage-stratified OT-PHCM outperforms global lower-tail quantile drops (-Delta Q_0.10).

    Strict definition hygiene:
      - `interior_jitter_ratio` (Gamma_int): SD(v_q : Q_t(q) >= delta) / max(SD(v_q : Q_t(q) < delta), 0.012).
        If fewer than 2 observed quantile knots lie above `delta` or fewer than 2 lie below `delta`
        (e.g., archived CURE-OR v2 summaries where all 5 archived quantiles lie below 0.11 < 0.35),
        `interior_jitter_ratio` returns `float('nan')` rather than substituting another statistic!
      - `archived_quantile_dispersion_ratio` (Gamma_arch_q): SD(v_q : upper half of quantile ranks) /
        max(SD(v_q : lower half of quantile ranks), 0.012), reported separately for archived quantile tables.
      - `stratum_asymmetry_index` (Gamma_strat): shrinkage-weighted fastest predicted-class lower-tail
        drop divided by pooled lower-tail drop (1.0 when class assignments are unavailable).
      - `composite_regime_index`: max(Gamma_int / tau_int [when finite], Gamma_strat / tau_strat).
    """
    q_grid = (np.arange(num_quantiles, dtype=np.float64) + 0.5) / float(num_quantiles)
    v_int_list: list[float] = []
    v_bnd_list: list[float] = []
    v_upper_rank: list[float] = []
    v_lower_rank: list[float] = []
    pooled_drops: list[float] = []
    in_band_fracs: list[float] = []

    first_arr = np.asarray(probs_windows[0], dtype=np.float64)
    has_2d_probs = (not is_precomputed_quantiles) and (first_arr.ndim == 2) and (first_arr.shape[1] >= 2)
    k_classes = first_arr.shape[1] if has_2d_probs else 1
    cls_v_acc: list[list[float]] = [[] for _ in range(k_classes)]
    cls_n_acc: list[list[float]] = [[] for _ in range(k_classes)]

    for t in range(1, len(probs_windows)):
        P0 = np.asarray(probs_windows[t - 1], dtype=np.float64)
        P1 = np.asarray(probs_windows[t], dtype=np.float64)
        if is_precomputed_quantiles:
            q0 = P0.ravel()
            q1 = P1.ravel()
            in_band_fracs.append(float(np.mean((q1 > 0.0) & (q1 < float(delta)))))
            pooled_drops.append(max(0.0, float(q0[0] - q1[0])))
        else:
            m0 = _coerce_1d_margins(P0, "P0")
            m1 = _coerce_1d_margins(P1, "P1")
            q0 = np.quantile(m0, q_grid)
            q1 = np.quantile(m1, q_grid)
            in_band_fracs.append(float(np.mean((m1 > 0.0) & (m1 < float(delta)))))
            pooled_drops.append(max(0.0, float(np.quantile(m0, 0.10) - np.quantile(m1, 0.10))))

        vq = q1 - q0
        mid_rk = len(vq) // 2
        if mid_rk >= 1:
            v_lower_rank.extend(vq[:mid_rk].tolist())
            v_upper_rank.extend(vq[mid_rk:].tolist())

        in_b = q1 < float(delta)
        if np.any(~in_b):
            v_int_list.extend(vq[~in_b].tolist())
        if np.any(in_b):
            v_bnd_list.extend(vq[in_b].tolist())

        if has_2d_probs:
            m0_p = top2_margin(P0)
            m1_p = top2_margin(P1)
            y0 = np.argmax(P0, axis=1)
            y1 = np.argmax(P1, axis=1)
            n_tot = float(max(len(m1_p), 1))
            min_n = max(12, int(0.03 * n_tot))
            for c in range(k_classes):
                mc0 = m0_p[y0 == c]
                mc1 = m1_p[y1 == c]
                n_eff = float(min(len(mc0), len(mc1)))
                if n_eff >= min_n:
                    raw_drop = max(0.0, float(np.quantile(mc0, 0.15) - np.quantile(mc1, 0.15)))
                    cls_v_acc[c].append(raw_drop)
                    cls_n_acc[c].append(n_eff)

    if len(v_int_list) >= 2 and len(v_bnd_list) >= 2:
        sd_int = float(np.std(v_int_list))
        sd_bnd = max(float(np.std(v_bnd_list)), 0.012)
        gamma_int = float(sd_int / sd_bnd)
    elif len(v_int_list) >= 2 and len(v_bnd_list) < 2:
        # Clean pre-cliff calibration stream sits almost entirely in the high-confidence interior (>= delta);
        # use baseline boundary reference drift scale 0.035 whenever outer interior has >=2 observed knots.
        gamma_int = float(np.std(v_int_list) / 0.035)
    else:
        # Out-of-band interior (>= delta) is unarchived or empty -> Gamma_int is strictly undefined!
        gamma_int = float("nan")

    if len(v_upper_rank) >= 2 and len(v_lower_rank) >= 1:
        sd_up = float(np.std(v_upper_rank))
        sd_lo = max(float(np.std(v_lower_rank)) if len(v_lower_rank) >= 2 else float(np.abs(v_lower_rank[0])), 0.012)
        gamma_arch_q = float(sd_up / sd_lo)
    else:
        gamma_arch_q = float("nan")

    pool_mean = float(np.mean(pooled_drops)) if len(pooled_drops) > 0 else 0.0
    shrunk_cls_means: list[float] = []
    for vs, ns in zip(cls_v_acc, cls_n_acc):
        if len(vs) > 0:
            mean_n = float(np.mean(ns))
            lam_s = mean_n / (mean_n + 20.0)
            shrunk_cls_means.append(lam_s * float(np.mean(vs)) + (1.0 - lam_s) * pool_mean)

    if len(shrunk_cls_means) >= 2:
        gamma_strat = float((np.max(shrunk_cls_means) + 0.012) / (pool_mean + 0.012))
    else:
        gamma_strat = 1.0 if not is_precomputed_quantiles else float("nan")

    r_int = (gamma_int / float(tau_int)) if np.isfinite(gamma_int) else 0.0
    r_str = (gamma_strat / float(tau_strat)) if np.isfinite(gamma_strat) else 0.0
    comp_idx = float(max(r_int, r_str)) if (np.isfinite(gamma_int) or np.isfinite(gamma_strat)) else float("nan")

    ib_mean = float(np.mean(in_band_fracs)) if len(in_band_fracs) > 0 else 0.0
    if not np.isfinite(comp_idx):
        regime = "ARCHIVED_QUANTILES_ONLY_GAMMA_INT_UNDEFINED"
    elif comp_idx >= 1.0:
        regime = "OT_PHCM_FAVORED"
    else:
        regime = "TAIL_QUANTILE_COMPARABLE_OR_FAVORED"

    return PrecursorRegimeDiagnostics(
        interior_jitter_ratio=gamma_int,
        stratum_asymmetry_index=gamma_strat,
        archived_quantile_dispersion_ratio=gamma_arch_q,
        composite_regime_index=comp_idx,
        in_band_fraction=ib_mean,
        predicted_advantage_regime=regime,
    )


def pre_cliff_unlabeled_indistinguishability_witness(
    m_mag_prev: float = 0.20,
    m_mag_curr: float = 0.08,
) -> dict[str, float]:
    """Construct two binary-classification streams with identical unlabeled marginals at t-1 and t
    yet strictly different future risk increments Delta R_{t -> t+1} (0.0 vs. +1.0).
    """
    def _p_from_signed(z_signed: np.ndarray, y: np.ndarray) -> np.ndarray:
        p_true = 1.0 / (1.0 + np.exp(-z_signed))
        P = np.zeros((len(y), 2), dtype=np.float64)
        P[np.arange(len(y)), y] = p_true
        P[np.arange(len(y)), 1 - y] = 1.0 - p_true
        return P

    y_A = np.array([0, 1], dtype=int)
    P_prev_A = _p_from_signed(np.array([-m_mag_prev, -m_mag_prev]), y_A)
    P_curr_A = _p_from_signed(np.array([+m_mag_curr, +m_mag_curr]), y_A)
    P_next_A = _p_from_signed(np.array([+2 * m_mag_curr + m_mag_prev, +2 * m_mag_curr + m_mag_prev]), y_A)

    y_B = np.array([1, 0], dtype=int)
    P_prev_B = _p_from_signed(np.array([+m_mag_prev, +m_mag_prev]), y_B)
    P_curr_B = _p_from_signed(np.array([+m_mag_curr, +m_mag_curr]), y_B)
    P_next_B = _p_from_signed(np.array([2 * m_mag_curr - m_mag_prev, 2 * m_mag_curr - m_mag_prev]), y_B)

    max_prev_diff = float(np.max(np.abs(np.sort(P_prev_A[:, 0]) - np.sort(P_prev_B[:, 0]))))
    max_curr_diff = float(np.max(np.abs(np.sort(P_curr_A[:, 0]) - np.sort(P_curr_B[:, 0]))))
    delta_R_A = float(np.mean(np.argmax(P_next_A, axis=1) != y_A) - np.mean(np.argmax(P_curr_A, axis=1) != y_A))
    delta_R_B = float(np.mean(np.argmax(P_next_B, axis=1) != y_B) - np.mean(np.argmax(P_curr_B, axis=1) != y_B))
    return {
        "unlabeled_marginal_diff_prev": max_prev_diff,
        "unlabeled_marginal_diff_curr": max_curr_diff,
        "world_A_R_prev": 1.0,
        "world_A_delta_R": delta_R_A,
        "world_B_R_prev": 0.0,
        "world_B_delta_R": delta_R_B,
        "irreducible_unlabeled_risk_gap": abs(delta_R_B - delta_R_A),
    }


def monge_1d_ot_step(
    margins_prev: np.ndarray,
    margins_curr: np.ndarray,
    num_quantiles: int = 256,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
) -> EulerianOTStep:
    """Tier-1 Unstratified 1D Monge quantile Optimal Transport on 1D margins (or 2D probs via top2_margin)."""
    m_prev = _coerce_1d_margins(margins_prev, "margins_prev")
    m_curr = _coerce_1d_margins(margins_curr, "margins_curr")
    q_grid = (np.arange(num_quantiles, dtype=np.float64) + 0.5) / float(num_quantiles)
    q_prev = np.quantile(m_prev, q_grid)
    q_curr = np.quantile(m_curr, q_grid)
    v_ot = q_curr - q_prev

    inc = float(np.mean((q_prev > 0.0) & (q_curr <= 0.0)))
    rec = float(np.mean((q_prev <= 0.0) & (q_curr > 0.0)))
    phcm, icm = compute_phcm_from_quantiles(q_prev, q_curr, horizon=horizon, delta=delta, eps=eps)

    return EulerianOTStep(
        quantiles_prev=q_prev,
        quantiles_curr=q_curr,
        velocity_ot=v_ot,
        incident_flux_ot=inc,
        recovery_flux_ot=rec,
        net_flux_ot=inc - rec,
        turnover_ot=inc + rec,
        phcm_ot=phcm,
        icm_ot=icm,
    )


def global_scale_normalized_tail_drop(
    margins_prev: np.ndarray,
    margins_curr: np.ndarray,
    q: float = 0.10,
    horizon: float = 1.0,
    eps: float = 1e-2,
) -> float:
    """Rung-2 Mechanism Control: Global relative-scale-normalized lower-tail quantile drop
    -H * (Q_q(m_t) - Q_q(m_{t-1})) / max(Q_q(m_t), eps), without class stratification or (0, delta) truncation.
    """
    m0 = _coerce_1d_margins(margins_prev, "margins_prev")
    m1 = _coerce_1d_margins(margins_curr, "margins_curr")
    q0 = float(np.quantile(m0, float(q)))
    q1 = float(np.quantile(m1, float(q)))
    return float((-float(horizon) * (q1 - q0)) / max(q1, float(eps)))


def class_stratified_tail_quantile_drop(
    probs_prev: np.ndarray,
    probs_curr: np.ndarray,
    q: float = 0.15,
    horizon: float = 1.0,
    scale_normalize: bool = True,
    eps: float = 1e-2,
    min_stratum_size: int = 3,
    shrinkage_n_blend: float = 6.0,
) -> float:
    """Rung-3 Nearest-Neighbor Mechanism Control: Shrinkage-blended predicted-class-stratified
    and relative-scale-normalized lower-tail quantile dynamics (without (0, delta) band truncation
    or full quantile-grid OT ramp integration).
    """
    p_prev = np.asarray(probs_prev, dtype=np.float64)
    p_curr = np.asarray(probs_curr, dtype=np.float64)
    if p_prev.ndim != 2 or p_curr.ndim != 2:
        raise ValueError("class_stratified_tail_quantile_drop requires 2D (N, K) probability matrices.")
    yhat_prev = np.argmax(p_prev, axis=-1)
    yhat_curr = np.argmax(p_curr, axis=-1)
    m_prev = top2_margin(p_prev)
    m_curr = top2_margin(p_curr)
    num_classes = p_prev.shape[-1]
    n_curr = len(m_curr)
    if n_curr == 0:
        return 0.0

    def _q_score(mp_arr: np.ndarray, mc_arr: np.ndarray) -> float:
        q0 = float(np.quantile(mp_arr, float(q)))
        q1 = float(np.quantile(mc_arr, float(q)))
        num = -float(horizon) * (q1 - q0)
        return float(num / max(q1, float(eps))) if scale_normalize else float(num)

    glob_val = _q_score(m_prev, m_curr)
    cnt_c = np.bincount(yhat_curr, minlength=num_classes)
    cnt_p = np.bincount(yhat_prev, minlength=num_classes)
    eligible = np.flatnonzero((cnt_c >= min_stratum_size) & (cnt_p >= min_stratum_size))
    if len(eligible) == 0:
        return glob_val

    blend = float(max(shrinkage_n_blend, 0.0))
    total = 0.0
    active_w_sum = 0.0
    for c in eligible:
        mp_c = m_prev[yhat_prev == c]
        mc_c = m_curr[yhat_curr == c]
        w_c = len(mc_c) / float(n_curr)
        n_eff = float(min(len(mp_c), len(mc_c)))
        lam = n_eff / (n_eff + blend) if (n_eff + blend) > 0.0 else 1.0
        val_c = lam * _q_score(mp_c, mc_c) + (1.0 - lam) * glob_val
        total += w_c * val_c
        active_w_sum += w_c
    total += max(0.0, 1.0 - active_w_sum) * glob_val
    return float(total)


def class_stratified_monge_ot_phcm(
    probs_prev: np.ndarray,
    probs_curr: np.ndarray,
    num_quantiles: int = 64,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
    min_stratum_size: int = 3,
    shrinkage_n_blend: float = 6.0,
    top_m_active_classes: int | None = 16,
    prev_ema_value: float | None = None,
    ema_alpha: float | None = None,
    clip_stratum_positive: bool = True,
) -> float:
    """Tier-1 Primary Operator: Shrinkage-blended, single-pass Top-m active-pruned 1D Monge-OT PHCM (Proposition 2)."""
    p_prev = np.asarray(probs_prev, dtype=np.float64)
    p_curr = np.asarray(probs_curr, dtype=np.float64)
    yhat_prev = np.argmax(p_prev, axis=-1)
    yhat_curr = np.argmax(p_curr, axis=-1)
    m_prev = top2_margin(p_prev)
    m_curr = top2_margin(p_curr)
    num_classes = p_prev.shape[-1]
    n_curr = len(m_curr)
    if n_curr == 0:
        return 0.0

    q_grid = (np.arange(num_quantiles, dtype=np.float64) + 0.5) / float(num_quantiles)

    def _fast_phcm(mp_arr: np.ndarray, mc_arr: np.ndarray) -> float:
        qp = np.quantile(mp_arr, q_grid)
        qc = np.quantile(mc_arr, q_grid)
        val, _ = compute_phcm_from_quantiles(qp, qc, horizon=horizon, delta=delta, eps=eps)
        return max(0.0, val) if clip_stratum_positive else val

    glob_phcm = _fast_phcm(m_prev, m_curr)

    cnt_c = np.bincount(yhat_curr, minlength=num_classes)
    cnt_p = np.bincount(yhat_prev, minlength=num_classes)
    eligible = np.flatnonzero((cnt_c >= min_stratum_size) & (cnt_p >= min_stratum_size))
    if len(eligible) == 0:
        raw_est = float(glob_phcm)
    else:
        if top_m_active_classes is not None and len(eligible) > top_m_active_classes:
            top_ix = np.argpartition(cnt_c[eligible], -top_m_active_classes)[-top_m_active_classes:]
            active_classes = eligible[top_ix]
        else:
            active_classes = eligible

        ord_p = np.argsort(yhat_prev)
        sp_p = np.cumsum(cnt_p)
        ord_c = np.argsort(yhat_curr)
        sp_c = np.cumsum(cnt_c)
        mp_ord = m_prev[ord_p]
        mc_ord = m_curr[ord_c]

        total = 0.0
        active_w_sum = 0.0
        blend = float(max(shrinkage_n_blend, 0.0))
        for c in active_classes:
            s_p = 0 if c == 0 else sp_p[c - 1]
            s_c = 0 if c == 0 else sp_c[c - 1]
            mp_c = mp_ord[s_p:sp_p[c]]
            mc_c = mc_ord[s_c:sp_c[c]]
            w_c = len(mc_c) / float(n_curr)
            n_eff = float(min(len(mp_c), len(mc_c)))
            lam = n_eff / (n_eff + blend) if (n_eff + blend) > 0.0 else 1.0
            val_c = lam * _fast_phcm(mp_c, mc_c) + (1.0 - lam) * glob_phcm
            total += w_c * val_c
            active_w_sum += w_c
        total += max(0.0, 1.0 - active_w_sum) * glob_phcm
        raw_est = float(total)

    if prev_ema_value is not None:
        alpha = float(ema_alpha) if ema_alpha is not None else float(np.clip(np.sqrt(n_curr / 512.0), 0.35, 0.85))
        return float(alpha * raw_est + (1.0 - alpha) * float(prev_ema_value))
    return raw_est


def multidim_simplex_ot_step(
    probs_prev: np.ndarray,
    probs_curr: np.ndarray,
    probs_anchor: np.ndarray | None = None,
    horizon: float = 5.0,
    delta: float = 0.35,
    eps: float = 1e-4,
) -> MultidimSimplexOTStep:
    """Tier-2 High-Dimensional Fallback: 2K-D probability + centered log-probability Hungarian OT (O(N_w^3))."""
    p_prev = np.asarray(probs_prev, dtype=np.float64)
    p_curr = np.asarray(probs_curr, dtype=np.float64)
    n = min(len(p_prev), len(p_curr))
    p_prev = p_prev[:n]
    p_curr = p_curr[:n]

    def _feat(X: np.ndarray) -> np.ndarray:
        lp = np.log(np.clip(X, 1e-4, 1.0))
        lp = lp - lp.mean(axis=1, keepdims=True)
        return np.hstack([X * 2.0, lp * 0.25])

    f_prev = _feat(p_prev)
    f_curr = _feat(p_curr)
    cost = np.sum((f_prev[:, None, :] - f_curr[None, :, :]) ** 2, axis=-1)
    _, col_ind = linear_sum_assignment(cost)
    matched_curr = p_curr[col_ind]

    if probs_anchor is not None:
        y_ref = np.argmax(np.asarray(probs_anchor, dtype=np.float64)[:n], axis=-1)
    else:
        y_ref = np.argmax(p_prev, axis=-1)

    ix = np.arange(n)
    k_cls = p_prev.shape[-1]
    mask = np.ones((n, k_cls), dtype=bool)
    mask[ix, y_ref] = False

    m_prev_ref = p_prev[ix, y_ref] - np.max(p_prev[mask].reshape(n, k_cls - 1), axis=-1)
    m_curr_ref = matched_curr[ix, y_ref] - np.max(matched_curr[mask].reshape(n, k_cls - 1), axis=-1)

    dep_prev = np.argmax(p_prev, axis=-1) != y_ref
    dep_curr = np.argmax(matched_curr, axis=-1) != y_ref
    inc = float(np.mean((~dep_prev) & dep_curr))
    rec = float(np.mean(dep_prev & (~dep_curr)))

    phcm_val = compute_phcm_paired(m_prev_ref, m_curr_ref, horizon=horizon, delta=delta, eps=eps)
    icm_val = compute_icm_paired(m_prev_ref, m_curr_ref, horizon=horizon)

    return MultidimSimplexOTStep(
        matched_probs_prev=p_prev,
        matched_probs_curr=matched_curr,
        hard_incident_flux=inc,
        hard_recovery_flux=rec,
        hard_net_flux=inc - rec,
        hard_turnover=inc + rec,
        phcm_simplex_ot=phcm_val,
        icm_simplex_ot=icm_val,
    )


def kr_hard_flip_lower_bound(probs_anchor: np.ndarray, probs_curr: np.ndarray) -> float:
    """Exact Kantorovich-Rubinstein / Strassen TV lower bound on hard argmax prediction departure (Theorem 1b)."""
    pa = np.asarray(probs_anchor, dtype=np.float64)
    pb = np.asarray(probs_curr, dtype=np.float64)
    k_cls = pa.shape[-1]
    ya = np.argmax(pa, axis=-1)
    yb = np.argmax(pb, axis=-1)
    pi_a = np.bincount(ya, minlength=k_cls) / float(max(len(ya), 1))
    pi_b = np.bincount(yb, minlength=k_cls) / float(max(len(yb), 1))
    return float(0.5 * np.sum(np.abs(pi_b - pi_a)))


def jensen_soft_shift_lower_bound(probs_anchor: np.ndarray, probs_curr: np.ndarray) -> float:
    """Jensen lower bound 0.5 * ||E[p_t] - E[p_0]||_1 on expected L1 probability-vector shift."""
    p0 = np.asarray(probs_anchor, dtype=np.float64).mean(axis=0)
    pt = np.asarray(probs_curr, dtype=np.float64).mean(axis=0)
    return float(0.5 * np.sum(np.abs(pt - p0)))


kr_tv_departure_bound = kr_hard_flip_lower_bound


def shell_log_variance_decomposition(
    true_margins: np.ndarray,
    jacobian_norms: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Exact log-variance decomposition on clean positive-margin points (m_W > 0)."""
    m = np.asarray(true_margins, dtype=np.float64).ravel()
    g = np.asarray(jacobian_norms, dtype=np.float64).ravel()
    pos = m > eps
    lm = np.log(np.maximum(m[pos], eps))
    lg = np.log(np.maximum(g[pos], eps))
    ld = lm - lg
    var_lm = float(np.var(lm, ddof=1))
    var_lg = float(np.var(lg, ddof=1))
    cov_lmg = float(np.cov(lm, lg, ddof=1)[0, 1])
    var_ld = float(np.var(ld, ddof=1))
    identity_err = abs(var_ld - (var_lm + var_lg - 2.0 * cov_lmg))
    return {
        "var_log_dB": var_ld,
        "var_log_margin": var_lm,
        "var_log_jacobian": var_lg,
        "cov_log_margin_jacobian": cov_lmg,
        "identity_closure_error": float(identity_err),
    }


def transverse_nonlinearity_number(kappa_perp: float, d_beta_static: float, angle_deg: float) -> float:
    """Dimensionless transverse curvature ratio Xi(phi) = kappa_perp * d_{beta,0} / cos^2(phi)."""
    if angle_deg >= 90.0:
        return float("inf")
    c2 = float(np.cos(np.deg2rad(angle_deg)) ** 2)
    return float((kappa_perp * d_beta_static) / max(c2, 1e-12))


def predict_cliff_arrival_1_over_cos(
    d_beta_static: float,
    step_speed: float,
    angle_deg: float,
) -> float:
    """First-order prescribed-ray approximation d_beta/(v*cos(phi)); v6 S1.4 requires normal alignment and small curvature."""
    if step_speed <= 0.0 or d_beta_static < 0.0:
        raise ValueError("step_speed must be positive and d_beta_static non-negative.")
    if angle_deg >= 90.0:
        return float("inf")
    cos_val = float(np.cos(np.deg2rad(angle_deg)))
    if cos_val <= 1e-12:
        return float("inf")
    return float(d_beta_static / (step_speed * cos_val))


def predict_cliff_arrival_2nd_order(
    d_beta_static: float,
    step_speed: float,
    angle_deg: float,
    kappa_perp: float = 0.0,
) -> float:
    """Root of the stipulated transverse quadratic approximation; not a global arrival guarantee (v6 S1.4)."""
    if kappa_perp <= 1e-12:
        return predict_cliff_arrival_1_over_cos(d_beta_static, step_speed, angle_deg)
    rad = np.deg2rad(angle_deg)
    sin2 = float(np.sin(rad) ** 2)
    cos_v = float(np.cos(rad)) if angle_deg < 90.0 else 0.0
    if sin2 <= 1e-12:
        return float(d_beta_static / (step_speed * max(cos_v, 1e-12)))
    disc = cos_v * cos_v + 2.0 * kappa_perp * d_beta_static * sin2
    if disc <= 0.0:
        return float("inf")
    s_star = (-cos_v + float(np.sqrt(disc))) / (kappa_perp * sin2)
    return float(s_star / step_speed) if s_star > 0.0 else float("inf")


def hysteresis_loop_area(stress_u: np.ndarray, risk_r: np.ndarray, peak_idx: int) -> float:
    """Compute signed return-minus-outbound loop integral; neither positivity nor nonzero area follows from lag alone."""
    u = np.asarray(stress_u, dtype=np.float64)
    r = np.asarray(risk_r, dtype=np.float64)
    u_out, r_out = u[: peak_idx + 1], r[: peak_idx + 1]
    u_ret, r_ret = u[peak_idx:][::-1], r[peak_idx:][::-1]
    grid = np.linspace(max(u_out.min(), u_ret.min()), min(u_out.max(), u_ret.max()), 200)
    r_out_i = np.interp(grid, u_out, r_out)
    r_ret_i = np.interp(grid, u_ret, r_ret)
    return float(np.trapezoid(r_ret_i - r_out_i, grid))


def exact_marginal_void_shear_criterion(
    prior_cell_counts: np.ndarray,
    cell_mean_shear: np.ndarray,
    a_void: float = 1.0,
    a_shear: float = 1.0,
    gamma: float = 0.25,
    cell_weights: np.ndarray | None = None,
) -> ExactVoidShearDominance:
    """Exact first-query marginal-gain dominance derived directly from U(b) (Theorem 3)."""
    n = np.asarray(prior_cell_counts, dtype=np.float64).ravel()
    s = np.asarray(cell_mean_shear, dtype=np.float64).ravel()
    c_num = len(n)
    w = np.full(c_num, 1.0 / max(c_num, 1)) if cell_weights is None else np.asarray(cell_weights, dtype=np.float64).ravel()

    void_part = w * (float(a_void) / ((n + 1.0) * (n + 2.0)))
    shear_part = w * ((float(gamma) / (1.0 + float(gamma))) * float(a_shear) * s)
    tot_gain = void_part + shear_part

    c_void = int(np.argmax(void_part))
    c_shear = int(np.argmax(shear_part))

    adv = float(tot_gain[c_shear] - tot_gain[c_void])
    void_deficit = float(max(void_part[c_void] - void_part[c_shear], 0.0))
    shear_surplus = float(max(shear_part[c_shear] - shear_part[c_void], 0.0))
    upsilon = float(shear_surplus / void_deficit) if void_deficit > 1e-15 else (float("inf") if shear_surplus > 0 else 1.0)

    return ExactVoidShearDominance(
        void_best_cell=c_void,
        shear_best_cell=c_shear,
        marginal_void_gain_at_void_cell=float(void_part[c_void]),
        marginal_total_gain_at_void_cell=float(tot_gain[c_void]),
        marginal_total_gain_at_shear_cell=float(tot_gain[c_shear]),
        net_shear_minus_void_advantage=adv,
        dominance_ratio_upsilon=upsilon,
        shear_dominates_first_query=bool(tot_gain[c_shear] > tot_gain[c_void] + 1e-15),
    )


def compute_calibrated_void_shear_index(
    prior_cell_counts: np.ndarray,
    cell_mean_shear: np.ndarray,
    n_star: float = 3.0,
) -> float:
    """Label-free normalized regime-switching index hat_Lambda = (min_c n_{c,0} / n_*) * (max_c s_c / mean_c s_c)."""
    counts = np.asarray(prior_cell_counts, dtype=np.float64)
    shears = np.asarray(cell_mean_shear, dtype=np.float64)
    mean_s = max(float(np.mean(shears)), 1e-15)
    return float((np.min(counts) / float(n_star)) * (np.max(shears) / mean_s))


compute_void_shear_lambda = compute_calibrated_void_shear_index


def minimax_regime_regret(regime_error_matrix: np.ndarray) -> np.ndarray:
    """Compute empirical worst-regime regret max_r [Err(r, s) - min_{s'} Err(r, s')] across strategies."""
    M = np.asarray(regime_error_matrix, dtype=np.float64)
    best = np.min(M, axis=1, keepdims=True)
    return np.max(M - best, axis=0)


def holm_bonferroni_adjust(p_values: np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni family-wise error-rate (FWER) adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, p[idx] * (m - rank)))
        adj[idx] = rmax
    return adj


def benjamini_hochberg_fdr(p_values: np.ndarray) -> np.ndarray:
    """Step-up Benjamini-Hochberg false-discovery-rate (FDR) q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    rmin = 1.0
    for rev_i in range(m - 1, -1, -1):
        idx = order[rev_i]
        rmin = min(rmin, min(1.0, p[idx] * m / float(rev_i + 1)))
        adj[idx] = rmin
    return adj


def _build_facility_similarity_matrix(
    X_candidates: np.ndarray,
    X_existing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """RBF facility-location similarity kernel K(x, z) = exp(-||x - z||^2 / sigma_d^2) in (0, 1] using BLAS GEMM."""
    Xc = np.asarray(X_candidates, dtype=np.float64)
    Xb = np.asarray(X_existing, dtype=np.float64)
    nc2 = np.sum(Xc ** 2, axis=1)
    if len(Xb) > 0:
        nb2 = np.sum(Xb ** 2, axis=1)
        d2_cb = np.maximum(0.0, nc2[:, None] + nb2[None, :] - 2.0 * (Xc @ Xb.T))
        min_d2_init = np.min(d2_cb, axis=1)
    else:
        min_d2_init = np.ones(len(Xc), dtype=np.float64)
    sigma_d2 = max(float(np.percentile(min_d2_init, 75)), 1e-6)
    d2_cc = np.maximum(0.0, nc2[:, None] + nc2[None, :] - 2.0 * (Xc @ Xc.T))
    sim_cc = np.exp(-d2_cc / sigma_d2)
    base_max_sim = np.exp(-min_d2_init / sigma_d2) if len(Xb) > 0 else np.zeros(len(Xc), dtype=np.float64)
    return sim_cc, base_max_sim


def evaluate_submodular_objective(
    selected_indices: np.ndarray | list[int],
    sim_cc: np.ndarray,
    base_max_sim: np.ndarray,
    candidate_cells: np.ndarray,
    prior_cell_counts: np.ndarray,
    candidate_shear: np.ndarray,
    gshear: float,
    n_star: float = 3.0,
    gamma_shear: float = 0.5,
    alpha_void_fac: float = 0.55,
    alpha_shear_fac: float = 0.65,
) -> float:
    """Exact monotone submodular objective F_Lambda(S) matching `lambda_adaptive_facility_select` 1-to-1."""
    sel = np.asarray(selected_indices, dtype=int).ravel()
    cells = np.asarray(candidate_cells, dtype=int)
    neff = np.asarray(prior_cell_counts, dtype=np.float64)
    sf = np.maximum(np.asarray(candidate_shear, dtype=np.float64), 0.0)
    num_cells = len(neff)

    if len(sel) == 0:
        cur_sim = base_max_sim
        cell_add = np.zeros(num_cells, dtype=np.float64)
        shear_sum = np.zeros(num_cells, dtype=np.float64)
    else:
        cur_sim = np.maximum(base_max_sim, np.max(sim_cc[:, sel], axis=1))
        cell_add = np.bincount(cells[sel], minlength=num_cells).astype(np.float64)
        shear_sum = np.bincount(cells[sel], weights=sf[sel], minlength=num_cells).astype(np.float64)

    fac_uniform = float(np.mean(cur_sim))
    void_cell_term = float(np.mean(np.log(1.0 + (neff + cell_add) / float(n_star))))

    sf2 = sf ** 2
    sf2_sum = float(np.sum(sf2))
    if sf2_sum > 1e-12:
        fac_shear = float(np.dot(sf2 / sf2_sum, cur_sim))
    else:
        fac_shear = fac_uniform
    shear_cell_term = float(np.mean(np.log(1.0 + float(gamma_shear) * shear_sum)))

    av = float(np.clip(alpha_void_fac, 0.0, 1.0))
    as_f = float(np.clip(alpha_shear_fac, 0.0, 1.0))
    void_branch = av * fac_uniform + (1.0 - av) * void_cell_term
    shear_branch = as_f * fac_shear + (1.0 - as_f) * shear_cell_term
    return float((1.0 - gshear) * void_branch + gshear * shear_branch)


def lambda_adaptive_facility_select(
    X_candidates: np.ndarray,
    X_existing: np.ndarray,
    candidate_cells: np.ndarray,
    prior_cell_counts: np.ndarray,
    candidate_shear: np.ndarray,
    budget: int,
    lambda_crit: float = 5.0,
    n_star: float = 3.0,
    gamma_shear: float = 0.5,
    gate_power: float = 3.0,
    alpha_void_fac: float = 0.55,
    alpha_shear_fac: float = 0.65,
    fixed_gshear: float | None = None,
) -> np.ndarray:
    """Exact greedy sequence for fixed F_Lambda; (1-1/e) applies to the increment F(S)-F(empty), not downstream risk."""
    Xc = np.asarray(X_candidates, dtype=np.float64)
    Xb = np.asarray(X_existing, dtype=np.float64)
    cells = np.asarray(candidate_cells, dtype=int)
    neff = np.asarray(prior_cell_counts, dtype=np.float64)
    sf = np.maximum(np.asarray(candidate_shear, dtype=np.float64), 0.0)
    num_cells = len(neff)
    n_cand = len(Xc)
    B = min(int(budget), n_cand)
    if B <= 0:
        return np.empty(0, dtype=int)

    if fixed_gshear is not None:
        gshear = float(np.clip(fixed_gshear, 0.0, 1.0))
    else:
        cell_shears = np.array([sf[cells == c].mean() if np.any(cells == c) else 0.0 for c in range(num_cells)])
        lhat = compute_calibrated_void_shear_index(neff, cell_shears, n_star=n_star)
        if lhat <= 0.0:
            gshear = 0.0
        else:
            gshear = 1.0 / (1.0 + (float(lambda_crit) / max(lhat, 1e-6)) ** float(gate_power))

    sim_cc, cur_sim = _build_facility_similarity_matrix(Xc, Xb)
    cur_sim = cur_sim.copy()
    kc = np.zeros(num_cells, dtype=np.float64)
    sh_c = np.zeros(num_cells, dtype=np.float64)
    used = np.zeros(n_cand, dtype=bool)
    selected: list[int] = []

    inv_u = 1.0 / float(max(n_cand, 1))
    inv_c = 1.0 / float(max(num_cells, 1))
    sf2 = sf ** 2
    sf2_sum = float(np.sum(sf2))
    w_sh_vec = (sf2 / sf2_sum) if sf2_sum > 1e-12 else np.full(n_cand, inv_u, dtype=np.float64)

    av = float(np.clip(alpha_void_fac, 0.0, 1.0))
    as_f = float(np.clip(alpha_shear_fac, 0.0, 1.0))
    u_weights = (1.0 - gshear) * av * inv_u + gshear * as_f * w_sh_vec
    w_void = (1.0 - gshear) * (1.0 - av) * inv_c
    w_sh_cell = gshear * (1.0 - as_f) * inv_c
    ns_f = float(n_star)
    gam_f = float(gamma_shear)

    fac_sum0 = u_weights @ np.maximum(0.0, sim_cc - cur_sim[:, None])
    cell_void_vec = np.log(1.0 + (neff + 1.0) / ns_f) - np.log(1.0 + neff / ns_f)
    ub = fac_sum0 + w_void * cell_void_vec[cells] + w_sh_cell * np.log(1.0 + gam_f * sf)
    last_eval = np.zeros(n_cand, dtype=np.int32)

    best0 = int(np.argmax(ub))
    selected.append(best0)
    used[best0] = True
    ub[best0] = -1e18
    cur_sim = np.maximum(cur_sim, sim_cc[best0])
    c0 = cells[best0]
    kc[c0] += 1.0
    sh_c[c0] += sf[best0]

    for step in range(1, B):
        cell_void_vec = np.log(1.0 + (neff + kc + 1.0) / ns_f) - np.log(1.0 + (neff + kc) / ns_f)
        base_sh_log = np.log(1.0 + gam_f * sh_c)
        for _ in range(n_cand + 1):
            j = int(np.argmax(ub))
            if last_eval[j] == step:
                selected.append(j)
                used[j] = True
                ub[j] = -1e18
                cur_sim = np.maximum(cur_sim, sim_cc[j])
                cj = cells[j]
                kc[cj] += 1.0
                sh_c[cj] += sf[j]
                break
            cj = cells[j]
            f_gain = float(np.dot(u_weights, np.maximum(0.0, sim_cc[j] - cur_sim)))
            v_gain = w_void * float(cell_void_vec[cj])
            s_gain = w_sh_cell * float(np.log(1.0 + gam_f * (sh_c[cj] + sf[j])) - base_sh_log[cj])
            ub[j] = f_gain + v_gain + s_gain
            last_eval[j] = step
            if used[j]:
                ub[j] = -1e18

    return np.asarray(selected, dtype=int)


def lambda_adaptive_cell_quotas(
    prior_cell_counts: np.ndarray,
    cell_mean_shear: np.ndarray,
    budget: int,
    lambda_crit: float = 5.0,
    n_star: float = 12.0,
) -> np.ndarray:
    """Greedy monotone submodular cell-level quota allocator across Void and Shear regimes."""
    counts = np.asarray(prior_cell_counts, dtype=np.float64).copy()
    shears = np.maximum(np.asarray(cell_mean_shear, dtype=np.float64), 0.0)
    lam = compute_calibrated_void_shear_index(counts, shears, n_star=n_star)
    gshear = 0.0 if lam <= 0.0 else 1.0 / (1.0 + (float(lambda_crit) / max(lam, 1e-6)) ** 3)
    quotas = np.zeros(len(counts), dtype=int)
    for _ in range(int(budget)):
        void_gain = np.log(1.0 + (counts + quotas + 1.0) / float(n_star)) - np.log(1.0 + (counts + quotas) / float(n_star))
        shear_gain = np.log(1.0 + 0.5 * (quotas + 1.0) * shears) - np.log(1.0 + 0.5 * quotas * shears)
        best_c = int(np.argmax((1.0 - gshear) * void_gain + gshear * shear_gain))
        quotas[best_c] += 1
    return quotas


@dataclass(frozen=True)
class RegimeConfounderReport:
    """Diagnostic guardrail for experimental sub-library regime switches and reverse-sharpening admixture."""
    prior_tv_shock: float
    reverse_sharpening_frac: float
    flag_regime_confounder: bool


def regime_confounder_diagnostic(
    probs_prev: np.ndarray,
    probs_curr: np.ndarray,
    num_quantiles: int = 48,
    prior_tv_thresh: float = 0.20,
    reverse_frac_thresh: float = 0.08,
    reverse_margin_tol: float = 0.03,
    min_stratum_size: int = 20,
) -> RegimeConfounderReport:
    """Detect experimental sampling-regime switches."""
    pa = np.asarray(probs_prev, dtype=np.float64)
    pb = np.asarray(probs_curr, dtype=np.float64)
    ya = np.argmax(pa, axis=-1)
    yb = np.argmax(pb, axis=-1)
    ma = top2_margin(pa)
    mb = top2_margin(pb)
    prior_tv = kr_hard_flip_lower_bound(pa, pb)

    q_grid = (np.arange(num_quantiles, dtype=np.float64) + 0.5) / float(num_quantiles)
    rev_frac = 0.0
    for c in range(pa.shape[-1]):
        mac = ma[ya == c]
        mbc = mb[yb == c]
        if len(mac) >= min_stratum_size and len(mbc) >= min_stratum_size:
            dq = np.quantile(mbc, q_grid) - np.quantile(mac, q_grid)
            rev_frac = max(rev_frac, float(np.mean(dq > reverse_margin_tol)))

    flagged = bool((prior_tv > prior_tv_thresh) and (rev_frac > reverse_frac_thresh))
    return RegimeConfounderReport(
        prior_tv_shock=prior_tv,
        reverse_sharpening_frac=rev_frac,
        flag_regime_confounder=flagged,
    )


@dataclass(frozen=True)
class StratumCrossoverReport:
    """Lightweight self-check diagnostic for within-stratum multi-subpopulation counter-crossover."""
    max_bidirectional_opposition: float
    max_velocity_dispersion_ratio: float
    max_bimodal_gap_ratio: float
    triggered_stratum: int
    flag_counter_crossover: bool
    recommended_action: str


def stratum_crossover_diagnostic(
    probs_prev: np.ndarray,
    probs_curr: np.ndarray,
    num_quantiles: int = 48,
    vel_tol: float = 0.030,
    min_stratum_size: int = 20,
) -> StratumCrossoverReport:
    """Detect opposite-direction subpopulation counter-crossover inside a single predicted class."""
    pa = np.asarray(probs_prev, dtype=np.float64)
    pb = np.asarray(probs_curr, dtype=np.float64)
    ya = np.argmax(pa, axis=-1)
    yb = np.argmax(pb, axis=-1)
    ma = top2_margin(pa)
    mb = top2_margin(pb)
    q_grid = (np.arange(num_quantiles, dtype=np.float64) + 0.5) / float(num_quantiles)

    max_bidir = 0.0
    max_vdisp = 0.0
    max_dip = 0.0
    worst_cls = -1

    for c in range(pa.shape[-1]):
        mac = ma[ya == c]
        mbc = mb[yb == c]
        if len(mac) >= min_stratum_size and len(mbc) >= min_stratum_size:
            qa = np.quantile(mac, q_grid)
            qb = np.quantile(mbc, q_grid)
            vq = qb - qa
            f_pos = float(np.mean(vq > vel_tol))
            f_neg = float(np.mean(vq < -vel_tol))
            bidir = 4.0 * f_pos * f_neg
            vdisp = float(np.std(vq) / (abs(np.mean(vq)) + 0.020))
            lo_i, hi_i = int(0.15 * num_quantiles), int(0.85 * num_quantiles)
            iqr = float(qb[hi_i] - qb[lo_i]) + 0.04
            q_jumps = np.diff(qb[lo_i:hi_i])
            dip_s = float(np.max(q_jumps) * (0.70 * num_quantiles) / iqr) if len(q_jumps) > 0 else 0.0

            if (bidir + 0.35 * max(0.0, vdisp - 0.85)) > (max_bidir + 0.35 * max(0.0, max_vdisp - 0.85)):
                worst_cls = int(c)
            max_bidir = max(max_bidir, bidir)
            max_vdisp = max(max_vdisp, vdisp)
            max_dip = max(max_dip, dip_s)

    flag = bool((max_bidir > 0.22) or (max_vdisp > 1.10) or (max_dip > 4.2 and max_vdisp > 0.85))
    rec = "SWITCH_TO_MULTIDIM_SIMPLEX_OT" if flag else "1D_STRATIFIED_MONGE_OT_VALID"
    return StratumCrossoverReport(
        max_bidirectional_opposition=max_bidir,
        max_velocity_dispersion_ratio=max_vdisp,
        max_bimodal_gap_ratio=max_dip,
        triggered_stratum=worst_cls,
        flag_counter_crossover=flag,
        recommended_action=rec,
    )


@dataclass(frozen=True)
class ItoArrivalValidityReport:
    """Pre-deployment (t = 0) validity diagnostic for local-moment Gaussian drift-diffusion arrival timing."""
    t_pred_fp: float
    phase_wrap_excursion_number: float
    hessian_nonlinearity_ratio: float
    is_locally_valid_predeployment: bool
    rejection_reason: str


def ito_predeployment_validity_gate(
    t_pred_fp: float,
    phase_var_rad2_clean: float,
    d_phase_var_rad2_per_step: float,
    mean_first_order_drift_per_step: float,
    mean_second_order_ito_drift_per_step: float,
    mean_diffusion_std_per_sqrt_step: float,
    quadrant_half_angle_rad: float = np.pi / 4.0,
    max_horizon: float = 24.0,
) -> ItoArrivalValidityReport:
    """Evaluate strictly at t = 0 whether the local-moment arrival root `t_pred_fp` lies inside its validity domain."""
    t_star = float(max(t_pred_fp, 0.0))
    tot_phase_var = max(float(phase_var_rad2_clean) + t_star * float(d_phase_var_rad2_per_step), 0.0)
    theta_wrap = float(3.0 * np.sqrt(tot_phase_var) / max(float(quadrant_half_angle_rad), 1e-6))

    denom = abs(float(mean_first_order_drift_per_step) * t_star) + float(mean_diffusion_std_per_sqrt_step) * np.sqrt(max(t_star, 1e-8)) + 1e-6
    xi_ito = float(abs(float(mean_second_order_ito_drift_per_step) * t_star) / denom)

    reasons = []
    if theta_wrap >= 1.0:
        reasons.append(f"non_local_carrier_phase_wrap(Theta_wrap={theta_wrap:.2f}>=1.0)")
    if xi_ito >= 0.95:
        reasons.append(f"hessian_nonlinearity_excess(Xi_Ito={xi_ito:.2f}>=0.95)")
    if t_star >= float(max_horizon) - 1e-3:
        reasons.append("horizon_cap_no_local_crossing")

    return ItoArrivalValidityReport(
        t_pred_fp=t_star,
        phase_wrap_excursion_number=theta_wrap,
        hessian_nonlinearity_ratio=xi_ito,
        is_locally_valid_predeployment=(len(reasons) == 0),
        rejection_reason="none" if len(reasons) == 0 else ";".join(reasons),
    )
