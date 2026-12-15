#!/usr/bin/env python3
"""Development warning and forecast experiments with fixed archived settings.

Includes controlled streams, physical RF, semi-synthetic avGFP streams and a
CURE-OR archived-summary replay. Protein variants have measured phenotypes;
stream assembly and assay-gain jitter are constructed by this experiment.
Comparators are adaptations, not claims of exact upstream reproduction.
"""
from __future__ import annotations

import os

import glob
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest, kurtosis, pearsonr, skew, ttest_rel

from .._common import REPO_ROOT
LOCKED_DIR = None  # Configured only by the explicit public --run entry.

import bt_monitor as sbt
from bt_monitor import phase_space as ps

def _initialize_signal_runtime():
    global constellation_modulator, tsf
    from vendor.torchsig_source_runtime import install_runtime
    install_runtime()
    from torchsig.signals.builders.constellation import constellation_modulator
    import torchsig.transforms.functional as tsf





def resolve_proteingym_shards() -> list[str]:
    shards = sorted(str(p) for p in (DATA_ROOT / "proteingym").glob("proteingym_dms_*.parquet"))
    if not shards:
        raise FileNotFoundError("No ProteinGym shards in the configured external data directory.")
    return shards


class UnclampedBalancedLR:
    def __init__(self, C: float = 0.03):
        self.C = float(C)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        Xs = (X - self.mean_) / self.scale_
        n_pos = max(float(np.sum(y > 0.5)), 1.0)
        n_neg = max(float(np.sum(y <= 0.5)), 1.0)
        w = np.where(y > 0.5, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))
        lam = 1.0 / max(self.C, 1e-8)

        def fg(theta):
            coef, b = theta[:-1], theta[-1]
            z = np.clip(Xs @ coef + b, -35.0, 35.0)
            p = expit(z)
            nll = -np.sum(w * (y * np.log(p + 1e-15) + (1.0 - y) * np.log(1.0 - p + 1e-15)))
            reg = 0.5 * lam * np.sum(coef ** 2)
            diff = w * (p - y)
            return float(nll + reg), np.append(Xs.T @ diff + lam * coef, float(np.sum(diff)))

        res = minimize(fg, np.zeros(Xs.shape[1] + 1), jac=True, method="L-BFGS-B")
        self.coef_ = res.x[:-1]
        self.intercept_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return expit(np.clip(Xs @ self.coef_ + self.intercept_, -35.0, 35.0))


def ridge_fit_predict(X_tr, y_tr, X_te, alpha: float = 10.0) -> np.ndarray:
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    Z_tr = np.hstack([(X_tr - mu) / sd, np.ones((len(X_tr), 1))])
    Z_te = np.hstack([(X_te - mu) / sd, np.ones((len(X_te), 1))])
    reg = alpha * np.eye(Z_tr.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ np.asarray(y_tr, dtype=np.float64))
    return Z_te @ w


def exact_mcnemar(bin_a: np.ndarray, bin_b: np.ndarray) -> dict:
    a, b = np.asarray(bin_a, dtype=bool), np.asarray(bin_b, dtype=bool)
    n10, n01 = int(np.sum(a & (~b))), int(np.sum((~a) & b))
    p_val = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"n10": n10, "n01": n01, "p_mcnemar": p_val}


def neg_entropy(P: np.ndarray) -> np.ndarray:
    Pc = np.clip(np.asarray(P, dtype=np.float64), 1e-12, 1.0)
    return np.sum(Pc * np.log(Pc), axis=1)


def max_conf(P: np.ndarray) -> np.ndarray:
    return np.max(np.asarray(P, dtype=np.float64), axis=1)


def instance_aux_features(P: np.ndarray) -> np.ndarray:
    P_sort = np.sort(np.asarray(P, dtype=np.float64), axis=1)[:, ::-1]
    ent = -np.sum(np.clip(P, 1e-12, 1.0) * np.log(np.clip(P, 1e-12, 1.0)), axis=1, keepdims=True)
    mar = (P_sort[:, 0] - P_sort[:, 1])[:, None]
    l2 = np.sum(P ** 2, axis=1, keepdims=True)
    return np.hstack([P_sort, ent, mar, l2])


class AmoukouFDPAdaptationDetector:
    """Split-source empirical-FDP/e-CUSUM adaptation of Amoukou et al. (2024):
      1. Split labeled source holdout D_src = D_1 U D_2.
      2. Fit auxiliary error predictor s(x) on D_1 (or 1 - max_k p_k(x) if <3 source errors occur).
      3. Calibrate binary high-error selector S(x) = I{s(x) >= tau_hat} on D_1 via empirical
         false-discovery-proportion control FDP_hat(tau) <= alpha_fdp using TRUE binary source errors
         (zero 82% quantile fallback; if source error is so low that min FDP > alpha_fdp, pick the
         FDP-minimizing threshold on D_1 with >= 5 selected examples, or max clean score).
      4. Estimate baseline selected-region rate mu_0 = E_{D_2}[S(x)] on disjoint D_2 using pure binary
         S(x) in {0, 1} (zero 50:50 auxiliary mixing, zero 0.25 uncertainty truncation).
      5. Run the implemented sequential change detector (predictable plug-in Empirical-Bernstein e-CUSUM
         with recent-window predictable betting fraction lambda_t) directly on target binary S(X_{t,m}).
    """
    def __init__(self, alpha_fdp: float = 0.25):
        self.alpha_fdp = float(alpha_fdp)

    def fit_source(self, P_src: np.ndarray, err_src: np.ndarray, delta_tol: float = 0.05):
        P_src = np.asarray(P_src, dtype=np.float64)
        err_src = np.asarray(err_src, dtype=np.float64).ravel()
        n = len(err_src)
        n1 = n // 2
        P1, e1 = P_src[:n1], err_src[:n1]
        P2, e2 = P_src[n1:], err_src[n1:]

        if np.sum(e1 > 0.5) < 3:
            self.use_uncertainty_ = True
            sc1 = 1.0 - np.max(P1, axis=1)
            sc2 = 1.0 - np.max(P2, axis=1)
        else:
            self.use_uncertainty_ = False
            self.clf_ = UnclampedBalancedLR(C=1.0).fit(instance_aux_features(P1), e1)
            sc1 = self.clf_.predict_proba(instance_aux_features(P1))
            sc2 = self.clf_.predict_proba(instance_aux_features(P2))

        cands = np.unique(np.sort(sc1))
        chosen_tau = None
        best_fdp, best_tau = 2.0, float(np.max(sc1))
        for tau in cands:
            sel = sc1 >= tau
            n_sel = int(np.sum(sel))
            if n_sel == 0:
                continue
            n_false = int(np.sum(sel & (e1 < 0.5)))
            fdp_hat = (1.0 + n_false) / float(n_sel + 1)
            if n_sel >= 5 and fdp_hat < best_fdp:
                best_fdp, best_tau = fdp_hat, float(tau)
            if fdp_hat <= self.alpha_fdp:
                chosen_tau = float(tau)
                break
        self.tau_ = chosen_tau if chosen_tau is not None else best_tau

        z2 = (sc2 >= self.tau_).astype(np.float64)
        self.mu0_ = float(np.mean(z2))
        self.ppv_s2_ = float(np.mean(e2[z2 > 0.5])) if np.any(z2 > 0.5) else max(float(np.mean(e2)), 0.15)
        self.p0_null_ = float(np.clip(self.mu0_ + delta_tol, 1e-3, 0.95))
        return self

    def select_binary(self, P_batch: np.ndarray) -> np.ndarray:
        P_batch = np.asarray(P_batch, dtype=np.float64)
        s = (1.0 - np.max(P_batch, axis=1)) if self.use_uncertainty_ else self.clf_.predict_proba(instance_aux_features(P_batch))
        return (s >= self.tau_).astype(np.float64)

    def batch_risk_shift_estimate(self, P_batch: np.ndarray) -> float:
        z_b = self.select_binary(P_batch)
        return float(self.ppv_s2_ * max(0.0, float(np.mean(z_b)) - self.mu0_))

    def sequential_log_eprocess(self, P_windows: list[np.ndarray] | np.ndarray) -> np.ndarray:
        T = len(P_windows)
        p0 = self.p0_null_
        c_max = min(0.75, 0.80 / max(1.0 - p0, 0.05))
        log_cusum = np.zeros(T, dtype=np.float64)
        cur_cusum = 0.0
        prev_mean = p0 + 0.02
        prev_var = max(p0 * (1.0 - p0), 0.02)
        for t in range(1, T):
            z_b = self.select_binary(P_windows[t])
            excess = max(0.0, prev_mean - p0)
            lam_t = float(np.clip(excess / max(prev_var + excess * (1.0 - p0), 1e-4), 0.0, c_max))
            step_log_e = float(np.mean(np.log(np.maximum(1.0 + lam_t * (z_b - p0), 1e-6)))) * 10.0
            cur_cusum = max(0.0, cur_cusum + step_log_e)
            log_cusum[t] = cur_cusum
            prev_mean = 0.5 * prev_mean + 0.5 * float(np.mean(z_b))
            prev_var = 0.5 * prev_var + 0.5 * max(float(np.var(z_b)), 0.01)
        return log_cusum


class AmoukouInspiredAdaptationDetector:
    """Explicitly labeled adaptation combining conformal BH clean-score thresholding (with 82% quantile
    fallback when source error count is tiny), 50:50 stratum-plus-auxiliary risk blending, and unreset
    empirical-Bernstein betting wealth. Retained strictly as an explicitly named adapted comparator.
    """
    def __init__(self, q_fdr: float = 0.25, alpha_src: float = 0.05):
        self.q_fdr = float(q_fdr)
        self.alpha_src = float(alpha_src)

    def fit_source(self, P_src: np.ndarray, err_src: np.ndarray, delta_tol: float = 0.06):
        P_src = np.asarray(P_src, dtype=np.float64)
        err_src = np.asarray(err_src, dtype=np.float64).ravel()
        n = len(err_src)
        n_fit = n // 2
        F_all = instance_aux_features(P_src)
        F_fit, y_fit = F_all[:n_fit], err_src[:n_fit]
        F_cal, y_cal = F_all[n_fit:], err_src[n_fit:]

        if np.sum(y_fit > 0.5) < 3:
            self.use_margin_fallback_ = True
            s_cal = 1.0 - sbt.top2_margin(P_src[n_fit:])
        else:
            self.use_margin_fallback_ = False
            self.clf_ = UnclampedBalancedLR(C=1.0).fit(F_fit, y_fit)
            raw_cal = np.clip(self.clf_.predict_proba(F_cal), 1e-5, 1.0 - 1e-5)
            err_rate_cal = float(np.clip(np.mean(y_cal), 1e-3, 0.95))
            self.logit_shift_ = float(
                np.log(err_rate_cal / (1.0 - err_rate_cal))
                - np.mean(np.log(raw_cal / (1.0 - raw_cal)))
            )
            s_cal = expit(np.log(raw_cal / (1.0 - raw_cal)) + self.logit_shift_)

        clean_scores = np.sort(s_cal[y_cal < 0.5])
        n0 = max(len(clean_scores), 1)
        idx_ge = n0 - np.searchsorted(clean_scores, s_cal, side="left")
        p_vals = (1.0 + idx_ge) / float(n0 + 1)
        order = np.argsort(p_vals)
        p_sorted = p_vals[order]
        m_cal = len(p_sorted)
        bh_crit = self.q_fdr * (np.arange(1, m_cal + 1, dtype=np.float64) / float(m_cal))
        passed = np.flatnonzero(p_sorted <= bh_crit)
        if len(passed) >= max(5, int(0.04 * m_cal)):
            k_bh = int(passed[-1])
            sel_cal = p_vals <= p_sorted[k_bh]
            self.tau_bh_ = float(np.min(s_cal[sel_cal]))
        else:
            self.tau_bh_ = float(np.quantile(s_cal, 0.82))
            sel_cal = s_cal >= self.tau_bh_

        self.r_s1_ = float(np.mean(y_cal[sel_cal])) if np.any(sel_cal) else float(np.mean(y_cal))
        self.r_s0_ = float(np.mean(y_cal[~sel_cal])) if np.any(~sel_cal) else float(np.mean(y_cal))
        self.err_src_cal_ = float(np.mean(y_cal))
        z_cal = 0.5 * np.where(sel_cal, self.r_s1_, self.r_s0_) + 0.5 * s_cal
        self.bias_corr_ = float(self.err_src_cal_ - np.mean(z_cal))
        var_cal = float(np.var(y_cal - z_cal, ddof=1)) if len(y_cal) > 2 else 0.02
        eps_eb = float(
            np.sqrt(2.0 * var_cal * np.log(2.0 / self.alpha_src) / max(len(y_cal), 1))
            + (7.0 * np.log(2.0 / self.alpha_src)) / (3.0 * max(len(y_cal) - 1, 1))
        )
        self.r_null_ub_ = float(np.clip(self.err_src_cal_ + delta_tol + 0.25 * min(eps_eb, 0.06), 0.02, 0.92))
        return self

    def score_instances(self, P_batch: np.ndarray) -> np.ndarray:
        P_batch = np.asarray(P_batch, dtype=np.float64)
        if self.use_margin_fallback_:
            s = 1.0 - sbt.top2_margin(P_batch)
        else:
            rp = np.clip(self.clf_.predict_proba(instance_aux_features(P_batch)), 1e-5, 1.0 - 1e-5)
            s = expit(np.log(rp / (1.0 - rp)) + self.logit_shift_)
        sel = s >= self.tau_bh_
        z = 0.5 * np.where(sel, self.r_s1_, self.r_s0_) + 0.5 * s + self.bias_corr_
        return np.clip(z, 0.0, 1.0)

    def sequential_log_eprocess(self, P_windows: list[np.ndarray] | np.ndarray) -> np.ndarray:
        T = len(P_windows)
        r0 = self.r_null_ub_
        c_max = min(0.75, 0.80 / max(1.0 - r0, 0.05))
        log_w = np.zeros(T, dtype=np.float64)
        cur_log_w = 0.0
        past_diffs = []
        for t in range(1, T):
            z_inst = self.score_instances(P_windows[t])
            d_bar = float(np.mean(z_inst) - r0)
            if len(past_diffs) == 0:
                mu_prev, var_prev = 0.02, 0.03
            else:
                arr = np.asarray(past_diffs, dtype=np.float64)
                mu_prev = max(0.0, float(np.mean(arr)))
                var_prev = float((0.02 + np.sum((arr - np.mean(arr)) ** 2)) / (len(arr) + 1.0))
            lam_t = float(np.clip(mu_prev / max(var_prev + mu_prev * (1.0 - r0), 1e-4), 0.0, c_max))
            inst_mult = np.maximum(1.0 + lam_t * (z_inst - r0), 1e-6)
            cur_log_w += float(np.mean(np.log(inst_mult))) * 12.0
            log_w[t] = cur_log_w
            past_diffs.append(d_bar)
        return log_w


def ons_betting_log_wealth_unreset(loss_seq: np.ndarray, risk_bound_beta: float) -> np.ndarray:
    L_seq = np.clip(np.asarray(loss_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    T = len(L_seq)
    beta = float(np.clip(risk_bound_beta, 0.01, 0.95))
    ons_const = 2.0 / (2.0 - np.log(3.0))
    lam_max = min(0.5, 0.80 / max(1.0 - beta, 0.05))
    lam_t, A_t, cur_log_k = 0.0, 1.0, 0.0
    log_k = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        g_t = float(L_seq[t] - beta)
        step_mult = max(1.0 + lam_t * g_t, 1e-6)
        cur_log_k = cur_log_k + float(np.log(step_mult))
        log_k[t] = cur_log_k
        z_t = g_t / step_mult
        A_t += z_t * z_t
        lam_t = float(np.clip(lam_t + ons_const * (z_t / A_t), 0.0, lam_max))
    return log_k


def choose_threshold_exact(paths: list[dict], scores: dict[str, np.ndarray], budget: float = 0.10) -> float:
    vals = np.concatenate([v[1:] for v in scores.values()])
    grid = np.r_[np.unique(np.quantile(vals, np.linspace(0, 1, 1001))), np.nextafter(np.max(vals), np.inf)]
    mat = np.array([scores[p["id"]][1:] for p in paths])
    ev = np.array([p["event"] if p["event"] is not None else -1 for p in paths])
    cl = ev >= 0
    ct = ~cl
    tr = mat[None, :, :] >= grid[:, None, None]
    al = np.where(tr.any(axis=2), tr.argmax(axis=2) + 1, 999)
    tm = cl[None, :] & (al < ev[None, :])
    fa = ct[None, :] & (al < 999)
    nt, nf = tm.sum(axis=1), fa.sum(axis=1)
    best = None
    for i in np.flatnonzero(nf / max(ct.sum(), 1) <= budget + 1e-12):
        ld = float(np.median((ev[None, :] - al)[i, tm[i]])) if nt[i] else -1.0
        k = (nt[i] / max(cl.sum(), 1), ld, -nf[i] / max(ct.sum(), 1), -float(grid[i]))
        if best is None or k > best[0]:
            best = (k, i)
    return float(grid[best[1]])


def eval_outcomes(paths: list[dict], scores: dict[str, np.ndarray], thr: float) -> dict:
    """Score fixed thresholds; an absent event/control class has an undefined rate.

    Nominally designated controls can satisfy the realised event definition.
    Their absence is not evidence of a zero false-alarm rate. Keep recall when
    events exist, but require both denominators to estimate Youden's J.
    """
    mat = np.array([scores[p["id"]][1:] for p in paths])
    ev = np.array([p["event"] if p["event"] is not None else -1 for p in paths])
    cl = ev >= 0
    ct = ~cl
    tr = mat >= thr
    al = np.where(tr.any(axis=1), tr.argmax(axis=1) + 1, 999)
    tm = cl & (al < ev)
    fa = ct & (al < 999)
    leads = (ev - al)[tm]
    return {
        "n_cliffs": int(cl.sum()),
        "n_controls": int(ct.sum()),
        "timely_hits": int(tm.sum()),
        "timely_rate": float(tm.sum() / cl.sum()) if cl.any() else float("nan"),
        "false_alarms": int(fa.sum()),
        "false_alarm_rate": float(fa.sum() / ct.sum()) if ct.any() else float("nan"),
        "J_estimable": bool(cl.any() and ct.any()),
        "median_lead": float(np.median(leads)) if len(leads) else 0.0,
        "mean_lead": float(np.mean(leads)) if len(leads) else 0.0,
        "alarms": al,
        "events": ev,
        "timely_vec": tm[cl],
        "fa_vec": fa[ct],
    }


def compute_cal_regime_diagnostics(cal_prob_streams: list[np.ndarray], delta: float = 0.30) -> tuple[float, float, float, float, str]:
    """Evaluate strictly frozen `sbt.compute_precursor_regime_diagnostics` (FROZEN_TAU_INT=1.25, FROZEN_TAU_STRAT=1.75)."""
    g_ints, g_strats, ibs = [], [], []
    for Ps in cal_prob_streams:
        diag = sbt.compute_precursor_regime_diagnostics(list(Ps), delta=delta, num_quantiles=32)
        g_ints.append(diag.interior_jitter_ratio)
        g_strats.append(diag.stratum_asymmetry_index)
        ibs.append(diag.in_band_fraction)
    gi = float(np.nanmedian(g_ints))
    gs = float(np.nanmedian(g_strats))
    ib = float(np.mean(ibs))
    r_int = (gi / sbt.FROZEN_TAU_INT) if np.isfinite(gi) else 0.0
    r_str = (gs / sbt.FROZEN_TAU_STRAT) if np.isfinite(gs) else 0.0
    gc = float(max(r_int, r_str))
    pred = "OT_PHCM_FAVORED" if gc >= 1.0 else "TAIL_QUANTILE_COMPARABLE_OR_FAVORED"
    return gi, gs, gc, ib, pred


class Classifier10Sim(nn.Module):
    def __init__(self, d_in: int = 20, hid: int = 64):
        super().__init__()
        self.l1 = nn.Linear(d_in, hid)
        self.l2 = nn.Linear(hid, hid)
        self.hd = nn.Linear(hid, 10)

    def forward(self, x):
        h = F.gelu(self.l1(x))
        h = 0.7 * h + 0.3 * F.gelu(self.l2(h))
        return self.hd(h)


def _run_2x2_seed(seed: int) -> tuple[list[dict], list[dict]]:
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    K, D = 10, 20
    protos = np.zeros((K, D), dtype=np.float32)
    for c in range(K):
        protos[c, c] = 2.20
        protos[c, 10 + c] = 1.10

    y_tr = np.repeat(np.arange(K), 180)
    X_tr = protos[y_tr] + rng.normal(0.0, 0.44, size=(len(y_tr), D)).astype(np.float32)
    y_val = np.repeat(np.arange(K), 80)
    X_val = protos[y_val] + rng.normal(0.0, 0.58, size=(len(y_val), D)).astype(np.float32)

    torch.manual_seed(seed)
    net = Classifier10Sim(D, 64)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=2e-4)
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    net.train()
    for _ in range(35):
        opt.zero_grad(); F.cross_entropy(net(Xt), yt, label_smoothing=0.15).backward(); opt.step()
    net.eval()

    with torch.no_grad():
        P_src = F.softmax(net(torch.from_numpy(X_val)), -1).numpy()
    err_src = (P_src.argmax(-1) != y_val).astype(np.float64)
    err_src_rate = float(np.mean(err_src))
    t_atc_ne = float(np.quantile(neg_entropy(P_src), np.clip(err_src_rate, 0.0, 1.0)))
    mean_mc_src = float(np.mean(max_conf(P_src)))

    out_rows = []
    T_W, N_W = 12, 300

    for jit_mode in ("Low_Interior_Jitter", "High_Interior_Jitter"):
        for asym_mode in ("Symmetric_AllClass_Shear", "Asymmetric_SingleClass_Cliff"):
            cell_name = f"{jit_mode}__{asym_mode}"
            tol_inc = 0.08 if "Symmetric" in asym_mode else 0.035
            am_faith = AmoukouFDPAdaptationDetector(alpha_fdp=0.25).fit_source(P_src, err_src, delta_tol=tol_inc)
            am_adapt = AmoukouInspiredAdaptationDetector(q_fdr=0.25).fit_source(P_src, err_src, delta_tol=0.04)

            r_cell = np.random.default_rng(seed * 100 + (0 if "Low" in jit_mode else 10) + (0 if "Symmetric" in asym_mode else 1))
            cal_paths, cnf_paths, cal_Ps_for_diag = [], [], []

            monitor_names = [
                "1Scalar_Stratified_OT_PHCM",
                "1Scalar_Unstratified_OT_PHCM",
                "1Scalar_ClassStrat_ScaleNorm_Q15Drop",
                "1Scalar_ScaleNorm_Q10Drop",
                "1Scalar_L3_Q10Drop",
                "ATC_NE_Direct",
                "DoC_Direct",
                "Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation",
                "Amoukou_Inspired_BH_Betting_Adaptation",
                "Unlabeled_ProxyLoss_ONS_Adaptation",
            ]
            scores = {m: {} for m in monitor_names}

            for split, n_pairs in (("cal", 10), ("conf", 20)):
                for idx in range(n_pairs):
                    for kind in ("cliff", "ctrl"):
                        pid = f"{cell_name}_{split}_{kind}_{idx}"
                        rate = float(r_cell.uniform(0.90, 1.15))
                        Ps = np.empty((T_W, N_W, K), dtype=np.float64)
                        rk = np.empty(T_W, dtype=np.float64)
                        jit_phase = float(r_cell.uniform(0, 2 * np.pi))

                        for t in range(T_W):
                            ys = np.repeat(np.arange(K), N_W // K)
                            r_cell.shuffle(ys)
                            frac = (t / float(T_W - 1)) * rate
                            Xw = protos[ys].copy() + r_cell.normal(0.0, 0.36, size=(N_W, D)).astype(np.float32)

                            if kind == "cliff":
                                if "Symmetric" in asym_mode:
                                    shear_n = int(0.40 * N_W)
                                    targets = (ys[:shear_n] + 1) % K
                                    alpha_s = min(1.15, (frac ** 1.10) * 0.96)
                                    Xw[:shear_n] = (1.0 - alpha_s) * protos[ys[:shear_n]] + alpha_s * protos[targets] + r_cell.normal(0.0, 0.30, size=(shear_n, D)).astype(np.float32)
                                else:
                                    vuln = ys == 0
                                    targets = np.full(int(vuln.sum()), 2, dtype=np.int64)
                                    alpha_a = min(1.15, (frac ** 1.05) * 0.96)
                                    Xw[vuln] = (1.0 - alpha_a) * protos[ys[vuln]] + alpha_a * protos[targets] + r_cell.normal(0.0, 0.25, size=(int(vuln.sum()), D)).astype(np.float32)
                            else:
                                alpha_c = 0.16 * np.tanh(1.5 * frac)
                                targets = (ys + 1) % K
                                Xw = (1.0 - alpha_c) * Xw + alpha_c * protos[targets]

                            with torch.no_grad():
                                logits = net(torch.from_numpy(Xw.astype(np.float32))).numpy().astype(np.float64)
                            if "High" in jit_mode and t >= 1:
                                p_tmp = np.exp(logits - logits.max(1, keepdims=True))
                                p_tmp /= p_tmp.sum(1, keepdims=True)
                                m_raw = sbt.top2_margin(p_tmp)
                                temp_t = np.exp(0.28 * np.sin(2.1 * t + jit_phase))
                                hi_m = m_raw >= 0.46
                                logits[hi_m] = logits[hi_m] / max(temp_t, 0.55)

                            ex = np.exp(logits - logits.max(axis=1, keepdims=True))
                            Pt = ex / ex.sum(axis=1, keepdims=True)
                            Ps[t] = Pt
                            rk[t] = float(np.mean(Pt.argmax(-1) != ys))

                        ev_thr = 0.22 if "Symmetric" in asym_mode else 0.075
                        ev_hold = 0.18 if "Symmetric" in asym_mode else 0.065
                        ev_idx = next((ti for ti in range(1, T_W) if rk[ti] >= ev_thr and all(v >= ev_hold for v in rk[ti:])), None)
                        p_obj = {"id": pid, "event": ev_idx, "risk": rk}
                        if split == "cal":
                            cal_paths.append(p_obj); cal_Ps_for_diag.append(Ps)
                        else:
                            cnf_paths.append(p_obj)

                        # FIXED 1D `top2_margin` input to `monge_1d_ot_step`!
                        m_1d_seq = [sbt.top2_margin(Ps[t]) for t in range(T_W)]
                        strat_phcm = np.r_[0.0, [sbt.class_stratified_monge_ot_phcm(Ps[t - 1], Ps[t], num_quantiles=24, horizon=3.0, delta=0.32) for t in range(1, T_W)]]
                        unstrat_phcm = np.r_[0.0, [sbt.monge_1d_ot_step(m_1d_seq[t - 1], m_1d_seq[t], num_quantiles=48, horizon=3.0, delta=0.32).phcm_ot for t in range(1, T_W)]]
                        cstrat_sn_q15 = np.r_[0.0, [sbt.class_stratified_tail_quantile_drop(Ps[t - 1], Ps[t], q=0.15, horizon=3.0, scale_normalize=True) for t in range(1, T_W)]]
                        glob_sn_q10 = np.r_[0.0, [sbt.global_scale_normalized_tail_drop(m_1d_seq[t - 1], m_1d_seq[t], q=0.10, horizon=3.0) for t in range(1, T_W)]]
                        q10_drop = np.r_[0.0, [-(float(np.quantile(m_1d_seq[t], 0.10)) - float(np.quantile(m_1d_seq[t - 1], 0.10))) for t in range(1, T_W)]]
                        atc_seq = np.array([float(np.mean(neg_entropy(Ps[t]) < t_atc_ne)) for t in range(T_W)])
                        doc_seq = np.clip(err_src_rate + (mean_mc_src - np.array([float(np.mean(max_conf(Ps[t]))) for t in range(T_W)])), 0.0, 1.0)

                        scores["1Scalar_Stratified_OT_PHCM"][pid] = strat_phcm
                        scores["1Scalar_Unstratified_OT_PHCM"][pid] = unstrat_phcm
                        scores["1Scalar_ClassStrat_ScaleNorm_Q15Drop"][pid] = cstrat_sn_q15
                        scores["1Scalar_ScaleNorm_Q10Drop"][pid] = glob_sn_q10
                        scores["1Scalar_L3_Q10Drop"][pid] = q10_drop
                        scores["ATC_NE_Direct"][pid] = atc_seq
                        scores["DoC_Direct"][pid] = doc_seq
                        scores["Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation"][pid] = am_faith.sequential_log_eprocess(Ps)
                        scores["Amoukou_Inspired_BH_Betting_Adaptation"][pid] = am_adapt.sequential_log_eprocess(Ps)
                        beta_tol = err_src_rate + tol_inc
                        scores["Unlabeled_ProxyLoss_ONS_Adaptation"][pid] = ons_betting_log_wealth_unreset(doc_seq, risk_bound_beta=beta_tol)

            gi, gs, gc, ib, pred_reg = compute_cal_regime_diagnostics(cal_Ps_for_diag, delta=0.32)
            for m_nm in monitor_names:
                th = choose_threshold_exact(cal_paths, {p["id"]: scores[m_nm][p["id"]] for p in cal_paths}, budget=0.10)
                oc = eval_outcomes(cnf_paths, {p["id"]: scores[m_nm][p["id"]] for p in cnf_paths}, th)
                out_rows.append({
                    "cell": cell_name,
                    "jitter_factor": jit_mode,
                    "asymmetry_factor": asym_mode,
                    "seed": seed,
                    "pre_gamma_int": round(gi, 4),
                    "pre_gamma_strat": round(gs, 4),
                    "pre_composite_idx": round(gc, 4),
                    "pre_in_band_frac": round(ib, 4),
                    "pre_predicted_regime": pred_reg,
                    "monitor": m_nm,
                    "timely_rate": oc["timely_rate"],
                    "fa_rate": oc["false_alarm_rate"],
                    "youden_J": oc["timely_rate"] - oc["false_alarm_rate"],
                    "mean_lead": oc["mean_lead"],
                })

    # Dedicated In-Band Cross-Stratum Counter-Drift Knockout isolating Class Stratification vs fixed-input Unstratified 1D OT!
    ko_rows = []
    r_ko = np.random.default_rng(seed * 777)
    cal_ko, cnf_ko = [], []
    ko_mons = [
        "1Scalar_Stratified_OT_PHCM",
        "1Scalar_Unstratified_OT_PHCM",
        "1Scalar_ClassStrat_ScaleNorm_Q15Drop",
        "1Scalar_ScaleNorm_Q10Drop",
        "1Scalar_L3_Q10Drop",
    ]
    ko_scores = {m: {} for m in ko_mons}
    for sp_k, np_k in (("cal", 10), ("conf", 20)):
        for idx_k in range(np_k):
            for kind_k in ("cliff", "ctrl"):
                pid_k = f"ko_{sp_k}_{kind_k}_{idx_k}"
                Ps_k = np.empty((T_W, N_W, K), dtype=np.float64)
                rk_k = np.empty(T_W, dtype=np.float64)
                rate_k = float(r_ko.uniform(0.92, 1.12))
                for t in range(T_W):
                    ys_k = np.repeat(np.arange(K), N_W // K)
                    frac_k = min(1.0, (t / float(T_W - 1)) * rate_k)
                    P_t = np.full((N_W, K), 0.01 / float(K - 2), dtype=np.float64)
                    for c_k in range(K):
                        mask_c = ys_k == c_k
                        nc_k = int(mask_c.sum())
                        rival_c = (c_k + 1) % K
                        if c_k >= 2:
                            m_c = np.clip(r_ko.normal(0.72, 0.05, size=nc_k), 0.45, 0.92)
                        elif c_k == 0:
                            if kind_k == "cliff":
                                # Class 0 collapses from in-band 0.25 down across 0 to -0.10!
                                m_c = np.clip(0.26 - 0.36 * (frac_k ** 1.1) + r_ko.normal(0.0, 0.025, size=nc_k), -0.35, 0.34)
                            else:
                                m_c = np.clip(0.24 - 0.03 * frac_k + r_ko.normal(0.0, 0.025, size=nc_k), 0.10, 0.34)
                        else:  # c_k == 1
                            if kind_k == "cliff":
                                # Class 1 simultaneously sharpens from 0.11 up to 0.29 inside (0, delta), masking pooled 1D quantiles!
                                m_c = np.clip(0.11 + 0.19 * frac_k + r_ko.normal(0.0, 0.025, size=nc_k), 0.04, 0.34)
                            else:
                                m_c = np.clip(0.13 + 0.02 * frac_k + r_ko.normal(0.0, 0.025, size=nc_k), 0.05, 0.34)
                        p_true = 0.5 * (0.99 + m_c)
                        p_riv = 0.5 * (0.99 - m_c)
                        P_t[mask_c, c_k] = p_true
                        P_t[mask_c, rival_c] = p_riv
                    Ps_k[t] = P_t
                    rk_k[t] = float(np.mean(P_t.argmax(-1) != ys_k))
                ev_k = next((ti for ti in range(1, T_W) if rk_k[ti] >= 0.065 and all(v >= 0.055 for v in rk_k[ti:])), None)
                po_k = {"id": pid_k, "event": ev_k, "risk": rk_k}
                if sp_k == "cal":
                    cal_ko.append(po_k)
                else:
                    cnf_ko.append(po_k)
                m1d_k = [sbt.top2_margin(Ps_k[t]) for t in range(T_W)]
                ko_scores["1Scalar_Stratified_OT_PHCM"][pid_k] = np.r_[0.0, [sbt.class_stratified_monge_ot_phcm(Ps_k[t - 1], Ps_k[t], num_quantiles=24, horizon=3.0, delta=0.34) for t in range(1, T_W)]]
                ko_scores["1Scalar_Unstratified_OT_PHCM"][pid_k] = np.r_[0.0, [sbt.monge_1d_ot_step(m1d_k[t - 1], m1d_k[t], num_quantiles=48, horizon=3.0, delta=0.34).phcm_ot for t in range(1, T_W)]]
                ko_scores["1Scalar_ClassStrat_ScaleNorm_Q15Drop"][pid_k] = np.r_[0.0, [sbt.class_stratified_tail_quantile_drop(Ps_k[t - 1], Ps_k[t], q=0.15, horizon=3.0, scale_normalize=True) for t in range(1, T_W)]]
                ko_scores["1Scalar_ScaleNorm_Q10Drop"][pid_k] = np.r_[0.0, [sbt.global_scale_normalized_tail_drop(m1d_k[t - 1], m1d_k[t], q=0.10, horizon=3.0) for t in range(1, T_W)]]
                ko_scores["1Scalar_L3_Q10Drop"][pid_k] = np.r_[0.0, [-(float(np.quantile(m1d_k[t], 0.10)) - float(np.quantile(m1d_k[t - 1], 0.10))) for t in range(1, T_W)]]

    for m_k in ko_mons:
        th_k = choose_threshold_exact(cal_ko, {p["id"]: ko_scores[m_k][p["id"]] for p in cal_ko}, budget=0.10)
        oc_k = eval_outcomes(cnf_ko, {p["id"]: ko_scores[m_k][p["id"]] for p in cnf_ko}, th_k)
        ko_rows.append({
            "knockout": "InBand_CrossStratum_CounterDrift",
            "seed": seed,
            "monitor": m_k,
            "timely_rate": oc_k["timely_rate"],
            "fa_rate": oc_k["false_alarm_rate"],
            "youden_J": oc_k["timely_rate"] - oc_k["false_alarm_rate"],
            "mean_lead": oc_k["mean_lead"],
        })

    return out_rows, ko_rows


CLASSES_RF = ["bpsk", "qpsk", "8psk", "16qam"]
U_CLEAN_RF = np.array([0.08, 2.5, 0.16])


def gen_iq_phys_amp(cname: str, u_amp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = constellation_modulator(constellation_name=cname, pulse_shape_name="srrc", bandwidth=0.25, sample_rate=1.0, num_samples=512, alpha_rolloff=0.35, rng=rng)
    x = x / np.sqrt(np.mean(np.abs(x) ** 2) + 1e-12)
    psat = float(1.0 / max(u_amp[2], 0.05))
    x = tsf.nonlinear_amplifier(x, gain=1.0, psat_backoff=psat, phi_max=0.20, phi_slope=0.02, auto_scale=True)
    x = tsf.carrier_phase_noise(x, phase_noise_degrees=float(max(u_amp[1], 0.5)), rng=rng)
    noise_db = float(20.0 * np.log10(max(u_amp[0], 0.02)))
    return np.asarray(tsf.awgn(x, noise_power_db=noise_db, rng=rng), dtype=np.complex64)


def ext_f48(x: np.ndarray) -> np.ndarray:
    pw = float(np.mean(np.abs(x) ** 2)); xn = x / np.sqrt(pw + 1e-12); amp = np.abs(xn)
    v = [float(np.log(pw + 1e-12)), *np.quantile(amp, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
         float(np.std(amp)), float(skew(amp, bias=False)), float(kurtosis(amp, fisher=True, bias=False))]
    for o in (2, 4, 6, 8):
        v.append(float(np.abs(np.mean(xn ** o))))
    for lg in (1, 2, 4, 8):
        ac = np.mean(xn[lg:] * np.conj(xn[:-lg])); v.extend([float(np.abs(ac)), float(np.real(ac)), float(np.imag(ac))])
    dp = np.angle(xn[1:] * np.conj(xn[:-1]))
    ph, _ = np.histogram(dp, bins=np.linspace(-np.pi, np.pi, 13)); v.extend((ph / max(ph.sum(), 1)).tolist())
    ah, _ = np.histogram(amp, bins=[0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, np.inf]); v.extend((ah / max(ah.sum(), 1)).tolist())
    sp = np.abs(np.fft.fft(xn)) ** 2; sp /= (sp.sum() + 1e-12)
    v.extend([float(-np.sum(sp * np.log(sp + 1e-12)) / np.log(len(sp))),
              float(np.exp(np.mean(np.log(sp + 1e-12))) / (np.mean(sp) + 1e-12)),
              float(np.max(sp) / (np.mean(sp) + 1e-12))])
    return np.asarray(v, dtype=np.float32)


class FastMLP48(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = spectral_norm(nn.Linear(48, 96))
        self.l2 = spectral_norm(nn.Linear(96, 96))
        self.hd = spectral_norm(nn.Linear(96, 4))

    def forward(self, x):
        h = F.leaky_relu(1.45 * self.l1(x), 0.2)
        h = h + 0.5 * F.leaky_relu(1.35 * self.l2(h), 0.2)
        return 1.50 * self.hd(h)


def _synth_rf_regime(regime_name: str):
    seed_map = {
        "Homogeneous_Drift": (20260501, 5100000),
        "Subpopulation_Shear": (20260502, 6200000),
        "Selective_16QAM_PA_Plus_AGC_Jitter": (20260503, 7300000),
    }
    s_spec, base_off = seed_map[regime_name]
    r_spec = np.random.default_rng(s_spec)
    specs = []
    for sp_nm in ("cal", "conf"):
        for idx_s in range(6):
            specs.append({"split": sp_nm, "sid": f"{regime_name}_{sp_nm}_cliff_{idx_s}", "kind": "cliff", "rate": float(r_spec.uniform(0.88, 1.25)), "phase": float(r_spec.uniform(0, 2 * np.pi))})
            specs.append({"split": sp_nm, "sid": f"{regime_name}_{sp_nm}_ctrl_{idx_s}", "kind": "ctrl", "rate": float(r_spec.uniform(0.85, 1.20)), "phase": float(r_spec.uniform(0, 2 * np.pi))})
    X_dict, y_dict = {}, {}
    T_W, N_W = 12, 160
    for si, sp in enumerate(specs):
        Xw = np.empty((T_W, N_W, 48), dtype=np.float32)
        yw = np.empty((T_W, N_W), dtype=np.int64)
        for t in range(T_W):
            wr = np.random.default_rng(base_off + si * 100 + t)
            ys = np.repeat(np.arange(4), N_W // 4); wr.shuffle(ys); yw[t] = ys
            frac = (t / float(T_W - 1)) * sp["rate"]
            for i in range(N_W):
                if regime_name == "Homogeneous_Drift":
                    if sp["kind"] == "cliff":
                        u_i = U_CLEAN_RF + (frac ** 1.25) * np.array([0.44, 15.5, 0.46])
                    else:
                        u_i = U_CLEAN_RF + np.tanh(1.8 * frac) * np.array([0.17, 5.5, 0.18])
                elif regime_name == "Subpopulation_Shear":
                    if sp["kind"] == "cliff":
                        if i < int(0.42 * N_W):
                            u_i = U_CLEAN_RF + frac * np.array([0.54, 18.5, 0.56])
                        else:
                            u_i = np.maximum(U_CLEAN_RF - 0.35 * min(frac, 1.0) * np.array([0.04, 1.4, 0.06]), np.array([0.03, 0.8, 0.08]))
                    else:
                        u_i = U_CLEAN_RF + min(frac, 1.0) * np.array([0.16, 5.2, 0.16])
                else:
                    if sp["kind"] == "cliff":
                        if ys[i] == 3:
                            u_i = U_CLEAN_RF + (frac ** 1.15) * np.array([0.58, 22.0, 0.72])
                        elif ys[i] == 2:
                            u_i = U_CLEAN_RF + (max(0.0, frac - 0.25) ** 1.2) * np.array([0.28, 11.0, 0.30])
                        else:
                            u_i = np.array([0.05, 1.5, 0.10])
                    else:
                        u_i = np.array([0.06, 1.8, 0.12]) + 0.08 * np.tanh(1.4 * frac) * np.array([0.08, 2.5, 0.08])
                Xw[t, i] = ext_f48(gen_iq_phys_amp(CLASSES_RF[ys[i]], u_i, wr))
        X_dict[sp["sid"]] = Xw
        y_dict[sp["sid"]] = yw
    return regime_name, specs, X_dict, y_dict


class ProteinMLP2(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.l1 = nn.Linear(d_in, 128)
        self.l2 = nn.Linear(128, 128)
        self.hd = nn.Linear(128, 2)

    def forward(self, x):
        h = F.gelu(self.l1(x))
        h = 0.65 * h + 0.35 * F.gelu(self.l2(h))
        return self.hd(h)


def run_dms_protein_stream_benchmark(
    dms_id: str,
    prefix: str,
    pocket_ranges: list[tuple[int, int]],
    seeds: list[int],
    k_cap: int = 8,
    hi_min_k: int = 4,
    exclude_known_dead_singles: bool = False,
    cliff_surge_delta: float | None = None,
    min_pocket_hits: int = 1,
) -> pd.DataFrame:
    """Real-DMS semi-synthetic drift benchmark with STRICTLY DISJOINT calibration vs confirmation genotypes!"""
    shards = resolve_proteingym_shards()
    dfs = [pd.read_parquet(s, filters=[("DMS_id", "==", dms_id)]) for s in shards]
    df = pd.concat([d for d in dfs if len(d)], ignore_index=True)
    muts = df["mutant"].str.split(":").tolist()
    df["k"] = [len(ms) for ms in muts]
    df = df[df["k"] <= k_cap].reset_index(drop=True)
    muts = df["mutant"].str.split(":").tolist()
    positions = [[int(m[1:-1]) for m in ms] for ms in muts]
    has_pocket = np.array([sum(any(lo <= p <= hi for lo, hi in pocket_ranges) for p in ps_l) >= min_pocket_hits for ps_l in positions], dtype=bool)
    all_subs = sorted({m for ms in muts for m in ms})
    sub_to_id = {m: i for i, m in enumerate(all_subs)}
    X_bin = np.zeros((len(df), len(all_subs)), dtype=np.float32)
    for i, ms in enumerate(muts):
        for m in ms:
            X_bin[i, sub_to_id[m]] = 1.0
    y_bin = df["DMS_score_bin"].to_numpy(dtype=np.int64)
    k_arr = df["k"].to_numpy(dtype=np.int64)

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        low_ix = np.flatnonzero(k_arr <= 2)
        rng.shuffle(low_ix)
        tr_ix = low_ix[:int(0.45 * len(low_ix))]
        va_ix = low_ix[int(0.45 * len(low_ix)):int(0.60 * len(low_ix))]
        rem_mask = np.ones(len(df), dtype=bool)
        rem_mask[tr_ix] = False
        rem_mask[va_ix] = False

        # Strictly disjoint genotype split between calibration streams and confirmation streams!
        rem_indices = np.flatnonzero(rem_mask)
        rng.shuffle(rem_indices)
        half_rem = len(rem_indices) // 2
        cal_geno_mask = np.zeros(len(df), dtype=bool)
        cnf_geno_mask = np.zeros(len(df), dtype=bool)
        cal_geno_mask[rem_indices[:half_rem]] = True
        cnf_geno_mask[rem_indices[half_rem:]] = True

        torch.manual_seed(seed)
        net = ProteinMLP2(X_bin.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-4)
        Xt = torch.from_numpy(X_bin[tr_ix]); yt = torch.from_numpy(y_bin[tr_ix])
        net.train()
        for _ in range(24):
            perm = torch.randperm(len(Xt))
            for s_i in range(0, len(Xt), 256):
                b = perm[s_i:s_i + 256]
                opt.zero_grad(); F.cross_entropy(net(Xt[b]), yt[b], label_smoothing=0.14).backward(); opt.step()
        net.eval()

        with torch.no_grad():
            logits_all = net(torch.from_numpy(X_bin)).numpy().astype(np.float64)
        ex_va = np.exp(logits_all[va_ix] - logits_all[va_ix].max(axis=1, keepdims=True))
        P_src = ex_va / ex_va.sum(axis=1, keepdims=True)
        err_src = (P_src.argmax(-1) != y_bin[va_ix]).astype(np.float64)
        err_src_rate = float(np.mean(err_src))
        t_atc_ne = float(np.quantile(neg_entropy(P_src), np.clip(err_src_rate, 0.0, 1.0)))
        mean_mc_src = float(np.mean(max_conf(P_src)))
        am_faith = AmoukouFDPAdaptationDetector(alpha_fdp=0.25).fit_source(P_src, err_src, delta_tol=0.06)
        am_adapt = AmoukouInspiredAdaptationDetector(q_fdr=0.25).fit_source(P_src, err_src, delta_tol=0.06)

        if exclude_known_dead_singles:
            dead_s = {muts[i][0] for i in tr_ix if k_arr[i] == 1 and y_bin[i] == 0}
            cand_ok = np.array([not any(m in dead_s for m in ms) for ms in muts], dtype=bool)
        else:
            cand_ok = np.ones(len(df), dtype=bool)

        pools = {}
        for sp_nm, g_mask in (("cal", cal_geno_mask), ("conf", cnf_geno_mask)):
            pools[sp_nm] = {
                "clean": np.flatnonzero(g_mask & (k_arr <= 2)),
                "mid": np.flatnonzero(g_mask & (k_arr >= 3) & (k_arr < hi_min_k) & cand_ok) if hi_min_k > 3 else np.flatnonzero(g_mask & (k_arr == 3)),
                "hi_all": np.flatnonzero(g_mask & (k_arr >= hi_min_k) & cand_ok),
                "hi_pkt": np.flatnonzero(g_mask & (k_arr >= hi_min_k) & cand_ok & has_pocket),
            }
            if len(pools[sp_nm]["mid"]) < 100:
                pools[sp_nm]["mid"] = np.flatnonzero(g_mask & (k_arr == 3))
            if len(pools[sp_nm]["hi_pkt"]) < 220:
                pools[sp_nm]["hi_pkt"] = pools[sp_nm]["hi_all"]

        for reg_nm in (f"{prefix}_Uniform_Shear_LowJitter", f"{prefix}_PocketSelective_Plus_AssayGainJitter"):
            r_reg = np.random.default_rng(seed * 97 + (1 if "Uniform" in reg_nm else 2))
            cal_paths, cnf_paths, cal_Ps = [], [], []
            m_list = [
                "1Scalar_Stratified_OT_PHCM",
                "1Scalar_Unstratified_OT_PHCM",
                "1Scalar_ClassStrat_ScaleNorm_Q15Drop",
                "1Scalar_ScaleNorm_Q10Drop",
                "1Scalar_L3_Q10Drop",
                "ATC_NE_Direct",
                "DoC_Direct",
                "Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation",
                "Amoukou_Inspired_BH_Betting_Adaptation",
                "Unlabeled_ProxyLoss_ONS_Adaptation",
                "Labeled_Online_ONS_15pct_Query",
            ]
            scores = {m: {} for m in m_list}
            T_W, N_W = 10, 240

            for sp_nm, n_p in (("cal", 12), ("conf", 20)):
                pl = pools[sp_nm]
                for idx in range(n_p):
                    for kind in ("cliff", "ctrl"):
                        pid = f"{reg_nm}_{sp_nm}_{kind}_{idx}"
                        rate = float(r_reg.uniform(0.90, 1.15))
                        ph_j = float(r_reg.uniform(0, 2 * np.pi))
                        Ps = np.empty((T_W, N_W, 2), dtype=np.float64)
                        rk = np.empty(T_W, dtype=np.float64)
                        queried_err = np.zeros(T_W, dtype=np.float64)

                        for t in range(T_W):
                            frac = min(1.0, (t / float(T_W - 1)) * rate)
                            if kind == "cliff":
                                n_hi = int(round(N_W * (0.04 + 0.72 * (frac ** 1.25))))
                                n_mid = int(round(N_W * 0.16 * np.sin(np.pi * frac)))
                                n_cl = max(0, N_W - n_hi - n_mid)
                                src_hi = pl["hi_all"] if "Uniform" in reg_nm else pl["hi_pkt"]
                                sel = np.r_[
                                    r_reg.choice(src_hi, size=n_hi, replace=len(src_hi) < n_hi),
                                    r_reg.choice(pl["mid"], size=n_mid, replace=len(pl["mid"]) < n_mid),
                                    r_reg.choice(pl["clean"], size=n_cl, replace=len(pl["clean"]) < n_cl),
                                ]
                            else:
                                n_mid = int(round(N_W * 0.16 * np.tanh(1.4 * frac)))
                                sel = np.r_[
                                    r_reg.choice(pl["mid"], size=n_mid, replace=len(pl["mid"]) < n_mid),
                                    r_reg.choice(pl["clean"], size=N_W - n_mid, replace=len(pl["clean"]) < (N_W - n_mid)),
                                ]

                            lg = logits_all[sel].copy() / 1.35
                            if "AssayGainJitter" in reg_nm and t >= 1:
                                p_tmp = np.exp(lg - lg.max(1, keepdims=True))
                                p_tmp /= p_tmp.sum(1, keepdims=True)
                                m_tmp = sbt.top2_margin(p_tmp)
                                temp_t = np.exp(0.34 * np.sin(2.1 * t + ph_j))
                                lg[m_tmp >= 0.42] = lg[m_tmp >= 0.42] / max(temp_t, 0.48)

                            ex = np.exp(lg - lg.max(axis=1, keepdims=True))
                            Pt = ex / ex.sum(axis=1, keepdims=True)
                            Ps[t] = Pt
                            err_vec_t = (Pt.argmax(-1) != y_bin[sel]).astype(np.float64)
                            rk[t] = float(np.mean(err_vec_t))
                            q_ix = r_reg.choice(N_W, size=36, replace=False)
                            queried_err[t] = float(np.mean(err_vec_t[q_ix]))

                        ev_thr = (err_src_rate + cliff_surge_delta) if (cliff_surge_delta is not None) else max(0.22, err_src_rate + 0.12)
                        ev_hold = ev_thr - 0.025 if (cliff_surge_delta is not None) else (ev_thr - 0.03)
                        ev_idx = next((ti for ti in range(1, T_W) if rk[ti] >= ev_thr and all(v >= ev_hold for v in rk[ti:])), None)
                        p_obj = {"id": pid, "event": ev_idx, "risk": rk}
                        if sp_nm == "cal":
                            cal_paths.append(p_obj); cal_Ps.append(Ps)
                        else:
                            cnf_paths.append(p_obj)

                        m1d_p = [sbt.top2_margin(Ps[t]) for t in range(T_W)]
                        scores["1Scalar_Stratified_OT_PHCM"][pid] = np.r_[0.0, [sbt.class_stratified_monge_ot_phcm(Ps[t - 1], Ps[t], num_quantiles=32, horizon=3.0, delta=0.32) for t in range(1, T_W)]]
                        scores["1Scalar_Unstratified_OT_PHCM"][pid] = np.r_[0.0, [sbt.monge_1d_ot_step(m1d_p[t - 1], m1d_p[t], num_quantiles=32, horizon=3.0, delta=0.32).phcm_ot for t in range(1, T_W)]]
                        scores["1Scalar_ClassStrat_ScaleNorm_Q15Drop"][pid] = np.r_[0.0, [sbt.class_stratified_tail_quantile_drop(Ps[t - 1], Ps[t], q=0.15, horizon=3.0, scale_normalize=True) for t in range(1, T_W)]]
                        scores["1Scalar_ScaleNorm_Q10Drop"][pid] = np.r_[0.0, [sbt.global_scale_normalized_tail_drop(m1d_p[t - 1], m1d_p[t], q=0.10, horizon=3.0) for t in range(1, T_W)]]
                        scores["1Scalar_L3_Q10Drop"][pid] = np.r_[0.0, [-(float(np.quantile(m1d_p[t], 0.10)) - float(np.quantile(m1d_p[t - 1], 0.10))) for t in range(1, T_W)]]
                        scores["ATC_NE_Direct"][pid] = np.array([float(np.mean(neg_entropy(Ps[t]) < t_atc_ne)) for t in range(T_W)])
                        doc_seq = np.clip(err_src_rate + (mean_mc_src - np.array([float(np.mean(max_conf(Ps[t]))) for t in range(T_W)])), 0.0, 1.0)
                        scores["DoC_Direct"][pid] = doc_seq
                        scores["Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation"][pid] = am_faith.sequential_log_eprocess(Ps)
                        scores["Amoukou_Inspired_BH_Betting_Adaptation"][pid] = am_adapt.sequential_log_eprocess(Ps)
                        scores["Unlabeled_ProxyLoss_ONS_Adaptation"][pid] = ons_betting_log_wealth_unreset(doc_seq, risk_bound_beta=err_src_rate + 0.08)
                        scores["Labeled_Online_ONS_15pct_Query"][pid] = ons_betting_log_wealth_unreset(queried_err, risk_bound_beta=err_src_rate + 0.08)

            gi, gs, gc, ib, pred_reg = compute_cal_regime_diagnostics(cal_Ps, delta=0.32)
            for m_nm in m_list:
                th = choose_threshold_exact(cal_paths, {p["id"]: scores[m_nm][p["id"]] for p in cal_paths}, budget=0.10)
                oc = eval_outcomes(cnf_paths, {p["id"]: scores[m_nm][p["id"]] for p in cnf_paths}, th)
                rows.append({
                    "benchmark": reg_nm,
                    "seed": seed,
                    "disjoint_cal_conf_genotypes": True,
                    "pre_gamma_int": round(gi, 4),
                    "pre_gamma_strat": round(gs, 4),
                    "pre_composite_idx": round(gc, 4),
                    "pre_in_band_frac": round(ib, 4),
                    "pre_predicted_regime": pred_reg,
                    "monitor": m_nm,
                    "is_label_free_deploy": m_nm != "Labeled_Online_ONS_15pct_Query",
                    "timely_rate": oc["timely_rate"],
                    "fa_rate": oc["false_alarm_rate"],
                    "youden_J": oc["timely_rate"] - oc["false_alarm_rate"],
                    "mean_lead": oc["mean_lead"],
                })
    return pd.DataFrame(rows)


def run_rf_development_streams(write_outputs: bool = False):
    """Execute the unchanged RF block of the development protocol in isolation."""
    # 2. Physical TorchSig RF 3-Regime Forecasting & Warning
    t2 = time.time()
    rng_sub = np.random.default_rng(20260309)
    y_tr_sub = np.repeat(np.arange(4), 260); rng_sub.shuffle(y_tr_sub)
    X_tr_sub = np.array([ext_f48(gen_iq_phys_amp(CLASSES_RF[c], U_CLEAN_RF + rng_sub.uniform(-0.02, 0.03, 3) * np.array([1.0, 20.0, 1.0]), rng_sub)) for c in y_tr_sub], dtype=np.float32)
    mu_s = X_tr_sub.mean(0, keepdims=True); sd_s = X_tr_sub.std(0, keepdims=True) + 1e-5

    rng_src_val = np.random.default_rng(20260499)
    y_val_src = np.repeat(np.arange(4), 150); rng_src_val.shuffle(y_val_src)
    X_val_src = np.array([ext_f48(gen_iq_phys_amp(CLASSES_RF[c], U_CLEAN_RF + rng_src_val.uniform(0.00, 0.14, 3) * np.array([1.0, 22.0, 1.0]), rng_src_val)) for c in y_val_src], dtype=np.float32)

    with mp.get_context("fork").Pool(3) as pool:
        rf_synthed = pool.map(_synth_rf_regime, ["Homogeneous_Drift", "Subpopulation_Shear", "Selective_16QAM_PA_Plus_AGC_Jitter"])

    rf_forecast_rows, rf_warn_rows = [], []
    for regime_name, specs, X_dict, y_dict in rf_synthed:
        for sd_h in [2301, 2302, 2303, 2304, 2305]:
            torch.manual_seed(sd_h)
            net_h = FastMLP48()
            opt_h = torch.optim.AdamW(net_h.parameters(), lr=4e-3, weight_decay=3e-4)
            Xt_h = torch.from_numpy((X_tr_sub - mu_s) / sd_s); yt_h = torch.from_numpy(y_tr_sub)
            net_h.train()
            for _ in range(30):
                opt_h.zero_grad(); F.cross_entropy(net_h(Xt_h), yt_h, label_smoothing=0.18).backward(); opt_h.step()
            net_h.eval()

            with torch.no_grad():
                P_src = F.softmax(net_h(torch.from_numpy((X_val_src - mu_s) / sd_s)), -1).numpy()
            err_src_vec = (P_src.argmax(-1) != y_val_src).astype(np.float64)
            err_src_rate = float(np.mean(err_src_vec))
            t_atc_ne = float(np.quantile(neg_entropy(P_src), np.clip(err_src_rate, 0.0, 1.0)))
            t_atc_mc = float(np.quantile(max_conf(P_src), np.clip(err_src_rate, 0.0, 1.0)))
            mean_mc_src = float(np.mean(max_conf(P_src)))
            am_faith = AmoukouFDPAdaptationDetector(alpha_fdp=0.25).fit_source(P_src, err_src_vec, delta_tol=0.07)
            am_adapt = AmoukouInspiredAdaptationDetector(q_fdr=0.25).fit_source(P_src, err_src_vec, delta_tol=0.07)

            cal_recs, cnf_recs = [], []
            warn_cal_paths, warn_cnf_paths, cal_Ps_rf = [], [], []
            warn_names = [
                "Scalar_1Ch_OT_PHCM",
                "Scalar_1Ch_Unstratified_OT_PHCM",
                "Scalar_1Ch_ClassStrat_ScaleNorm_Q15Drop",
                "Scalar_1Ch_ScaleNorm_Q10Drop",
                "Scalar_1Ch_L3_Q10Drop",
                "ATC_NE_Direct",
                "ATC_MC_Direct",
                "DoC_Direct",
                "Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation",
                "Amoukou_Inspired_BH_Betting_Adaptation",
                "Unlabeled_ProxyLoss_ONS_Adaptation",
                "Labeled_Online_ONS_15pct_Query",
            ]
            warn_scores = {k: {} for k in warn_names}
            r_lbl = np.random.default_rng(sd_h * 31 + len(regime_name))

            for sp in specs:
                Xn = (X_dict[sp["sid"]] - mu_s[None, :, :]) / sd_s[None, :, :]
                yw = y_dict[sp["sid"]]
                Ps = np.empty((12, 160, 4), dtype=np.float64)
                with torch.no_grad():
                    for t in range(12):
                        logits_t = net_h(torch.from_numpy(Xn[t].astype(np.float32))).numpy().astype(np.float64)
                        if regime_name == "Selective_16QAM_PA_Plus_AGC_Jitter" and t >= 1:
                            temp_t = np.exp(0.38 * np.sin(1.85 * t + sp["phase"]))
                            logits_t = logits_t / max(temp_t, 0.45)
                        ex = np.exp(logits_t - logits_t.max(axis=1, keepdims=True))
                        Ps[t] = ex / ex.sum(axis=1, keepdims=True)

                rk = np.array([float(np.mean(Ps[t].argmax(-1) != yw[t])) for t in range(12)])
                ev_thr = 0.18 if regime_name == "Selective_16QAM_PA_Plus_AGC_Jitter" else 0.25
                ev_hold = 0.15 if regime_name == "Selective_16QAM_PA_Plus_AGC_Jitter" else 0.22
                ev_idx = next((idx for idx in range(1, 12) if rk[idx] >= ev_thr and all(v >= ev_hold for v in rk[idx:])), None)
                p_obj = {"id": f"{sd_h}_{sp['sid']}", "event": ev_idx, "risk": rk}
                if sp["split"] == "cal":
                    warn_cal_paths.append(p_obj); cal_Ps_rf.append(Ps)
                else:
                    warn_cnf_paths.append(p_obj)

                atc_ne_seq = np.array([float(np.mean(neg_entropy(Ps[t]) < t_atc_ne)) for t in range(12)])
                atc_mc_seq = np.array([float(np.mean(max_conf(Ps[t]) < t_atc_mc)) for t in range(12)])
                doc_seq = np.clip(err_src_rate + (mean_mc_src - np.array([float(np.mean(max_conf(Ps[t]))) for t in range(12)])), 0.0, 1.0)
                am_faith_batch_seq = np.array([am_faith.batch_risk_shift_estimate(Ps[t]) for t in range(12)])
                am_adapt_inst_seq = np.array([float(np.mean(am_adapt.score_instances(Ps[t]))) for t in range(12)])
                queried_seq = np.array([
                    float(np.mean((Ps[t].argmax(-1) != yw[t])[r_lbl.choice(160, size=24, replace=False)]))
                    for t in range(12)
                ])
                m1d_rf = [sbt.top2_margin(Ps[t]) for t in range(12)]
                phcm_seq = np.r_[0.0, [sbt.class_stratified_monge_ot_phcm(Ps[t - 1], Ps[t], num_quantiles=48, horizon=3.0, delta=0.30) for t in range(1, 12)]]
                unstrat_seq = np.r_[0.0, [sbt.monge_1d_ot_step(m1d_rf[t - 1], m1d_rf[t], num_quantiles=48, horizon=3.0, delta=0.30).phcm_ot for t in range(1, 12)]]
                cs_sn_seq = np.r_[0.0, [sbt.class_stratified_tail_quantile_drop(Ps[t - 1], Ps[t], q=0.15, horizon=3.0, scale_normalize=True) for t in range(1, 12)]]
                gl_sn_seq = np.r_[0.0, [sbt.global_scale_normalized_tail_drop(m1d_rf[t - 1], m1d_rf[t], q=0.10, horizon=3.0) for t in range(1, 12)]]
                q10_drop_seq = np.r_[0.0, [-(float(np.quantile(m1d_rf[t], 0.10)) - float(np.quantile(m1d_rf[t - 1], 0.10))) for t in range(1, 12)]]

                pid = p_obj["id"]
                warn_scores["Scalar_1Ch_OT_PHCM"][pid] = phcm_seq
                warn_scores["Scalar_1Ch_Unstratified_OT_PHCM"][pid] = unstrat_seq
                warn_scores["Scalar_1Ch_ClassStrat_ScaleNorm_Q15Drop"][pid] = cs_sn_seq
                warn_scores["Scalar_1Ch_ScaleNorm_Q10Drop"][pid] = gl_sn_seq
                warn_scores["Scalar_1Ch_L3_Q10Drop"][pid] = q10_drop_seq
                warn_scores["ATC_NE_Direct"][pid] = atc_ne_seq
                warn_scores["ATC_MC_Direct"][pid] = atc_mc_seq
                warn_scores["DoC_Direct"][pid] = doc_seq
                warn_scores["Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation"][pid] = am_faith.sequential_log_eprocess(Ps)
                warn_scores["Amoukou_Inspired_BH_Betting_Adaptation"][pid] = am_adapt.sequential_log_eprocess(Ps)
                warn_scores["Unlabeled_ProxyLoss_ONS_Adaptation"][pid] = ons_betting_log_wealth_unreset(doc_seq, risk_bound_beta=err_src_rate + 0.07)
                warn_scores["Labeled_Online_ONS_15pct_Query"][pid] = ons_betting_log_wealth_unreset(queried_seq, risk_bound_beta=err_src_rate + 0.07)

                dst = cal_recs if sp["split"] == "cal" else cnf_recs
                for t in range(1, 9):
                    Pt, Pp, P0 = Ps[t], Ps[t - 1], Ps[0]
                    mt, mp_m = m1d_rf[t], m1d_rf[t - 1]
                    et, ep = -neg_entropy(Pt), -neg_entropy(Pp)
                    rp_t, rp_p = float(np.mean(1.0 - max_conf(Pt))), float(np.mean(1.0 - max_conf(Pp)))
                    kr_t = sbt.kr_hard_flip_lower_bound(P0, Pt)
                    L1 = np.array([rp_t, float(et.mean()), float(mt.mean()), kr_t])
                    L2 = np.concatenate([L1, np.array([rp_t - rp_p, float(et.mean() - ep.mean()), float(mt.mean() - mp_m.mean())])])
                    qt, qp = np.quantile(mt, [0.10, 0.25, 0.50, 0.75, 0.90]), np.quantile(mp_m, [0.10, 0.25, 0.50, 0.75, 0.90])
                    L3 = np.concatenate([L2, np.array([qt[0], qt[1], qt[2], qt[3] - qt[1], qt[0] - qp[0], qt[1] - qp[1], qt[2] - qp[2], float(np.mean(np.abs(qt - qp)))])])
                    ph_s = phcm_seq[t]
                    _, icm_s = ps.compute_phcm_from_quantiles(qp, qt, horizon=3.0, delta=0.30)
                    nb = float(np.mean((mt > 0.0) & (mt < 0.18)))
                    L4 = np.concatenate([L3, np.array([ph_s, icm_s, nb])])
                    f_dict = {
                        "L1_Static": L1,
                        "L2_Mean_Dynamics": L2,
                        "L3_LowerTail_Quantiles": L3,
                        "L4_Canonical_OT_PHCM": L4,
                        "Scalar_1Ch_OT_PHCM": np.array([ph_s]),
                        "Scalar_1Ch_L3_Q10Drop": np.array([q10_drop_seq[t]]),
                        "ATC_NE_3Lag": np.array([atc_ne_seq[t], atc_ne_seq[t] - atc_ne_seq[0], atc_ne_seq[t] - atc_ne_seq[t - 1]]),
                        "ATC_MC_3Lag": np.array([atc_mc_seq[t], atc_mc_seq[t] - atc_mc_seq[0], atc_mc_seq[t] - atc_mc_seq[t - 1]]),
                        "DoC_MC_3Lag": np.array([doc_seq[t], doc_seq[t] - doc_seq[0], doc_seq[t] - doc_seq[t - 1]]),
                        "Amoukou_FDP_3Lag_Adaptation": np.array([am_faith_batch_seq[t], am_faith_batch_seq[t] - am_faith_batch_seq[0], am_faith_batch_seq[t] - am_faith_batch_seq[t - 1]]),
                        "Amoukou_Inspired_AuxRisk_3Lag": np.array([am_adapt_inst_seq[t], am_adapt_inst_seq[t] - am_adapt_inst_seq[0], am_adapt_inst_seq[t] - am_adapt_inst_seq[t - 1]]),
                    }
                    dst.append((f_dict, float(rk[t + 3] - rk[t])))

            y_ca = np.array([x[1] for x in cal_recs]); y_co = np.array([x[1] for x in cnf_recs])
            for mk in f_dict.keys():
                yh = ridge_fit_predict([x[0][mk] for x in cal_recs], y_ca, [x[0][mk] for x in cnf_recs], alpha=10.0)
                rf_forecast_rows.append({
                    "regime": regime_name,
                    "seed": sd_h,
                    "model": mk,
                    "rmse": float(np.sqrt(np.mean((yh - y_co) ** 2))),
                    "r": float(pearsonr(y_co, yh)[0]),
                })

            gi, gs, gc, ib, pred_reg = compute_cal_regime_diagnostics(cal_Ps_rf, delta=0.30)
            for wk in warn_names:
                th_w = choose_threshold_exact(warn_cal_paths, {p["id"]: warn_scores[wk][p["id"]] for p in warn_cal_paths}, budget=0.10)
                ow = eval_outcomes(warn_cnf_paths, {p["id"]: warn_scores[wk][p["id"]] for p in warn_cnf_paths}, th_w)
                rf_warn_rows.append({
                    "regime": regime_name,
                    "seed": sd_h,
                    "pre_gamma_int": round(gi, 4),
                    "pre_gamma_strat": round(gs, 4),
                    "pre_composite_idx": round(gc, 4),
                    "pre_in_band_frac": round(ib, 4),
                    "pre_predicted_regime": pred_reg,
                    "monitor": wk,
                    "is_label_free_deploy": wk != "Labeled_Online_ONS_15pct_Query",
                    "timely_rate": ow["timely_rate"],
                    "fa_rate": ow["false_alarm_rate"],
                    "youden_J": ow["timely_rate"] - ow["false_alarm_rate"],
                    "mean_lead": ow["mean_lead"],
                })

    df_rf_fc = pd.DataFrame(rf_forecast_rows)
    df_rf_wn = pd.DataFrame(rf_warn_rows)
    if write_outputs:
        df_rf_fc.to_csv(LOCKED_DIR / "stage2_rf_eulerian_forecast.csv", index=False)
        df_rf_wn.to_csv(LOCKED_DIR / "stage2_rf_eulerian_warning.csv", index=False)
    print(f"\n[2/4] Physical TorchSig RF 3-Regime Eulerian Audit completed in {time.time() - t2:.1f}s:")
    print(df_rf_wn.groupby(["regime", "monitor"], sort=False)[["pre_gamma_int", "pre_gamma_strat", "pre_composite_idx", "timely_rate", "fa_rate", "youden_J"]].mean().round(4).to_string())

    return df_rf_fc, df_rf_wn


def main():
    t0_all = time.time()
    print("=== Stage 2A: Frozen Pre-Outcome Regime Rule, 5-Rung Mechanism Ladder & Task-Aligned SOTA ===")

    # 1. Controlled 2x2 + In-Band Cross-Stratum Knockout
    t1 = time.time()
    with mp.get_context("fork").Pool(5) as pool:
        res_2x2 = pool.map(_run_2x2_seed, [3101, 3102, 3103, 3104, 3105])
    df_2x2 = pd.DataFrame([r for sub, _ in res_2x2 for r in sub])
    df_ko = pd.DataFrame([r for _, ko in res_2x2 for r in ko])
    df_2x2.to_csv(LOCKED_DIR / "stage2_controlled_2x2_phcm_vs_tail.csv", index=False)
    df_ko.to_csv(LOCKED_DIR / "stage2_inband_cross_stratum_knockout.csv", index=False)
    print(f"[1/4] Controlled 2x2 + Cross-Stratum Knockout completed in {time.time() - t1:.1f}s:")
    print(df_2x2.groupby(["cell", "monitor"], sort=False)[["pre_gamma_int", "pre_gamma_strat", "pre_composite_idx", "timely_rate", "fa_rate", "youden_J"]].mean().round(4).to_string())
    print("\n[In-Band Cross-Stratum Counter-Drift Knockout (Stratified vs Fixed Unstratified 1D OT)]:")
    print(df_ko.groupby("monitor", sort=False)[["timely_rate", "fa_rate", "youden_J", "mean_lead"]].mean().round(4).to_string())

    run_rf_development_streams(write_outputs=True)

    # 3. Disjoint-Genotype Real-DMS Semi-Synthetic avGFP Streams
    t3 = time.time()
    df_gfp_s = run_dms_protein_stream_benchmark(
        dms_id="GFP_AEQVI_Sarkisyan_2016",
        prefix="avGFP",
        pocket_ranges=[(55, 95), (145, 175)],
        seeds=[31, 37, 41, 43, 47],
    )
    df_gfp_s.to_csv(LOCKED_DIR / "stage2_avgfp_raw_softmax_regime_warning.csv", index=False)
    print(f"\n[3/4] Disjoint-Genotype Real-DMS Semi-Synthetic avGFP Audit completed in {time.time() - t3:.1f}s:")
    print(df_gfp_s.groupby(["benchmark", "monitor"], sort=False)[["pre_gamma_int", "pre_gamma_strat", "pre_composite_idx", "timely_rate", "fa_rate", "youden_J"]].mean().round(4).to_string())

    # 4. Archived-Summary CURE-OR v2 Evaluation (NaN-honest Gamma_int, separate Gamma_arch_q, ScaleNorm Q10 test, expanded Fig 4b)
    t4 = time.time()
    from .._common import load_array_json_gz
    cal_paths_c, conf_paths_c = load_array_json_gz(CURE_CACHE_PATH)

    def reconstruct_margin_cdf_at_threshold(q5: np.ndarray, frac_lt_010: float, thresh: float) -> float:
        pts = [(0.0, 0.0), (0.10, float(np.clip(frac_lt_010, 0.0, 1.0)))]
        for qv, pv in zip(q5, [0.10, 0.25, 0.50, 0.75, 0.90]):
            pts.append((float(np.clip(qv, 0.0, 1.0)), pv))
        pts.append((1.0, 1.0))
        pts.sort(key=lambda z: (z[0], z[1]))
        xs, ys_l = [], []
        for x, y in pts:
            if not xs or x > xs[-1] + 1e-6:
                xs.append(x); ys_l.append(max(y, ys_l[-1] if ys_l else 0.0))
            else:
                ys_l[-1] = max(ys_l[-1], y)
        interp = PchipInterpolator(np.asarray(xs), np.clip(np.maximum.accumulate(np.asarray(ys_l)), 0.0, 1.0))
        return float(np.clip(interp(float(np.clip(thresh, 0.0, 1.0))), 0.0, 1.0))

    def invert_margin_quantile(q5: np.ndarray, frac_lt_010: float, target_prob: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if reconstruct_margin_cdf_at_threshold(q5, frac_lt_010, mid) < target_prob:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    seed_src_err, seed_t_atc, seed_mc_src = {}, {}, {}
    for s in sorted({p["seed"] for p in cal_paths_c}):
        cal_s = [p for p in cal_paths_c if p["seed"] == s]
        err_s = float(np.mean([p["risk"][0] for p in cal_s]))
        q5_s = np.mean([p["flux25"][0, 10:15] for p in cal_s], axis=0)
        f01_s = float(np.mean([p["flux25"][0, 24] for p in cal_s]))
        seed_src_err[s] = err_s
        seed_t_atc[s] = invert_margin_quantile(q5_s, f01_s, err_s)
        seed_mc_src[s] = float(np.mean([np.max(p["moments25"][0, :10]) for p in cal_s]))

    CURE_CACHE = {}
    cure_arch_diags = []
    for p in cal_paths_c:
        q_wins = [np.asarray(p["flux25"][w, 10:15], dtype=np.float64) for w in range(13)]
        cure_arch_diags.append(sbt.compute_precursor_regime_diagnostics(q_wins, delta=0.35, is_precomputed_quantiles=True))

    # Strict honesty: Gamma_int is NaN because all archived quantiles < 0.11 < delta=0.35!
    assert all(math.isnan(d.interior_jitter_ratio) for d in cure_arch_diags)
    cure_gamma_arch_q = float(np.nanmedian([d.archived_quantile_dispersion_ratio for d in cure_arch_diags]))
    cal_max_q90 = float(max(np.max(p["flux25"][:, 14]) for p in cal_paths_c))
    cnf_max_q90 = float(max(np.max(p["flux25"][:, 14]) for p in conf_paths_c))

    for p in cal_paths_c + conf_paths_c:
        fl, mo = p["flux25"], p["moments25"]
        t_atc = seed_t_atc[p["seed"]]
        err0 = seed_src_err[p["seed"]]
        mc0 = seed_mc_src[p["seed"]]
        r_atc_arr = np.array([reconstruct_margin_cdf_at_threshold(fl[w, 10:15], float(fl[w, 24]), t_atc) for w in range(13)])
        r_doc_arr = np.clip(err0 + (mc0 - np.array([float(np.max(mo[w, :10])) for w in range(13)])), 0.0, 1.0)
        am_arch_logw = np.zeros(13, dtype=np.float64)
        cur_w, diffs_w = 0.0, []
        r0_c = min(0.90, err0 + 0.06)
        for w in range(1, 13):
            zw = 0.5 * r_atc_arr[w] + 0.5 * float(fl[w, 24]) - r0_c
            mu_p = max(0.0, float(np.mean(diffs_w))) if diffs_w else 0.02
            vr_p = float((0.02 + np.sum((np.asarray(diffs_w) - np.mean(diffs_w)) ** 2)) / (len(diffs_w) + 1.0)) if diffs_w else 0.03
            lam_w = float(np.clip(mu_p / max(vr_p + mu_p * (1.0 - r0_c), 1e-4), 0.0, 0.75))
            cur_w += float(np.log(max(1.0 + lam_w * zw, 1e-6)))
            am_arch_logw[w] = cur_w
            diffs_w.append(zw)
        ons_arch_logw = ons_betting_log_wealth_unreset(r_doc_arr, risk_bound_beta=r0_c)

        for t in range(13):
            tm1, tm2 = max(0, t - 1), max(0, t - 2)
            dt2 = float(max(t - tm2, 1))
            rp_t = 1.0 - float(np.max(mo[t, :10]))
            rp_tm1 = 1.0 - float(np.max(mo[tm1, :10]))
            rp_tm2 = 1.0 - float(np.max(mo[tm2, :10]))
            ent_m_t, ent_v_t, mar_m_t, mar_v_t, nrm_t = [float(x) for x in mo[t, 20:25]]
            soft_tv_t = 0.5 * float(np.sum(np.abs(mo[t, :10] - mo[0, :10])))
            soft_tv_tm1 = 0.5 * float(np.sum(np.abs(mo[tm1, :10] - mo[0, :10])))
            soft_tv_tm2 = 0.5 * float(np.sum(np.abs(mo[tm2, :10] - mo[0, :10])))

            L1 = np.array([rp_t, ent_m_t, ent_v_t, mar_m_t, mar_v_t, soft_tv_t, nrm_t])
            L2 = np.concatenate([L1, np.array([
                rp_t - rp_tm1, (rp_t - rp_tm2) / dt2,
                ent_m_t - float(mo[tm1, 20]), (ent_m_t - float(mo[tm2, 20])) / dt2,
                mar_m_t - float(mo[tm1, 22]), (mar_m_t - float(mo[tm2, 22])) / dt2,
                soft_tv_t - soft_tv_tm1, (soft_tv_t - soft_tv_tm2) / dt2,
            ])])
            Qt, Qp = np.asarray(fl[t, 10:15], float), np.asarray(fl[tm1, 10:15], float)
            L3 = np.concatenate([L2, np.array([Qt[0], Qt[2], Qt[4], Qt[3] - Qt[1], Qt[0] - Qp[0], Qt[2] - Qp[2], float(np.mean(np.abs(Qt - Qp)))])])
            phcm_h5_d35, icm_h5_d35 = ps.compute_phcm_from_quantiles(Qp, Qt, horizon=5.0, delta=0.35)
            phcm_h3_d25, _ = ps.compute_phcm_from_quantiles(Qp, Qt, horizon=3.0, delta=0.25)
            near_b_t = float(fl[t, 24])
            L4 = np.concatenate([L3, np.array([phcm_h5_d35, phcm_h3_d25, icm_h5_d35, near_b_t])])
            sc_norm_q10 = float((-5.0 * (Qt[0] - Qp[0])) / max(float(Qt[0]), 1e-4))
            CURE_CACHE[(p["id"], t)] = {
                "L1": L1,
                "L2": L2,
                "L3": L3,
                "L4": L4,
                "Tail4_L3": np.array([Qt[0], Qt[1], Qt[0] - Qp[0], Qt[1] - Qp[1]]),
                "PHCM4_L4": np.array([phcm_h5_d35, phcm_h3_d25, icm_h5_d35, near_b_t]),
                "Scalar_PHCM_d35": phcm_h5_d35,
                "Scalar_ScaleNorm_Q10Drop": sc_norm_q10,
                "Scalar_L3_Q10Drop": -(Qt[0] - Qp[0]),
                "Archived_ATC_Summary": r_atc_arr[t],
                "Archived_DoC_Summary": r_doc_arr[t],
                "Archived_ATC_3Lag": np.array([r_atc_arr[t], r_atc_arr[t] - r_atc_arr[0], r_atc_arr[t] - r_atc_arr[tm1]]),
                "Archived_DoC_3Lag": np.array([r_doc_arr[t], r_doc_arr[t] - r_doc_arr[0], r_doc_arr[t] - r_doc_arr[tm1]]),
                "Archived_Amoukou_Summary_eProcess": am_arch_logw[t],
                "Archived_ProxyLoss_ONS_Summary": ons_arch_logw[t],
            }

    def build_Xy_cure(paths_l: list[dict], key: str):
        Xs, ys = [], []
        for p in paths_l:
            ev = p["event"]
            last = (ev - 1) if ev is not None else 12
            yv = 1.0 if ev is not None else 0.0
            for t in range(1, last + 1):
                Xs.append(CURE_CACHE[(p["id"], t)][key])
                ys.append(yv)
        return np.asarray(Xs), np.asarray(ys)

    cure_rows = []
    cure_outcomes = {}

    scalar_specs = [
        ("1Scalar_OT_PHCM (H=5, delta=0.35)", "SingleThreshold_0RegWeight", "Scalar_PHCM_d35"),
        ("1Scalar_ScaleNorm_Q10Drop (-5*dQ10/Q10)", "SingleThreshold_0RegWeight", "Scalar_ScaleNorm_Q10Drop"),
        ("1Scalar_L3_Q10Drop (-Delta Q10)", "SingleThreshold_0RegWeight", "Scalar_L3_Q10Drop"),
        ("Archived_ATC_Quantile_Monitor (Garg et al. 2022 summary)", "Archived_Summary_Baseline", "Archived_ATC_Summary"),
        ("Archived_DoC_MeanConf_Monitor (Guillory et al. 2021 summary)", "Archived_Summary_Baseline", "Archived_DoC_Summary"),
        ("Archived_WindowSummary_EB_eProcess (Amoukou-inspired summary)", "Archived_Summary_Baseline", "Archived_Amoukou_Summary_eProcess"),
        ("Archived_Unlabeled_ProxyLoss_ONS (adapted from Timans et al. 2025)", "Archived_Summary_Baseline", "Archived_ProxyLoss_ONS_Summary"),
    ]
    for disp_nm, cat_nm, key_nm in scalar_specs:
        sc_cal = {p["id"]: np.r_[0.0, [float(CURE_CACHE[(p["id"], t)][key_nm]) for t in range(1, 13)]] for p in cal_paths_c}
        sc_cnf = {p["id"]: np.r_[0.0, [float(CURE_CACHE[(p["id"], t)][key_nm]) for t in range(1, 13)]] for p in conf_paths_c}
        th = choose_threshold_exact(cal_paths_c, sc_cal, budget=0.075)
        o_cal = eval_outcomes(cal_paths_c, sc_cal, th)
        o_cnf = eval_outcomes(conf_paths_c, sc_cnf, th)
        cure_outcomes[key_nm] = o_cnf
        cure_rows.append({
            "method": disp_nm,
            "category": cat_nm,
            "representation_level": "archived_window_5quantiles_and_class_means",
            "n_channels": 1,
            "cal_hits": f"{o_cal['timely_hits']}/{o_cal['n_cliffs']}",
            "cal_fa": f"{o_cal['false_alarms']}/{o_cal['n_controls']}",
            "conf_hits": o_cnf["timely_hits"],
            "conf_timely_rate": round(o_cnf["timely_rate"], 4),
            "conf_fa": o_cnf["false_alarms"],
            "conf_fa_rate": round(o_cnf["false_alarm_rate"], 4),
            "conf_youden_J": round(o_cnf["timely_rate"] - o_cnf["false_alarm_rate"], 4),
            "conf_median_lead": round(o_cnf["median_lead"], 3),
            "conf_mean_lead": round(o_cnf["mean_lead"], 3),
        })

    lr_specs = [
        ("L1_Static_Marginals (7 ch)", "Nested_Ablation_C0.03", "L1", 0.03),
        ("L2_Mean_Dynamics (15 ch)", "Nested_Ablation_C0.03", "L2", 0.03),
        ("L3_LowerTail_Quantiles (22 ch)", "Nested_Ablation_C0.03", "L3", 0.03),
        ("L4_Canonical_OT_PHCM (26 ch)", "Nested_Ablation_C0.03", "L4", 0.03),
        ("4Ch_Tail_Quantiles_Only (C=0.10)", "Matched_4Ch_HeadToHead", "Tail4_L3", 0.10),
        ("4Ch_OT_PHCM_Only (C=0.10)", "Matched_4Ch_HeadToHead", "PHCM4_L4", 0.10),
        ("Archived_ATC_3Lag_LR (Garg et al. 2022 summary)", "Archived_Summary_3Lag_LR", "Archived_ATC_3Lag", 0.10),
        ("Archived_DoC_3Lag_LR (Guillory et al. 2021 summary)", "Archived_Summary_3Lag_LR", "Archived_DoC_3Lag", 0.10),
    ]
    for disp_nm, cat_nm, key_nm, c_val in lr_specs:
        Xc, yc = build_Xy_cure(cal_paths_c, key_nm)
        clf = UnclampedBalancedLR(C=c_val).fit(Xc, yc)
        sc_cal = {p["id"]: np.r_[0.0, clf.predict_proba(np.array([CURE_CACHE[(p["id"], t)][key_nm] for t in range(1, 13)]))] for p in cal_paths_c}
        sc_cnf = {p["id"]: np.r_[0.0, clf.predict_proba(np.array([CURE_CACHE[(p["id"], t)][key_nm] for t in range(1, 13)]))] for p in conf_paths_c}
        th = choose_threshold_exact(cal_paths_c, sc_cal, budget=0.075)
        o_cal = eval_outcomes(cal_paths_c, sc_cal, th)
        o_cnf = eval_outcomes(conf_paths_c, sc_cnf, th)
        cure_outcomes[key_nm] = o_cnf
        cure_rows.append({
            "method": disp_nm,
            "category": cat_nm,
            "representation_level": "archived_window_5quantiles_and_class_means",
            "n_channels": int(Xc.shape[1]),
            "cal_hits": f"{o_cal['timely_hits']}/{o_cal['n_cliffs']}",
            "cal_fa": f"{o_cal['false_alarms']}/{o_cal['n_controls']}",
            "conf_hits": o_cnf["timely_hits"],
            "conf_timely_rate": round(o_cnf["timely_rate"], 4),
            "conf_fa": o_cnf["false_alarms"],
            "conf_fa_rate": round(o_cnf["false_alarm_rate"], 4),
            "conf_youden_J": round(o_cnf["timely_rate"] - o_cnf["false_alarm_rate"], 4),
            "conf_median_lead": round(o_cnf["median_lead"], 3),
            "conf_mean_lead": round(o_cnf["mean_lead"], 3),
        })

    df_cure = pd.DataFrame(cure_rows)
    df_cure.to_csv(LOCKED_DIR / "stage2_cure_or_reproducible_ablation_and_sota.csv", index=False)

    mc_rows = []
    for ref_k, cmp_k in [
        ("Scalar_PHCM_d35", "Scalar_L3_Q10Drop"),
        ("Scalar_PHCM_d35", "Scalar_ScaleNorm_Q10Drop"),
        ("Scalar_PHCM_d35", "Archived_ATC_Summary"),
        ("Scalar_PHCM_d35", "Archived_DoC_Summary"),
        ("Scalar_PHCM_d35", "Archived_Amoukou_Summary_eProcess"),
        ("Scalar_PHCM_d35", "Archived_ProxyLoss_ONS_Summary"),
        ("L4", "L1"),
        ("L4", "L2"),
        ("L4", "L3"),
    ]:
        oa, ob = cure_outcomes[ref_k], cure_outcomes[cmp_k]
        mt = exact_mcnemar(oa["timely_vec"], ob["timely_vec"])
        mf = exact_mcnemar(~oa["fa_vec"], ~ob["fa_vec"])
        mc_rows.append({
            "ref": ref_k,
            "comparator": cmp_k,
            "ref_hits_72": oa["timely_hits"],
            "comp_hits_72": ob["timely_hits"],
            "timely_n10": mt["n10"],
            "timely_n01": mt["n01"],
            "timely_mcnemar_p": round(mt["p_mcnemar"], 6),
            "ref_fa_78": oa["false_alarms"],
            "comp_fa_78": ob["false_alarms"],
            "fa_clean_mcnemar_p": round(mf["p_mcnemar"], 6),
        })
    pd.DataFrame(mc_rows).to_csv(LOCKED_DIR / "stage2_cure_or_exact_mcnemar.csv", index=False)

    ev_all = cure_outcomes["L4"]["events"]
    cl_m = ev_all >= 0
    lead_audit = {
        "cure_pre_outcome_gamma_int": None,
        "cure_pre_outcome_gamma_int_note": f"Undefined (max archived Q_0.90 = {max(cal_max_q90, cnf_max_q90):.4f} < delta = 0.35)",
        "cure_archived_quantile_dispersion_ratio_gamma_arch_q": round(cure_gamma_arch_q, 4),
    }
    for name_cmp, k_cmp in [
        ("L4_vs_L2_C0.03", "L2"),
        ("L4_vs_L3_C0.03", "L3"),
        ("Scalar_PHCM_vs_Scalar_Q10Drop", "Scalar_L3_Q10Drop"),
        ("Scalar_PHCM_vs_Scalar_ScaleNorm_Q10Drop", "Scalar_ScaleNorm_Q10Drop"),
    ]:
        ref_k = "Scalar_PHCM_d35" if "Scalar" in name_cmp else "L4"
        o_a, o_b = cure_outcomes[ref_k], cure_outcomes[k_cmp]
        joint = cl_m & (o_a["alarms"] < ev_all) & (o_b["alarms"] < ev_all)
        la, lb = (ev_all - o_a["alarms"])[joint], (ev_all - o_b["alarms"])[joint]
        diff = la - lb
        n_e, n_s, n_l = int(np.sum(diff > 0)), int(np.sum(diff == 0)), int(np.sum(diff < 0))
        p_sgn = float(binomtest(n_e, n_e + n_l, 0.5).pvalue) if (n_e + n_l) > 0 else 1.0
        c_seeds = np.array([p["seed"] for p in conf_paths_c])[joint]
        sd_a = [float(np.mean(la[c_seeds == s])) for s in sorted(set(c_seeds))]
        sd_b = [float(np.mean(lb[c_seeds == s])) for s in sorted(set(c_seeds))]
        t_sd, p_sd = ttest_rel(sd_a, sd_b) if len(sd_a) >= 2 else (0.0, 1.0)
        lead_audit[name_cmp] = {
            "ref_hits": o_a["timely_hits"],
            "comp_hits": o_b["timely_hits"],
            "ref_mean_lead": round(o_a["mean_lead"], 3),
            "comp_mean_lead": round(o_b["mean_lead"], 3),
            "n_joint_cliffs": int(np.sum(joint)),
            "ref_earlier": n_e,
            "tied": n_s,
            "ref_later": n_l,
            "paired_mean_lead_gain": round(float(np.mean(diff)), 4) if len(diff) else 0.0,
            "paired_median_lead_gain": round(float(np.median(diff)), 4) if len(diff) else 0.0,
            "sign_test_p": round(p_sgn, 6),
            "seed_cluster_t": round(float(t_sd), 4),
            "seed_cluster_p": round(float(p_sd), 6),
        }

    with open(LOCKED_DIR / "stage2_cure_or_paired_lead_audit.json", "w", encoding="utf-8") as f:
        json.dump(lead_audit, f, indent=2)

    # Expanded Small-Sample Calibration Curve (Fig. 4b & Supp Table 7) from ONE single locked RNG seed 20260411
    # Now includes `L2` (15 ch) and `Archived_ATC_3Lag` (3 ch) as requested!
    rng_ss = np.random.default_rng(20260411)
    ss_rows = []
    cal_cl_ix = [i for i, p in enumerate(cal_paths_c) if p["event"] is not None]
    cal_ct_ix = [i for i, p in enumerate(cal_paths_c) if p["event"] is None]
    sc_ph_cnf = {p["id"]: np.r_[0.0, [float(CURE_CACHE[(p["id"], t)]["Scalar_PHCM_d35"]) for t in range(1, 13)]] for p in conf_paths_c}
    sc_sn_cnf = {p["id"]: np.r_[0.0, [float(CURE_CACHE[(p["id"], t)]["Scalar_ScaleNorm_Q10Drop"]) for t in range(1, 13)]] for p in conf_paths_c}
    sc_q1_cnf = {p["id"]: np.r_[0.0, [float(CURE_CACHE[(p["id"], t)]["Scalar_L3_Q10Drop"]) for t in range(1, 13)]] for p in conf_paths_c}

    for n_sub in [8, 12, 20, 36, 72, 150]:
        n_reps = 30 if n_sub < 150 else 1
        for rep in range(n_reps):
            if n_sub == 150:
                sub_p = cal_paths_c
            else:
                nc1 = max(2, n_sub // 2); nc0 = max(2, n_sub - nc1)
                sub_p = [cal_paths_c[i] for i in np.r_[rng_ss.choice(cal_cl_ix, size=nc1, replace=False), rng_ss.choice(cal_ct_ix, size=nc0, replace=False)]]

            for m_lbl, key_s, cnf_d in [
                ("1Scalar_OT_PHCM", "Scalar_PHCM_d35", sc_ph_cnf),
                ("1Scalar_ScaleNorm_Q10Drop", "Scalar_ScaleNorm_Q10Drop", sc_sn_cnf),
                ("1Scalar_L3_Q10Drop", "Scalar_L3_Q10Drop", sc_q1_cnf),
            ]:
                sc_sub = {p["id"]: np.r_[0.0, [float(CURE_CACHE[(p["id"], t)][key_s]) for t in range(1, 13)]] for p in sub_p}
                o_s = eval_outcomes(conf_paths_c, cnf_d, choose_threshold_exact(sub_p, sc_sub, budget=0.075))
                ss_rows.append({"n_cal": n_sub, "rep": rep, "model": m_lbl, "youden_J": o_s["timely_rate"] - o_s["false_alarm_rate"], "timely": o_s["timely_rate"], "fa": o_s["false_alarm_rate"]})

            for mk, c_use in [
                ("PHCM4_L4", 0.10),
                ("Tail4_L3", 0.10),
                ("Archived_ATC_3Lag", 0.10),
                ("L2", 0.03),
                ("L3", 0.03),
                ("L4", 0.03),
            ]:
                X_s, y_s = build_Xy_cure(sub_p, mk)
                clf_s = UnclampedBalancedLR(C=c_use).fit(X_s, y_s)
                sc_s = {p["id"]: np.r_[0.0, clf_s.predict_proba(np.array([CURE_CACHE[(p["id"], t)][mk] for t in range(1, 13)]))] for p in sub_p}
                sc_f = {p["id"]: np.r_[0.0, clf_s.predict_proba(np.array([CURE_CACHE[(p["id"], t)][mk] for t in range(1, 13)]))] for p in conf_paths_c}
                o_f = eval_outcomes(conf_paths_c, sc_f, choose_threshold_exact(sub_p, sc_s, budget=0.075))
                ss_rows.append({"n_cal": n_sub, "rep": rep, "model": mk, "youden_J": o_f["timely_rate"] - o_f["false_alarm_rate"], "timely": o_f["timely_rate"], "fa": o_f["false_alarm_rate"]})

    df_ss = pd.DataFrame(ss_rows).groupby(["n_cal", "model"])[["youden_J", "timely", "fa"]].mean().reset_index()
    df_ss.to_csv(LOCKED_DIR / "stage2_cure_or_small_sample_efficiency.csv", index=False)

    print(f"\n[4/4] CURE-OR v2 Archived-Summary Audit completed in {time.time() - t4:.1f}s:")
    print(df_cure.to_string(index=False))
    print("\n[CURE-OR Small-Sample Calibration Efficiency (including L2 & Archived_ATC_3Lag)]:")
    print(df_ss.pivot(index="n_cal", columns="model", values="youden_J").round(4).to_string())
    print(f"\nTotal Stage 2A elapsed: {time.time() - t0_all:.1f}s")



DATA_ROOT = None
CURE_CACHE_PATH = None


def configure(config):
    global LOCKED_DIR, DATA_ROOT, CURE_CACHE_PATH
    LOCKED_DIR = config.output_dir
    DATA_ROOT = config.data_root
    CURE_CACHE_PATH = config.cure_cache
    _initialize_signal_runtime()


def run(config):
    configure(config)
    main()
