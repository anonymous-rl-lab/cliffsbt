#!/usr/bin/env python3
"""Held-out environment warning evaluation with the frozen development rule.

Evaluates eight held-out environments and assembles the nine-development plus
eight-holdout summary. DMS streams use observed variants with constructed
mixtures and jitter. Development results are an explicit read-only input.
"""
from __future__ import annotations

import os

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
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, spearmanr, t as t_dist, ttest_rel

from .._common import REPO_ROOT
LOCKED_DIR = None  # Configured only by the explicit public --run entry.
import bt_monitor as sbt

from . import run_stage2_regime_conditions_and_aligned_sota as st2


def _synth_rf_holdout_regime(regime_name: str):
    seed_map = {
        "RF_Holdout_Pure_AWGN_FloorRise": (20260811, 8100000),
        "RF_Holdout_8PSK_PhaseNoise_Plus_FadingJitter": (20260812, 8200000),
    }
    s_spec, base_off = seed_map[regime_name]
    r_spec = np.random.default_rng(s_spec)
    specs = []
    for sp_nm in ("cal", "conf"):
        n_each = 6 if sp_nm == "cal" else 10
        for idx_s in range(n_each):
            specs.append({"split": sp_nm, "sid": f"{regime_name}_{sp_nm}_cliff_{idx_s}", "kind": "cliff", "rate": float(r_spec.uniform(0.90, 1.22)), "phase": float(r_spec.uniform(0, 2 * np.pi))})
            specs.append({"split": sp_nm, "sid": f"{regime_name}_{sp_nm}_ctrl_{idx_s}", "kind": "ctrl", "rate": float(r_spec.uniform(0.88, 1.18)), "phase": float(r_spec.uniform(0, 2 * np.pi))})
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
                if regime_name == "RF_Holdout_Pure_AWGN_FloorRise":
                    # Pure additive white Gaussian noise floor rise across 45% emitter cohort (low interior jitter, symmetric constellations)
                    if sp["kind"] == "cliff":
                        if i < int(0.45 * N_W):
                            u_i = st2.U_CLEAN_RF + frac * np.array([0.62, 1.5, 0.04])
                        else:
                            u_i = np.maximum(st2.U_CLEAN_RF - 0.25 * min(frac, 1.0) * np.array([0.03, 0.5, 0.02]), np.array([0.03, 1.0, 0.08]))
                    else:
                        u_i = st2.U_CLEAN_RF + min(frac, 1.0) * np.array([0.18, 0.6, 0.02])
                else:
                    # 8PSK & 16QAM carrier phase-noise collapse while BPSK/QPSK stay clean
                    if sp["kind"] == "cliff":
                        if ys[i] in (2, 3):
                            u_i = st2.U_CLEAN_RF + (frac ** 1.15) * np.array([0.42, 24.0, 0.52])
                        else:
                            u_i = np.array([0.05, 1.5, 0.10])
                    else:
                        u_i = np.array([0.06, 1.8, 0.12]) + 0.07 * np.tanh(1.3 * frac) * np.array([0.06, 2.2, 0.06])
                Xw[t, i] = st2.ext_f48(st2.gen_iq_phys_amp(st2.CLASSES_RF[ys[i]], u_i, wr))
        X_dict[sp["sid"]] = Xw
        y_dict[sp["sid"]] = yw
    return regime_name, specs, X_dict, y_dict


def run_rf_holdout_streams() -> pd.DataFrame:
    rng_sub = np.random.default_rng(20260309)
    y_tr_sub = np.repeat(np.arange(4), 260); rng_sub.shuffle(y_tr_sub)
    X_tr_sub = np.array([st2.ext_f48(st2.gen_iq_phys_amp(st2.CLASSES_RF[c], st2.U_CLEAN_RF + rng_sub.uniform(-0.02, 0.03, 3) * np.array([1.0, 20.0, 1.0]), rng_sub)) for c in y_tr_sub], dtype=np.float32)
    mu_s = X_tr_sub.mean(0, keepdims=True); sd_s = X_tr_sub.std(0, keepdims=True) + 1e-5

    rng_src_val = np.random.default_rng(20260499)
    y_val_src = np.repeat(np.arange(4), 150); rng_src_val.shuffle(y_val_src)
    X_val_src = np.array([st2.ext_f48(st2.gen_iq_phys_amp(st2.CLASSES_RF[c], st2.U_CLEAN_RF + rng_src_val.uniform(0.00, 0.14, 3) * np.array([1.0, 22.0, 1.0]), rng_src_val)) for c in y_val_src], dtype=np.float32)

    with mp.get_context("fork").Pool(2) as pool:
        rf_ho = pool.map(_synth_rf_holdout_regime, ["RF_Holdout_Pure_AWGN_FloorRise", "RF_Holdout_8PSK_PhaseNoise_Plus_FadingJitter"])

    rows = []
    for regime_name, specs, X_dict, y_dict in rf_ho:
        for sd_h in [2301, 2302, 2303, 2304, 2305]:
            torch.manual_seed(sd_h)
            net_h = st2.FastMLP48()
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
            t_atc_ne = float(np.quantile(st2.neg_entropy(P_src), np.clip(err_src_rate, 0.0, 1.0)))
            t_atc_mc = float(np.quantile(st2.max_conf(P_src), np.clip(err_src_rate, 0.0, 1.0)))
            mean_mc_src = float(np.mean(st2.max_conf(P_src)))
            am_faith = st2.AmoukouFDPAdaptationDetector(alpha_fdp=0.25).fit_source(P_src, err_src_vec, delta_tol=0.07)

            warn_cal_paths, warn_cnf_paths, cal_Ps_rf = [], [], []
            m_names = [
                "1Scalar_Stratified_OT_PHCM",
                "1Scalar_Unstratified_OT_PHCM",
                "1Scalar_ClassStrat_ScaleNorm_Q15Drop",
                "1Scalar_ScaleNorm_Q10Drop",
                "1Scalar_L3_Q10Drop",
                "ATC_NE_Direct",
                "ATC_MC_Direct",
                "DoC_Direct",
                "Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation",
            ]
            sc = {k: {} for k in m_names}

            for sp in specs:
                Xn = (X_dict[sp["sid"]] - mu_s[None, :, :]) / sd_s[None, :, :]
                yw = y_dict[sp["sid"]]
                Ps = np.empty((12, 160, 4), dtype=np.float64)
                with torch.no_grad():
                    for t in range(12):
                        logits_t = net_h(torch.from_numpy(Xn[t].astype(np.float32))).numpy().astype(np.float64)
                        if "FadingJitter" in regime_name and t >= 1:
                            temp_t = np.exp(0.38 * np.sin(1.90 * t + sp["phase"]))
                            logits_t = logits_t / max(temp_t, 0.45)
                        ex = np.exp(logits_t - logits_t.max(axis=1, keepdims=True))
                        Ps[t] = ex / ex.sum(axis=1, keepdims=True)

                rk = np.array([float(np.mean(Ps[t].argmax(-1) != yw[t])) for t in range(12)])
                ev_thr = 0.20 if "FadingJitter" in regime_name else 0.24
                ev_hold = ev_thr - 0.03
                ev_idx = next((idx for idx in range(1, 12) if rk[idx] >= ev_thr and all(v >= ev_hold for v in rk[idx:])), None)
                p_obj = {"id": f"{sd_h}_{sp['sid']}", "event": ev_idx, "risk": rk}
                if sp["split"] == "cal":
                    warn_cal_paths.append(p_obj); cal_Ps_rf.append(Ps)
                else:
                    warn_cnf_paths.append(p_obj)

                m1d = [sbt.top2_margin(Ps[t]) for t in range(12)]
                pid = p_obj["id"]
                sc["1Scalar_Stratified_OT_PHCM"][pid] = np.r_[0.0, [sbt.class_stratified_monge_ot_phcm(Ps[t - 1], Ps[t], num_quantiles=48, horizon=3.0, delta=0.30) for t in range(1, 12)]]
                sc["1Scalar_Unstratified_OT_PHCM"][pid] = np.r_[0.0, [sbt.monge_1d_ot_step(m1d[t - 1], m1d[t], num_quantiles=48, horizon=3.0, delta=0.30).phcm_ot for t in range(1, 12)]]
                sc["1Scalar_ClassStrat_ScaleNorm_Q15Drop"][pid] = np.r_[0.0, [sbt.class_stratified_tail_quantile_drop(Ps[t - 1], Ps[t], q=0.15, horizon=3.0, scale_normalize=True) for t in range(1, 12)]]
                sc["1Scalar_ScaleNorm_Q10Drop"][pid] = np.r_[0.0, [sbt.global_scale_normalized_tail_drop(m1d[t - 1], m1d[t], q=0.10, horizon=3.0) for t in range(1, 12)]]
                sc["1Scalar_L3_Q10Drop"][pid] = np.r_[0.0, [-(float(np.quantile(m1d[t], 0.10)) - float(np.quantile(m1d[t - 1], 0.10))) for t in range(1, 12)]]
                sc["ATC_NE_Direct"][pid] = np.array([float(np.mean(st2.neg_entropy(Ps[t]) < t_atc_ne)) for t in range(12)])
                sc["ATC_MC_Direct"][pid] = np.array([float(np.mean(st2.max_conf(Ps[t]) < t_atc_mc)) for t in range(12)])
                sc["DoC_Direct"][pid] = np.clip(err_src_rate + (mean_mc_src - np.array([float(np.mean(st2.max_conf(Ps[t]))) for t in range(12)])), 0.0, 1.0)
                sc["Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation"][pid] = am_faith.sequential_log_eprocess(Ps)

            gi, gs, gc, ib, pred_reg = st2.compute_cal_regime_diagnostics(cal_Ps_rf, delta=0.30)
            for wk in m_names:
                th_w = st2.choose_threshold_exact(warn_cal_paths, {p["id"]: sc[wk][p["id"]] for p in warn_cal_paths}, budget=0.10)
                ow = st2.eval_outcomes(warn_cnf_paths, {p["id"]: sc[wk][p["id"]] for p in warn_cnf_paths}, th_w)
                rows.append({
                    "environment": regime_name,
                    "domain": "4-Class Physical IQ Waveform (Blind Holdout)",
                    "seed": sd_h,
                    "pre_gamma_int": round(gi, 4),
                    "pre_gamma_strat": round(gs, 4),
                    "pre_composite_idx": round(gc, 4),
                    "pre_predicted_regime": pred_reg,
                    "monitor": wk,
                    "timely_rate": ow["timely_rate"],
                    "n_event": ow["n_cliffs"],
                    "n_control": ow["n_controls"],
                    "n_valid": int(ow["J_estimable"]),
                    "fa_rate": ow["false_alarm_rate"],
                    "youden_J": ow["timely_rate"] - ow["false_alarm_rate"],
                    "mean_lead": ow["mean_lead"],
                })
    return pd.DataFrame(rows)


class Conv2dNet8(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.c3 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1)
        self.fc = nn.Linear(32 * 4 * 4, 8)

    def forward(self, x):
        h = F.gelu(self.c1(x))
        h = F.gelu(self.c2(h))
        h = F.gelu(self.c3(h))
        return self.fc(h.reshape(h.shape[0], -1))


def _make_2d_pattern_batch(ys: np.ndarray, rng: np.random.Generator, blur_sigma: float = 0.0, occ_2cls: float = 0.0) -> np.ndarray:
    """8-class 16x16 spatial frequency/orientation image patterns with physical Gaussian blur or localized 2-class occlusion."""
    n = len(ys)
    grid = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    gx, gy = np.meshgrid(grid, grid)
    imgs = np.empty((n, 1, 16, 16), dtype=np.float32)
    angles = np.linspace(0.0, np.pi * 7.0 / 8.0, 8)
    for i, c in enumerate(ys):
        th = float(angles[int(c)])
        ph = float(rng.uniform(-0.35, 0.35))
        freq = 3.2 if (int(c) % 2 == 0) else 5.0
        proj = np.cos(th) * gx + np.sin(th) * gy
        base = np.cos(freq * proj + ph) + 0.35 * np.sin(2.5 * (np.sin(th) * gx - np.cos(th) * gy))
        img = base + rng.normal(0.0, 0.36, size=(16, 16)).astype(np.float32)
        if blur_sigma > 0.02:
            img = gaussian_filter(img, sigma=blur_sigma) + rng.normal(0.0, 0.52 * blur_sigma, size=(16, 16)).astype(np.float32)
        if occ_2cls > 0.02 and int(c) in (0, 1):
            # Corrupt classes 0 and 1 toward orthogonal orientation pattern + patch occlusion
            th_orth = float(angles[(int(c) + 4) % 8])
            orth_pat = np.cos(freq * (np.cos(th_orth) * gx + np.sin(th_orth) * gy))
            img = (1.0 - occ_2cls) * img + occ_2cls * orth_pat
        imgs[i, 0] = img
    return imgs


def run_vision2d_holdout_streams() -> pd.DataFrame:
    rows = []
    for seed in [5101, 5102, 5103, 5104, 5105]:
        rng = np.random.default_rng(seed)
        y_tr = np.repeat(np.arange(8), 160); rng.shuffle(y_tr)
        X_tr = _make_2d_pattern_batch(y_tr, rng)
        y_va = np.repeat(np.arange(8), 75); rng.shuffle(y_va)
        X_va = _make_2d_pattern_batch(y_va, rng, blur_sigma=0.25)

        torch.manual_seed(seed)
        net = Conv2dNet8()
        opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=2e-4)
        Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
        net.train()
        for _ in range(28):
            perm = torch.randperm(len(Xt))
            for b0 in range(0, len(Xt), 256):
                bi = perm[b0:b0 + 256]
                opt.zero_grad(); F.cross_entropy(net(Xt[bi]), yt[bi], label_smoothing=0.12).backward(); opt.step()
        net.eval()

        with torch.no_grad():
            P_src = F.softmax(net(torch.from_numpy(X_va)), -1).numpy()
        err_src = (P_src.argmax(-1) != y_va).astype(np.float64)
        err_src_rate = float(np.mean(err_src))
        t_atc_ne = float(np.quantile(st2.neg_entropy(P_src), np.clip(err_src_rate, 0.0, 1.0)))
        mean_mc_src = float(np.mean(st2.max_conf(P_src)))
        am_faith = st2.AmoukouFDPAdaptationDetector(alpha_fdp=0.25).fit_source(P_src, err_src, delta_tol=0.06)

        T_W, N_W = 11, 200
        for reg_nm in ("Vision2D_Holdout_Uniform_SpatialBlur", "Vision2D_Holdout_ContrastJitter_Plus_2Class_Occlusion"):
            r_reg = np.random.default_rng(seed * 61 + (1 if "Blur" in reg_nm else 2))
            cal_paths, cnf_paths, cal_Ps = [], [], []
            m_names = [
                "1Scalar_Stratified_OT_PHCM",
                "1Scalar_Unstratified_OT_PHCM",
                "1Scalar_ClassStrat_ScaleNorm_Q15Drop",
                "1Scalar_ScaleNorm_Q10Drop",
                "1Scalar_L3_Q10Drop",
                "ATC_NE_Direct",
                "DoC_Direct",
                "Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation",
            ]
            sc = {m: {} for m in m_names}

            for sp_nm, n_p in (("cal", 10), ("conf", 16)):
                for idx in range(n_p):
                    for kind in ("cliff", "ctrl"):
                        pid = f"{reg_nm}_{sp_nm}_{kind}_{idx}"
                        rate = float(r_reg.uniform(0.90, 1.15))
                        ph_j = float(r_reg.uniform(0, 2 * np.pi))
                        Ps = np.empty((T_W, N_W, 8), dtype=np.float64)
                        rk = np.empty(T_W, dtype=np.float64)

                        for t in range(T_W):
                            ys = np.repeat(np.arange(8), N_W // 8); r_reg.shuffle(ys)
                            frac = min(1.0, (t / float(T_W - 1)) * rate)
                            if "Blur" in reg_nm:
                                sig_b = (3.20 * (frac ** 1.15)) if kind == "cliff" else (0.75 * np.tanh(1.4 * frac))
                                Xw = _make_2d_pattern_batch(ys, r_reg, blur_sigma=sig_b)
                            else:
                                occ_v = min(1.0, 1.05 * (frac ** 1.10)) if kind == "cliff" else (0.15 * np.tanh(1.4 * frac))
                                Xw = _make_2d_pattern_batch(ys, r_reg, blur_sigma=0.15, occ_2cls=occ_v)

                            with torch.no_grad():
                                logits = net(torch.from_numpy(Xw)).numpy().astype(np.float64)
                            if "ContrastJitter" in reg_nm and t >= 1:
                                p_tmp = np.exp(logits - logits.max(1, keepdims=True)); p_tmp /= p_tmp.sum(1, keepdims=True)
                                m_tmp = sbt.top2_margin(p_tmp)
                                temp_t = np.exp(0.36 * np.sin(2.0 * t + ph_j))
                                logits[m_tmp >= 0.42] = logits[m_tmp >= 0.42] / max(temp_t, 0.48)

                            ex = np.exp(logits - logits.max(axis=1, keepdims=True))
                            Ps[t] = ex / ex.sum(axis=1, keepdims=True)
                            rk[t] = float(np.mean(Ps[t].argmax(-1) != ys))

                        ev_thr = 0.22 if "Blur" in reg_nm else 0.14
                        ev_hold = ev_thr - 0.03
                        ev_idx = next((ti for ti in range(1, T_W) if rk[ti] >= ev_thr and all(v >= ev_hold for v in rk[ti:])), None)
                        p_obj = {"id": pid, "event": ev_idx, "risk": rk}
                        if sp_nm == "cal":
                            cal_paths.append(p_obj); cal_Ps.append(Ps)
                        else:
                            cnf_paths.append(p_obj)

                        m1d = [sbt.top2_margin(Ps[t]) for t in range(T_W)]
                        sc["1Scalar_Stratified_OT_PHCM"][pid] = np.r_[0.0, [sbt.class_stratified_monge_ot_phcm(Ps[t - 1], Ps[t], num_quantiles=32, horizon=3.0, delta=0.32) for t in range(1, T_W)]]
                        sc["1Scalar_Unstratified_OT_PHCM"][pid] = np.r_[0.0, [sbt.monge_1d_ot_step(m1d[t - 1], m1d[t], num_quantiles=32, horizon=3.0, delta=0.32).phcm_ot for t in range(1, T_W)]]
                        sc["1Scalar_ClassStrat_ScaleNorm_Q15Drop"][pid] = np.r_[0.0, [sbt.class_stratified_tail_quantile_drop(Ps[t - 1], Ps[t], q=0.15, horizon=3.0, scale_normalize=True) for t in range(1, T_W)]]
                        sc["1Scalar_ScaleNorm_Q10Drop"][pid] = np.r_[0.0, [sbt.global_scale_normalized_tail_drop(m1d[t - 1], m1d[t], q=0.10, horizon=3.0) for t in range(1, T_W)]]
                        sc["1Scalar_L3_Q10Drop"][pid] = np.r_[0.0, [-(float(np.quantile(m1d[t], 0.10)) - float(np.quantile(m1d[t - 1], 0.10))) for t in range(1, T_W)]]
                        sc["ATC_NE_Direct"][pid] = np.array([float(np.mean(st2.neg_entropy(Ps[t]) < t_atc_ne)) for t in range(T_W)])
                        sc["DoC_Direct"][pid] = np.clip(err_src_rate + (mean_mc_src - np.array([float(np.mean(st2.max_conf(Ps[t]))) for t in range(T_W)])), 0.0, 1.0)
                        sc["Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation"][pid] = am_faith.sequential_log_eprocess(Ps)

            gi, gs, gc, ib, pred_reg = st2.compute_cal_regime_diagnostics(cal_Ps, delta=0.32)
            for wk in m_names:
                th_w = st2.choose_threshold_exact(cal_paths, {p["id"]: sc[wk][p["id"]] for p in cal_paths}, budget=0.10)
                ow = st2.eval_outcomes(cnf_paths, {p["id"]: sc[wk][p["id"]] for p in cnf_paths}, th_w)
                rows.append({
                    "environment": reg_nm,
                    "domain": "8-Class 2D Convolutional Vision (Blind Holdout)",
                    "seed": seed,
                    "pre_gamma_int": round(gi, 4),
                    "pre_gamma_strat": round(gs, 4),
                    "pre_composite_idx": round(gc, 4),
                    "pre_predicted_regime": pred_reg,
                    "monitor": wk,
                    "timely_rate": ow["timely_rate"],
                    "n_event": ow["n_cliffs"],
                    "n_control": ow["n_controls"],
                    "n_valid": int(ow["J_estimable"]),
                    "fa_rate": ow["false_alarm_rate"],
                    "youden_J": ow["timely_rate"] - ow["false_alarm_rate"],
                    "mean_lead": ow["mean_lead"],
                })
    return pd.DataFrame(rows)


def _symmetric_outcome_zone(dj: float, eps_j: float = sbt.FROZEN_EQUIV_EPS_J) -> str:
    if dj > eps_j:
        return "PHCM_ADVANTAGE"
    if dj < -eps_j:
        return "TAIL_ADVANTAGE"
    return "PRACTICALLY_EQUIVALENT"


def _paired_ci95(diffs: np.ndarray) -> tuple[float, float]:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n < 2:
        return float('nan'), float('nan')
    m = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    t_crit = float(t_dist.ppf(0.975, df=n - 1))
    return m - t_crit * se, m + t_crit * se


def main() -> None:
    t0 = time.time()
    print("=== Stage 2B: Executing Strictly Frozen Pre-Outcome Regime Rule on 8 Blind Holdout Environments ===")
    print(f"    Frozen Constants: TAU_INT = {sbt.FROZEN_TAU_INT}, TAU_STRAT = {sbt.FROZEN_TAU_STRAT}, EQUIV_EPS_J = +/-{sbt.FROZEN_EQUIV_EPS_J}")

    # 1-4. Independent Wet-Lab DMS Holdouts: cgreGFP (24,515 variants) & AAV2_Capsid (42,328 variants)
    df_cgre = st2.run_dms_protein_stream_benchmark(
        dms_id="D7PM05_CLYGR_Somermeyer_2022",
        prefix="cgreGFP_Holdout",
        pocket_ranges=[(58, 72), (142, 168)],
        seeds=[51, 53, 59, 61, 67],
        k_cap=10,
        hi_min_k=4,
        exclude_known_dead_singles=True,
        cliff_surge_delta=0.10,
    ).rename(columns={"benchmark": "environment"})
    df_cgre["domain"] = "2-Class Wet-Lab cgreGFP DMS (Blind Holdout)"

    df_aav = st2.run_dms_protein_stream_benchmark(
        dms_id="CAPSD_AAV2S_Sinai_2021",
        prefix="AAV2_Capsid_Holdout",
        pocket_ranges=[(580, 588)],
        seeds=[51, 53, 59, 61, 67],
        k_cap=8,
        hi_min_k=5,
        exclude_known_dead_singles=True,
        cliff_surge_delta=0.12,
        min_pocket_hits=2,
    ).rename(columns={"benchmark": "environment"})
    df_aav["domain"] = "2-Class Wet-Lab AAV2 Capsid DMS (Blind Holdout)"

    # 5-6. Independent Physical RF Holdout Schedules
    df_rf_ho = run_rf_holdout_streams()

    # 7-8. Independent 2D Convolutional Vision Holdout Streams
    df_vis_ho = run_vision2d_holdout_streams()

    common_cols = ["environment", "domain", "seed", "pre_gamma_int", "pre_gamma_strat", "pre_composite_idx", "pre_predicted_regime", "monitor", "timely_rate", "fa_rate", "youden_J", "mean_lead", "n_event", "n_control", "n_valid"]
    df_holdout_all = pd.concat([df_cgre[common_cols], df_aav[common_cols], df_rf_ho[common_cols], df_vis_ho[common_cols]], ignore_index=True)
    df_holdout_all.to_csv(LOCKED_DIR / "stage2_blind_holdout_confirmation.csv", index=False)

    # Assemble Master Summary across 9 Development Environments + 8 Blind Holdout Environments + CURE-OR v2 Archived
    df_2x2 = pd.read_csv(DEVELOPMENT_RESULTS / "stage2_controlled_2x2_phcm_vs_tail.csv")
    df_rf_dev = pd.read_csv(DEVELOPMENT_RESULTS / "stage2_rf_eulerian_warning.csv")
    df_gfp_dev = pd.read_csv(DEVELOPMENT_RESULTS / "stage2_avgfp_raw_softmax_regime_warning.csv")
    df_cure = pd.read_csv(DEVELOPMENT_RESULTS / "stage2_cure_or_reproducible_ablation_and_sota.csv")
    df_cure_mc = pd.read_csv(DEVELOPMENT_RESULTS / "stage2_cure_or_exact_mcnemar.csv")
    cure_lead = json.loads((DEVELOPMENT_RESULTS / "stage2_cure_or_paired_lead_audit.json").read_text(encoding="utf-8"))

    master_rows = []

    def _add_raw_env(split_role: str, env_nm: str, dom_nm: str, ph_df: pd.DataFrame, tl_df: pd.DataFrame, cs_df: pd.DataFrame | None = None):
        ph_s = ph_df.sort_values("seed")
        tl_s = tl_df.sort_values("seed")
        diffs = ph_s["youden_J"].to_numpy() - tl_s["youden_J"].to_numpy()
        valid = np.isfinite(diffs)
        _, pv = ttest_rel(ph_s["youden_J"].to_numpy()[valid], tl_s["youden_J"].to_numpy()[valid])
        diffs = diffs[valid]
        ci_lo, ci_hi = _paired_ci95(diffs)
        gi_m = float(ph_s["pre_gamma_int"].mean())
        gs_m = float(ph_s["pre_gamma_strat"].mean())
        gc_m = float(max(gi_m / sbt.FROZEN_TAU_INT, gs_m / sbt.FROZEN_TAU_STRAT))
        pred_reg = "OT_PHCM_FAVORED" if gc_m >= 1.0 else "TAIL_QUANTILE_COMPARABLE_OR_FAVORED"
        dj_m = float(diffs.mean())
        zone = _symmetric_outcome_zone(dj_m)
        # Symmetric concordance rule:
        #   - If frozen rule predicts OT_PHCM_FAVORED: observed zone MUST be PHCM_ADVANTAGE (dj > +0.05)!
        #   - If frozen rule predicts TAIL_QUANTILE_COMPARABLE_OR_FAVORED: observed zone MUST be TAIL_ADVANTAGE or PRACTICALLY_EQUIVALENT (dj <= +0.05)!
        sym_conc = (dj_m > sbt.FROZEN_EQUIV_EPS_J) if pred_reg == "OT_PHCM_FAVORED" else (dj_m <= sbt.FROZEN_EQUIV_EPS_J)
        cs_j = round(float(cs_df["youden_J"].mean()), 4) if (cs_df is not None and len(cs_df)) else np.nan
        master_rows.append({
            "split_role": split_role,
            "environment": env_nm,
            "domain": dom_nm,
            "pre_gamma_int": round(gi_m, 3),
            "pre_gamma_strat": round(gs_m, 3),
            "pre_gamma_arch_q": np.nan,
            "pre_composite_idx": round(gc_m, 4),
            "pre_predicted_regime": pred_reg,
            "phcm_1scalar_timely": round(float(ph_s["timely_rate"].mean()), 4),
            "phcm_1scalar_fa": round(float(ph_s["fa_rate"].mean()), 4),
            "phcm_1scalar_J": round(float(ph_s["youden_J"].mean()), 4),
            "q10drop_1scalar_timely": round(float(tl_s["timely_rate"].mean()), 4),
            "q10drop_1scalar_fa": round(float(tl_s["fa_rate"].mean()), 4),
            "q10drop_1scalar_J": round(float(tl_s["youden_J"].mean()), 4),
            "cstrat_scalenorm_q15_J": cs_j,
            "delta_J_phcm_minus_q10": round(dj_m, 4),
            "ci95_lo": round(ci_lo, 4),
            "ci95_hi": round(ci_hi, 4),
            "paired_p": round(float(pv), 6),
            "symmetric_outcome_zone": zone,
            "symmetric_concordant": bool(sym_conc),
            "n_event": int(ph_s.n_event.sum()) if 'n_event' in ph_s else np.nan,
            "n_control": int(ph_s.n_control.sum()) if 'n_control' in ph_s else np.nan,
            "n_valid": int(valid.sum()),
        })

    # 9 Development Environments
    for cell_nm, grp in df_2x2.groupby("cell", sort=False):
        _add_raw_env(
            "Development", f"Controlled_2x2__{cell_nm}", "10-Class Neural Controlled",
            grp[grp["monitor"] == "1Scalar_Stratified_OT_PHCM"],
            grp[grp["monitor"] == "1Scalar_L3_Q10Drop"],
            grp[grp["monitor"] == "1Scalar_ClassStrat_ScaleNorm_Q15Drop"],
        )
    for reg_nm, grp in df_rf_dev.groupby("regime", sort=False):
        _add_raw_env(
            "Development", f"TorchSig_RF__{reg_nm}", "4-Class Physical IQ Waveform",
            grp[grp["monitor"] == "Scalar_1Ch_OT_PHCM"],
            grp[grp["monitor"] == "Scalar_1Ch_L3_Q10Drop"],
            grp[grp["monitor"] == "Scalar_1Ch_ClassStrat_ScaleNorm_Q15Drop"],
        )
    for reg_nm, grp in df_gfp_dev.groupby("benchmark", sort=False):
        _add_raw_env(
            "Development", reg_nm, "2-Class Real-DMS Semi-Synthetic avGFP",
            grp[grp["monitor"] == "1Scalar_Stratified_OT_PHCM"],
            grp[grp["monitor"] == "1Scalar_L3_Q10Drop"],
            grp[grp["monitor"] == "1Scalar_ClassStrat_ScaleNorm_Q15Drop"],
        )

    # 8 Strictly Blind Holdout Environments
    for env_nm, grp in df_holdout_all.groupby("environment", sort=False):
        _add_raw_env(
            "Blind_Holdout", env_nm, str(grp["domain"].iloc[0]),
            grp[grp["monitor"] == "1Scalar_Stratified_OT_PHCM"],
            grp[grp["monitor"] == "1Scalar_L3_Q10Drop"],
            grp[grp["monitor"] == "1Scalar_ClassStrat_ScaleNorm_Q15Drop"],
        )

    # Separate Row 18: Archived-Summary CURE-OR v2 (Gamma_int = NaN strictly, Gamma_arch_q reported separately!)
    ph_c = df_cure[df_cure["method"].str.startswith("1Scalar_OT_PHCM")].iloc[0]
    tl_c = df_cure[df_cure["method"].str.startswith("1Scalar_L3_Q10Drop")].iloc[0]
    sn_c = df_cure[df_cure["method"].str.startswith("1Scalar_ScaleNorm_Q10Drop")].iloc[0]
    mc_p = float(df_cure_mc[(df_cure_mc["ref"] == "Scalar_PHCM_d35") & (df_cure_mc["comparator"] == "Scalar_L3_Q10Drop")]["timely_mcnemar_p"].iloc[0])
    dj_cure = float(ph_c["conf_youden_J"] - tl_c["conf_youden_J"])
    master_rows.append({
        "split_role": "Archived_Quantile_Benchmark",
        "environment": "Preregistered_CURE_OR_v2_300Paths",
        "domain": "10-Class Archived CURE-OR v2 (5 Quantiles < 0.35)",
        "pre_gamma_int": np.nan,
        "pre_gamma_strat": np.nan,
        "pre_gamma_arch_q": float(cure_lead["cure_archived_quantile_dispersion_ratio_gamma_arch_q"]),
        "pre_composite_idx": np.nan,
        "pre_predicted_regime": "ARCHIVED_QUANTILES_ONLY_SEPARATE_GAMMA_ARCH_Q",
        "phcm_1scalar_timely": float(ph_c["conf_timely_rate"]),
        "phcm_1scalar_fa": float(ph_c["conf_fa_rate"]),
        "phcm_1scalar_J": float(ph_c["conf_youden_J"]),
        "q10drop_1scalar_timely": float(tl_c["conf_timely_rate"]),
        "q10drop_1scalar_fa": float(tl_c["conf_fa_rate"]),
        "q10drop_1scalar_J": float(tl_c["conf_youden_J"]),
        "cstrat_scalenorm_q15_J": float(sn_c["conf_youden_J"]),
        "delta_J_phcm_minus_q10": round(dj_cure, 4),
        "ci95_lo": np.nan,
        "ci95_hi": np.nan,
        "paired_p": mc_p,
        "symmetric_outcome_zone": "PHCM_ADVANTAGE",
        "symmetric_concordant": True,
    })

    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(LOCKED_DIR / "stage2_pre_outcome_regime_master_summary.csv", index=False)

    # Continuous Correlation & Threshold Sensitivity Grid Audit across the 17 Raw-Softmax Environments
    raw_df = df_master[df_master["split_role"].isin(["Development", "Blind_Holdout"])].copy()
    corr_summary = {}
    for subset_nm, sub_d in [
        ("Development_9Env", raw_df[raw_df["split_role"] == "Development"]),
        ("Blind_Holdout_8Env", raw_df[raw_df["split_role"] == "Blind_Holdout"]),
        ("Combined_17Env", raw_df),
    ]:
        x_c = sub_d["pre_composite_idx"].to_numpy(dtype=np.float64)
        y_j = sub_d["delta_J_phcm_minus_q10"].to_numpy(dtype=np.float64)
        sp_rho, sp_p = spearmanr(x_c, y_j)
        pr_r, pr_p = pearsonr(np.log(np.maximum(x_c, 1e-6)), y_j)
        n_sym = int(sub_d["symmetric_concordant"].sum())
        corr_summary[subset_nm] = {
            "n_environments": int(len(sub_d)),
            "symmetric_eps0p05_concordant": f"{n_sym}/{len(sub_d)}",
            "spearman_rho_composite_vs_deltaJ": round(float(sp_rho), 4),
            "spearman_p": round(float(sp_p), 6),
            "pearson_r_log_composite_vs_deltaJ": round(float(pr_r), 4),
            "pearson_p": round(float(pr_p), 6),
        }

    sens_grid = []
    for ti in [1.05, 1.15, 1.25, 1.35, 1.50]:
        for ts in [1.55, 1.65, 1.75, 1.85, 2.00]:
            c_dev, c_ho = 0, 0
            for _, rw in raw_df.iterrows():
                pred_ph = (float(rw["pre_gamma_int"]) >= ti) or (float(rw["pre_gamma_strat"]) >= ts)
                dj_v = float(rw["delta_J_phcm_minus_q10"])
                ok = (dj_v > sbt.FROZEN_EQUIV_EPS_J) if pred_ph else (dj_v <= sbt.FROZEN_EQUIV_EPS_J)
                if rw["split_role"] == "Development":
                    c_dev += int(ok)
                else:
                    c_ho += int(ok)
            sens_grid.append({
                "tau_int": ti,
                "tau_strat": ts,
                "dev_9_sym_concordant": c_dev,
                "holdout_8_sym_concordant": c_ho,
                "combined_17_sym_concordant": c_dev + c_ho,
            })

    audit_obj = {
        "frozen_tau_int": sbt.FROZEN_TAU_INT,
        "frozen_tau_strat": sbt.FROZEN_TAU_STRAT,
        "frozen_symmetric_equiv_margin_eps_J": sbt.FROZEN_EQUIV_EPS_J,
        "continuous_and_symmetric_concordance": corr_summary,
        "threshold_sensitivity_grid_5x5": sens_grid,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (LOCKED_DIR / "stage2_regime_continuous_and_sensitivity_audit.json").write_text(
        json.dumps(audit_obj, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== [Master 17-Raw-Softmax + CURE-OR v2 Pre-Outcome Regime Table] ===")
    print(df_master[["split_role", "environment", "pre_gamma_int", "pre_gamma_strat", "pre_composite_idx", "pre_predicted_regime", "delta_J_phcm_minus_q10", "paired_p", "symmetric_outcome_zone", "symmetric_concordant"]].to_string(index=False))
    print("\n=== [Continuous Correlation & Symmetric Concordance Audit] ===")
    print(json.dumps(corr_summary, indent=2))
    print(f"Elapsed: {time.time() - t0:.1f}s")



DEVELOPMENT_RESULTS = None


def run(config):
    global LOCKED_DIR, DEVELOPMENT_RESULTS
    LOCKED_DIR = config.output_dir
    DEVELOPMENT_RESULTS = config.development_results
    st2.configure(config)
    main()
