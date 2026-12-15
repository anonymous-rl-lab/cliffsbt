#!/usr/bin/env python3
"""Physical RF local-moment arrival generator, v6 portable entry.

Preserves the supplied physical schedules, seeds and training parameters. The
predictor is a finite-difference local-moment Gaussian approximation, not a
full Fokker--Planck solve. This packaging pass performs no retraining.
"""
from __future__ import annotations


def run(config) -> None:
    import os
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"

    import json
    import shutil
    import sys
    import time
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.parametrizations import spectral_norm
    from scipy.optimize import brentq
    from scipy.special import ndtr
    from scipy.stats import kurtosis, pearsonr, skew

    torch.set_num_threads(1)

    from pathlib import Path
    OUT_DIR = config.output_dir
    import bt_monitor as sbt
    from vendor.torchsig_source_runtime import install_runtime
    install_runtime()
    from torchsig.signals.builders.constellation import constellation_modulator
    import torchsig.transforms.functional as tsf

    CLASSES = ["bpsk", "qpsk", "8psk", "16qam"]


    def gen_iq_phys_power(cname: str, pwr_vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = constellation_modulator(
            constellation_name=cname, pulse_shape_name="srrc", bandwidth=0.25,
            sample_rate=1.0, num_samples=512, alpha_rolloff=0.35, rng=rng,
        )
        x = x / np.sqrt(np.mean(np.abs(x) ** 2) + 1e-12)
        psat = float(1.0 / max(pwr_vec[2], 0.04))
        x = tsf.nonlinear_amplifier(x, gain=1.0, psat_backoff=max(psat, 1.02), phi_max=0.20, phi_slope=0.02, auto_scale=True)
        phase_deg = float(np.rad2deg(np.sqrt(max(pwr_vec[1], 1e-6))))
        x = tsf.carrier_phase_noise(x, phase_noise_degrees=max(phase_deg, 0.2), rng=rng)
        noise_db = float(10.0 * np.log10(max(pwr_vec[0], 1e-5)))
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


    t0 = time.time()
    # Clean physical anchor: sigma_awgn^2 = 0.015 (-18.2 dB), sigma_phi^2 = 0.004 rad^2 (3.6 deg), gamma_pa = 0.16
    THETA_0 = np.array([0.015, 0.004, 0.160], dtype=np.float64)
    PWR_SCHEDULES = [
        ("Pwr_1_Fast_All",       np.array([0.0130, 0.0032, 0.0250])),
        ("Pwr_2_Med_All",        np.array([0.0078, 0.0019, 0.0150])),
        ("Pwr_3_Slow_All",       np.array([0.0052, 0.0013, 0.0100])),
        ("Pwr_4_AWGN_Heavy",     np.array([0.0210, 0.0005, 0.0050])),
        ("Pwr_5_PhaseVar_Wrap",  np.array([0.0005, 0.0750, 0.0020])),  # extreme phase-noise power -> non-local carrier phase wrap!
        ("Pwr_6_PA_Heavy",       np.array([0.0045, 0.0014, 0.0360])),
    ]

    rng_tr = np.random.default_rng(20262400)
    y_tr_p = np.repeat(np.arange(4), 260); rng_tr.shuffle(y_tr_p)
    X_tr_p = np.array([
        ext_f48(gen_iq_phys_power(CLASSES[c], THETA_0 + rng_tr.uniform(-0.2, 0.4, 3) * np.array([0.010, 0.003, 0.04]), rng_tr))
        for c in y_tr_p
    ], dtype=np.float32)
    mu_p = X_tr_p.mean(0, keepdims=True); sd_p = X_tr_p.std(0, keepdims=True) + 1e-5

    # Pure t=0 clean anchor single-waveform features + local differential probes around THETA_0 (strictly local around t=0!)
    N_ANC = 240
    y_anc = np.repeat(np.arange(4), N_ANC // 4)
    M_MC = 8
    dtheta_probe = np.array([0.012, 0.0012, 0.030], dtype=np.float64)

    X_anc_draws0 = np.empty((N_ANC, M_MC, 48), dtype=np.float32)
    X_anc_drawsk = np.empty((3, N_ANC, M_MC, 48), dtype=np.float32)
    for i in range(N_ANC):
        c_nm = CLASSES[y_anc[i]]
        for m in range(M_MC):
            seed_im = 410000 + i * 20 + m
            X_anc_draws0[i, m] = ((ext_f48(gen_iq_phys_power(c_nm, THETA_0, np.random.default_rng(seed_im))) - mu_p) / sd_p)[0]
            for kd in range(3):
                ek = np.zeros(3); ek[kd] = dtheta_probe[kd]
                X_anc_drawsk[kd, i, m] = ((ext_f48(gen_iq_phys_power(c_nm, THETA_0 + ek, np.random.default_rng(seed_im))) - mu_p) / sd_p)[0]

    # Single-waveform clean anchor is m=0 draw (no centroid averaging!)
    X_anc_single0 = X_anc_draws0[:, 0, :]

    # Unseen deployment streams t=0..24
    T_MAX = 25
    y_te_p = np.repeat(np.arange(4), 45)
    pwr_streams = {}
    for snm, dth in PWR_SCHEDULES:
        Xs = np.empty((T_MAX, len(y_te_p), 48), dtype=np.float32)
        for t in range(T_MAX):
            th_t = THETA_0 + t * dth
            for i in range(len(y_te_p)):
                Xs[t, i] = ext_f48(gen_iq_phys_power(CLASSES[y_te_p[i]], th_t, np.random.default_rng(7400000 + t * 1000 + i)))
        pwr_streams[snm] = (Xs - mu_p[None, :, :]) / sd_p[None, :, :]


    def eval_true_margins(net: nn.Module, X_flat: np.ndarray, y_rep: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            lg = net(torch.from_numpy(X_flat))
            zy = lg[torch.arange(len(y_rep)), y_rep]
            mk = lg.clone(); mk[torch.arange(len(y_rep)), y_rep] = -1e9
            return (zy - mk.max(1).values).numpy().astype(np.float64)


    ito_rows = []
    BETA_CLIFF = 0.25

    for sd_i in [2401, 2402, 2403, 2404, 2405]:
        torch.manual_seed(sd_i); np.random.seed(sd_i)
        net_i = FastMLP48()
        opt_i = torch.optim.AdamW(net_i.parameters(), lr=4e-3, weight_decay=3e-4)
        Xt_i = torch.from_numpy((X_tr_p - mu_p) / sd_p); yt_i = torch.from_numpy(y_tr_p)
        net_i.train()
        for _ in range(30):
            opt_i.zero_grad(); F.cross_entropy(net_i(Xt_i), yt_i, label_smoothing=0.18).backward(); opt_i.step()
        net_i.eval()

        # Clean single-waveform anchor margins m_{i,0}
        m0_single = eval_true_margins(net_i, X_anc_single0, y_anc)

        # Local finite-difference mean-margin and variance sensitivities at t=0.
        y_mc_rep = np.repeat(y_anc, M_MC)
        m_mc0 = eval_true_margins(net_i, X_anc_draws0.reshape(-1, 48), y_mc_rep).reshape(N_ANC, M_MC)
        dm_mean_dth = np.zeros((3, N_ANC), dtype=np.float64)
        dm_var_dth = np.zeros((3, N_ANC), dtype=np.float64)
        var0_i = np.var(m_mc0, axis=1, ddof=1)
        for kd in range(3):
            m_mck = eval_true_margins(net_i, X_anc_drawsk[kd].reshape(-1, 48), y_mc_rep).reshape(N_ANC, M_MC)
            dm_mean_dth[kd] = (m_mck.mean(axis=1) - m_mc0.mean(axis=1)) / dtheta_probe[kd]
            dm_var_dth[kd] = np.maximum(0.0, (np.var(m_mck, axis=1, ddof=1) - var0_i) / dtheta_probe[kd])

        # Retain the recorded linear-feature comparison and residual diagnostic; this is not an exact Hessian decomposition.
        Xa_t = torch.from_numpy(X_anc_single0).requires_grad_(True)
        lga = net_i(Xa_t)
        zy = lga[torch.arange(N_ANC), y_anc]
        mk = lga.clone(); mk[torch.arange(N_ANC), y_anc] = -1e9
        gx_np = torch.autograd.grad((zy - mk.max(1).values).sum(), Xa_t)[0].detach().numpy().astype(np.float64)
        dmuX_dth = np.array([(X_anc_drawsk[kd].mean(axis=1) - X_anc_draws0.mean(axis=1)) / dtheta_probe[kd] for kd in range(3)])

        for snm, dth in PWR_SCHEDULES:
            # Class-conditioned Itô drift & variance rate at t=0
            mu_m_raw = np.einsum("k,kn->n", dth, dm_mean_dth)
            var_m_raw = np.einsum("k,kn->n", dth, dm_var_dth)
            mu_m = np.zeros(N_ANC, dtype=np.float64)
            var_m = np.zeros(N_ANC, dtype=np.float64)
            for c in range(4):
                cm = y_anc == c
                mu_m[cm] = np.mean(mu_m_raw[cm])
                var_m[cm] = max(float(np.mean(var_m_raw[cm])), 1e-5)

            drift_1st_only = np.sum(gx_np * np.einsum("k,knd->nd", dth, dmuX_dth), axis=1)
            ito_2nd_share = mu_m_raw - drift_1st_only

            def pred_risk_fp(t_val: float) -> float:
                if t_val <= 1e-8:
                    return float(np.mean(m0_single <= 0.0))
                z = -(m0_single + mu_m * t_val) / np.sqrt(var_m * t_val + 1e-6)
                return float(np.mean(ndtr(z)))

            if pred_risk_fp(0.0) >= BETA_CLIFF:
                t_pred = 0.0
            elif pred_risk_fp(24.0) < BETA_CLIFF:
                t_pred = 24.0
            else:
                t_pred = float(brentq(lambda tau: pred_risk_fp(tau) - BETA_CLIFF, 0.0, 24.0))

            # Strict t=0 pre-deployment validity gate!
            gate = sbt.ito_predeployment_validity_gate(
                t_pred_fp=t_pred,
                phase_var_rad2_clean=float(THETA_0[1]),
                d_phase_var_rad2_per_step=float(dth[1]),
                mean_first_order_drift_per_step=float(np.mean(drift_1st_only)),
                mean_second_order_ito_drift_per_step=float(np.mean(ito_2nd_share)),
                mean_diffusion_std_per_sqrt_step=float(np.mean(np.sqrt(var_m))),
                max_horizon=24.0,
            )

            Xs_n = pwr_streams[snm]
            with torch.no_grad():
                rc = np.array([float((net_i(torch.from_numpy(Xs_n[t])).argmax(1).numpy() != y_te_p).mean()) for t in range(T_MAX)])
            if np.max(rc) >= BETA_CLIFF:
                ix_c = int(np.argmax(rc >= BETA_CLIFF))
                t_obs = float((ix_c - 1) + (BETA_CLIFF - rc[ix_c - 1]) / max(rc[ix_c] - rc[ix_c - 1], 1e-6)) if ix_c > 0 else 0.0
            else:
                t_obs = 24.0

            ito_rows.append({
                "sched": snm,
                "seed": sd_i,
                "t_pred_fp": round(t_pred, 3),
                "t_obs": round(t_obs, 3),
                "err": round(abs(t_pred - t_obs), 3),
                "theta_wrap_t0": round(gate.phase_wrap_excursion_number, 3),
                "xi_ito_t0": round(gate.hessian_nonlinearity_ratio, 3),
                "t0_gate_trusted": bool(gate.is_locally_valid_predeployment),
                "t0_gate_reason": gate.rejection_reason,
            })

    df_ito_v4 = pd.DataFrame(ito_rows)
    df_ito_v4.to_csv(os.path.join(OUT_DIR, "physical_rf_local_moment_arrival.csv"), index=False)


    def _arr_metrics(sub_df: pd.DataFrame) -> dict:
        tp = sub_df["t_pred_fp"].to_numpy()
        to = sub_df["t_obs"].to_numpy()
        r2 = float(1.0 - np.sum((tp - to) ** 2) / max(np.sum((to - to.mean()) ** 2), 1e-12))
        return {
            "n_runs": int(len(sub_df)),
            "mae_win": round(float(np.mean(np.abs(tp - to))), 3),
            "pearson_r": round(float(pearsonr(tp, to)[0]), 4),
            "zero_fit_R2": round(r2, 4),
        }


    m_all30 = _arr_metrics(df_ito_v4)
    m_trusted = _arr_metrics(df_ito_v4[df_ito_v4["t0_gate_trusted"]])
    print(f"Completed Direct Single-Waveform t=0 Itô Arrival & Gate in {time.time() - t0:.1f}s!")
    print("\n[P1-3 Per-Schedule Mean & t=0 Pre-Deployment Gate Pass Rate]:")
    print(df_ito_v4.groupby("sched", sort=False)[["t_pred_fp", "t_obs", "err", "theta_wrap_t0", "xi_ito_t0", "t0_gate_trusted"]].mean().round(3).to_string())
    print("\n[Unscreened All 30/30 Runs (incl. Phase-Wrap Pwr_5)]:", m_all30)
    print("[Pre-Deployment t=0 Gate-Trusted Runs (0 post-hoc info)]:", m_trusted)

    with open(os.path.join(OUT_DIR, "physical_rf_local_moment_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"all_30_unscreened": m_all30, "t0_gate_trusted": m_trusted}, f, indent=2)


