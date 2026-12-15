#!/usr/bin/env python3
"""RF acquisition across 16 stations, five support levels and four query budgets.

The supplied simulation, random seeds, selection rules and training schedules
are retained. Signal generation and training begin only on explicit --run.
"""
from __future__ import annotations

import os

import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kurtosis, skew, ttest_rel

from .._common import REPO_ROOT
LOCKED_DIR = None  # Configured only by the explicit public --run entry.

import bt_monitor as sbt

def _initialize_signal_runtime():
    global constellation_modulator, tsf
    from vendor.torchsig_source_runtime import install_runtime
    install_runtime()
    from torchsig.signals.builders.constellation import constellation_modulator
    import torchsig.transforms.functional as tsf




CLASSES = ["bpsk", "qpsk", "8psk", "16qam"]


def gen_iq(cname: str, th: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = constellation_modulator(
        constellation_name=cname, pulse_shape_name="srrc", bandwidth=0.25,
        sample_rate=1.0, num_samples=512, alpha_rolloff=0.35, rng=rng,
    )
    x = x / np.sqrt(np.mean(np.abs(x) ** 2) + 1e-12)
    backoff = float(4.0 * np.exp(-0.8 * np.clip(th[2], -2.5, 4.0)))
    pn_deg = float(max(0.2, 6.0 + 6.0 * th[1]))
    snr_db = float(18.0 - 8.0 * th[0])
    x = tsf.nonlinear_amplifier(x, gain=1.0, psat_backoff=backoff, phi_max=0.20, phi_slope=0.02, auto_scale=True)
    x = tsf.carrier_phase_noise(x, phase_noise_degrees=pn_deg, rng=rng)
    return np.asarray(tsf.awgn(x, noise_power_db=float(-snr_db), rng=rng), dtype=np.complex64)


def ext_48d(x: np.ndarray) -> np.ndarray:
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


class SwiGLUNet66(nn.Module):
    def __init__(self, d_in: int = 66, d_hid: int = 72):
        super().__init__()
        self.p = nn.Linear(d_in, d_hid)
        self.w1 = nn.Linear(d_hid, d_hid * 2)
        self.w2 = nn.Linear(d_hid, d_hid)
        self.hd = nn.Linear(d_hid, 4)

    def forward_feat(self, xf):
        h = self.p(xf)
        a, b = self.w1(h).chunk(2, dim=-1)
        return h + self.w2(F.silu(a) * b)

    def forward(self, xf):
        return self.hd(self.forward_feat(xf))




def samp_st(cid: int, npc: int, rng: np.random.Generator):
    ys = np.repeat(np.arange(4), npc); rng.shuffle(ys)
    Xf = np.empty((len(ys), 66), np.float32); ctx = np.zeros(16, np.float32); ctx[cid] = 2.0
    for i, c in enumerate(ys):
        u1, u2 = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
        f48 = ext_48d(gen_iq(CLASSES[c], np.array([-0.35, -0.15, -0.20]), rng)) + ST_BIAS[cid] * 0.75
        if cid >= 12:
            pw = np.sin(2.4 * u1 + 0.8 * (cid - 12)) + 0.7 * (u2 ** 2 - 0.33)
            am = float(1.0 / (1.0 + np.exp(-3.2 * (pw - 0.15)))) * 0.82
            f48 = (1.0 - am) * f48 + am * (PROTO[(int(c) + 1 + ((cid - 12) % 2)) % 4] + ST_BIAS[cid] * 0.75)
        Xf[i, :48] = f48; Xf[i, 48:64] = ctx; Xf[i, 64:] = [u1, u2]
    return Xf, ys.astype(np.int64)




def fit_fast(X: np.ndarray, y: np.ndarray, seed: int) -> SwiGLUNet66:
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.from_numpy((X - RMU) / RSD)
    yt = torch.from_numpy(y)
    net = SwiGLUNet66(d_in=66, d_hid=72)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-2, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36)
    net.train()
    for _ in range(36):
        opt.zero_grad(); F.cross_entropy(net(Xt), yt).backward(); opt.step(); sch.step()
    net.eval()
    return net


def eval_err(net: SwiGLUNet66) -> float:
    with torch.no_grad():
        return float((net(torch.from_numpy(Xev_n_np)).argmax(1).numpy() != y_ev).mean())


def select_coreset_kcenter_blas(H_cand: np.ndarray, H_base: np.ndarray, B: int) -> np.ndarray:
    Hc = np.asarray(H_cand, dtype=np.float64)
    Hb = np.asarray(H_base, dtype=np.float64)
    nc2 = np.sum(Hc ** 2, axis=1)
    nb2 = np.sum(Hb ** 2, axis=1)
    min_d2 = np.min(np.maximum(0.0, nc2[:, None] + nb2[None, :] - 2.0 * (Hc @ Hb.T)), axis=1)
    sel = []
    used = np.zeros(len(Hc), dtype=bool)
    for _ in range(B):
        scores = np.where(used, -1.0, min_d2)
        bi = int(np.argmax(scores))
        sel.append(bi); used[bi] = True
        d_new = np.maximum(0.0, nc2 + nc2[bi] - 2.0 * (Hc @ Hc[bi]))
        min_d2 = np.minimum(min_d2, d_new)
    return np.asarray(sel, dtype=int)


def select_badge_blas(H_cand: np.ndarray, probs_cand: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    yhat = np.argmax(probs_cand, axis=1)
    resid = probs_cand.copy()
    resid[np.arange(len(probs_cand)), yhat] -= 1.0
    G = (resid[:, :, None] * H_cand[:, None, :]).reshape(len(probs_cand), -1).astype(np.float64)
    norms2 = np.sum(G ** 2, axis=1)
    first = int(np.argmax(norms2))
    sel = [first]
    used = np.zeros(len(G), dtype=bool); used[first] = True
    min_d2 = np.maximum(0.0, norms2 + norms2[first] - 2.0 * (G @ G[first]))
    for _ in range(1, B):
        probs = np.where(used, 0.0, min_d2)
        tot = float(np.sum(probs))
        if tot <= 1e-12:
            bi = int(rng.choice(np.flatnonzero(~used)))
        else:
            bi = int(rng.choice(len(G), p=probs / tot))
        sel.append(bi); used[bi] = True
        d_new = np.maximum(0.0, norms2 + norms2[bi] - 2.0 * (G @ G[bi]))
        min_d2 = np.minimum(min_d2, d_new)
    return np.asarray(sel, dtype=int)


def select_v26_legacy_heuristic(Xpn_arr, Xbn_arr, c_arr, neff, sf, B, lambda_c=5.0):
    Xc = np.asarray(Xpn_arr, dtype=np.float64)
    Xb = np.asarray(Xbn_arr, dtype=np.float64)
    nc2 = np.sum(Xc ** 2, axis=1)
    nb2 = np.sum(Xb ** 2, axis=1)
    cs = np.array([sf[c_arr == c].mean() for c in range(16)])
    lhat_old = (1.0 + float(np.min(neff)) / 3.0) * float(np.max(cs) / max(np.mean(cs), 1e-6))
    gshear = 1.0 / (1.0 + (lambda_c / max(lhat_old, 1e-6)) ** 3)
    min_d2 = np.min(np.maximum(0.0, nc2[:, None] + nb2[None, :] - 2.0 * (Xc @ Xb.T)), axis=1)
    d2_scale = max(float(np.percentile(min_d2, 95)), 1e-6)
    sel = []; us = np.zeros(len(Xc), bool); kc = np.zeros(16)
    for _ in range(B):
        st_void = np.log(1.0 + (neff + kc + 1.0) / 3.0) - np.log(1.0 + (neff + kc) / 3.0)
        void_score = 0.55 * (min_d2 / d2_scale) + 0.45 * st_void[c_arr]
        div_factor = np.sqrt(np.clip(min_d2 / d2_scale, 0.04, 1.0))
        shear_score = sf * (0.45 + 0.55 * div_factor)
        gn = (1.0 - gshear) * void_score + gshear * shear_score
        gn[us] = -1e9
        bi = int(np.argmax(gn))
        sel.append(bi); us[bi] = True; kc[c_arr[bi]] += 1.0
        d_new = np.maximum(0.0, nc2 + nc2[bi] - 2.0 * (Xc @ Xc[bi]))
        min_d2 = np.minimum(min_d2, d_new)
    return np.asarray(sel, int)


def run_one_seed(s: int):
    torch.set_num_threads(1)
    rng_s = np.random.default_rng(40000 + s)
    ysrc = np.repeat(np.arange(4), 70); rng_s.shuffle(ysrc)
    Xsrc = np.zeros((len(ysrc), 66), np.float32)
    for i, c in enumerate(ysrc):
        Xsrc[i, :48] = ext_48d(gen_iq(CLASSES[c], rng_s.uniform(-0.8, -0.3, 3), rng_s))
        Xsrc[i, 64:] = rng_s.uniform(-1, 1, 2)

    s_rows, s_lc = [], []
    for kap in [0, 32, 64, 192, 512]:
        Xb = Xsrc if kap == 0 else np.vstack([Xsrc, X_amb[:kap]])
        yb = ysrc.astype(np.int64) if kap == 0 else np.concatenate([ysrc.astype(np.int64), y_amb[:kap]])
        bn = fit_fast(Xb, yb, s)
        base_err = eval_err(bn)

        Xbn = (Xb - RMU) / RSD
        with torch.no_grad():
            H_cand = bn.forward_feat(torch.from_numpy(Xpn)).numpy()
            ppl = F.softmax(bn.hd(torch.from_numpy(H_cand)), -1).numpy()

        top2_m = sbt.top2_margin(ppl)
        sf = np.exp(-top2_m / 0.22)
        ent_cand = -np.sum(np.clip(ppl, 1e-8, 1.0) * np.log(np.clip(ppl, 1e-8, 1.0)), axis=1)
        neff = np.array([float(np.sum(np.linalg.norm(Xb[:, 48:64] - STATION_CENTERS[c], axis=1) < 0.5)) for c in range(16)])
        cs = np.array([sf[c_pl == c].mean() for c in range(16)])

        lhat_v4 = sbt.compute_calibrated_void_shear_index(neff, cs, n_star=3.0)
        upsilon_obj = sbt.exact_marginal_void_shear_criterion(neff, cs)

        ix_core_256 = select_coreset_kcenter_blas(Xpn, Xbn, 256)
        ix_haz_256  = np.argsort(-sf)[:256]
        ix_ent_256  = np.argsort(-ent_cand)[:256]
        ix_v4_256   = sbt.lambda_adaptive_facility_select(Xpn, Xbn, c_pl, neff, sf, budget=256, lambda_crit=5.0, n_star=3.0, gamma_shear=0.5)
        ix_f50_256  = sbt.lambda_adaptive_facility_select(Xpn, Xbn, c_pl, neff, sf, budget=256, lambda_crit=5.0, n_star=3.0, gamma_shear=0.5, fixed_gshear=0.50)
        ix_v26_256  = select_v26_legacy_heuristic(Xpn, Xbn, c_pl, neff, sf, 256, lambda_c=5.0)

        def _run_sel(ix):
            return eval_err(fit_fast(np.vstack([Xb, X_pl[ix]]), np.concatenate([yb, y_pl[ix]]), s))

        for B in [32, 64, 128, 256]:
            ra = np.random.default_rng(80000 + s * 1000 + kap + B)
            ix_rand = ra.choice(len(X_pl), size=B, replace=False)
            ix_cov  = np.concatenate([ra.choice(np.flatnonzero(c_pl == c_i), size=B // 16, replace=False) for c_i in range(16)])
            ix_bdg  = select_badge_blas(H_cand, ppl, B, ra)

            e_rand = _run_sel(ix_rand)
            e_cov  = _run_sel(ix_cov)
            e_core = _run_sel(ix_core_256[:B])
            e_haz  = _run_sel(ix_haz_256[:B])
            e_ent  = _run_sel(ix_ent_256[:B])
            e_bdg  = _run_sel(ix_bdg)
            e_v4   = _run_sel(ix_v4_256[:B])
            e_f50  = _run_sel(ix_f50_256[:B])
            e_v26  = _run_sel(ix_v26_256[:B])
            sh_v4  = float((c_pl[ix_v4_256[:B]] >= 12).mean())
            sh_f50 = float((c_pl[ix_f50_256[:B]] >= 12).mean())

            s_rows.append({
                "seed": s,
                "kappa_0": kap,
                "budget": B,
                "lambda_hat_v4": lhat_v4,
                "upsilon_1st_query": upsilon_obj.dominance_ratio_upsilon,
                "base": base_err,
                "rand": e_rand,
                "cov": e_cov,
                "coreset": e_core,
                "haz": e_haz,
                "entropy": e_ent,
                "badge": e_bdg,
                "fixed_50_50_static_hybrid": e_f50,
                "adap_v4_submodular": e_v4,
                "adap_v26_legacy_heuristic": e_v26,
                "haz_minus_cov": e_haz - e_cov,
                "shear_alloc_v4": sh_v4,
                "shear_alloc_fixed50": sh_f50,
            })

            if B == 128:
                for lcv in [2.5, 5.0, 7.5, 10.0]:
                    if lcv == 5.0:
                        elc, slc = e_v4, sh_v4
                    else:
                        ix_lc = sbt.lambda_adaptive_facility_select(Xpn, Xbn, c_pl, neff, sf, budget=128, lambda_crit=lcv, n_star=3.0, gamma_shear=0.5)
                        elc = _run_sel(ix_lc)
                        slc = float((c_pl[ix_lc] >= 12).mean())
                    s_lc.append({"seed": s, "kappa_0": kap, "lambda_c": lcv, "err_v4": elc, "shear_alloc_v4": slc})
    return s_rows, s_lc


def main():
    t0 = time.time()
    print("=== Running 5-Seed 66-D 16-Station RF 2D Phase Diagram with Fixed 50:50 Static Hybrid Control ===", flush=True)
    with mp.get_context("fork").Pool(5) as pool:
        res_all = pool.map(run_one_seed, [301, 302, 303, 304, 305])

    rows_p4 = [r for sr, _ in res_all for r in sr]
    lc_rows_p4 = [r for _, sl in res_all for r in sl]
    df_p4 = pd.DataFrame(rows_p4).sort_values(["seed", "kappa_0", "budget"]).reset_index(drop=True)
    df_p4.to_csv(LOCKED_DIR / "waveform_phase_diagram_2d_rows.csv", index=False)
    df_lc4 = pd.DataFrame(lc_rows_p4).sort_values(["seed", "kappa_0", "lambda_c"]).reset_index(drop=True)
    df_lc4.to_csv(LOCKED_DIR / "waveform_lambda_c_sensitivity.csv", index=False)

    print(f"Completed all 5 seeds in {time.time() - t0:.1f}s!", flush=True)
    pol_cols = ["rand", "cov", "coreset", "haz", "entropy", "badge", "fixed_50_50_static_hybrid", "adap_v4_submodular", "adap_v26_legacy_heuristic"]
    by_kap = df_p4.groupby("kappa_0")[["lambda_hat_v4", *pol_cols, "shear_alloc_v4", "shear_alloc_fixed50"]].mean()
    print("\n[By-Kappa Mean Error Across Budgets & 5 Seeds]:")
    print(by_kap.round(4).to_string())

    reg_mat = df_p4.groupby("kappa_0")[["rand", "cov", "coreset", "haz", "entropy", "badge", "fixed_50_50_static_hybrid", "adap_v4_submodular"]].mean()
    best_per_kap = reg_mat.min(axis=1)
    worst_regret = (reg_mat.sub(best_per_kap, axis=0)).max(axis=0) * 100.0

    seed_means = df_p4.groupby("seed")[pol_cols].mean()
    paired_p4 = []
    for comp in ["haz", "badge", "entropy", "rand", "cov", "coreset", "fixed_50_50_static_hybrid", "adap_v26_legacy_heuristic"]:
        a = seed_means["adap_v4_submodular"].to_numpy()
        b = seed_means[comp].to_numpy()
        t_st, p_vl = ttest_rel(a, b)
        diff_pp = (a - b) * 100.0
        paired_p4.append({
            "comparator": comp,
            "v4_grand_mean_pct": round(float(a.mean() * 100.0), 3),
            "comp_grand_mean_pct": round(float(b.mean() * 100.0), 3),
            "mean_diff_pp": round(float(diff_pp.mean()), 3),
            "sd_diff_pp": round(float(diff_pp.std(ddof=1)), 3),
            "paired_t": round(float(t_st), 4),
            "raw_p": float(p_vl),
            "comp_worst_regime_regret_pp": round(float(worst_regret[comp]) if comp in worst_regret else np.nan, 3),
        })

    df_p4_stats = pd.DataFrame(paired_p4)
    df_p4_stats["v4_worst_regime_regret_pp"] = round(float(worst_regret["adap_v4_submodular"]), 3)
    df_p4_stats.to_csv(LOCKED_DIR / "waveform_phase_diagram_paired_stats.csv", index=False)
    print("\n[Seed-Clustered Paired Tests & Minimax Worst-Regime Regret]:")
    print(df_p4_stats.to_string(index=False))


def _initialize_waveform_arrays():
    global rng_b, ST_BIAS, PROTO, Xe, ye, X_ev, y_ev, Xp, yp, X_pl, y_pl, c_pl, RMU, RSD, Xpn, Xev_n_np, rng_am, Xam, yam, X_amb, y_amb, STATION_CENTERS
    rng_b = np.random.default_rng(20264242)
    ST_BIAS = rng_b.normal(0.0, 0.85, size=(16, 48)).astype(np.float32)
    PROTO = np.array([
        np.mean([ext_48d(gen_iq(CLASSES[c], np.array([-0.45, -0.20, -0.25]), rng_b)) for _ in range(25)], 0)
        for c in range(4)
    ], np.float32)

    Xe, ye = zip(*[samp_st(c, 30, np.random.default_rng(8800 + c)) for c in range(16)])
    X_ev, y_ev = np.vstack(Xe), np.concatenate(ye)
    Xp, yp = zip(*[samp_st(c, 35, np.random.default_rng(7700 + c)) for c in range(16)])
    X_pl, y_pl = np.vstack(Xp), np.concatenate(yp)
    c_pl = np.repeat(np.arange(16), 140)
    RMU, RSD = X_pl.mean(0, keepdims=True), X_pl.std(0, keepdims=True) + 1e-4
    Xpn = (X_pl - RMU) / RSD
    Xev_n_np = (X_ev - RMU) / RSD

    rng_am = np.random.default_rng(202655)
    Xam, yam = zip(*[samp_st(c, 1, rng_am) for _ in range(10) for c in range(16)])
    X_amb, y_amb = np.vstack(Xam), np.concatenate(yam)
    STATION_CENTERS = np.array([X_pl[c_pl == c, 48:64].mean(0) for c in range(16)])


def run(config):
    global LOCKED_DIR
    LOCKED_DIR = config.output_dir
    _initialize_signal_runtime()
    _initialize_waveform_arrays()
    main()
