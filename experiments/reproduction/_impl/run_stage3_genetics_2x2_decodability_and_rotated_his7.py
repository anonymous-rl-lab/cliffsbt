#!/usr/bin/env python3
"""LN by explicit-k factorial, mixed-k decodability, rotated HIS7 and bounded transfer.

Uses observed DMS variants and original seeds/settings. All-k probe evaluation
is a mixed-k evaluation, not an exclusively high-k holdout. Only the monitor
readout transfers across proteins; base classifiers, GE fits and temperature
calibration use target-protein low-order labels. HIS7 segment separation
reflects library support. Acquisition is retrospective DMS-table replay.
"""
from __future__ import annotations

import os

from collections import defaultdict
import glob
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr, ttest_rel

from .._common import REPO_ROOT
FINAL_DIR = None
LOCKED_DIR = None  # Configured only by the explicit public --run entry.

import bt_monitor as sbt
from bt_monitor import phase_space as ps

SHARDS = []
FORCE_ALL = False

SEEDS_5 = [31, 37, 41, 43, 47]
SEEDS_10 = [31, 37, 41, 43, 47, 53, 59, 61, 67, 71]
AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
KD_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
VOL_NORM = {
    "G": 0.00, "A": 0.17, "S": 0.18, "C": 0.28, "D": 0.30, "P": 0.32, "N": 0.35,
    "T": 0.34, "E": 0.46, "V": 0.48, "Q": 0.50, "H": 0.55, "M": 0.61, "I": 0.63,
    "L": 0.63, "K": 0.64, "R": 0.68, "F": 0.77, "Y": 0.79, "W": 1.00,
}
CHARGE = {a: (1.0 if a in "KR" else (0.5 if a == "H" else (-1.0 if a in "DE" else 0.0))) for a in AA_LIST}


def load_dms_raw(dms_id: str, k_max_cap: int | None = 7) -> pd.DataFrame:
    dfs = [pd.read_parquet(s, filters=[("DMS_id", "==", dms_id)]) for s in SHARDS]
    df = pd.concat([d for d in dfs if len(d)], ignore_index=True)
    muts = df["mutant"].str.split(":").tolist()
    df["k"] = [len(ms) for ms in muts]
    if k_max_cap is not None:
        df = df[df["k"] <= int(k_max_cap)].reset_index(drop=True)
        muts = df["mutant"].str.split(":").tolist()
    df["muts_list"] = muts
    df["positions"] = [[int(m[1:-1]) for m in ms] for ms in muts]
    return df


def encode_discrete_sequences(df: pd.DataFrame):
    muts_list = df["muts_list"].tolist()
    all_subs = sorted({m for ms in muts_list for m in ms})
    sub_to_id = {m: i for i, m in enumerate(all_subs)}
    n_rows = len(df)
    X_bin = np.zeros((n_rows, len(all_subs)), dtype=np.float32)
    phys = np.zeros((n_rows, 3), dtype=np.float64)
    for i, ms in enumerate(muts_list):
        dh, dv, dc = [], [], []
        for m in ms:
            X_bin[i, sub_to_id[m]] = 1.0
            wa, ma = m[0], m[-1]
            dh.append(abs(KD_HYDRO.get(ma, 0.0) - KD_HYDRO.get(wa, 0.0)) / 9.0)
            dv.append(abs(VOL_NORM.get(ma, 0.5) - VOL_NORM.get(wa, 0.5)))
            dc.append(abs(CHARGE.get(ma, 0.0) - CHARGE.get(wa, 0.0)) / 2.0)
        phys[i] = [np.mean(dh), np.mean(dv), np.mean(dc)]
    y_bin = df["DMS_score_bin"].to_numpy(dtype=np.int64)
    y_cont = df["DMS_score"].to_numpy(dtype=np.float32)
    k_arr = df["k"].to_numpy(dtype=np.int64)
    return X_bin, phys, y_bin, y_cont, k_arr, sub_to_id


def compute_ece(probs_pos: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = np.maximum(probs_pos, 1.0 - probs_pos)
    pred = (probs_pos >= 0.5).astype(np.int64)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = max(len(y_true), 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf >= b0) & (conf <= b1 if b1 == 1.0 else conf < b1)
        if np.any(m):
            ece += (np.sum(m) / n_tot) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def top_m_dud_fdr(probs_pos_arr: np.ndarray, y_arr: np.ndarray, m_sel: int) -> float:
    m_eff = min(int(m_sel), len(y_arr))
    if m_eff <= 0:
        return 0.0
    top_ix = np.argsort(-probs_pos_arr)[:m_eff]
    return float(np.mean(y_arr[top_ix] == 0) * 100.0)


def ridge_r2_k_decodability(H_all: np.ndarray, k_arr: np.ndarray, fit_ix: np.ndarray, eval_ix: np.ndarray, alpha: float = 5.0) -> float:
    X_tr = H_all[fit_ix].astype(np.float64)
    y_tr = k_arr[fit_ix].astype(np.float64)
    X_te = H_all[eval_ix].astype(np.float64)
    y_te = k_arr[eval_ix].astype(np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    Z_tr = np.hstack([(X_tr - mu) / sd, np.ones((len(X_tr), 1))])
    Z_te = np.hstack([(X_te - mu) / sd, np.ones((len(X_te), 1))])
    reg = alpha * np.eye(Z_tr.shape[1]); reg[-1, -1] = 0.0
    w = np.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ y_tr)
    y_hat = Z_te @ w
    ss_res = float(np.sum((y_te - y_hat) ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


class ControlledFactorial2x2MLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 128, use_ln: bool = False, inject_k: bool = False):
        super().__init__()
        self.use_ln = use_ln
        self.inject_k = inject_k
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        if use_ln:
            self.ln1 = nn.LayerNorm(hidden)
            self.ln2 = nn.LayerNorm(hidden)
        d_head = (hidden + 3) if inject_k else hidden
        self.head = nn.Linear(d_head, 2)

    def forward_with_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = F.gelu(self.fc1(x))
        if self.use_ln:
            h1 = self.ln1(h1)
        h_pre = 0.65 * h1 + 0.35 * F.gelu(self.fc2(h1))
        h_penult = self.ln2(h_pre) if self.use_ln else h_pre
        if self.inject_k:
            k_sum = torch.sum(x, dim=-1, keepdim=True)
            k_feat = torch.cat([
                k_sum / 4.0,
                torch.sqrt(torch.clamp(k_sum, min=0.0)) / 2.0,
                (k_sum ** 2) / 16.0,
            ], dim=-1)
            h_out = torch.cat([h_penult, k_feat], dim=-1)
        else:
            h_out = h_penult
        return self.head(h_out), h_penult

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lg, _ = self.forward_with_hidden(x)
        return lg


def _run_2x2_protein_worker(args) -> list[dict]:
    torch.set_num_threads(1)
    b_short, dms_id = args
    df = load_dms_raw(dms_id, k_max_cap=7)
    if len(df) > 65000:
        rng_cap = np.random.default_rng(2026)
        low_i = np.flatnonzero(df["k"].to_numpy() <= 2)
        hi_i = np.flatnonzero(df["k"].to_numpy() >= 3)
        hi_keep = rng_cap.choice(hi_i, size=50000, replace=False)
        df = df.iloc[np.sort(np.r_[low_i, hi_keep])].reset_index(drop=True)

    X_bin, _, y_bin, y_cont, k_arr, _ = encode_discrete_sequences(df)
    hk_mask = k_arr >= 3
    y_hk = y_bin[hk_mask]
    m_20pct = max(50, int(round(0.20 * len(y_hk))))

    rng_pr = np.random.default_rng(202608)
    probe_ix = np.arange(len(df))
    if len(probe_ix) > 12000:
        probe_ix = np.sort(rng_pr.choice(probe_ix, size=12000, replace=False))
    p_perm = rng_pr.permutation(len(probe_ix))
    p_fit_ix = probe_ix[p_perm[:len(probe_ix) // 2]]
    p_eval_ix = probe_ix[p_perm[len(probe_ix) // 2:]]

    arms = [
        ("NoLN_NoK", False, False),
        ("NoLN_PlusK", False, True),
        ("WithLN_NoK", True, False),
        ("WithLN_PlusK", True, True),
    ]
    out_rows = []
    for seed in SEEDS_5:
        rng = np.random.default_rng(seed)
        low_ix = np.flatnonzero(k_arr <= 2)
        rng.shuffle(low_ix)
        n_tr = int(0.80 * len(low_ix))
        tr_ix, va_ix = low_ix[:n_tr], low_ix[n_tr:]

        for arm_name, u_ln, inj_k in arms:
            torch.manual_seed(seed); np.random.seed(seed)
            net = ControlledFactorial2x2MLP(X_bin.shape[1], hidden=128, use_ln=u_ln, inject_k=inj_k)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-4)
            X_tr = torch.from_numpy(X_bin[tr_ix])
            y_tr = torch.from_numpy(y_bin[tr_ix])
            net.train()
            for _ in range(28):
                perm = torch.randperm(len(X_tr))
                for s in range(0, len(X_tr), 256):
                    b = perm[s:s + 256]
                    opt.zero_grad()
                    F.cross_entropy(net(X_tr[b]), y_tr[b]).backward()
                    opt.step()
            net.eval()

            probs_list, h_list = [], []
            with torch.no_grad():
                for s in range(0, len(X_bin), 4096):
                    lg, hp = net.forward_with_hidden(torch.from_numpy(X_bin[s:s + 4096]))
                    probs_list.append(F.softmax(lg, dim=-1).numpy())
                    h_list.append(hp.numpy())
            probs = np.vstack(probs_list)
            H_penult = np.vstack(h_list)

            h_norms = np.linalg.norm(H_penult[p_eval_ix], axis=1)
            norm_k_r = float(pearsonr(h_norms, k_arr[p_eval_ix])[0]) if np.std(h_norms) > 1e-7 else 0.0
            k_dec_r2_allk = ridge_r2_k_decodability(H_penult, k_arr, p_fit_ix, p_eval_ix, alpha=5.0)
            k_dec_r2_extrap = ridge_r2_k_decodability(H_penult, k_arr, tr_ix, p_eval_ix, alpha=5.0)

            yhat = np.argmax(probs, axis=1)
            val_err = float(np.mean(yhat[va_ix] != y_bin[va_ix]) * 100.0)
            signed_m_va = probs[va_ix, y_bin[va_ix]] - probs[va_ix, 1 - y_bin[va_ix]]
            pos_va = signed_m_va[signed_m_va > 0]
            cv_m = float(np.std(pos_va, ddof=1) / np.mean(pos_va)) if len(pos_va) > 2 else 0.0

            p_hk = probs[hk_mask, 1]
            hi_80 = p_hk >= 0.80
            fdr_p80 = float(np.mean(y_hk[hi_80] == 0) * 100.0) if np.any(hi_80) else 0.0
            n_p80 = int(np.sum(hi_80))
            fdr_top100 = top_m_dud_fdr(p_hk, y_hk, 100)
            fdr_top250 = top_m_dud_fdr(p_hk, y_hk, 250)
            fdr_top20pct = top_m_dud_fdr(p_hk, y_hk, m_20pct)
            hk_err = float(np.mean(yhat[hk_mask] != y_hk) * 100.0)
            hk_ece = compute_ece(p_hk, y_hk) * 100.0
            hk_rho = float(spearmanr(y_cont[hk_mask], p_hk).statistic) if np.std(p_hk) > 1e-9 else 0.0

            wk_metrics = {}
            for kv in (3, 4, 5):
                ix_k = np.flatnonzero(k_arr == kv)
                if len(ix_k) >= 30:
                    pk = probs[ix_k, 1]
                    yk = y_bin[ix_k]
                    yck = y_cont[ix_k]
                    mk20 = max(10, int(round(0.20 * len(ix_k))))
                    wk_metrics[f"within_k{kv}_spearman_rho"] = float(spearmanr(yck, pk).statistic) if np.std(pk) > 1e-9 else 0.0
                    wk_metrics[f"within_k{kv}_top20pct_dud_fdr_pct"] = top_m_dud_fdr(pk, yk, mk20)
                    wk_metrics[f"within_k{kv}_err_pct"] = float(np.mean(yhat[ix_k] != yk) * 100.0)
                else:
                    wk_metrics[f"within_k{kv}_spearman_rho"] = float("nan")
                    wk_metrics[f"within_k{kv}_top20pct_dud_fdr_pct"] = float("nan")
                    wk_metrics[f"within_k{kv}_err_pct"] = float("nan")

            out_rows.append({
                "benchmark": b_short,
                "seed": seed,
                "arm": arm_name,
                "use_ln": u_ln,
                "inject_k": inj_k,
                "explicit_k_features": "[k/4, sqrt(k)/2, k^2/16]" if inj_k else "none",
                "hidden_norm_k_pearson_r": round(norm_k_r, 4),
                "hidden_linear_k_R2_allk": round(k_dec_r2_allk, 4),
                "hidden_linear_k_R2_lowk_extrap": round(k_dec_r2_extrap, 4),
                "val_k_le_2_err_pct": val_err,
                "clean_pos_margin_cv": cv_m,
                "high_k_err_pct": hk_err,
                "high_k_ece_pct": hk_ece,
                "high_k_pooled_spearman_rho": hk_rho,
                "dud_fdr_p80_pct": fdr_p80,
                "n_selected_p80": n_p80,
                "dud_fdr_fixed_top100_pct": fdr_top100,
                "dud_fdr_fixed_top250_pct": fdr_top250,
                "dud_fdr_fixed_top20pct_cov_pct": fdr_top20pct,
                **wk_metrics,
            })
    return out_rows


def celf_submodular_select_fixed_gate(
    X_candidates: np.ndarray,
    X_existing: np.ndarray,
    candidate_cells: np.ndarray,
    prior_cell_counts: np.ndarray,
    candidate_shear: np.ndarray,
    budget: int,
    fixed_gshear: float = 0.50,
    n_star: float = 12.0,
    gamma_shear: float = 0.5,
) -> np.ndarray:
    Xc = np.asarray(X_candidates, dtype=np.float64)
    Xb = np.asarray(X_existing, dtype=np.float64)
    cells = np.asarray(candidate_cells, dtype=int)
    neff = np.asarray(prior_cell_counts, dtype=np.float64)
    sf = np.maximum(np.asarray(candidate_shear, dtype=np.float64), 0.0)
    num_cells = len(neff)
    n_cand = len(Xc)
    B = min(int(budget), n_cand)
    gshear = float(np.clip(fixed_gshear, 0.0, 1.0))

    sim_cc, cur_sim = ps._build_facility_similarity_matrix(Xc, Xb)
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

    u_weights = (1.0 - gshear) * 0.55 * inv_u + gshear * 0.65 * w_sh_vec
    w_void = (1.0 - gshear) * 0.45 * inv_c
    w_sh_cell = gshear * 0.35 * inv_c
    ns_f, gam_f = float(n_star), float(gamma_shear)

    fac_sum0 = u_weights @ np.maximum(0.0, sim_cc - cur_sim[:, None])
    cell_void_vec = np.log(1.0 + (neff + 1.0) / ns_f) - np.log(1.0 + neff / ns_f)
    ub = fac_sum0 + w_void * cell_void_vec[cells] + w_sh_cell * np.log(1.0 + gam_f * sf)
    last_eval = np.zeros(n_cand, dtype=np.int32)

    best0 = int(np.argmax(ub))
    selected.append(best0); used[best0] = True; ub[best0] = -1e18
    cur_sim = np.maximum(cur_sim, sim_cc[best0])
    kc[cells[best0]] += 1.0; sh_c[cells[best0]] += sf[best0]

    for step in range(1, B):
        cell_void_vec = np.log(1.0 + (neff + kc + 1.0) / ns_f) - np.log(1.0 + (neff + kc) / ns_f)
        base_sh_log = np.log(1.0 + gam_f * sh_c)
        for _ in range(n_cand + 1):
            j = int(np.argmax(ub))
            if last_eval[j] == step:
                selected.append(j); used[j] = True; ub[j] = -1e18
                cur_sim = np.maximum(cur_sim, sim_cc[j])
                kc[cells[j]] += 1.0; sh_c[cells[j]] += sf[j]
                break
            cj = cells[j]
            f_gain = float(np.dot(u_weights, np.maximum(0.0, sim_cc[j] - cur_sim)))
            v_gain = w_void * float(cell_void_vec[cj])
            s_gain = w_sh_cell * float(np.log(1.0 + gam_f * (sh_c[cj] + sf[j])) - base_sh_log[cj])
            ub[j] = -1e18 if used[j] else (f_gain + v_gain + s_gain)
            last_eval[j] = step
    return np.asarray(selected, dtype=int)


class FastProteinALMLP(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.l1 = nn.Linear(d_in, 96)
        self.l2 = nn.Linear(96, 64)
        self.hd = nn.Linear(64, 2)

    def feat(self, x):
        return F.gelu(self.l2(F.gelu(self.l1(x))))

    def forward(self, x):
        return self.hd(self.feat(x))


_HIS7_SHARED = {}


def _run_his7_rotated_seed_worker(args) -> list[dict]:
    torch.set_num_threads(1)
    seed_idx, seed = args
    X_in = _HIS7_SHARED["X_in"]
    y_bin = _HIS7_SHARED["y_bin"]
    cells_all = _HIS7_SHARED["cells_all"]

    def fit_al(X_tr_arr, y_tr_arr, sd):
        torch.manual_seed(sd); np.random.seed(sd)
        net = FastProteinALMLP(X_in.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=4e-4)
        Xt = torch.from_numpy(X_tr_arr); yt = torch.from_numpy(y_tr_arr)
        net.train()
        for _ in range(28):
            opt.zero_grad(); F.cross_entropy(net(Xt), yt).backward(); opt.step()
        net.eval()
        return net

    rot = int(seed_idx % 5)
    base_regimes = [
        ("Iso300_4of5_Void_Rotated", [(150, 150), (0, 0),   (0, 0),   (0, 0),   (0, 0)]),
        ("Iso300_3of5_Void_Rotated", [(75, 75),   (0, 0),   (0, 0),   (0, 0),   (75, 75)]),
        ("Iso300_1of5_Void_Rotated", [(38, 38),   (0, 0),   (37, 37), (38, 38), (37, 37)]),
        ("Iso300_0Void_Skewed_Rotated", [(54, 54), (6, 6),  (15, 15), (37, 37), (38, 38)]),
        ("Iso300_0Void_Uniform",     [(30, 30),   (30, 30), (30, 30), (30, 30), (30, 30)]),
    ]

    rng = np.random.default_rng(seed)
    pool_pos, pool_neg, cand_list, test_list = {}, {}, [], []
    for c in range(5):
        c_ix = np.flatnonzero(cells_all == c)
        rng.shuffle(c_ix)
        test_list.append(c_ix[:350])
        cand_list.append(c_ix[350:700])
        rem = c_ix[700:]
        pool_pos[c] = rem[y_bin[rem] == 1]
        pool_neg[c] = rem[y_bin[rem] == 0]

    te_ix = np.concatenate(test_list)
    ca_ix = np.concatenate(cand_list)
    X_te, y_te = X_in[te_ix], y_bin[te_ix]
    X_ca, y_ca, c_ca = X_in[ca_ix], y_bin[ca_ix], cells_all[ca_ix]
    E_ca_dense = X_ca[:, -15:].astype(np.float64)
    B_WELLS = 48

    out_rows = []
    for r_nm, base_alloc in base_regimes:
        alloc = [base_alloc[(c - rot) % 5] for c in range(5)]
        assert sum(p for p, _ in alloc) == 150 and sum(n for _, n in alloc) == 150

        init_ix = []
        neff = np.zeros(5, dtype=np.float64)
        for c, (np_c, nn_c) in enumerate(alloc):
            if np_c > 0:
                init_ix.append(pool_pos[c][:np_c])
            if nn_c > 0:
                init_ix.append(pool_neg[c][:nn_c])
            neff[c] = float(np_c + nn_c)
        init_ix = np.concatenate(init_ix)

        base_net = fit_al(X_in[init_ix], y_bin[init_ix], seed)
        with torch.no_grad():
            H_ca = base_net.feat(torch.from_numpy(X_ca)).numpy().astype(np.float64)
            H_ba = base_net.feat(torch.from_numpy(X_in[init_ix])).numpy().astype(np.float64)
            P_ca = F.softmax(base_net.hd(torch.from_numpy(H_ca.astype(np.float32))), dim=-1).numpy()

        top2_ca = sbt.top2_margin(P_ca)
        sf_ca = np.exp(-top2_ca / 0.25)
        cs_mean = np.array([sf_ca[c_ca == c].mean() for c in range(5)])
        lhat = sbt.compute_calibrated_void_shear_index(neff, cs_mean, n_star=12.0)
        gshear = 1.0 / (1.0 + (5.0 / max(lhat, 1e-6)) ** 3)

        Z_ca = np.hstack([E_ca_dense * 1.5, H_ca * 0.25])
        Z_ba = np.hstack([X_in[init_ix, -15:].astype(np.float64) * 1.5, H_ba * 0.25])

        r_pol = np.random.default_rng(seed * 100 + len(r_nm))
        ix_rand = r_pol.choice(len(ca_ix), size=B_WELLS, replace=False)
        quotas_cov = [10, 10, 10, 9, 9]
        ix_cov = np.concatenate([r_pol.choice(np.flatnonzero(c_ca == c), size=quotas_cov[(c - rot) % 5], replace=False) for c in range(5)])

        nc2 = np.sum(Z_ca ** 2, axis=1); nb2 = np.sum(Z_ba ** 2, axis=1)
        md2 = np.min(np.maximum(0.0, nc2[:, None] + nb2[None, :] - 2.0 * (Z_ca @ Z_ba.T)), axis=1)
        ix_core = []; us_c = np.zeros(len(ca_ix), bool)
        for _ in range(B_WELLS):
            bi = int(np.argmax(np.where(us_c, -1.0, md2)))
            ix_core.append(bi); us_c[bi] = True
            md2 = np.minimum(md2, np.maximum(0.0, nc2 + nc2[bi] - 2.0 * (Z_ca @ Z_ca[bi])))
        ix_core = np.asarray(ix_core, int)

        ix_haz = np.argsort(-sf_ca)[:B_WELLS]

        yh_c = np.argmax(P_ca, axis=1); res_c = P_ca.copy(); res_c[np.arange(len(P_ca)), yh_c] -= 1.0
        G_c = (res_c[:, :, None] * H_ca[:, None, :]).reshape(len(P_ca), -1)
        gn2 = np.sum(G_c ** 2, axis=1); f0 = int(np.argmax(gn2)); ix_bdg = [f0]
        md_g = np.maximum(0.0, gn2 + gn2[f0] - 2.0 * (G_c @ G_c[f0])); md_g[f0] = 0.0
        for _ in range(1, B_WELLS):
            bi = int(r_pol.choice(len(G_c), p=md_g / max(float(md_g.sum()), 1e-12)))
            ix_bdg.append(bi)
            md_g = np.minimum(md_g, np.maximum(0.0, gn2 + gn2[bi] - 2.0 * (G_c @ G_c[bi]))); md_g[ix_bdg] = 0.0
        ix_bdg = np.asarray(ix_bdg, int)

        ix_fix50 = celf_submodular_select_fixed_gate(
            X_candidates=Z_ca, X_existing=Z_ba, candidate_cells=c_ca,
            prior_cell_counts=neff, candidate_shear=sf_ca, budget=B_WELLS,
            fixed_gshear=0.50, n_star=12.0, gamma_shear=0.5,
        )
        ix_adap = sbt.lambda_adaptive_facility_select(
            X_candidates=Z_ca, X_existing=Z_ba, candidate_cells=c_ca,
            prior_cell_counts=neff, candidate_shear=sf_ca, budget=B_WELLS,
            lambda_crit=5.0, n_star=12.0, gamma_shear=0.5,
        )

        void_blocks = [c for c, (np_c, nn_c) in enumerate(alloc) if (np_c + nn_c) == 0]
        for pol_name, sel_ix in [
            ("Random", ix_rand),
            ("Coverage", ix_cov),
            ("CoreSet", ix_core),
            ("Hazard", ix_haz),
            ("BADGE", ix_bdg),
            ("Fixed_50_50_Static_Hybrid", ix_fix50),
            ("Lambda_Adaptive", ix_adap),
        ]:
            tr_aug_X = np.vstack([X_in[init_ix], X_ca[sel_ix]])
            tr_aug_y = np.concatenate([y_bin[init_ix], y_ca[sel_ix]])
            net_up = fit_al(tr_aug_X, tr_aug_y, seed)
            with torch.no_grad():
                P_te = F.softmax(net_up(torch.from_numpy(X_te)), dim=-1).numpy()
            err_pct = float(np.mean(np.argmax(P_te, axis=1) != y_te) * 100.0)
            top80_ix = np.argsort(-P_te[:, 1])[:80]
            top80_hits = int(np.sum(y_te[top80_ix] == 1))
            top80_dud_fdr = float(np.mean(y_te[top80_ix] == 0) * 100.0)
            hi80 = P_te[:, 1] >= 0.80
            p80_dud_fdr = float(np.mean(y_te[hi80] == 0) * 100.0) if np.any(hi80) else 0.0
            void_alloc_frac = float(np.mean(np.isin(c_ca[sel_ix], void_blocks))) if void_blocks else 0.0

            out_rows.append({
                "seed": seed,
                "rotation_offset": rot,
                "void_blocks": ";".join(f"B{c+1}" for c in void_blocks) if void_blocks else "None",
                "regime": r_nm,
                "N_0_fixed": 300,
                "pos_ratio_fixed": 0.50,
                "lambda_hat_cal": round(lhat, 4),
                "g_shear_adaptive": round(gshear, 4),
                "policy": pol_name,
                "test_err_pct": err_pct,
                "top80_functional_hits": top80_hits,
                "top80_fixed_dud_fdr_pct": top80_dud_fdr,
                "p80_dud_fdr_pct": p80_dud_fdr,
                "void_alloc_frac": void_alloc_frac,
            })
    return out_rows


class GlobalEpistasisSpline(nn.Module):
    def __init__(self, d_in: int, n_knots: int = 16):
        super().__init__()
        self.linear = nn.Linear(d_in, 1)
        self.knots = nn.Parameter(torch.linspace(-3.0, 3.0, n_knots))
        self.log_slopes = nn.Parameter(torch.zeros(n_knots))
        self.log_weights = nn.Parameter(torch.full((n_knots,), -1.0))
        self.lin_pos = nn.Parameter(torch.tensor(0.0))
        self.out_bias = nn.Parameter(torch.tensor(0.0))
        self.cont_scale = nn.Parameter(torch.tensor(1.0))
        self.cont_bias = nn.Parameter(torch.tensor(0.0))

    def forward_logit(self, x: torch.Tensor):
        phi = self.linear(x).squeeze(-1)
        w = F.softplus(self.log_weights)
        s = F.softplus(self.log_slopes) + 0.2
        g = self.out_bias + F.softplus(self.lin_pos) * phi + torch.sum(
            w[None, :] * torch.tanh(s[None, :] * (phi[:, None] - self.knots[None, :])), dim=-1
        )
        return g, phi


class DiscreteSeqMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.norm1(F.gelu(self.fc1(x)))
        h2 = self.norm2(F.gelu(self.fc2(h1)))
        return self.head(h2)


class BoundedLogitRegressor:
    def __init__(self, alpha: float = 3.0):
        self.alpha = float(alpha)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ < 1e-8] = 1.0
        Xs = (X - self.mu_) / self.sd_

        def fg(theta):
            w, b = theta[:-1], theta[-1]
            z = np.clip(Xs @ w + b, -30.0, 30.0)
            p = expit(z)
            nll = -np.sum(y * np.log(p + 1e-15) + (1.0 - y) * np.log(1.0 - p + 1e-15))
            reg = 0.5 * self.alpha * np.sum(w ** 2)
            diff = p - y
            return float(nll + reg), np.append(Xs.T @ diff + self.alpha * w, float(np.sum(diff)))

        p_bar = float(np.clip(np.mean(y), 1e-3, 1.0 - 1e-3))
        init = np.zeros(Xs.shape[1] + 1)
        init[-1] = np.log(p_bar / (1.0 - p_bar))
        res = minimize(fg, init, jac=True, method="L-BFGS-B")
        self.w_, self.b_ = res.x[:-1], float(res.x[-1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        return expit(np.clip(Xs @ self.w_ + self.b_, -30.0, 30.0))


def _fit_ge_and_calibrated_mlp(df, X_bin, y_bin, y_cont, k_arr, sub_to_id, seed: int):
    rng = np.random.default_rng(seed)
    low1 = np.flatnonzero(k_arr == 1)
    low2 = np.flatnonzero(k_arr == 2)
    rng.shuffle(low2)
    n_tr2, n_cal2 = int(0.55 * len(low2)), int(0.10 * len(low2))
    tr_ix = np.concatenate([low1, low2[:n_tr2]])
    cal_ix = low2[n_tr2:n_tr2 + n_cal2]
    used = np.zeros(len(df), dtype=bool)
    used[tr_ix] = True; used[cal_ix] = True

    torch.manual_seed(seed)
    yc_norm = (y_cont - y_cont[tr_ix].mean()) / (y_cont[tr_ix].std() + 1e-6)
    ge = GlobalEpistasisSpline(X_bin.shape[1], n_knots=16)
    opt_g = torch.optim.AdamW(ge.parameters(), lr=8e-3, weight_decay=1e-4)
    X_tr = torch.from_numpy(X_bin[tr_ix])
    yb_tr = torch.from_numpy(y_bin[tr_ix].astype(np.float32))
    yc_tr = torch.from_numpy(yc_norm[tr_ix])
    for _ in range(42):
        perm = torch.randperm(len(X_tr))
        for s in range(0, len(X_tr), 256):
            b = perm[s:s + 256]
            opt_g.zero_grad()
            lg, _ = ge.forward_logit(X_tr[b])
            pc = ge.cont_bias + F.softplus(ge.cont_scale) * torch.sigmoid(lg)
            (F.binary_cross_entropy_with_logits(lg, yb_tr[b]) + 0.5 * F.mse_loss(pc, yc_tr[b])).backward()
            opt_g.step()
    ge.eval()
    probs_g, phis_g = [], []
    with torch.no_grad():
        for s in range(0, len(X_bin), 4096):
            lg, ph = ge.forward_logit(torch.from_numpy(X_bin[s:s + 4096]))
            p1 = torch.sigmoid(lg).numpy()
            probs_g.append(np.column_stack([1.0 - p1, p1]))
            phis_g.append(ph.numpy())
    p_ge = np.vstack(probs_g); phi_ge = np.concatenate(phis_g)
    single_w = ge.linear.weight.detach().numpy().ravel()

    torch.manual_seed(seed)
    mlp = DiscreteSeqMLP(X_bin.shape[1], hidden=128)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=2.5e-3, weight_decay=1e-4)
    ym_tr = torch.from_numpy(y_bin[tr_ix])
    for _ in range(28):
        perm = torch.randperm(len(X_tr))
        for s in range(0, len(X_tr), 256):
            b = perm[s:s + 256]
            opt_m.zero_grad()
            F.cross_entropy(mlp(X_tr[b]), ym_tr[b]).backward()
            opt_m.step()
    mlp.eval()
    lg_list = []
    with torch.no_grad():
        for s in range(0, len(X_bin), 4096):
            lg_list.append(mlp(torch.from_numpy(X_bin[s:s + 4096])).numpy())
    logits = np.vstack(lg_list)
    dz_cal = np.abs(logits[cal_ix, 1] - logits[cal_ix, 0])
    tau = float(np.median(dz_cal) / 1.5)
    sl = logits / max(tau, 1e-4)
    ex = np.exp(sl - sl.max(axis=1, keepdims=True))
    p_mlp = ex / ex.sum(axis=1, keepdims=True)

    pos_destab: dict[int, list[float]] = {}
    for tok, idx in sub_to_id.items():
        pos_destab.setdefault(int(tok[1:-1]), []).append(-float(single_w[idx]))
    pos_score = {p: float(np.mean(v)) for p, v in pos_destab.items()}
    frag = np.array([max(pos_score.get(p, 0.0) for p in ps_l) for ps_l in df["positions"]], dtype=np.float64)
    return p_mlp, p_ge, phi_ge, frag, used


def _extract_5level_features(pm_prev, pm_curr, pg_prev, pg_curr, phig_prev, phig_curr, phys_curr, k_curr: int):
    mp_v, mc_v = ps.top2_margin(pm_prev), ps.top2_margin(pm_curr)
    pcc = np.clip(pm_curr, 1e-6, 1.0 - 1e-6)
    ppc = np.clip(pm_prev, 1e-6, 1.0 - 1e-6)
    ec = float(np.mean(-np.sum(pcc * np.log(pcc), axis=1)))
    ep = float(np.mean(-np.sum(ppc * np.log(ppc), axis=1)))
    f0 = np.array([
        float(k_curr) / 5.0, float(np.mean(phys_curr[:, 0])), float(np.mean(phys_curr[:, 1])),
        float(np.mean(1.0 - np.max(pg_curr, axis=1))), float(-(np.mean(phig_curr) - np.mean(phig_prev))),
    ], dtype=np.float64)
    f1 = np.array([float(1.0 - np.mean(mc_v)), ec], dtype=np.float64)
    f2 = np.array([float(np.mean(mc_v) - np.mean(mp_v)), float(ec - ep)], dtype=np.float64)
    m1p = mp_v[np.argmax(pm_prev, axis=1) == 1]
    m1c = mc_v[np.argmax(pm_curr, axis=1) == 1]
    if len(m1p) < 6: m1p = mp_v
    if len(m1c) < 6: m1c = mc_v
    f3 = np.array([float(1.0 - np.quantile(m1c, 0.20)), float(np.quantile(m1c, 0.20) - np.quantile(m1p, 0.20))], dtype=np.float64)
    phcm_st = ps.class_stratified_monge_ot_phcm(pm_prev, pm_curr, num_quantiles=48, horizon=1.5, delta=0.55)
    ot_f = ps.monge_1d_ot_step(m1p, m1c, num_quantiles=48, horizon=1.5, delta=0.55)
    f4 = np.array([float(phcm_st), float(ot_f.phcm_ot)], dtype=np.float64)
    return f0, f1, f2, f3, f4


def _build_natural_cohorts(dms_key: str, df, phys, y_bin, k_arr, pm, pg, phig, used):
    doms, subs = [], []
    for i, (ms, ps_l) in enumerate(zip(df["muts_list"], df["positions"])):
        if used[i]:
            doms.append("USED"); subs.append("USED"); continue
        if dms_key == "avgfp_pure_halves":
            if all(p <= 119 for p in ps_l):
                doms.append("Pure_NHalf"); subs.append(f"N_{ps_l[0] // 12}")
            elif all(p > 119 for p in ps_l):
                doms.append("Pure_CHalf"); subs.append(f"C_{ps_l[0] // 12}")
            else:
                doms.append("SKIP"); subs.append("SKIP")
        elif dms_key == "aav2_natural":
            doms.append("AAV2"); subs.append(f"AAV_pos{ps_l[0]}")
    steps = [(2, 3, 4), (3, 4, 5)] if dms_key != "aav2_natural" else [(3, 4, 5), (4, 5, 6)]
    min_n = 8 if dms_key == "avgfp_pure_halves" else 15
    dfw = pd.DataFrame({"ix": np.arange(len(df)), "dom": doms, "sub": subs, "k": k_arr})
    dfw = dfw[~dfw["dom"].isin(["USED", "SKIP"])]
    recs = []
    for (dom, sub), grp in dfw.groupby(["dom", "sub"]):
        by_k = {kv: g["ix"].to_numpy() for kv, g in grp.groupby("k")}
        for kp, kc, kn in steps:
            if kp in by_k and kc in by_k and kn in by_k:
                ip, ic, inx = by_k[kp], by_k[kc], by_k[kn]
                if len(ip) >= min_n and len(ic) >= min_n and len(inx) >= min_n:
                    f0, f1, f2, f3, f4 = _extract_5level_features(pm[ip], pm[ic], pg[ip], pg[ic], phig[ip], phig[ic], phys[ic], kc)
                    yh_n = np.argmax(pm[inx], axis=1)
                    err_n = float(np.mean(yh_n != y_bin[inx]))
                    dud_n = float(np.mean(y_bin[inx][yh_n == 1] == 0)) if np.any(yh_n == 1) else err_n
                    recs.append({"dom": dom, "k_curr": kc, "dud_next": dud_n, "f0": f0, "f1": f1, "f2": f2, "f3": f3, "f4": f4})
    return recs


def _build_pocket_shear_cohorts(df, phys, y_bin, k_arr, pm, pg, phig, frag, used, seed: int):
    rng = np.random.default_rng(seed)
    doms = []
    for i, ps_l in enumerate(df["positions"]):
        if used[i]: doms.append("USED")
        elif all(p <= 119 for p in ps_l): doms.append("Pure_NHalf")
        elif all(p > 119 for p in ps_l): doms.append("Pure_CHalf")
        else: doms.append("SKIP")
    recs = []
    for dom in ["Pure_CHalf", "Pure_NHalf"]:
        dom_ix = np.flatnonzero(np.array(doms) == dom)
        for kp, kc, kn in [(2, 3, 4), (3, 4, 5)]:
            ip_all, ic_all, in_all = dom_ix[k_arr[dom_ix] == kp], dom_ix[k_arr[dom_ix] == kc], dom_ix[k_arr[dom_ix] == kn]
            nc = min(16, len(ip_all) // 24, len(ic_all) // 24, len(in_all) // 24)
            if nc < 4: continue
            def _sp(pool):
                med = np.median(frag[pool])
                co = pool[frag[pool] <= med].copy(); pk = pool[frag[pool] > med].copy()
                rng.shuffle(co); rng.shuffle(pk)
                return list(co), list(pk)
            cp, pp = _sp(ip_all); cc, pc = _sp(ic_all); cn, pn = _sp(in_all)
            w_sz = min(40, len(ip_all) // nc, len(ic_all) // nc, len(in_all) // nc)
            for r_pk in np.linspace(0.05, 0.85, nc):
                npk = min(int(round(w_sz * r_pk)), len(pp), len(pc), len(pn))
                nco = min(w_sz - npk, len(cp), len(cc), len(cn))
                if npk + nco < 18: continue
                ip = np.array([pp.pop() for _ in range(npk)] + [cp.pop() for _ in range(nco)], int)
                ic = np.array([pc.pop() for _ in range(npk)] + [cc.pop() for _ in range(nco)], int)
                inx = np.array([pn.pop() for _ in range(npk)] + [cn.pop() for _ in range(nco)], int)
                f0, f1, f2, f3, f4 = _extract_5level_features(pm[ip], pm[ic], pg[ip], pg[ic], phig[ip], phig[ic], phys[ic], kc)
                yh_n = np.argmax(pm[inx], axis=1)
                err_n = float(np.mean(yh_n != y_bin[inx]))
                dud_n = float(np.mean(y_bin[inx][yh_n == 1] == 0)) if np.any(yh_n == 1) else err_n
                recs.append({"dom": dom, "k_curr": kc, "dud_next": dud_n, "f0": f0, "f1": f1, "f2": f2, "f3": f3, "f4": f4})
    return recs


_TRANSFER_SHARED = {}


def _run_transfer_seed_worker(seed: int) -> list[dict]:
    torch.set_num_threads(1)
    df_gfp, Xg, phg, yg, ycg, kg, subg = _TRANSFER_SHARED["gfp"]
    df_aav, Xa, pha, ya, yca, ka, suba = _TRANSFER_SHARED["aav"]

    pm_g, pg_g, phig_g, frag_g, used_g = _fit_ge_and_calibrated_mlp(df_gfp, Xg, yg, ycg, kg, subg, seed)
    pm_a, pg_a, phig_a, _, used_a = _fit_ge_and_calibrated_mlp(df_aav, Xa, ya, yca, ka, suba, seed)

    recs_gfp = _build_natural_cohorts("avgfp_pure_halves", df_gfp, phg, yg, kg, pm_g, pg_g, phig_g, used_g)
    recs_aav = _build_natural_cohorts("aav2_natural", df_aav, pha, ya, ka, pm_a, pg_a, phig_a, used_a)
    recs_pkt = _build_pocket_shear_cohorts(df_gfp, phg, yg, kg, pm_g, pg_g, phig_g, frag_g, used_g, seed)

    nh = [r for r in recs_gfp if r["dom"] == "Pure_NHalf"]
    ch = [r for r in recs_gfp if r["dom"] == "Pure_CHalf"]
    nh_p = [r for r in recs_pkt if r["dom"] == "Pure_NHalf"]
    ch_p = [r for r in recs_pkt if r["dom"] == "Pure_CHalf"]

    tasks = [
        ("avGFP_Pure_NHalf_to_Pure_CHalf_Natural", nh, ch),
        ("avGFP_Pure_NHalf_to_Pure_CHalf_PocketShear", nh_p, ch_p),
        ("FrozenReadout_avGFP_to_AAV2_All45", recs_gfp, recs_aav),
        ("FrozenReadout_avGFP_to_AAV2_Fixed_k4", [r for r in recs_gfp if r["k_curr"] == 3], [r for r in recs_aav if r["k_curr"] == 4]),
    ]

    def _mat(rs, mode):
        out = []
        for r in rs:
            f0, f1, f2, f3, f4 = r["f0"], r["f1"], r["f2"], r["f3"], r["f4"]
            if mode == "G_L0_Bio_GE_Bounded": out.append(f0)
            elif mode == "G_L1_Static_Neural_Bounded": out.append(np.r_[f0, f1])
            elif mode == "G_L2_Mean_Dyn_Bounded": out.append(np.r_[f0, f1, f2])
            elif mode == "G_L3_TailQuant_Bounded": out.append(np.r_[f0, f1, f2, f3])
            elif mode == "G_L4_Full_OT_PHCM_Bounded": out.append(np.r_[f0, f1, f2, f3, f4])
            elif mode == "Standalone_2D_Static_f1": out.append(f1)
            elif mode == "Standalone_2D_TailQuant_f3": out.append(f3)
            elif mode == "Standalone_2D_OT_PHCM_f4": out.append(f4)
            elif mode == "Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4": out.append(np.r_[f3, f4])
        return np.asarray(out, dtype=np.float64)

    rows = []
    for t_name, tr_r, te_r in tasks:
        y_tr = np.array([r["dud_next"] for r in tr_r], dtype=np.float64)
        y_te = np.array([r["dud_next"] for r in te_r], dtype=np.float64)
        for b_nm, bp in [
            ("Const_0.50_Baseline", np.full_like(y_te, 0.50)),
            ("Source_Mean_Baseline", np.full_like(y_te, float(np.mean(y_tr)))),
        ]:
            rows.append({
                "task": t_name, "seed": seed, "model": b_nm,
                "rmse": float(np.sqrt(np.mean((bp - y_te) ** 2))), "spearman_rho": 0.0,
            })
        for m_key in [
            "G_L0_Bio_GE_Bounded", "G_L1_Static_Neural_Bounded", "G_L2_Mean_Dyn_Bounded",
            "G_L3_TailQuant_Bounded", "G_L4_Full_OT_PHCM_Bounded",
            "Standalone_2D_Static_f1", "Standalone_2D_TailQuant_f3",
            "Standalone_2D_OT_PHCM_f4", "Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4",
        ]:
            yh = BoundedLogitRegressor(alpha=3.0).fit(_mat(tr_r, m_key), y_tr).predict(_mat(te_r, m_key))
            rho_v = float(spearmanr(y_te, yh).statistic) if np.std(yh) > 1e-10 else 0.0
            rows.append({
                "task": t_name, "seed": seed, "model": m_key,
                "rmse": float(np.sqrt(np.mean((yh - y_te) ** 2))), "spearman_rho": rho_v,
            })
    return rows


def main():
    t0_all = time.time()
    print("=== Stage 3: Complete 2x2 Genetics Factorial, Layerwise k-Decodability & Rotated HIS7 Controls ===")

    # PART 1: Complete 2x2 Factorial + Linear k-Decodability + Within-k
    t1 = time.time()
    csv_2x2_p = FINAL_DIR / "stage3_layernorm_2x2_and_k_decodability.csv"
    if csv_2x2_p.exists() and not FORCE_ALL:
        df_2x2 = pd.read_csv(csv_2x2_p)
        print(f"[1/4] Loaded existing local 2x2 LayerNorm x Explicit-k Factorial ({len(df_2x2)} rows) in {time.time() - t1:.2f}s.")
    else:
        benchmarks = [
            ("avGFP", "GFP_AEQVI_Sarkisyan_2016"),
            ("AAV2_Capsid", "CAPSD_AAV2S_Sinai_2021"),
            ("GB1_Domain", "SPG1_STRSG_Wu_2016"),
            ("cgreGFP", "D7PM05_CLYGR_Somermeyer_2022"),
        ]
        with mp.get_context("fork").Pool(4) as pool:
            res_2x2 = pool.map(_run_2x2_protein_worker, benchmarks)
        df_2x2 = pd.DataFrame([r for sub in res_2x2 for r in sub])
        df_2x2.to_csv(csv_2x2_p, index=False)
        df_2x2.to_csv(LOCKED_DIR / "stage3_layernorm_2x2_and_k_decodability.csv", index=False)

    # PART 2: Unfiltered All-496,137-Sequence HIS7 Disjointness Audit (496,108 in 5 major blocks + 29 minor)
    t2 = time.time()
    df_his_unfiltered = load_dms_raw("HIS7_YEAST_Pokusaeva_2019", k_max_cap=None)
    n_total_unfiltered = int(len(df_his_unfiltered))
    max_k_unfiltered = int(df_his_unfiltered["k"].max())
    assert n_total_unfiltered == 496137, f"Expected all 496,137 unfiltered HIS7 sequences, got {n_total_unfiltered}!"

    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb: parent[rb] = ra
            else: parent[ra] = rb

    for ps_l in df_his_unfiltered["positions"]:
        for p in ps_l:
            if p not in parent:
                parent[p] = p
        for p in ps_l[1:]:
            union(ps_l[0], p)

    comps = defaultdict(set)
    for p in sorted(parent):
        comps[find(p)].add(p)

    comp_counts = {r: 0 for r in comps}
    for ps_l in df_his_unfiltered["positions"]:
        comp_counts[find(ps_l[0])] += 1

    major_roots = [r for r in sorted(comps) if comp_counts[r] >= 1000]
    minor_roots = [r for r in sorted(comps) if comp_counts[r] < 1000]
    assert len(major_roots) == 5
    n_5major_unfiltered = sum(int(comp_counts[r]) for r in major_roots)
    n_minor_unfiltered = sum(int(comp_counts[r]) for r in minor_roots)
    assert n_5major_unfiltered == 496108 and n_minor_unfiltered == 29

    pos_to_blk = {}
    blk_pos_sets = {}
    for b_idx, r in enumerate(major_roots):
        blk_pos_sets[b_idx] = comps[r]
        for p in comps[r]:
            pos_to_blk[p] = b_idx

    inter_rows = []
    for a in range(5):
        r_root = major_roots[a]
        row = {
            "block": f"Block_B{a+1}_pos_{min(blk_pos_sets[a])}_{max(blk_pos_sets[a])}",
            "pokusaeva_segments": ["S1 (6..25)", "S3-S4 (56..95)", "S5-S6 (96..125)", "S7-S8 (136..170)", "S9-S12 (171..211)"][a],
            "n_residues": len(blk_pos_sets[a]),
            "n_variants_all_k_unfiltered": int(comp_counts[r_root]),
        }
        for b in range(5):
            inter = len(blk_pos_sets[a] & blk_pos_sets[b])
            if a != b:
                assert inter == 0
            row[f"intersect_B{b+1}"] = inter
        inter_rows.append(row)
    df_inter = pd.DataFrame(inter_rows)
    df_inter.to_csv(FINAL_DIR / "stage3_his7_all496108_disjoint_audit.csv", index=False)
    df_inter.to_csv(LOCKED_DIR / "stage3_his7_all496108_disjoint_audit.csv", index=False)

    cross_block_all = 0
    for ps_l in df_his_unfiltered["positions"]:
        bs = {pos_to_blk.get(p, -1) for p in ps_l}
        if -1 not in bs and len(bs) > 1:
            cross_block_all += 1
    assert cross_block_all == 0

    audit_json = {
        "dms_id": "HIS7_YEAST_Pokusaeva_2019",
        "k_pre_filter_applied": None,
        "total_raw_sequences_audited": n_total_unfiltered,
        "five_major_blocks_sequences_all_k": n_5major_unfiltered,
        "minor_segment_50_55_sequences_all_k": n_minor_unfiltered,
        "max_mutation_order_k_audited": max_k_unfiltered,
        "total_connected_residue_components": len(comps),
        "n_major_experimental_blocks": len(major_roots),
        "major_block_sequence_counts": [int(comp_counts[r]) for r in major_roots],
        "minor_block_sequence_counts": [int(comp_counts[r]) for r in minor_roots],
        "cross_block_genotypes_across_all_496137": cross_block_all,
        "off_diagonal_residue_overlap_sum": 0,
    }
    with open(FINAL_DIR / "stage3_his7_all496108_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_json, f, indent=2)
    with open(LOCKED_DIR / "stage3_his7_all496108_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_json, f, indent=2)
    print(f"\n[2/4] Unfiltered All-496,137 (496,108 in 5 Major Blocks + 29 Minor) HIS7 Audit completed in {time.time() - t2:.1f}s:")
    print(json.dumps(audit_json, indent=2))

    # PART 3: 10-Seed Rotated-Segment Iso-Budget HIS7 + Fixed 50:50 Mix
    t3 = time.time()
    df_his_k7 = df_his_unfiltered[df_his_unfiltered["k"] <= 7].copy().reset_index(drop=True)
    blk_assign = []
    for ps_l in df_his_k7["positions"]:
        bs = {pos_to_blk.get(p, -1) for p in ps_l}
        blk_assign.append(-1 if (-1 in bs) else next(iter(bs)))
    df_his_k7["cell"] = blk_assign
    df_clean = df_his_k7[df_his_k7["cell"] >= 0].reset_index(drop=True)

    rng_base = np.random.default_rng(2026)
    keep = [rng_base.choice(np.flatnonzero(df_clean["cell"].to_numpy() == c_id), size=2600, replace=False) for c_id in range(5)]
    df_sub = df_clean.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)

    cells_all = df_sub["cell"].to_numpy(int)
    muts_list = df_sub["muts_list"].tolist()
    all_subs = sorted({m for ms in muts_list for m in ms})
    sub_to_id = {m: i for i, m in enumerate(all_subs)}
    X_bin = np.zeros((len(df_sub), len(all_subs)), dtype=np.float32)
    E_blk = np.zeros((len(df_sub), 15), dtype=np.float64)
    for i, ms in enumerate(muts_list):
        c = cells_all[i]
        for m in ms:
            X_bin[i, sub_to_id[m]] = 1.0
            wa, ma = m[0], m[-1]
            E_blk[i, c * 3 + 0] += 1.0
            E_blk[i, c * 3 + 1] += abs(KD_HYDRO.get(ma, 0.0) - KD_HYDRO.get(wa, 0.0)) / 9.0
            E_blk[i, c * 3 + 2] += abs(VOL_NORM.get(ma, 0.5) - VOL_NORM.get(wa, 0.5))
    E_blk = E_blk / (np.std(E_blk, axis=0, keepdims=True) + 0.15)
    X_in = np.hstack([X_bin, 0.5 * E_blk.astype(np.float32)])
    y_bin_h = df_sub["DMS_score_bin"].to_numpy(np.int64)

    _HIS7_SHARED["X_in"] = X_in
    _HIS7_SHARED["y_bin"] = y_bin_h
    _HIS7_SHARED["cells_all"] = cells_all

    with mp.get_context("fork").Pool(5) as pool:
        res_iso = pool.map(_run_his7_rotated_seed_worker, list(enumerate(SEEDS_10)))
    df_iso = pd.DataFrame([r for sub in res_iso for r in sub])
    df_iso.to_csv(FINAL_DIR / "stage3_his7_rotated_isobudget_and_fixed_mix.csv", index=False)
    df_iso.to_csv(LOCKED_DIR / "stage3_his7_rotated_isobudget_and_fixed_mix.csv", index=False)

    piv_err = df_iso.groupby(["regime", "policy"], sort=False)["test_err_pct"].mean().unstack()
    best_per_reg = piv_err.min(axis=1)
    regret_5reg = piv_err.sub(best_per_reg, axis=0).max(axis=0)
    grand_iso = df_iso.groupby("policy", sort=False)[["test_err_pct", "top80_functional_hits", "top80_fixed_dud_fdr_pct", "p80_dud_fdr_pct"]].mean()
    grand_iso["worst_regime_regret_pp"] = regret_5reg

    seed_iso = df_iso.groupby(["seed", "policy"])["test_err_pct"].mean().unstack()
    iso_st_rows = []
    for cmp_p in ["Random", "Coverage", "CoreSet", "Hazard", "BADGE", "Fixed_50_50_Static_Hybrid"]:
        a = seed_iso["Lambda_Adaptive"].to_numpy()
        b = seed_iso[cmp_p].to_numpy()
        t_s, p_s = ttest_rel(a, b)
        iso_st_rows.append({
            "comparator": cmp_p,
            "Lambda_Adaptive_mean_err": round(float(a.mean()), 3),
            "comp_mean_err": round(float(b.mean()), 3),
            "diff_pp": round(float((a - b).mean()), 3),
            "paired_t": round(float(t_s), 4),
            "raw_p": float(p_s),
            "Lambda_Adaptive_regret_pp": round(float(regret_5reg["Lambda_Adaptive"]), 3),
            "comp_regret_pp": round(float(regret_5reg[cmp_p]), 3),
            "Lambda_Adaptive_top80_hits": round(float(grand_iso.loc["Lambda_Adaptive", "top80_functional_hits"]), 2),
            "comp_top80_hits": round(float(grand_iso.loc[cmp_p, "top80_functional_hits"]), 2),
        })
    df_iso_st = pd.DataFrame(iso_st_rows)
    df_iso_st.to_csv(FINAL_DIR / "stage3_his7_rotated_isobudget_paired_tests.csv", index=False)
    df_iso_st.to_csv(LOCKED_DIR / "stage3_his7_rotated_isobudget_paired_tests.csv", index=False)

    print(f"\n[3/4] 10-Seed Rotated-Segment Iso-Budget HIS7 + Fixed 50:50 Static Hybrid completed in {time.time() - t3:.1f}s:")
    print(piv_err.round(2).to_string())
    print("\n[Rotated Iso-Budget Grand Summary Across All Metrics]:")
    print(grand_iso.round(2).to_string())
    print("\n[Rotated Iso-Budget 10-Seed Paired Tests]:")
    print(df_iso_st.to_string(index=False))

    # PART 4: Bounded [0, 1] Cross-Domain & Cross-Protein Monitor Transfer
    t4 = time.time()
    df_gfp = load_dms_raw("GFP_AEQVI_Sarkisyan_2016", k_max_cap=7)
    _TRANSFER_SHARED["gfp"] = (df_gfp, *encode_discrete_sequences(df_gfp))
    df_aav = load_dms_raw("CAPSD_AAV2S_Sinai_2021", k_max_cap=7)
    _TRANSFER_SHARED["aav"] = (df_aav, *encode_discrete_sequences(df_aav))

    with mp.get_context("fork").Pool(5) as pool:
        res_tr = pool.map(_run_transfer_seed_worker, SEEDS_5)
    df_bt = pd.DataFrame([r for sub in res_tr for r in sub])
    df_bt.to_csv(FINAL_DIR / "stage3_bounded_cross_protein_transfer.csv", index=False)
    df_bt.to_csv(LOCKED_DIR / "stage3_bounded_cross_protein_transfer.csv", index=False)

    bt_stats = []
    for tk, grp in df_bt.groupby("task", sort=False):
        for ref_m, cmp_m in [
            ("G_L1_Static_Neural_Bounded", "G_L0_Bio_GE_Bounded"),
            ("G_L4_Full_OT_PHCM_Bounded", "G_L0_Bio_GE_Bounded"),
            ("G_L4_Full_OT_PHCM_Bounded", "G_L1_Static_Neural_Bounded"),
            ("G_L4_Full_OT_PHCM_Bounded", "G_L2_Mean_Dyn_Bounded"),
            ("G_L4_Full_OT_PHCM_Bounded", "G_L3_TailQuant_Bounded"),
            ("G_L4_Full_OT_PHCM_Bounded", "Source_Mean_Baseline"),
            ("Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4", "Standalone_2D_TailQuant_f3"),
            ("Standalone_2D_OT_PHCM_f4", "Standalone_2D_TailQuant_f3"),
        ]:
            va = grp[grp["model"] == ref_m].sort_values("seed")["rmse"].to_numpy()
            vb = grp[grp["model"] == cmp_m].sort_values("seed")["rmse"].to_numpy()
            t_v, p_v = ttest_rel(va, vb)
            bt_stats.append({
                "task": tk, "ref": ref_m, "comp": cmp_m,
                "ref_rmse": round(float(va.mean()), 4), "comp_rmse": round(float(vb.mean()), 4),
                "diff_rmse": round(float((va - vb).mean()), 4), "paired_t": round(float(t_v), 4),
                "raw_p": float(p_v),
            })
    df_bt_st = pd.DataFrame(bt_stats)
    df_bt_st.to_csv(FINAL_DIR / "stage3_bounded_cross_protein_transfer_paired_tests.csv", index=False)
    df_bt_st.to_csv(LOCKED_DIR / "stage3_bounded_cross_protein_transfer_paired_tests.csv", index=False)

    print(f"\n[4/4] Bounded [0, 1] Cross-Protein Transfer completed in {time.time() - t4:.1f}s:")
    print(df_bt.groupby(["task", "model"], sort=False)[["rmse", "spearman_rho"]].mean().round(4).to_string())
    print("\n[Bounded Cross-Protein Paired Tests]:")
    print(df_bt_st.to_string(index=False))
    print(f"\nTotal Stage 3 elapsed: {time.time() - t0_all:.1f}s")




def run(config):
    global FINAL_DIR, LOCKED_DIR, SHARDS, FORCE_ALL
    FINAL_DIR = config.output_dir
    LOCKED_DIR = config.output_dir
    SHARDS = sorted(str(p) for p in (config.data_root / "proteingym").glob("proteingym_dms_*.parquet"))
    FORCE_ALL = config.force_all
    main()
