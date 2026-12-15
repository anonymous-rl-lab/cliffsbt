#!/usr/bin/env python3
"""Observed discrete-variant neural recipes and global-epistasis adaptation.

This v6 entry retains the supplied G3-1 computation and helpers only. Superseded
unbounded transfer/acquisition modules and their consolidator are excluded.
Each base model is fitted on target-protein low-order labels; no new assays are
performed. See docs/EXPERIMENTS_V6.md for source and validation scope.
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from scipy.stats import pearsonr, spearmanr, ttest_rel

from pathlib import Path
from .._common import REPO_ROOT
from bt_monitor import phase_space as ps

SHARDS = []
OUT_DIR = None

SEEDS = [31, 37, 41, 43, 47]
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


def load_dms_raw(dms_id: str, k_max_cap: int = 8) -> pd.DataFrame:
    dfs = [pd.read_parquet(s, filters=[("DMS_id", "==", dms_id)]) for s in SHARDS]
    df = pd.concat([d for d in dfs if len(d)], ignore_index=True)
    muts = df["mutant"].str.split(":").tolist()
    df["k"] = [len(ms) for ms in muts]
    df = df[df["k"] <= k_max_cap].reset_index(drop=True)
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
    phys = np.zeros((n_rows, 3), dtype=np.float64)  # [mean_dHydro, mean_dVol, mean_dCharge]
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


class GlobalEpistasisSpline(nn.Module):
    """Monotone-spline global-epistasis adaptation, following Otwinowski et al. (2018):
    Additive site-specific latent potential phi(x) = b_0 + sum_{s in x} theta_s
    passed through a strictly monotone multi-hinge nonlinearity g(phi).
    """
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
    """Sequence-to-functionality classifier comparing scale-normalizing LayerNorm vs norm-preserving Bi-Lipschitz SN."""
    def __init__(self, d_in: int, hidden: int = 128, mode: str = "ln_ce", c_lip: float = 4.0):
        super().__init__()
        self.mode = mode
        self.c_lip = c_lip
        if mode == "bilip_sn_ls":
            self.fc1 = spectral_norm(nn.Linear(d_in, hidden))
            self.fc2 = spectral_norm(nn.Linear(hidden, hidden))
            self.head = spectral_norm(nn.Linear(hidden, 2))
        else:
            self.fc1 = nn.Linear(d_in, hidden)
            self.norm1 = nn.LayerNorm(hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.norm2 = nn.LayerNorm(hidden)
            self.head = nn.Linear(hidden, 2)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "bilip_sn_ls":
            h1 = F.gelu(self.c_lip * self.fc1(x))
            return 0.65 * h1 + 0.35 * F.gelu(self.c_lip * self.fc2(h1))
        h1 = self.norm1(F.gelu(self.fc1(x)))
        return self.norm2(F.gelu(self.fc2(h1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        return (self.c_lip * self.head(h)) if self.mode == "bilip_sn_ls" else self.head(h)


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


def fit_ge_spline(X_bin: np.ndarray, y_bin: np.ndarray, y_cont: np.ndarray, tr_ix: np.ndarray, seed: int):
    torch.manual_seed(seed)
    yc_norm = (y_cont - y_cont[tr_ix].mean()) / (y_cont[tr_ix].std() + 1e-6)
    ge = GlobalEpistasisSpline(X_bin.shape[1], n_knots=16)
    opt = torch.optim.AdamW(ge.parameters(), lr=8e-3, weight_decay=1e-4)
    X_tr = torch.from_numpy(X_bin[tr_ix])
    yb_tr = torch.from_numpy(y_bin[tr_ix].astype(np.float32))
    yc_tr = torch.from_numpy(yc_norm[tr_ix])
    for _ in range(42):
        perm = torch.randperm(len(X_tr))
        for s in range(0, len(X_tr), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            lg, _ = ge.forward_logit(X_tr[b])
            pc = ge.cont_bias + F.softplus(ge.cont_scale) * torch.sigmoid(lg)
            loss = F.binary_cross_entropy_with_logits(lg, yb_tr[b]) + 0.5 * F.mse_loss(pc, yc_tr[b])
            loss.backward()
            opt.step()
    ge.eval()
    probs, phis = [], []
    with torch.no_grad():
        for s in range(0, len(X_bin), 4096):
            lg, ph = ge.forward_logit(torch.from_numpy(X_bin[s:s + 4096]))
            p1 = torch.sigmoid(lg).numpy()
            probs.append(np.column_stack([1.0 - p1, p1]))
            phis.append(ph.numpy())
    single_w = ge.linear.weight.detach().numpy().ravel()
    return np.vstack(probs), np.concatenate(phis), single_w


def fit_neural_recipe(X_bin: np.ndarray, y_bin: np.ndarray, tr_ix: np.ndarray, mode: str, ls: float, seed: int, epochs: int = 28):
    torch.manual_seed(seed)
    model = DiscreteSeqMLP(X_bin.shape[1], hidden=128, mode=mode, c_lip=4.0)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    X_tr = torch.from_numpy(X_bin[tr_ix])
    y_tr = torch.from_numpy(y_bin[tr_ix])
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr))
        for s in range(0, len(X_tr), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            loss = F.cross_entropy(model(X_tr[b]), y_tr[b], label_smoothing=ls)
            loss.backward()
            opt.step()
    model.eval()
    logits_list = []
    with torch.no_grad():
        for s in range(0, len(X_bin), 4096):
            logits_list.append(model(torch.from_numpy(X_bin[s:s + 4096])).numpy())
    logits = np.vstack(logits_list)
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    return probs, logits


# ==============================================================================
# EXPERIMENT G3-1: 100% Legal Discrete Multi-Mutant Extrapolation & Biophysical GE Baseline
# ==============================================================================
def run_g3_1():
    print("\n[G3-1] Running 100% Legal Discrete Multi-Mutant Extrapolation & Biophysical Global-Epistasis Comparison...")
    benchmarks = [
        ("avGFP", "GFP_AEQVI_Sarkisyan_2016"),
        ("AAV2_Capsid", "CAPSD_AAV2S_Sinai_2021"),
        ("GB1_Domain", "SPG1_STRSG_Wu_2016"),
        ("cgreGFP", "D7PM05_CLYGR_Somermeyer_2022"),
    ]
    rows = []
    regime_diag_records = []

    for b_short, dms_id in benchmarks:
        df_full = load_dms_raw(dms_id, k_max_cap=7)
        # Subsample GB1 k=4 (121,174 -> 25,000 fixed deterministic subset) for memory speed while keeping 100% k<=3
        if dms_id == "SPG1_STRSG_Wu_2016":
            rng0 = np.random.default_rng(2026)
            ix_le3 = df_full.index[df_full["k"] <= 3].to_numpy()
            ix_k4 = rng0.choice(df_full.index[df_full["k"] == 4].to_numpy(), size=25000, replace=False)
            df = df_full.loc[np.sort(np.concatenate([ix_le3, ix_k4]))].reset_index(drop=True)
        else:
            df = df_full

        X_bin, phys, y_bin, y_cont, k_arr, _ = encode_discrete_sequences(df)
        # Pre-index legal single-to-double discrete edges (m1) -> (m1:m2) in measured DMS table!
        single_map = {df["mutant"].iloc[i]: i for i in np.flatnonzero(k_arr == 1)}
        legal_1to2_pairs = []
        for i2 in np.flatnonzero(k_arr == 2):
            m_a, m_b = df["muts_list"].iloc[i2]
            if m_a in single_map:
                legal_1to2_pairs.append((single_map[m_a], i2))
            if m_b in single_map:
                legal_1to2_pairs.append((single_map[m_b], i2))
        legal_1to2_pairs = np.array(legal_1to2_pairs[:4000], dtype=int) if len(legal_1to2_pairs) else np.zeros((0, 2), dtype=int)

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            low_ix = np.flatnonzero(k_arr <= 2)
            rng.shuffle(low_ix)
            n_tr = int(0.80 * len(low_ix))
            tr_ix, va_ix = low_ix[:n_tr], low_ix[n_tr:]

            p_ge, _, _ = fit_ge_spline(X_bin, y_bin, y_cont, tr_ix, seed=seed)
            p_ln_ce, _ = fit_neural_recipe(X_bin, y_bin, tr_ix, "ln_ce", 0.0, seed=seed)
            p_ln_ls, _ = fit_neural_recipe(X_bin, y_bin, tr_ix, "ln_ls", 0.08, seed=seed)
            p_bilip, _ = fit_neural_recipe(X_bin, y_bin, tr_ix, "bilip_sn_ls", 0.08, seed=seed)

            if b_short == "AAV2_Capsid" and seed == SEEDS[0]:
                rep23 = ps.regime_confounder_diagnostic(p_ln_ce[k_arr == 2], p_ln_ce[k_arr == 3])
                rep34 = ps.regime_confounder_diagnostic(p_ln_ce[k_arr == 3], p_ln_ce[k_arr == 4])
                regime_diag_records.append({
                    "benchmark": b_short,
                    "k2_to_k3_prior_tv_shock": rep23.prior_tv_shock,
                    "k3_to_k4_prior_tv_shock": rep34.prior_tv_shock,
                })

            models = [
                ("Global_Epistasis_Spline", p_ge),
                ("Unconstrained_LN_CE", p_ln_ce),
                ("Unconstrained_LN_LS", p_ln_ls),
                ("BiLip_SN_LS", p_bilip),
            ]
            for m_name, probs in models:
                yhat = np.argmax(probs, axis=1)
                err_k2_val = float(np.mean(yhat[va_ix] != y_bin[va_ix]) * 100.0)
                signed_prob_m = probs[np.arange(len(y_bin)), y_bin] - probs[np.arange(len(y_bin)), 1 - y_bin]
                pos_va = signed_prob_m[va_ix][signed_prob_m[va_ix] > 0]
                cv_prob_m = float(np.std(pos_va, ddof=1) / np.mean(pos_va)) if len(pos_va) > 2 else 0.0

                # Real legal 1->2 discrete step margin change on measured (single, double) pairs
                unlab_m = ps.top2_margin(probs)
                if len(legal_1to2_pairs) > 0:
                    legal_step_drop = float(np.mean(unlab_m[legal_1to2_pairs[:, 0]] - unlab_m[legal_1to2_pairs[:, 1]]))
                else:
                    legal_step_drop = 0.0

                err_by_k = {2: err_k2_val}
                for kv in [3, 4, 5, 6, 7]:
                    ix_k = np.flatnonzero(k_arr == kv)
                    if len(ix_k) >= 20:
                        err_by_k[kv] = float(np.mean(yhat[ix_k] != y_bin[ix_k]) * 100.0)

                ks_avail = sorted(err_by_k.keys())
                jumps_2 = [err_by_k[k2] - err_by_k[k1] for k1 in ks_avail for k2 in ks_avail if k2 - k1 == 2]
                jumps_1 = [err_by_k[k2] - err_by_k[k1] for k1 in ks_avail for k2 in ks_avail if k2 - k1 == 1]
                max_jump = float(max(jumps_2)) if len(jumps_2) > 0 else float(max(jumps_1))

                hi_mask = (k_arr >= 3) & (probs[:, 1] >= 0.80)
                high_conf_fdr = float(np.mean(y_bin[hi_mask] == 0) * 100.0) if np.any(hi_mask) else 0.0
                ece_high_k = compute_ece(probs[k_arr >= 3, 1], y_bin[k_arr >= 3]) * 100.0
                mean_err_high_k = float(np.mean(yhat[k_arr >= 3] != y_bin[k_arr >= 3]) * 100.0)

                rows.append({
                    "benchmark": b_short,
                    "dms_id": dms_id,
                    "seed": seed,
                    "model": m_name,
                    "val_k_le_2_err_pct": err_k2_val,
                    "clean_pos_prob_margin_cv": cv_prob_m,
                    "legal_1to2_margin_drop": legal_step_drop,
                    "err_k3_pct": err_by_k.get(3, np.nan),
                    "err_k4_pct": err_by_k.get(4, np.nan),
                    "err_k5_pct": err_by_k.get(5, np.nan),
                    "err_k6_pct": err_by_k.get(6, np.nan),
                    "mean_high_k_err_pct": mean_err_high_k,
                    "max_discrete_2shell_jump_pp": max_jump,
                    "high_conf_dud_fdr_p80_pct": high_conf_fdr,
                    "high_k_ece_pct": ece_high_k,
                })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(OUT_DIR, "genetics_natural_discrete_shell_ge.csv"), index=False)
    for b_short, grp in df_out.groupby("benchmark", sort=False):
        print(f"  [{b_short}] 5-seed mean summary:")
        agg = grp.groupby("model", sort=False)[
            ["val_k_le_2_err_pct", "clean_pos_prob_margin_cv", "mean_high_k_err_pct", "max_discrete_2shell_jump_pp", "high_conf_dud_fdr_p80_pct", "high_k_ece_pct"]
        ].agg(["mean", "std"])
        for m_name in ["Global_Epistasis_Spline", "Unconstrained_LN_CE", "Unconstrained_LN_LS", "BiLip_SN_LS"]:
            r = agg.loc[m_name]
            print(f"    {m_name:24s} | k<=2 err={r[('val_k_le_2_err_pct','mean')]:5.2f}±{r[('val_k_le_2_err_pct','std')]:4.2f}% "
                  f"| CV(m+)={r[('clean_pos_prob_margin_cv','mean')]:.3f} "
                  f"| k>=3 err={r[('mean_high_k_err_pct','mean')]:5.2f}% "
                  f"| 2-shell jump={r[('max_discrete_2shell_jump_pp','mean')]:5.2f}pp "
                  f"| Dud FDR(p>=0.8)={r[('high_conf_dud_fdr_p80_pct','mean')]:5.2f}%")
    return df_out, regime_diag_records


def configure(config):
    global SHARDS, OUT_DIR
    SHARDS = sorted(str(p) for p in (config.data_root / "proteingym").glob("proteingym_dms_*.parquet"))
    OUT_DIR = str(config.output_dir)


def run(config):
    configure(config)
    run_g3_1()
