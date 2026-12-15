#!/usr/bin/env python3
"""Natural-prior four-protein offline acquisition replay.

Retains avGFP, HIS7, GB1 and AAV2 replay and paired tests. The obsolete report
consolidator and its unrelated extra model fit are not executed.
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel

from pathlib import Path
from .._common import REPO_ROOT
from bt_monitor import phase_space as ps
from .run_genetics_natural_shell_and_ge import (
    AA_LIST, KD_HYDRO, VOL_NORM, SEEDS, load_dms_raw, fit_neural_recipe, encode_discrete_sequences
)

OUT_DIR = None


class FastALMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 80):
        super().__init__()
        self.f1 = nn.Linear(d_in, hidden)
        self.n1 = nn.LayerNorm(hidden)
        self.f2 = nn.Linear(hidden, 40)
        self.n2 = nn.LayerNorm(40)
        self.hd = nn.Linear(40, 2)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.n2(F.gelu(self.f2(self.n1(F.gelu(self.f1(x))))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hd(self.embed(x))


def train_eval_subset(X_mat: np.ndarray, y_arr: np.ndarray, tr_ix: np.ndarray, eval_ix: np.ndarray,
                      seed: int, epochs: int = 24, return_embed: bool = False):
    torch.manual_seed(seed)
    m = FastALMLP(X_mat.shape[1], hidden=80)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X_mat[tr_ix])
    yt = torch.from_numpy(y_arr[tr_ix])
    bs = min(256, max(64, len(tr_ix) // 3))
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), bs):
            b = perm[s:s + bs]
            opt.zero_grad()
            F.cross_entropy(m(Xt[b]), yt[b]).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        xe = torch.from_numpy(X_mat[eval_ix])
        emb = m.embed(xe)
        pr = F.softmax(m.hd(emb), dim=-1).numpy()
        if return_embed:
            return pr, emb.numpy()
        return pr


def main():
    t0 = time.time()
    print("[G3-3] Running Optimized 5-Seed 48-Well Plate Active-Learning Replay across avGFP, HIS7, GB1 & AAV2...")
    al_benchmarks = [
        ("avGFP", "GFP_AEQVI_Sarkisyan_2016"),
        ("HIS7_Enzyme", "HIS7_YEAST_Pokusaeva_2019"),
        ("GB1_Domain", "SPG1_STRSG_Wu_2016"),
        ("AAV2_Capsid", "CAPSD_AAV2S_Sinai_2021"),
    ]
    strats = ["Lambda_Adaptive", "Coverage", "CoreSet", "Hazard", "BADGE", "Random"]
    regime_names = ["R0_SevereVoid", "R1_ModVoid", "R2_Transition", "R3_ModShear", "R4_DenseShear"]
    budget = 48
    all_rows = []

    for b_short, dms_id in al_benchmarks:
        tb = time.time()
        df_raw = load_dms_raw(dms_id, k_max_cap=7)
        if b_short == "HIS7_Enzyme":
            def _h_seg(ps_l):
                p0 = ps_l[0]
                if p0 <= 25: return 0
                if 50 <= p0 <= 55: return -1
                if 56 <= p0 <= 95: return 1
                if 96 <= p0 <= 125: return 2
                if 136 <= p0 <= 170: return 3
                return 4
            df_raw["cell"] = [_h_seg(ps_l) for ps_l in df_raw["positions"]]
            df_raw = df_raw[df_raw["cell"] >= 0].reset_index(drop=True)
        elif b_short == "avGFP":
            edges = [45, 90, 135, 185]
            df_raw["cell"] = [int(np.searchsorted(edges, np.mean(ps_l))) for ps_l in df_raw["positions"]]
        elif b_short == "AAV2_Capsid":
            edges = [565, 570, 575, 581]
            df_raw["cell"] = [int(np.searchsorted(edges, np.mean(ps_l))) for ps_l in df_raw["positions"]]
        else:
            aa_grp = {a: i % 5 for i, a in enumerate(AA_LIST)}
            df_raw["cell"] = [aa_grp.get(ms[0][-1], 0) for ms in df_raw["muts_list"]]

        rng_base = np.random.default_rng(2026)
        keep = []
        for _, grp in df_raw.groupby("cell"):
            ix = grp.index.to_numpy()
            if len(ix) > 2600:
                ix = rng_base.choice(ix, size=2600, replace=False)
            keep.append(ix)
        df = df_raw.loc[np.sort(np.concatenate(keep))].reset_index(drop=True)
        num_cells = 5
        cells_all = df["cell"].to_numpy(int)
        muts_list = df["muts_list"].tolist()
        all_subs = sorted({m for ms in muts_list for m in ms})
        sub_to_id = {m: i for i, m in enumerate(all_subs)}
        X_bin = np.zeros((len(df), len(all_subs)), dtype=np.float32)
        E_struct = np.zeros((len(df), num_cells * 3), dtype=np.float64)
        for i, ms in enumerate(muts_list):
            c = cells_all[i]
            for m in ms:
                X_bin[i, sub_to_id[m]] = 1.0
                wa, ma = m[0], m[-1]
                E_struct[i, c * 3 + 0] += 1.0
                E_struct[i, c * 3 + 1] += abs(KD_HYDRO.get(ma, 0.0) - KD_HYDRO.get(wa, 0.0)) / 9.0
                E_struct[i, c * 3 + 2] += abs(VOL_NORM.get(ma, 0.5) - VOL_NORM.get(wa, 0.5))
        E_struct = E_struct / (np.std(E_struct, axis=0, keepdims=True) + 0.15)
        X_in = np.hstack([X_bin, 0.5 * E_struct.astype(np.float32)])
        y_bin = df["DMS_score_bin"].to_numpy(np.int64)

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            pool_by_c, test_list = {}, []
            for c in range(num_cells):
                c_ix = np.flatnonzero(cells_all == c)
                rng.shuffle(c_ix)
                sp = int(0.70 * len(c_ix))
                pool_by_c[c] = c_ix[:sp]
                test_list.append(c_ix[sp:sp + 400])
            test_ix = np.concatenate(test_list)

            c_bal = int(np.argmin([abs(np.mean(y_bin[pool_by_c[c]]) - 0.50) for c in range(num_cells)]))
            q0 = [0] * num_cells; q0[c_bal] = 120
            q1 = [0] * num_cells; q1[c_bal] = 90; q1[(c_bal + 1) % num_cells] = 90
            q2 = [12] * num_cells; q2[c_bal] = 16
            q3 = [65] * num_cells
            q4 = [180] * num_cells
            specs = [q0, q1, q2, q3, q4]

            seed_err_mat = np.zeros((len(specs), len(strats)), dtype=np.float64)
            seed_recs_tmp = []

            for r_idx, (r_name, quotas) in enumerate(zip(regime_names, specs)):
                prior_ix = np.array([x for c in range(num_cells) for x in pool_by_c[c][:quotas[c]]], dtype=int)
                U_ix = np.array([x for c in range(num_cells) for x in pool_by_c[c][quotas[c]:quotas[c] + 350]], dtype=int)

                p_cand, H_cand = train_eval_subset(X_in, y_bin, prior_ix, U_ix, seed=seed, epochs=24, return_embed=True)
                m_cand = ps.top2_margin(p_cand)
                cand_shear = np.exp(-m_cand / 0.22) * (1.0 - m_cand)
                E_cand, E_exist = E_struct[U_ix], E_struct[prior_ix]
                cand_cells = cells_all[U_ix]
                prior_counts = np.array([np.sum(cells_all[prior_ix] == c) for c in range(num_cells)], dtype=np.float64)
                cs = np.array([cand_shear[cand_cells == c].mean() for c in range(num_cells)])
                lam_hat = ps.compute_calibrated_void_shear_index(prior_counts, cs, n_star=14.0)

                for s_idx, st in enumerate(strats):
                    if st == "Lambda_Adaptive":
                        sel = ps.lambda_adaptive_facility_select(
                            E_cand, E_exist, cand_cells, prior_counts, cand_shear,
                            budget=budget, lambda_crit=2.8, n_star=14.0, gamma_shear=0.8
                        )
                    elif st == "Coverage":
                        sel = ps.lambda_adaptive_facility_select(
                            E_cand, E_exist, cand_cells, prior_counts, cand_shear,
                            budget=budget, lambda_crit=1e9, n_star=14.0, gamma_shear=0.8
                        )
                    elif st == "Hazard":
                        sel = np.argsort(-cand_shear)[:budget]
                    elif st == "CoreSet":
                        dmin = np.min(((E_cand[:, None, :] - E_exist[None, :, :]) ** 2).sum(-1), axis=1)
                        picks = []
                        for _ in range(budget):
                            j = int(np.argmax(dmin)); picks.append(j)
                            dmin = np.minimum(dmin, ((E_cand - E_cand[j]) ** 2).sum(-1)); dmin[j] = -1.0
                        sel = np.array(picks, dtype=int)
                    elif st == "BADGE":
                        yh_c = (p_cand[:, 1] >= 0.5).astype(np.float64)
                        G = ((p_cand[:, 1] - yh_c)[:, None]) * H_cand
                        d2 = np.sum(G ** 2, axis=1)
                        picks = []
                        rb = np.random.default_rng(seed + r_idx * 17)
                        for bi in range(budget):
                            j = int(np.argmax(d2)) if (bi == 0 or d2.sum() <= 1e-12) else int(rb.choice(len(U_ix), p=d2 / d2.sum()))
                            picks.append(j)
                            d2 = np.minimum(d2, ((G - G[j]) ** 2).sum(-1)); d2[j] = 0.0
                        sel = np.array(picks, dtype=int)
                    else:
                        sel = rng.choice(len(U_ix), size=budget, replace=False)

                    acq_ix = U_ix[sel]
                    p_te = train_eval_subset(X_in, y_bin, np.concatenate([prior_ix, acq_ix]), test_ix, seed=seed, epochs=24)
                    err_pct = float(np.mean(np.argmax(p_te, axis=1) != y_bin[test_ix]) * 100.0)
                    top80 = test_ix[np.argsort(-p_te[:, 1])[:80]]
                    hits80 = int(np.sum(y_bin[top80] == 1))
                    hi_c = test_ix[p_te[:, 1] >= 0.80]
                    dud_pct = float(np.mean(y_bin[hi_c] == 0) * 100.0) if len(hi_c) > 0 else 100.0
                    acq_func_hits = int(np.sum(y_bin[acq_ix] == 1))

                    seed_err_mat[r_idx, s_idx] = err_pct
                    seed_recs_tmp.append({
                        "benchmark": b_short, "dms_id": dms_id, "seed": seed,
                        "regime": r_name, "lambda_hat": lam_hat, "strategy": st,
                        "post_update_err_pct": err_pct,
                        "top80_prioritized_hits": hits80,
                        "high_conf_dud_fdr_pct": dud_pct,
                        "acquired_plate_hits_of_48": acq_func_hits,
                    })

            seed_regrets = ps.minimax_regime_regret(seed_err_mat)
            regret_map = dict(zip(strats, seed_regrets))
            for rec in seed_recs_tmp:
                rec["seed_worst_regime_regret_pp"] = float(regret_map[rec["strategy"]])
                all_rows.append(rec)

        df_sub = pd.DataFrame([r for r in all_rows if r["benchmark"] == b_short])
        print(f"  [{b_short}] finished in {time.time()-tb:.1f}s:")
        for st in strats:
            sg = df_sub[df_sub["strategy"] == st]
            by_seed_err = sg.groupby("seed")["post_update_err_pct"].mean()
            by_seed_reg = sg.groupby("seed")["seed_worst_regime_regret_pp"].first()
            by_seed_hit = sg.groupby("seed")["top80_prioritized_hits"].mean()
            by_seed_dud = sg.groupby("seed")["high_conf_dud_fdr_pct"].mean()
            print(f"    {st:16s} | mean_err={by_seed_err.mean():5.2f}±{by_seed_err.std(ddof=1):4.2f}% "
                  f"| worst_regret={by_seed_reg.mean():4.2f}±{by_seed_reg.std(ddof=1):4.2f}pp "
                  f"| top80_hits={by_seed_hit.mean():4.1f}/80 "
                  f"| dud_FDR={by_seed_dud.mean():5.2f}%")

    df_g3 = pd.DataFrame(all_rows)
    df_g3.to_csv(os.path.join(OUT_DIR, "genetics_his7_natural_prior_replay.csv"), index=False)

    al_tests = []
    for b_short, grp in df_g3.groupby("benchmark", sort=False):
        piv_err = grp.groupby(["seed", "strategy"])["post_update_err_pct"].mean().unstack()
        piv_reg = grp.groupby(["seed", "strategy"])["seed_worst_regime_regret_pp"].first().unstack()
        for ref_st in ["Coverage", "CoreSet", "Hazard", "BADGE", "Random"]:
            d_e = piv_err["Lambda_Adaptive"].to_numpy() - piv_err[ref_st].to_numpy()
            te, pe = ttest_rel(piv_err["Lambda_Adaptive"].to_numpy(), piv_err[ref_st].to_numpy())
            d_r = piv_reg["Lambda_Adaptive"].to_numpy() - piv_reg[ref_st].to_numpy()
            tr_s, pr_s = ttest_rel(piv_reg["Lambda_Adaptive"].to_numpy(), piv_reg[ref_st].to_numpy())
            al_tests.append({
                "benchmark": b_short,
                "contrast": f"Lambda_Adaptive_vs_{ref_st}",
                "mean_delta_err_pp": float(np.mean(d_e)),
                "sd_delta_err_pp": float(np.std(d_e, ddof=1)),
                "t_stat_err": float(te),
                "p_two_sided_err": float(pe),
                "mean_delta_worst_regret_pp": float(np.mean(d_r)),
                "sd_delta_worst_regret_pp": float(np.std(d_r, ddof=1)),
                "t_stat_worst_regret": float(tr_s),
                "p_two_sided_worst_regret": float(pr_s),
            })
    df_p3 = pd.DataFrame(al_tests)
    df_p3["p_holm_worst_regret"] = ps.holm_bonferroni_adjust(df_p3["p_two_sided_worst_regret"].fillna(1.0).to_numpy())
    df_p3["q_bh_fdr_worst_regret"] = ps.benjamini_hochberg_fdr(df_p3["p_two_sided_worst_regret"].fillna(1.0).to_numpy())
    df_p3.to_csv(os.path.join(OUT_DIR, "genetics_his7_natural_prior_replay_paired_tests.csv"), index=False)


    print(f"Completed natural-prior replay and paired tests in {time.time() - t0:.1f}s")


def run(config):
    global OUT_DIR
    from . import run_genetics_natural_shell_and_ge as ge
    ge.configure(config)
    OUT_DIR = str(config.output_dir)
    main()
