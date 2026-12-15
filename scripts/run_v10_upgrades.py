#!/usr/bin/env python3
"""Repo-relative support-allocation runner and certificate-table verifier.

Supports:
  * `--verify-cached`: Check required result tables and fixed-total identity cases,
    and recompute the complete conditional certificate table from declared inputs.
    Source-file checksums and paired-statistics derivation belong to the top-level
    reproduction pipeline.
  * `--run-his7-spatial`: Re-runs the isomorphic fixed-total (`Iso300` & `Iso500`) 5-block
    spatial-support distribution study on HIS7 fresh confirmation seeds (73..113, 5 rotations/seed).
  * `--run-cert-table`: Recomputes the exact 3-tier certificate scaling table (`Prop. S1.6`,
    `Cor. S1.7`, `Prop. S1.8 / Eq. 4`) across N in [256..131072].
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bt_monitor as btm
from bt_monitor import certificates as cc

EXPECTED_V10_FILES = [
    "v10_iso192_spatial_support_mechanism_rows.csv",
    "v10_iso192_spatial_support_summary.csv",
    "v10_1_his7_fixed_total_spatial_support_rows.csv",
    "v10_1_his7_fixed_total_spatial_support_summary.csv",
    "v10_rf_unsupervised_cells_all_rows.csv",
    "v10_his7_unsupervised_cells_all_rows.csv",
    "v10_closed_loop_phcm_acquisition_rows.csv",
    "v10_holdout8_zero_cliff_and_supervised_cal_rows.csv",
    "v10_holdout8_calibration_protocol_summary.csv",
    "v10_prop_s1_5_five_term_decomposition.csv",
    "v10_three_tier_certificate_tightness.csv",
]


def _gate(lam: float) -> float:
    return 0.0 if lam <= 0.0 else 1.0 / (1.0 + (5.0 / max(float(lam), 1e-6)) ** 3)


CERTIFICATE_PARAMETERS = {
    "role": "deterministic illustration of conditional discrepancy radii, not an empirical coverage experiment",
    "bound_target": "absolute discrepancy |Delta R - empirical PHCM|",
    "one_sided_conversion": "Delta R <= min(1, empirical PHCM + discrepancy radius)",
    "batch_sizes": [256, 512, 2048, 8192, 32768, 131072],
    "horizons": [1.0, 3.0],
    "small_ball_constants": [0.8, 1.0, 1.5],
    "delta": 0.35,
    "ramp_epsilon": 0.01,
    "prev_error_cap": 0.015,
    "curr_error_cap": 0.020,
    "crossover_l1_cap": 0.004,
    "jump_cap": 0.010,
    "remainder_cap": 0.008,
    "small_ball_radius": 0.35,
    "alpha_prev": 0.025,
    "alpha_curr": 0.025,
    "alpha_caps": 0.0,
    "alpha_risk": 0.05,
    "grid_construction": "u_i=(i+0.5)/N; m_prev=clip(0.06+0.80*u_i,0,1); m_curr=clip(m_prev-0.025/H,0,1)",
    "interpretation": "Caps and small-ball constants are stipulated inputs. Deterministic arrays illustrate the formula's dependence on N, H and L_Z. No universal sample-size threshold or coverage frequency is inferred.",
    "rate": "The W1-DKW sampling contribution is O(N^-1/4) through the square-root tube when its interior optimizer is feasible. Fixed structural caps need not vanish as N grows.",
}


def certificate_scaling_table() -> pd.DataFrame:
    """Recompute all rows from explicitly declared conditional inputs."""
    p = CERTIFICATE_PARAMETERS
    rows = []
    for h_val in p["horizons"]:
        for l_z in p["small_ball_constants"]:
            for n in p["batch_sizes"]:
                u = (np.arange(n) + 0.5) / n
                m_prev = np.clip(0.06 + 0.80 * u, 0.0, 1.0)
                m_curr = np.clip(m_prev - (0.025 / h_val), 0.0, 1.0)
                fp = cc.finite_panel_certificate(
                    m_prev, m_curr, horizon=h_val, delta=p["delta"], ramp_epsilon=p["ramp_epsilon"],
                    prev_error_rate_ub=p["prev_error_cap"], curr_error_rate_ub=p["curr_error_cap"],
                    crossover_l1_ub=p["crossover_l1_cap"], out_of_band_jump_ub=p["jump_cap"],
                    remainder_abs_ub=p["remainder_cap"], same_latent_panel=True,
                    assume_empirical_caps_valid=True,
                )
                iid = cc.iid_panel_population_transfer(
                    fp, alpha_risk=p["alpha_risk"], alpha_caps=p["alpha_caps"],
                    iid_trajectories=True, fixed_time_and_horizon=True,
                )
                pop = cc.population_plugin_certificate(
                    m_prev, m_curr, horizon=h_val, delta=p["delta"], ramp_epsilon=p["ramp_epsilon"],
                    prev_population_error_ub=p["prev_error_cap"], curr_population_error_ub=p["curr_error_cap"],
                    population_crossover_l1_ub=p["crossover_l1_cap"], population_out_of_band_jump_ub=p["jump_cap"],
                    population_remainder_abs_ub=p["remainder_cap"], projected_small_ball_L=l_z,
                    projected_small_ball_radius=p["small_ball_radius"], alpha_prev=p["alpha_prev"], alpha_curr=p["alpha_curr"],
                    alpha_caps=p["alpha_caps"], iid_within_each_batch=True,
                    assume_population_conditions_valid=True, fixed_model_time_and_horizon=True,
                )
                rows.append({
                    "horizon_H": h_val, "subdensity_L_Z": l_z, "batch_size_N": n,
                    "dkw_eps_curr": round(pop["dkw_epsilon_curr"], 5),
                    "hoeffding_slack": round(iid["hoeffding_slack"], 5),
                    "finite_panel_bound_S1_6": round(fp["conditional_bound"], 4),
                    "paired_iid_bound_S1_7": round(iid["conditional_bound"], 4),
                    "unpaired_wdkw_tube": round(pop["tube"]["bound"], 4),
                    "unpaired_wdkw_bound_Eq4": round(pop["conditional_bound"], 4),
                    "discrepancy_radius_lt_1": bool(pop["conditional_bound"] < 1.0),
                    "empirical_phcm": round(pop["observable"]["phcm"], 8),
                    "unpaired_risk_change_upper": round(pop["risk_change_upper"], 8),
                    "risk_change_upper_lt_1": bool(pop["risk_change_upper"] < 1.0),
                })
    return pd.DataFrame(rows)


def run_cert_table(out_dir: Path) -> pd.DataFrame:
    df = certificate_scaling_table()
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "v10_three_tier_certificate_tightness.csv", index=False)
    (out_dir / "certificate_parameters.json").write_text(
        json.dumps(CERTIFICATE_PARAMETERS, indent=2) + "\n", encoding="utf-8"
    )
    return df


def run_his7_spatial_mechanism(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    import torch
    import torch.nn.functional as F
    from experiments.reproduction._impl import run_stage3_genetics_2x2_decodability_and_rotated_his7 as HIS

    his_cache = np.load(ROOT / "data/v9/inputs/his7/benchmark_arrays.npz", allow_pickle=False)
    his_x, his_y, his_cells = his_cache["X_in"], his_cache["y_bin"], his_cache["cells_all"]
    fresh_seeds = [73, 79, 83, 89, 97, 101, 103, 107, 109, 113]
    protocols = [
        ("Iso300", 300, [
            ("4/5 empty (300,0,0,0,0)", 0, 4, [(150, 150), (0, 0), (0, 0), (0, 0), (0, 0)]),
            ("3/5 empty (150,150,0,0,0)", 0, 3, [(75, 75), (75, 75), (0, 0), (0, 0), (0, 0)]),
            ("2/5 empty (100,100,100,0,0)", 0, 2, [(50, 50), (50, 50), (50, 50), (0, 0), (0, 0)]),
            ("0 empty, skewed (108..12)", 12, 0, [(54, 54), (38, 38), (37, 37), (15, 15), (6, 6)]),
            ("0 empty, uniform (60x5)", 60, 0, [(30, 30)] * 5),
        ]),
        ("Iso500", 500, [
            ("4/5 empty (500,0,0,0,0)", 0, 4, [(250, 250), (0, 0), (0, 0), (0, 0), (0, 0)]),
            ("3/5 empty (250,250,0,0,0)", 0, 3, [(125, 125), (125, 125), (0, 0), (0, 0), (0, 0)]),
            ("2/5 empty (168,166,166,0,0)", 0, 2, [(84, 84), (83, 83), (83, 83), (0, 0), (0, 0)]),
            ("0 empty, skewed (160..30)", 30, 0, [(80, 80), (65, 65), (55, 55), (35, 35), (15, 15)]),
            ("0 empty, uniform (100x5)", 100, 0, [(50, 50)] * 5),
        ]),
    ]
    all_rows, summary_rows = [], []
    for proto_name, n_tot, regimes in protocols:
        for cfg_label, min_n, n_empty, ba in regimes:
            s_gb, s_gu, s_lo, s_lk = [], [], [], []
            h_gb, h_lo, h_lk = [], [], []
            for seed in fresh_seeds:
                rng = np.random.default_rng(seed)
                pp, pn, test, cand = {}, {}, [], []
                for c in range(5):
                    ix = np.flatnonzero(his_cells == c)
                    rng.shuffle(ix)
                    test.append(ix[:350])
                    cand.append(ix[350:700])
                    rem = ix[700:]
                    pp[c] = rem[his_y[rem] == 1]
                    pn[c] = rem[his_y[rem] == 0]
                te = np.concatenate(test)
                ca = np.concatenate(cand)
                c_ca = his_cells[ca]
                rb, ru, ro, rk = [], [], [], []
                hb, ho, hk = [], [], []
                for rot in range(5):
                    alloc = [ba[(c - rot) % 5] for c in range(5)]
                    init = []
                    neff = np.zeros(5, dtype=float)
                    for c, (np_c, nn_c) in enumerate(alloc):
                        if np_c:
                            init.append(pp[c][:np_c])
                        if nn_c:
                            init.append(pn[c][:nn_c])
                        neff[c] = float(np_c + nn_c)
                    init = np.concatenate(init)
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    bn = HIS.FastProteinALMLP(his_x.shape[1])
                    opt = torch.optim.AdamW(bn.parameters(), lr=5e-3, weight_decay=4e-4)
                    xt, yt = torch.from_numpy(his_x[init]), torch.from_numpy(his_y[init])
                    bn.train()
                    for _ in range(28):
                        opt.zero_grad()
                        F.cross_entropy(bn(xt), yt).backward()
                        opt.step()
                    bn.eval()
                    with torch.no_grad():
                        h_ca = bn.feat(torch.from_numpy(his_x[ca])).numpy().astype(float)
                        h_ba = bn.feat(torch.from_numpy(his_x[init])).numpy().astype(float)
                        prob = F.softmax(bn.hd(torch.from_numpy(h_ca.astype(np.float32))), dim=-1).numpy()
                        base_err = float(np.mean(bn(torch.from_numpy(his_x[te])).argmax(1).numpy() != his_y[te]) * 100.0)
                    sf = np.exp(-btm.top2_margin(prob) / 0.25)
                    zc = np.hstack([his_x[ca, -15:].astype(float) * 1.5, h_ca * 0.25])
                    zb = np.hstack([his_x[init, -15:].astype(float) * 1.5, h_ba * 0.25])
                    mean_cnt = float(np.mean(neff))
                    g_glob = _gate(mean_cnt / 12.0)
                    g_loc = _gate(float(np.min(neff)) / 12.0)
                    unif_cnt = np.full(5, mean_cnt, dtype=float)
                    ix_gb = btm.lambda_adaptive_facility_select(
                        zc, zb, np.zeros(len(ca), dtype=int), np.array([float(len(init))]),
                        sf, budget=48, n_star=12.0, lambda_crit=5.0, gamma_shear=0.5, fixed_gshear=g_glob
                    )[:48]
                    ix_gu = btm.lambda_adaptive_facility_select(
                        zc, zb, c_ca, unif_cnt, sf, budget=48, n_star=12.0, lambda_crit=5.0,
                        gamma_shear=0.5, fixed_gshear=g_glob
                    )[:48]
                    ix_lo = ix_gu if np.allclose(neff, unif_cnt) else btm.lambda_adaptive_facility_select(
                        zc, zb, c_ca, neff, sf, budget=48, n_star=12.0, lambda_crit=5.0,
                        gamma_shear=0.5, fixed_gshear=g_loc
                    )[:48]
                    cent, lab_c = kmeans2(zc, 5, iter=80, minit="++", seed=seed * 13 + rot)
                    r95 = np.array([
                        np.quantile(np.linalg.norm(zc[lab_c == k] - cent[k], axis=1), 0.95)
                        if np.any(lab_c == k) else 1.0 for k in range(5)
                    ])
                    d_b = np.linalg.norm(zb[:, None, :] - cent[None, :, :], axis=2)
                    nk = np.argmin(d_b, axis=1)
                    in_sup = d_b[np.arange(len(zb)), nk] <= (1.25 * r95[nk] + 1e-6)
                    cnt5 = np.bincount(nk[in_sup], minlength=5).astype(float)
                    g_u5 = _gate(float(np.min(cnt5) / 12.0))
                    ix_u5 = btm.lambda_adaptive_facility_select(
                        zc, zb, lab_c, cnt5, sf, budget=48, n_star=12.0, lambda_crit=5.0,
                        gamma_shear=0.5, fixed_gshear=g_u5
                    )[:48]

                    def eval_sel(sel_ix):
                        torch.manual_seed(seed)
                        np.random.seed(seed)
                        net = HIS.FastProteinALMLP(his_x.shape[1])
                        opt2 = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=4e-4)
                        xt2 = torch.from_numpy(his_x[np.concatenate([init, ca[sel_ix]])])
                        yt2 = torch.from_numpy(his_y[np.concatenate([init, ca[sel_ix]])])
                        net.train()
                        for _ in range(28):
                            opt2.zero_grad()
                            F.cross_entropy(net(xt2), yt2).backward()
                            opt2.step()
                        net.eval()
                        with torch.no_grad():
                            p_te = F.softmax(net(torch.from_numpy(his_x[te])), dim=-1).numpy()
                        err = float(np.mean(p_te.argmax(1) != his_y[te]) * 100.0)
                        hits = int(np.sum(his_y[te[np.argsort(-p_te[:, 1])[:80]]] == 1))
                        return err, hits

                    eb, hit_b = eval_sel(ix_gb)
                    eu, hit_u = eval_sel(ix_gu)
                    eo, hit_o = (eu, hit_u) if np.allclose(neff, unif_cnt) else eval_sel(ix_lo)
                    ek, hit_k = eval_sel(ix_u5)
                    rb.append(eb); ru.append(eu); ro.append(eo); rk.append(ek)
                    hb.append(hit_b); ho.append(hit_o); hk.append(hit_k)
                    for pol_nm, g_val, ev, hv in [
                        ("Global_Count_Blind", g_glob, eb, hit_b),
                        ("Global_Count_CellUnif", g_glob, eu, hit_u),
                        ("Local_Support_Oracle", g_loc, eo, hit_o),
                        ("Local_Support_UnsupK5", g_u5, ek, hit_k),
                    ]:
                        all_rows.append({
                            "protocol": proto_name, "n_total_initial": n_tot, "config_label": cfg_label,
                            "n_empty_blocks": n_empty, "min_block_labels": min_n, "seed": seed, "rotation": rot,
                            "policy": pol_nm, "g_shear": g_val, "base_err_pct": base_err,
                            "test_err_pct": ev, "top80_functional_hits": hv,
                        })
                s_gb.append(np.mean(rb)); s_gu.append(np.mean(ru)); s_lo.append(np.mean(ro)); s_lk.append(np.mean(rk))
                h_gb.append(np.mean(hb)); h_lo.append(np.mean(ho)); h_lk.append(np.mean(hk))
            s_gb, s_gu, s_lo, s_lk = map(np.array, (s_gb, s_gu, s_lo, s_lk))
            tcrit = stats.t.ppf(0.975, df=9)

            def ci_p(comp, targ):
                d = comp - targ
                if np.allclose(d, 0.0):
                    return 0.0, 0.0, 0.0, 1.0
                m = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                return m, m - tcrit * se, m + tcrit * se, float(stats.ttest_rel(comp, targ).pvalue)

            gou, lo_ou, hi_ou, p_ou = ci_p(s_gu, s_lo)
            gob, lo_ob, hi_ob, p_ob = ci_p(s_gb, s_lo)
            gub, lo_ub, hi_ub, p_ub = ci_p(s_gb, s_lk)
            guu, _, _, p_uu = ci_p(s_gu, s_lk)
            summary_rows.append({
                "protocol": proto_name, "n_total_initial": n_tot, "config_label": cfg_label,
                "n_empty_blocks": n_empty, "min_block_labels": min_n,
                "global_blind_err_pct": float(s_gb.mean()), "global_blind_sd": float(s_gb.std(ddof=1)),
                "global_cellunif_err_pct": float(s_gu.mean()), "global_cellunif_sd": float(s_gu.std(ddof=1)),
                "local_oracle_err_pct": float(s_lo.mean()), "local_oracle_sd": float(s_lo.std(ddof=1)),
                "local_unsup_k5_err_pct": float(s_lk.mean()), "local_unsup_k5_sd": float(s_lk.std(ddof=1)),
                "oracle_gain_vs_cellunif_pp": gou, "oracle_vs_cellunif_ci95_low": lo_ou,
                "oracle_vs_cellunif_ci95_high": hi_ou, "oracle_vs_cellunif_p": p_ou,
                "oracle_gain_vs_blind_pp": gob, "oracle_vs_blind_ci95_low": lo_ob,
                "oracle_vs_blind_ci95_high": hi_ob, "oracle_vs_blind_p": p_ob,
                "unsup_k5_gain_vs_blind_pp": gub, "unsup_k5_vs_blind_ci95_low": lo_ub,
                "unsup_k5_vs_blind_ci95_high": hi_ub, "unsup_k5_vs_blind_p": p_ub,
                "unsup_k5_gain_vs_cellunif_pp": guu, "unsup_k5_vs_cellunif_p": p_uu,
                "top80_hits_global_blind": float(np.mean(h_gb)),
                "top80_hits_local_oracle": float(np.mean(h_lo)),
                "top80_hits_unsup_k5": float(np.mean(h_lk)),
            })
    df_r = pd.DataFrame(all_rows)
    df_s = pd.DataFrame(summary_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_r.to_csv(out_dir / "v10_1_his7_fixed_total_spatial_support_rows.csv", index=False)
    df_s.to_csv(out_dir / "v10_1_his7_fixed_total_spatial_support_summary.csv", index=False)
    return df_r, df_s


def verify_cached(data_dir: Path) -> None:
    missing = [f for f in EXPECTED_V10_FILES if not (data_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing result files in {data_dir}: {missing}")
    rf_iso = pd.read_csv(data_dir / "v10_iso192_spatial_support_summary.csv")
    assert len(rf_iso) == 4 and abs(rf_iso.iloc[-1]["oracle_gain_pp"]) < 1e-9
    his_iso = pd.read_csv(data_dir / "v10_1_his7_fixed_total_spatial_support_summary.csv")
    assert len(his_iso) == 10
    assert abs(his_iso[his_iso["config_label"].str.contains("uniform")]["oracle_gain_vs_cellunif_pp"]).max() < 1e-9
    cert = pd.read_csv(data_dir / "v10_three_tier_certificate_tightness.csv")
    expected = certificate_scaling_table()
    if list(cert.columns) != list(expected.columns) or len(cert) != len(expected):
        raise AssertionError("Certificate-table schema differs from its generator.")
    for column in expected.columns:
        if not np.allclose(cert[column].to_numpy(dtype=float), expected[column].to_numpy(dtype=float), rtol=0, atol=1e-10):
            raise AssertionError(f"Certificate-table values disagree with declared inputs: {column}")
    metadata = json.loads((data_dir / "certificate_parameters.json").read_text(encoding="utf-8"))
    if metadata != CERTIFICATE_PARAMETERS:
        raise AssertionError("Certificate parameter metadata differs from the generating inputs.")
    print(f"Verified {len(EXPECTED_V10_FILES)} result tables, fixed-total identities and all {len(cert)} regenerated certificate rows.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/v10")
    parser.add_argument("--verify-cached", action="store_true", help="Check result tables and recompute all conditional certificate rows.")
    parser.add_argument("--run-cert-table", action="store_true", help="Regenerate 3-tier certificate scaling CSV.")
    parser.add_argument("--run-his7-spatial", action="store_true", help="Regenerate HIS7 Iso300/Iso500 spatial CSVs.")
    args = parser.parse_args(argv)
    if args.run_cert_table:
        run_cert_table(args.data_dir)
    if args.run_his7_spatial:
        run_his7_spatial_mechanism(args.data_dir)
    if args.verify_cached or not (args.run_cert_table or args.run_his7_spatial):
        verify_cached(args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
