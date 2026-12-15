#!/usr/bin/env python3
"""Build current Generalization Cliffs figures and Supplementary Tables 42--46.

The historical entry-point filename is retained for compatibility.  All paths
are repository-relative.  Statistical panels use derive_v11_statistics.py and
derive_v12_statistics.py, which average repeated conditions within a seed
before paired inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from derive_v11_statistics import derive
from derive_v12_statistics import derive as derive_v12

REPO = Path(__file__).resolve().parents[1]
V10_DATA = REPO / "data" / "v10"
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#333333"]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.2, "axes.titlesize": 7.8, "axes.labelsize": 7.2,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.0,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def panel_tag(ax, letter: str, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=7.4, fontweight="bold", pad=7)
    ax.text(-0.15, 1.06, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")


def save_fig(fig, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _ci_errorbar(ax, sub, x, *, color, marker, label=None, offset=0):
    mean = sub.mean_gain_pp.to_numpy()
    ax.errorbar(np.asarray(x) + offset, mean,
                yerr=np.vstack([mean - sub.ci95_low.to_numpy(), sub.ci95_high.to_numpy() - mean]),
                fmt=marker + "-", color=color, lw=1.1, capsize=2.2, ms=4.1, label=label)


def build_fig6(fig_dir: Path, derived: Path, postprocess=None) -> None:
    # Give the deployment trajectory more space than the static comparisons.
    # Panel labels a--f are preserved for manuscript cross-references.
    fig = plt.figure(figsize=(7.08, 7.70), constrained_layout=True)
    grid = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.78, 1.22], hspace=0.08)
    axes = np.empty((3, 2), dtype=object)
    for row, ratios in enumerate(([1.0, 1.0], [1.0, 1.0], [1.48, 1.0])):
        row_grid = grid[row].subgridspec(1, 2, width_ratios=ratios, wspace=0.10)
        axes[row, 0] = fig.add_subplot(row_grid[0, 0])
        axes[row, 1] = fig.add_subplot(row_grid[0, 1])
    # a: Five seed means, each averaging the same four query budgets.
    ax = axes[0, 0]
    rf = pd.read_csv(derived / "rf_fixed192_contrasts.csv")
    rf = rf[rf.target == "Local_Support_Oracle"].sort_values("n_low")
    ax.axvline(0, color="#666666", ls=":", lw=0.8)
    y = np.arange(4)
    m = rf.mean_gain_pp.to_numpy()
    ax.errorbar(m, y, xerr=np.vstack([m-rf.ci95_low, rf.ci95_high-m]), fmt="o", color=COLORS[2], capsize=2.8, ms=4.5, lw=1.4)
    for i, row in enumerate(rf.itertuples()):
        ax.text(8.45, i, f"{row.comparator_mean:.2f} → {row.target_mean:.2f}", ha="center", va="center", fontsize=6.5)
    ax.text(8.45, -0.65, "Count → local\nerror (%)", ha="center", va="center", fontsize=6.0, color="#444444")
    ax.set_yticks(y, ["(0,24)\n8/16 empty", "(4,20)\nall covered", "(8,16)\nall covered", "(12,12)\nuniform"])
    ax.set_ylim(3.55, -1.0)
    ax.set_xlim(-0.5, 10.6)
    ax.set_xticks([0, 2, 4, 6])
    ax.spines["bottom"].set_bounds(0, 6.8)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Local-support error reduction (pp; 95% CI)")
    ax.grid(axis="x", alpha=0.16)
    panel_tag(ax, "a", "RF: fixed 192 initial labels")

    # b: The extra label budget interacts with local support; no monotonicity is imposed.
    ax = axes[0, 1]
    hc = pd.read_csv(derived / "his7_fixed_total_contrasts.csv")
    for proto, color, mark, off in [("Iso300", COLORS[0], "o", -0.04), ("Iso500", COLORS[2], "s", 0.04)]:
        sub = hc[(hc.protocol == proto) & (hc.comparator == "Global_Count_CellUnif") & (hc.target == "Local_Support_Oracle")].sort_values("config_order")
        _ci_errorbar(ax, sub, np.arange(5), color=color, marker=mark, label=f"{proto[3:]} initial labels", offset=off)
    ax.axhline(0, color="#666666", ls=":", lw=0.8)
    ax.set_xticks(range(5), ["4 empty", "3 empty", "2 empty", "Covered\nskewed", "Covered\nuniform"])
    ax.set_ylabel("Local-support error reduction (pp)")
    ax.set_ylim(-1.1, 8.3)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="upper left", frameon=False, fontsize=6.1)
    panel_tag(ax, "b", "HIS7: initial budget × local support")

    # c: Independent training seeds, not the 20 repeated design cells, are plotted.
    ax = axes[1, 0]
    rs = pd.read_csv(derived / "rf_confirmation_summary.csv")
    rcseed = pd.read_csv(derived / "rf_confirmation_seed_means.csv")
    policies = ["Support_only", "Unsup_KMeans66_Support_only", "Unsup_Waveform50_Support_only", "Full", "Binary_empty", "TypiClust_shared", "Fixed_mix"]
    names = ["Known\ncells", "Cluster\n66D", "Masked\n50D", "Full\ngate", "Binary\ngate", "Typi-\nClust", "Fixed\n1:1"]
    palette = [COLORS[2], COLORS[0], COLORS[5], "#7A8B99", "#9AA8B2", COLORS[3], COLORS[1]]
    for i, (p, c) in enumerate(zip(policies, palette)):
        row = rs[rs.policy == p].iloc[0]
        ax.errorbar(i, row.mean_error_pct, yerr=row.sd_error_pct, fmt="o", ms=4.4, color=c, capsize=2.5, lw=1.2)
        vals = rcseed.loc[rcseed.policy == p, "test_err_pct"].to_numpy()
        ax.scatter(i + np.linspace(-0.11, 0.11, len(vals)), vals, s=8, color=c, alpha=0.55, zorder=3)
    ax.set_xticks(range(len(policies)), names, rotation=0, ha="center", fontsize=5.9)
    ax.set_ylabel("RF test error (%)")
    ax.set_ylim(7.5, 15.2)
    ax.grid(axis="y", alpha=0.18)
    panel_tag(ax, "c", "RF: confirmation across 20 design cells")

    # d: Four main comparisons; all six paired contrasts are supplied in Source Data.
    ax = axes[1, 1]
    dc = pd.read_csv(derived / "rf_confirmation_contrasts.csv")
    specs = [("Fixed_mix", "Support_only", "Fixed − known cells", COLORS[2]),
             ("Fixed_mix", "Unsup_Waveform50_Support_only", "Fixed − masked 50D", COLORS[0]),
             ("TypiClust_shared", "Support_only", "TypiClust − known cells", COLORS[2]),
             ("TypiClust_shared", "Unsup_Waveform50_Support_only", "TypiClust − masked 50D", COLORS[0])]
    for i, (comp, target, label, color) in enumerate(specs):
        row = dc[(dc.comparator == comp) & (dc.target == target)].iloc[0]
        ax.errorbar(row.mean_gain_pp, i, xerr=[[row.mean_gain_pp-row.ci95_low], [row.ci95_high-row.mean_gain_pp]], fmt="o", color=color, capsize=2.7, ms=4.5, lw=1.3)
        ax.text(row.mean_gain_pp, i-0.18, f"{row.mean_gain_pp:.2f}", fontsize=6.0, ha="center", va="bottom")
    ax.axvline(0, color="#666666", ls=":", lw=0.8)
    ax.set_yticks(range(len(specs)), [s[2] for s in specs], fontsize=6.1)
    ax.set_ylim(3.65, -0.65)
    ax.set_xlim(-0.3, 6.2)
    ax.set_xlabel("Paired error reduction (pp; 95% CI)")
    ax.grid(axis="x", alpha=0.18)
    panel_tag(ax, "d", "RF: paired confirmation effects")

    # e: Existing 20-window deployment replay, with unrounded means over windows 6--20.
    ax = axes[2, 0]
    cl = pd.read_csv(derived / "closed_loop_summary.csv").set_index("policy")
    traj = pd.read_csv(derived / "closed_loop_trajectories.csv")
    specs = [("No_Repair", "No repair", "#444444", "--"),
             ("PHCM_Triggered__Pure_Hazard", "PHCM + boundary", COLORS[1], "-."),
             ("PHCM_Triggered__Global_Count_Gate", "PHCM + count", COLORS[4], ":"),
             ("PHCM_Triggered__TypiClust_Shared", "PHCM + TypiClust", COLORS[3], "-"),
             ("Reactive_PostCliff_Trigger__Unsup50_Support", "Reactive + masked 50D", "#B27C16", "--"),
             ("PHCM_Triggered__Unsup50_Support_Only", "PHCM + masked 50D", COLORS[0], "-"),
             ("PHCM_Triggered__Oracle_Support_Only", "PHCM + known cells", COLORS[2], "-")]
    for policy, label, color, ls in specs:
        sub = traj[traj.policy == policy]
        ax.plot(sub.window, sub.mean_error_pct, ls=ls, color=color,
                lw=1.55 if "Support_Only" in policy else 1.0,
                marker="d" if policy.startswith("Reactive") else None,
                markersize=2.0,
                label=f"{label}: {cl.loc[policy, 'mean_error_w6_20_pct']:.1f}%")
    raw_cl = pd.read_csv(V10_DATA / "v10_closed_loop_phcm_acquisition_rows.csv")
    mean_trigger = raw_cl[raw_cl.policy == "No_Repair"].t_phcm_trigger.mean() + 1
    ax.axvline(mean_trigger, color="#666666", ls="--", lw=0.75)
    ax.axhline(20, color="#AA3333", ls=":", lw=0.75)
    ax.text(mean_trigger+0.4, 30, "Mean alarm\n1.4-window lead", fontsize=5.8, va="bottom", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
    ax.set(xlabel="Deployment window", ylabel="Mean stream error (%)", xlim=(1,20), ylim=(0,66))
    ax.grid(alpha=0.16)
    ax.legend(loc="upper left", fontsize=5.4, frameon=False, title="Mean error, windows 6–20", title_fontsize=5.6)
    panel_tag(ax, "e", "Warning-triggered intervention")

    # f: Measured protein landscapes evaluated under the designed support priors.
    ax = axes[2, 1]
    nat = pd.read_csv(REPO / "data/v5/genetics_his7_natural_prior_replay.csv")
    proteins = ["avGFP", "HIS7_Enzyme", "GB1_Domain", "AAV2_Capsid"]
    methods = ["Random", "Coverage", "CoreSet", "Hazard", "BADGE", "Lambda_Adaptive"]
    m = nat.pivot_table(index="benchmark", columns="strategy", values="post_update_err_pct").reindex(index=proteins, columns=methods)
    delta = m.iloc[:,:-1].subtract(m.Lambda_Adaptive, axis=0)
    im = ax.imshow(delta.to_numpy(), cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
    ax.set_xticks(range(5), ["Random", "Coverage", "CoreSet", "Boundary", "BADGE"], rotation=38, ha="right")
    ax.set_yticks(range(4), ["avGFP", "HIS7", "GB1", "AAV2"])
    for r in range(4):
        for c in range(5):
            value = delta.iloc[r,c]
            ax.text(c,r,f"{value:+.2f}",ha="center",va="center",fontsize=6.2,color="white" if abs(value)>1.05 else "#111111")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Comparator − adaptive error (pp)", fontsize=6.2)
    panel_tag(ax, "f", "Measured protein landscapes")
    if postprocess is not None:
        postprocess(fig, axes)
    save_fig(fig, fig_dir, "Fig6")


def build_ed_fig5(fig_dir: Path, derived: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.08, 5.35), constrained_layout=True)
    ax = axes[0,0]
    d = pd.read_csv(REPO / "data/v5/waveform_finite_batch_Nw_scaling.csv")
    ax.plot(d.N_w,d.raw_r,"o-",color=COLORS[1],ms=3.8,lw=1.1,label="Raw")
    ax.plot(d.N_w,d.causal_ema_r,"s-",color=COLORS[0],ms=3.8,lw=1.1,label="Causal EMA")
    ax.set(xscale="log",xlabel="Window batch size $N_w$",ylabel="Correlation with population reference")
    ax.grid(alpha=0.18); ax.legend(frameon=False)
    panel_tag(ax,"a","Finite-batch estimation")

    ax = axes[0,1]
    d = pd.read_csv(REPO / "data/v5/waveform_label_shift_robustness.csv")
    ax.plot(d.minority_prop*100,d.global_1d_ot_mae,"o-",color=COLORS[1],ms=3.8,lw=1.1,label="Global OT")
    ax.plot(d.minority_prop*100,d.shrinkage_stratified_mae,"s-",color=COLORS[0],ms=3.8,lw=1.1,label="Stratified OT")
    ax.set(xlabel="Minority-class proportion (%)",ylabel="PHCM MAE")
    ax.grid(alpha=0.18); ax.legend(frameon=False)
    panel_tag(ax,"b","Changing class prevalence")

    ax = axes[0,2]
    d = pd.read_csv(REPO / "data/v5/waveform_highK_latency_benchmark.csv")
    ax.plot(d.K_classes,d.ms_full_unpruned_v4,"o-",color=COLORS[1],ms=3.8,lw=1.1,label="All strata")
    ax.plot(d.K_classes,d.ms_top16_v4,"s-",color=COLORS[0],ms=3.8,lw=1.1,label="Top 16 strata")
    ax.set(xscale="log",yscale="log",xlabel="Number of classes $K$",ylabel="CPU latency (ms)")
    ax.grid(alpha=0.18); ax.legend(frameon=False)
    panel_tag(ax,"c","Computational scaling")

    ax = axes[1,0]
    cert = pd.read_csv(V10_DATA / "v10_three_tier_certificate_tightness.csv")
    sub = cert[(cert.horizon_H==3)&(cert.subdensity_L_Z==1)].sort_values("batch_size_N")
    for key,mark,color,label in [
        ("finite_panel_bound_S1_6","^--",COLORS[2],"Finite panel"),
        ("paired_iid_bound_S1_7","s-",COLORS[0],"Paired IID"),
        ("unpaired_wdkw_bound_Eq4","o-",COLORS[1],"Unpaired marginals"),
    ]:
        ax.plot(sub.batch_size_N,sub[key],mark,color=color,ms=3.8,lw=1.2,label=label)
    ax.axhline(1,color="#777777",ls=":",lw=0.8,label="Radius = 1 reference")
    ax.set(xscale="log",xlabel="Batch / panel size $N$",ylabel="Conditional discrepancy radius",ylim=(0.05,1.48))
    ax.grid(alpha=0.18); ax.legend(fontsize=5.5,frameon=True,facecolor="white",edgecolor="none",framealpha=0.9,loc="lower left",bbox_to_anchor=(0.01,0.35))
    panel_tag(ax,"d","Illustrative certificate scaling")

    ax = axes[1,1]
    cal = pd.read_csv(derived / "holdout_calibration_summary.csv").pivot(index="method",columns="calibration",values="mean_youden_J")
    methods = ["Global_branch_variant","Frozen_route","Global_PHCM","Stratified_PHCM","Q10","ATC_NE"]
    labels = ["Global-branch variant","Frozen route","Global PHCM","Stratified PHCM",r"$Q_{10}$","ATC-NE"]
    y = np.arange(len(methods)); width=0.34
    ax.barh(y-width/2,cal.loc[methods,"labelled_paths"],height=width,color=COLORS[0],alpha=0.88,label="Labelled paths")
    ax.barh(y+width/2,cal.loc[methods,"control_only"],height=width,color=COLORS[2],alpha=0.88,label="Control only")
    ax.set_yticks(y,labels,fontsize=5.7); ax.invert_yaxis()
    ax.set(xlabel="Eight-environment mean Youden $J$",xlim=(0,0.56))
    ax.grid(axis="x",alpha=0.18); ax.legend(fontsize=5.3,frameon=False,loc="lower right")
    panel_tag(ax,"e","Calibration supervision")

    ax = axes[1,2]
    cohort = pd.read_csv(derived / "cohort_transition_summary.csv").set_index("regime")
    regimes = ["RF_16QAM_PA_Plus_AGC_Smooth","avGFP_DMS_Trajectory","cgreGFP_Holdout_Trajectory","AAV2_Holdout_Trajectory"]
    terms = [("term1_ramp_gap","Ramp gap","#888888"),
             ("term2_ot_crossover_err","OT term",COLORS[4]),
             ("term5_curvature_tube_Ttrue","Tube term",COLORS[5]),
             ("term4_out_of_band_jump_Jdelta",r"Jump $J_\delta$",COLORS[1]),
             ("term3_baseline_folding_Rp_plus_2Rc","Baseline folding",COLORS[3])]
    bottom=np.zeros(4)
    for key,label,color in terms:
        vals=cohort.loc[regimes,key].to_numpy()
        ax.bar(range(4),vals,width=0.55,bottom=bottom,color=color,label=label)
        bottom+=vals
    ax.plot(range(4),cohort.loc[regimes,"actual_abs_err"],"D",color="#111111",ms=3.5,label=r"$|\Delta R-\widehat{\mathrm{PHCM}}|$")
    ax.set_xticks(range(4),["RF","avGFP","cgreGFP","AAV2"],rotation=25,ha="right")
    ax.set(ylabel="Diagnostic term magnitude",ylim=(0,1.26))
    ax.grid(axis="y",alpha=0.18); ax.legend(fontsize=5.1,frameon=False,loc="upper left",ncol=2,columnspacing=0.7,handlelength=1.1)
    panel_tag(ax,"f","Cohort-transition summaries")
    save_fig(fig,fig_dir,"ED_Fig5")


def build_ed_fig6(fig_dir: Path, derived: Path) -> None:
    fig, axes = plt.subplots(3,2,figsize=(7.08,7.30),constrained_layout=True)
    ax=axes[0,0]
    rf=pd.read_csv(derived / "rf_fixed192_budget_contrasts.csv")
    for target,label,color,marker,offset in [
        ("Local_Support_Oracle","Known-cell support",COLORS[2],"o",-0.03),
        ("Local_Support_Unsup50","Masked-50D partition",COLORS[0],"^",0.03),
    ]:
        sub=rf[rf.target==target].sort_values("budget")
        _ci_errorbar(ax,sub,np.arange(4),color=color,marker=marker,label=label,offset=offset)
    ax.axhline(0,color="#666666",ls=":",lw=0.8)
    ax.set_xticks(range(4),["32","64","128","256"])
    ax.set(xlabel="Query budget $B$",ylabel="Error reduction vs count policy (pp)")
    ax.grid(axis="y",alpha=0.18); ax.legend(fontsize=5.9,frameon=False)
    panel_tag(ax,"a","RF: half the stations initially empty")

    ax=axes[0,1]
    his=pd.read_csv(derived / "his7_fixed_total_summary.csv")
    for policy,label,color,fmt in [
        ("Global_Count_Blind","Count: no partition","#777777","v:"),
        ("Global_Count_CellUnif","Count: uniform block prior",COLORS[1],"s--"),
        ("Local_Support_UnsupK5","Block-feature clustering (K5)",COLORS[0],"^-"),
        ("Local_Support_Oracle","Known-block local support",COLORS[2],"o-"),
    ]:
        sub=his[(his.protocol=="Iso500")&(his.policy==policy)].sort_values("config_order")
        ax.errorbar(np.arange(5),sub.mean_error_pct,yerr=sub.sd_error_pct,fmt=fmt,color=color,capsize=2,ms=3.8,lw=1.1,label=label)
    ax.set_xticks(range(5),["4 empty","3 empty","2 empty","Covered\nskewed","Covered\nuniform"])
    ax.set_ylabel("HIS7 error with 500 initial labels (%)")
    ax.grid(axis="y",alpha=0.18); ax.legend(fontsize=5.4,frameon=False,loc="upper right")
    panel_tag(ax,"b","HIS7: local counts and block features")

    comp_policies=["Full","Binary_empty","Support_only","Fixed_mix","TypiClust_shared"]
    fresh_policies=["Full","Binary_empty","Support_only","Unsup_KMeans5_Support_only","Fixed_mix","TypiClust_shared"]
    labels=["Full","Binary","Known\nblocks","Clustered\nK5","Fixed","TypiClust"]
    hcomp=pd.read_csv(REPO / "data/v9/gate/results/his7/rows.csv")
    hfresh=pd.read_csv(V10_DATA / "v10_his7_unsupervised_cells_all_rows.csv")
    cseed=hcomp.groupby(["seed","policy"]).test_err_pct.mean().unstack().reindex(columns=comp_policies)
    fseed=hfresh.groupby(["seed","policy"]).test_err_pct.mean().unstack().reindex(columns=fresh_policies)
    cix=np.array([0,1,2,4,5])
    ax=axes[1,0]
    ax.errorbar(cix-0.12,cseed.mean(),yerr=cseed.std(ddof=1),fmt="o",color=COLORS[0],capsize=2.2,ms=4,label="Component seeds")
    ax.errorbar(np.arange(6)+0.12,fseed.mean(),yerr=fseed.std(ddof=1),fmt="s",color=COLORS[1],capsize=2.2,ms=4,label="Confirmation seeds")
    ax.set_xticks(range(6),labels,rotation=0,ha="center",fontsize=6.0);ax.set_ylabel("HIS7 test error (%)")
    ax.grid(axis="y",alpha=0.18);ax.legend(fontsize=5.8,frameon=False)
    panel_tag(ax,"c","HIS7: component comparisons")

    ax=axes[1,1]
    nat=pd.read_csv(REPO / "data/v5/genetics_his7_natural_prior_replay.csv")
    proteins=["avGFP","HIS7_Enzyme","GB1_Domain","AAV2_Capsid"]
    regimes=["R0_SevereVoid","R1_ModVoid","R2_Transition","R3_ModShear","R4_DenseShear"]
    adaptive=nat[nat.strategy=="Lambda_Adaptive"].pivot_table(index="benchmark",columns="regime",values="post_update_err_pct").reindex(index=proteins,columns=regimes)
    best=nat.groupby(["benchmark","regime","strategy"]).post_update_err_pct.mean().groupby(["benchmark","regime"]).min().unstack().reindex(index=proteins,columns=regimes)
    gap=adaptive-best
    im=ax.imshow(gap.to_numpy(),cmap="Reds",vmin=0,vmax=3.2,aspect="auto")
    ax.set_xticks(range(5),["Severe\nvoid","Mod.\nvoid","Trans.","Mod.\nshear","Dense\nshear"])
    ax.set_yticks(range(4),["avGFP","HIS7","GB1","AAV2"])
    for r in range(4):
        for c in range(5):
            value=gap.iloc[r,c]
            ax.text(c,r,f"{value:.1f}",ha="center",va="center",fontsize=6.2,color="white" if value>1.5 else "#111111")
    cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03);cb.set_label("Adaptive − best error (pp)",fontsize=6.1)
    panel_tag(ax,"d","Measured-landscape support priors")

    ax=axes[2,0]
    ctop=hcomp.groupby(["seed","policy"]).top80_functional_hits.mean().unstack().reindex(columns=comp_policies)
    ftop=hfresh.groupby(["seed","policy"]).top80_functional_hits.mean().unstack().reindex(columns=fresh_policies)
    ax.errorbar(cix-0.12,ctop.mean(),yerr=ctop.std(ddof=1),fmt="o-",color=COLORS[0],capsize=2.2,ms=3.8,lw=.9,label="Component seeds")
    ax.errorbar(np.arange(6)+.12,ftop.mean(),yerr=ftop.std(ddof=1),fmt="s-",color=COLORS[1],capsize=2.2,ms=3.8,lw=.9,label="Confirmation seeds")
    ax.set_xticks(range(6),labels,rotation=0,ha="center",fontsize=6.0);ax.set_ylabel("Functional hits among top 80")
    ax.grid(axis="y",alpha=.18);ax.legend(fontsize=5.8,frameon=False)
    panel_tag(ax,"e","Functional enrichment endpoint")

    ax=axes[2,1]
    rfu=pd.read_csv(V10_DATA / "v10_rf_unsupervised_cells_all_rows.csv")
    for i,(policy,label) in enumerate([("Full","Full gate"),("Support_only","Known-cell support"),("Unsup_Waveform50_Support_only","Masked-50D partition"),("Binary_empty","Binary empty-cell")]):
        sub=rfu[rfu.policy==policy].groupby(["seed","kappa_0"]).g_shear.mean().unstack()
        ax.errorbar(np.arange(5),sub.mean(),yerr=sub.std(ddof=1),fmt="o-",color=COLORS[i],capsize=2.2,ms=3.6,lw=1,label=label)
    ax.set_xticks(range(5),["0","32","64","192","512"])
    ax.set(xlabel=r"Prior ambient support $\kappa_0$",ylabel="Boundary weight $g$",ylim=(-.04,1.05))
    ax.grid(axis="y",alpha=.18);ax.legend(fontsize=5.7,frameon=False)
    panel_tag(ax,"f","RF: support-dependent objective weight")
    save_fig(fig,fig_dir,"ED_Fig6")


def _write_table(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def _p(value: float, identity: bool = False) -> str:
    if identity:
        return r"\textit{identity}"
    if value < .001:
        mantissa, exponent=f"{value:.2e}".split("e")
        return rf"${mantissa}\!\times\!10^{{{int(exponent)}}}$"
    return f"{value:.4f}"


def _gain(row, digits=3) -> str:
    return rf"${row.mean_gain_pp:+.{digits}f}\;[{row.ci95_low:.{digits}f},{row.ci95_high:.{digits}f}]$"


def build_si_tables_42_to_46(tab_dir: Path, derived: Path, derived_v12: Path | None = None) -> None:
    tab_dir.mkdir(parents=True,exist_ok=True)
    derived_v12 = derived_v12 if derived_v12 is not None else REPO / "data/v12"
    cert=pd.read_csv(V10_DATA / "v10_three_tier_certificate_tightness.csv")
    sel=cert[((cert.horizon_H==1)&(cert.subdensity_L_Z==1))|((cert.horizon_H==3)&(cert.subdensity_L_Z.isin([.8,1,1.5])))]
    lines=[
        r"\begin{table}[!htbp]\centering\small",
        r"\caption{\textbf{Illustrative scaling of three conditional discrepancy radii.} The radii bound $|\Delta R-\widehat{\mathrm{PHCM}}|$; the final column converts the unpaired radius into an upper bound on $\Delta R$. The deterministic quantile grids use $\delta=0.35$, ramp width $0.01$, crossover cap $0.004$, remainder cap $0.008$, small-ball radius $0.35$, prior-risk caps $0.015$ and $0.020$, and jump cap $0.010$. Marginal DKW failure probabilities are $0.025$ each; caps are stipulated inputs. Finite-panel and paired-IID columns correspond to Proposition~S1.6 and Corollary~S1.7; the unpaired column corresponds to Proposition~S1.8 and main-text equation~(4). These evaluations illustrate the formulas and are not empirical coverage experiments. Full parameters and the 36-row grid are supplied as Source Data.}\label{tab:s42}",
        r"\setlength{\tabcolsep}{4pt}\begin{tabular}{rrrrrrrrr}",r"\toprule",
        r"$H$ & $L_Z$ & $N$ & $\epsilon_t$ & \shortstack{Finite-panel\\radius} & \shortstack{Paired-IID\\radius} & \shortstack{Unpaired\\radius $C_\alpha$} & $\widehat{\mathrm{PHCM}}$ & \shortstack{Upper bound\\on $\Delta R$} \\",r"\midrule",
    ]
    for row in sel.itertuples():
        lines.append(f"{row.horizon_H:g} & {row.subdensity_L_Z:g} & {int(row.batch_size_N)} & {row.dkw_eps_curr:.4f} & {row.finite_panel_bound_S1_6:.4f} & {row.paired_iid_bound_S1_7:.4f} & {row.unpaired_wdkw_bound_Eq4:.4f} & {row.empirical_phcm:.4f} & {row.unpaired_risk_change_upper:.4f} \\\\")
    lines += [r"\bottomrule\end{tabular}",r"\end{table}"]
    _write_table(tab_dir / "v10_tab42_cert_tightness.tex",lines)

    env=pd.read_csv(derived / "holdout_calibration_environment_means.csv")
    cal_family=pd.read_csv(derived / "holdout_calibration_family_contrasts.csv")
    cal_lab=cal_family[(cal_family.calibration=="labelled_paths")&(cal_family.comparator=="Q10")].iloc[0]
    cal_ctrl=cal_family[(cal_family.calibration=="control_only")&(cal_family.comparator=="Q10")].iloc[0]
    def short_env(e):
        low=e.lower()
        if "cgregfp" in low:return "cgreGFP: uniform" if "uniform" in low else "cgreGFP: pocket + jitter"
        if "aav2" in low:return "AAV2: uniform" if "uniform" in low else "AAV2: pocket + jitter"
        if "rf_" in low:return "RF: AWGN rise" if "awgn" in low else "RF: phase + fading"
        return "Vision: blur" if "blur" in low else "Vision: contrast + occlusion"
    lab=env[env.calibration=="labelled_paths"].set_index("environment")
    ctrl=env[env.calibration=="control_only"].set_index("environment")
    lines=[r"\begin{table}[!htbp]\centering\small",
        r"\caption{\textbf{Holdout warning performance under two threshold-calibration protocols.} Rows average confirmation-seed Youden's $J$ where both event and control denominators are positive; the bottom row gives the equal-weight mean of eight environments from unrounded values. H5 contains 78 event and 22 control paths across five seeds. Seeds 2301 and 2305 lack controls, leaving three estimable seeds; the other held-out environments each have five. Table~\ref{tab:s16} reports all denominators. Labelled-path thresholds use a nominal $10\%$ calibration false-alarm cap where calibration controls exist. Control-only thresholds use the 90th empirical quantile of calm controls. In either protocol, the frozen diagnostic selects stratified PHCM at $\Gamma\ge1$ and $Q_{10}$ otherwise; the global variant substitutes pooled PHCM on that branch. Control-only values are reconstructed from per-seed metrics under the stated shared-confirmation-pool design. Its raw path identities and calibration thresholds are unavailable for independent verification of that alignment. Across four task-family means, frozen-route minus $Q_{10}$ differences are "
        + f"${cal_lab.mean_difference_J:.4f}$ (95\\% CI $[{cal_lab.ci95_low:.4f},{cal_lab.ci95_high:.4f}]$) for labelled calibration and ${cal_ctrl.mean_difference_J:.4f}$ ($[{cal_ctrl.ci95_low:.4f},{cal_ctrl.ci95_high:.4f}]$) for control-only calibration."
        + r"}\label{tab:s43}",
        r"\setlength{\tabcolsep}{3.5pt}\begin{tabular}{lrrrrrrrr}",r"\toprule",
        r" & \multicolumn{4}{c}{Labelled-path calibration} & \multicolumn{4}{c}{Control-only calibration} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Environment & \shortstack{Frozen\\route} & \shortstack{Global\\variant} & $Q_{10}$ & ATC-NE & \shortstack{Frozen\\route} & \shortstack{Global\\variant} & $Q_{10}$ & ATC-NE \\",r"\midrule",
    ]
    columns=["Frozen_route","Global_branch_variant","Q10","ATC_NE"]
    assert len(lab)==len(ctrl)==8 and lab.index.equals(ctrl.index)
    for name in lab.index:
        vals=[lab.loc[name,c] for c in columns]+[ctrl.loc[name,c] for c in columns]
        seed_note=f" ($n_J={int(lab.loc[name,'n_valid'])}$)" if lab.loc[name,'n_valid']<5 else ""
        lines.append(short_env(name)+seed_note+" & "+" & ".join(f"{v:.3f}" for v in vals)+r" \\")
    lines.append(r"\midrule")
    means=[lab[c].mean() for c in columns]+[ctrl[c].mean() for c in columns]
    summary=pd.read_csv(derived / "holdout_calibration_summary.csv").set_index(["calibration","method"])
    audit=[]
    for calibration,block in [("labelled_paths",lab),("control_only",ctrl)]:
        for column in columns:
            mean=float(block[column].mean())
            expected=float(summary.loc[(calibration,column),'mean_youden_J'])
            assert np.isclose(mean,expected,atol=1e-12,rtol=0)
            audit.append(dict(calibration=calibration,column=column,n_environments=8,
                mean_from_eight_rows=mean,derived_summary_mean=expected,absolute_difference=abs(mean-expected)))
    pd.DataFrame(audit).to_csv(derived / "holdout_calibration_table43_column_audit.csv",index=False)
    lines.append(r"\textbf{Eight-environment mean} & "+" & ".join(f"{v:.4f}" for v in means)+r" \\")
    lines += [r"\bottomrule\end{tabular}",r"\end{table}"]
    _write_table(tab_dir / "v10_tab43_zero_cliff_cal.tex",lines)

    cohort=pd.read_csv(derived / "cohort_transition_summary.csv").set_index("regime")
    specs=[("RF_16QAM_PA_Plus_AGC_Smooth","RF 16QAM + AGC"),
           ("avGFP_DMS_Trajectory",r"avGFP ($k:2\to3\to5$)"),
           ("cgreGFP_Holdout_Trajectory",r"cgreGFP ($k:2\to3\to5$)"),
           ("AAV2_Holdout_Trajectory",r"AAV2 ($k:2\to3\to6$)")]
    terms=["term1_ramp_gap","term2_ot_crossover_err","term3_baseline_folding_Rp_plus_2Rc","term4_out_of_band_jump_Jdelta","term5_curvature_tube_Ttrue"]
    lines=[r"\begin{table}[!htbp]\centering\small",
        r"\caption{\textbf{Cohort-transition diagnostic summaries for RF and measured mutational landscapes.} Values are means of five supplied seed summaries, with $\widehat P=\widehat{\mathrm{PHCM}}^{\mathrm{OT}}$. The terms follow the algebraic categories of Proposition~S1.5: ramp approximation, transport discrepancy, historical-error folding, out-of-band jumps and a remainder tube. Their sum is an upper-bound-style diagnostic, not an additive causal attribution. The protein rows compare mutation-load cohorts; they do not establish a matched within-variant trajectory or isolate epistasis. The current-to-future transitions span two shells for avGFP/cgreGFP and three for AAV2.}\label{tab:s44}",
        r"\setlength{\tabcolsep}{3pt}\begin{tabular}{lrrrrrrrrr}",r"\toprule",
        r"Cohorts & $\Delta R$ & $\widehat{P}$ & $|\Delta R-\widehat{P}|$ & \shortstack{Ramp\\term} & \shortstack{OT\\term} & \shortstack{$R_{t-1}$\\$+2R_t$} & $J_\delta$ & \shortstack{Tube\\term} & Sum \\",r"\midrule",
    ]
    for key,disp in specs:
        row=cohort.loc[key]
        nums=[row.actual_delta_R,row.phcm_unpaired_ot,row.actual_abs_err]+[row[k] for k in terms]+[sum(row[k] for k in terms)]
        lines.append(disp+" & "+" & ".join(f"{v:.4f}" for v in nums)+r" \\")
    lines += [r"\bottomrule\end{tabular}",r"\end{table}"]
    _write_table(tab_dir / "v10_tab44_prop_s15_five_term.tex",lines)

    rf=pd.read_csv(derived / "rf_fixed192_contrasts.csv")
    rcs=pd.read_csv(derived / "rf_confirmation_summary.csv").set_index("policy")
    rcc=pd.read_csv(derived / "rf_confirmation_contrasts.csv")
    closed=pd.read_csv(derived / "closed_loop_summary.csv").set_index("policy")
    closed_contrasts=pd.read_csv(derived / "closed_loop_contrasts.csv")
    c_typi=closed_contrasts[(closed_contrasts.target=="PHCM_Triggered__Unsup50_Support_Only")&(closed_contrasts.comparator=="PHCM_Triggered__TypiClust_Shared")].iloc[0]
    c_reactive=closed_contrasts[(closed_contrasts.target=="PHCM_Triggered__Unsup50_Support_Only")&(closed_contrasts.comparator=="Reactive_PostCliff_Trigger__Unsup50_Support")].iloc[0]
    closed_raw=pd.read_csv(V10_DATA / "v10_closed_loop_phcm_acquisition_rows.csv")
    leads=closed_raw[closed_raw.policy=="No_Repair"].sort_values("seed").phcm_lead_windows
    lead_text=",".join(f"{v:g}" for v in leads)
    lines=[r"\begin{table}[!htbp]\centering\small",
        r"\caption{\textbf{RF support-allocation comparisons and warning-triggered intervention.} All panels use five independent training seeds (331--335). Panel a averages query budgets $B\in\{32,64,128,256\}$ within each seed; total initial labels are 192 across 16 stations. Panel b averages 20 support-budget design cells within each seed. The 66-dimensional partition includes station context; the 50-dimensional partition masks its 16 one-hot station coordinates while retaining waveform and operating features. The predictive model retains its full inputs. Panel c uses the existing 20-window deployment replay with $B=96$. Panel d describes query composition in the eight-empty-station condition of panel a, averaging the same four budgets within each seed. Uncertainty is seed-level s.d. or a paired 95\% $t$ interval as indicated; reported $p$ values are nominal.}\label{tab:s45}",
        r"\textbf{a. Fixed initial total: eight stations at each label count}\par\smallskip",
        r"\setlength{\tabcolsep}{3.2pt}\begin{tabular}{lrrrll}",r"\toprule",
        r"Label split & \shortstack{Count policy\\error (\%)} & \shortstack{Known-cell\\error (\%)} & \shortstack{Masked-50D\\error (\%)} & \shortstack{Count minus known-cell\\gain [95\% CI], pp} & $p$ \\",r"\midrule",
    ]
    for nl in [0,4,8,12]:
        oracle=rf[(rf.n_low==nl)&(rf.target=="Local_Support_Oracle")].iloc[0]
        masked=rf[(rf.n_low==nl)&(rf.target=="Local_Support_Unsup50")].iloc[0]
        lines.append(f"({nl},{24-nl}) & {oracle.comparator_mean:.3f} $\\pm$ {oracle.comparator_sd:.3f} & {oracle.target_mean:.3f} $\\pm$ {oracle.target_sd:.3f} & {masked.target_mean:.3f} $\\pm$ {masked.target_sd:.3f} & {_gain(oracle)} & {_p(oracle.nominal_p,bool(oracle.identity))} \\\\")
    lines += [r"\bottomrule\end{tabular}",r"\medskip\par\textbf{b. Confirmation across support and query budgets}\par\smallskip",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{46mm}rlll}",r"\toprule",
        r"Policy & \shortstack{Error (\%)\\mean $\pm$ s.d.} & ARI & \shortstack{Fixed mix minus policy\\gain [95\% CI], pp} & \shortstack{TypiClust minus policy\\gain [95\% CI], pp} \\",r"\midrule",
    ]
    policy_names=[("Support_only","Known-cell support"),("Unsup_KMeans66_Support_only","Context-inclusive clustering (66D)"),("Unsup_Waveform50_Support_only","Station-context-masked partition (50D)"),("Full","Full gate"),("Binary_empty","Binary empty-cell gate"),("TypiClust_shared","TypiClust, shared classifier"),("Fixed_mix","Fixed 1:1 objective weight")]
    for policy,name in policy_names:
        row=rcs.loc[policy]
        ari="---" if pd.isna(row.ari_mean) else f"{row.ari_mean:.3f}"
        gains=[]
        for comparator in ["Fixed_mix","TypiClust_shared"]:
            c=rcc[(rcc.comparator==comparator)&(rcc.target==policy)]
            gains.append(_gain(c.iloc[0],2) if len(c) else "---")
        lines.append(f"{name} & {row.mean_error_pct:.3f} $\\pm$ {row.sd_error_pct:.3f} & {ari} & {gains[0]} & {gains[1]} \\\\")
    lines += [r"\bottomrule\end{tabular}",r"\end{table}\clearpage",
        r"\begin{table}[!htbp]\ContinuedFloat\centering\small",
        r"\caption[]{\textbf{RF support-allocation comparisons and warning-triggered intervention (continued).} Panels c and d retain the independent-seed inference unit described above.}",
        r"\textbf{c. Warning-triggered deployment replay}\par\smallskip",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{61.5mm}rrrr}",r"\toprule",
        r"Policy & \shortstack{Mean error\\windows 6--20 (\%)} & \shortstack{Mean error\\windows 11--20 (\%)} & \shortstack{Mean individual\\peak (\%)} & \shortstack{Seeds exceeding\\20\% error} \\",r"\midrule",
    ]
    cl_names=[("No_Repair","No repair"),("Late_Fixed_Schedule_w14__Random","Fixed schedule (window 14) + random"),("PHCM_Triggered__Pure_Hazard","PHCM alarm + boundary sampling"),("PHCM_Triggered__Global_Count_Gate","PHCM alarm + count-driven policy"),("Reactive_PostCliff_Trigger__Unsup50_Support","Reactive trigger + masked-50D support"),("PHCM_Triggered__TypiClust_Shared","PHCM alarm + TypiClust"),("PHCM_Triggered__Unsup50_Support_Only","PHCM alarm + masked-50D support"),("PHCM_Triggered__Oracle_Support_Only","PHCM alarm + known-cell support")]
    for policy,name in cl_names:
        row=closed.loc[policy]
        lines.append(f"{name} & {row.mean_error_w6_20_pct:.2f} $\\pm$ {row.sd_error_w6_20_pct:.2f} & {row.mean_error_w11_20_pct:.2f} & {row.mean_individual_peak_pct:.2f} & {int(row.n_seeds_above_20pct)}/5 \\\\")
    lines += [r"\bottomrule\end{tabular}",
        r"\smallskip\par\raggedright Windows are numbered from 1. The PHCM alarm leads the unmitigated 20\% crossing by "
        + f"{leads.mean():.1f} windows on average; individual leads are ${lead_text}$. Alarm plus masked-50D support differs from alarm plus TypiClust by ${c_typi.mean_gain_pp:.3f}$ pp (95\\% CI $[{c_typi.ci95_low:.3f},{c_typi.ci95_high:.3f}]$, $p={c_typi.nominal_p:.3f}$) and from reactive masked-50D support by ${c_reactive.mean_gain_pp:.3f}$ pp ($[{c_reactive.ci95_low:.3f},{c_reactive.ci95_high:.3f}]$, $p={c_reactive.nominal_p:.3f}$). "
        + "These comparisons estimate mitigation on this replay; they do not establish universal prevention or an isolated significant benefit of earlier triggering."]
    query=pd.read_csv(derived_v12 / "rf192_half_empty_summary.csv").set_index("policy")
    query_contrasts=pd.read_csv(derived_v12 / "rf192_half_empty_contrast_summary.csv").set_index("contrast")
    query_difference=query_contrasts.loc["known_cell_minus_count_query_share_pp"]
    lines += [r"\medskip\par\centering\textbf{d. Query composition with eight initially empty stations}\par\smallskip",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{59mm}rrr}",r"\toprule",
        r"Policy & \shortstack{Boundary\\weight $g$} & \shortstack{Queries in initially empty\\stations (\%): mean $\pm$ s.d.} & \shortstack{Post-update error (\%)\\mean $\pm$ s.d.} \\",r"\midrule",
    ]
    query_policies=[("Global_Count_Gate","Count-driven policy"),
                    ("Local_Support_Oracle","Known-cell local support"),
                    ("Local_Support_Unsup50","Station-context-masked support (50D)")]
    for policy,name in query_policies:
        row=query.loc[policy]
        lines.append(f"{name} & {row.g_shear_mean:.3f} & {row.low_station_query_share_pct_mean:.3f} $\\pm$ {row.low_station_query_share_pct_sd:.3f} & {row.test_err_pct_mean:.3f} $\\pm$ {row.test_err_pct_sd:.3f} \\\\")
    lines += [r"\bottomrule\end{tabular}",
        r"\smallskip\par\raggedright Query share is the fraction of acquired labels drawn from the eight stations with zero initial labels. The known-cell minus count-driven share difference is "
        + f"${query_difference.mean_pp:+.3f}$ pp (paired 95\\% CI $[{query_difference.ci95_low:.3f},{query_difference.ci95_high:.3f}]$, $p={query_difference.nominal_two_sided_p:.4f}$). "
        + r"Both policies place more than 95\% of their queries in those stations. Regional query share alone therefore does not isolate how within-region choices or the objective's two support-dependent components produce the error difference; the count-to-local comparison changes both $g$ and the occupancy prior.",
        r"\end{table}"]
    _write_table(tab_dir / "v10_tab45_iso192_unsup_closedloop.tex",lines)

    design=pd.read_csv(derived / "his7_protocol_definitions.csv")
    hs=pd.read_csv(derived / "his7_fixed_total_summary.csv")
    hc=pd.read_csv(derived / "his7_fixed_total_contrasts.csv")
    inter=pd.read_csv(derived / "his7_budget_interactions.csv")
    lines=[r"\begin{table}[!htbp]\centering\small",
        r"\caption{\textbf{Fixed-total support allocation in the HIS7 measured landscape.} Total initial labels (300 or 500), a 1:1 functional/non-functional balance and query budget $B=48$ are fixed within each protocol. Every row averages five cyclic block rotations within each of ten independent seeds (73, 79, 83, 89, 97, 101, 103, 107, 109 and 113). The no-partition count policy pools candidates into one cell; the block-uniform count policy retains the five blocks but assumes uniform initial counts. Known-block support uses actual local counts in both the objective weight and occupancy prior. K5 clusters block-encoded descriptors and model features. It is a feature-partition comparison rather than a zero-metadata experiment.}\label{tab:s46}",
        r"\textbf{a. Test error (\%): mean $\pm$ s.d. across ten seed means}\par\smallskip",
        r"\setlength{\tabcolsep}{3.2pt}\begin{tabular}{llrrrr}",r"\toprule",
        r"$N_0$ & Labels in five blocks & \shortstack{Count\\no partition} & \shortstack{Count\\block uniform} & \shortstack{Known-block\\local support} & \shortstack{Block-feature\\clustering (K5)} \\",r"\midrule",
    ]
    hpol=["Global_Count_Blind","Global_Count_CellUnif","Local_Support_Oracle","Local_Support_UnsupK5"]
    for conf in design.itertuples():
        sub=hs[(hs.protocol==conf.protocol)&(hs.config_label==conf.config_label)].set_index("policy")
        vals=[f"{sub.loc[p,'mean_error_pct']:.3f} $\\pm$ {sub.loc[p,'sd_error_pct']:.3f}" for p in hpol]
        lines.append(f"{conf.n_total_initial} & {conf.allocation} & "+" & ".join(vals)+r" \\")
    lines += [r"\bottomrule\end{tabular}",r"\medskip\par\textbf{b. Paired error reductions relative to the block-uniform count policy}\par\smallskip",
        r"\begin{tabular}{llrlrl}",r"\toprule",
        r"$N_0$ & Support pattern & \shortstack{Known-block gain\\{}[95\% CI], pp} & $p$ & \shortstack{K5 gain\\{}[95\% CI], pp} & $p$ \\",r"\midrule",
    ]
    pattern_names=["4 empty","3 empty","2 empty","Covered, skewed","Covered, uniform"]
    for conf in design.itertuples():
        sub=hc[(hc.protocol==conf.protocol)&(hc.config_label==conf.config_label)&(hc.comparator=="Global_Count_CellUnif")].set_index("target")
        oracle=sub.loc["Local_Support_Oracle"];k5=sub.loc["Local_Support_UnsupK5"]
        lines.append(f"{conf.n_total_initial} & {pattern_names[conf.config_order]} & {_gain(oracle)} & {_p(oracle.nominal_p,bool(oracle.identity))} & {_gain(k5)} & {_p(k5.nominal_p,bool(k5.identity))} \\\\")
    lines += [r"\bottomrule\end{tabular}",
        r"\smallskip\par\raggedright Intervals and two-sided $t$ tests use ten paired seed means, not 50 rotations. All displayed $p$ values are nominal. Uniform known-block and block-uniform policies coincide by construction; their exact zero difference is an identity. K5 remains a distinct policy. Full contrasts against the no-partition count policy and seed-level values are supplied as Source Data.",
        r"\end{table}\clearpage",
        r"\begin{table}[!htbp]\ContinuedFloat\centering\small",
        r"\caption[]{\textbf{Fixed-total support allocation in the HIS7 measured landscape (continued).} Secondary budget comparisons use the same ten paired seed means, after averaging the five cyclic block rotations within each seed.}",
        r"\textbf{c. Secondary paired budget-by-support interaction}\par\smallskip",
        r"\begin{tabular}{lrrrl}",r"\toprule",
        r"Empty blocks & \shortstack{Gain at\\$N_0=300$, pp} & \shortstack{Gain at\\$N_0=500$, pp} & \shortstack{Increase in gain\\{}[95\% CI], pp} & Nominal $p$ \\",r"\midrule",
    ]
    for row in inter.itertuples():
        lines.append(f"{row.n_empty_blocks}/5 & {row.gain_iso300_pp:.3f} & {row.gain_iso500_pp:.3f} & {_gain(row)} & {_p(row.nominal_p)} \\\\")
    changes=pd.read_csv(derived_v12 / "his7_two_empty_change_summary.csv").set_index("contrast")
    budget_seed=pd.read_csv(derived_v12 / "his7_two_empty_policy_seed_means.csv")
    budget_summary=budget_seed.groupby(["protocol","policy"]).test_err_pct.agg(["mean","std"])
    lines += [r"\bottomrule\end{tabular}",
        r"\medskip\par\textbf{d. Absolute error changes with two empty blocks: 300 to 500 initial labels}\par\smallskip",
        r"\setlength{\tabcolsep}{3.2pt}\begin{tabular}{>{\raggedright\arraybackslash}p{43mm}rrrl}",r"\toprule",
        r"Policy & \shortstack{Error at $N_0=300$\\(\%): mean $\pm$ s.d.} & \shortstack{Error at $N_0=500$\\(\%): mean $\pm$ s.d.} & \shortstack{Change: 500 minus 300\\{}[95\% CI], pp} & Nominal $p$ \\",r"\midrule",
    ]
    budget_policies=[("Global_Count_Blind","Count: no partition","pooled_count_error_change_500_minus_300_pp"),
                     ("Global_Count_CellUnif","Count: block-uniform prior","uniform_prior_error_change_500_minus_300_pp"),
                     ("Local_Support_Oracle","Known-block local support","local_support_error_change_500_minus_300_pp"),
                     ("Local_Support_UnsupK5","Block-feature clustering (K5)","block_feature_k5_error_change_500_minus_300_pp")]
    for policy,name,contrast in budget_policies:
        n300=budget_summary.loc[("Iso300",policy)]
        n500=budget_summary.loc[("Iso500",policy)]
        row=changes.loc[contrast]
        interval=rf"${row.mean_pp:+.3f}\;[{row.ci95_low:.3f},{row.ci95_high:.3f}]$"
        lines.append(f"{name} & {n300['mean']:.3f} $\\pm$ {n300['std']:.3f} & {n500['mean']:.3f} $\\pm$ {n500['std']:.3f} & {interval} & {_p(row.nominal_two_sided_p)} \\\\")
    lines += [r"\bottomrule\end{tabular}",
        r"\smallskip\par\raggedright Panel c compares each seed's (block-uniform count minus known-block support) error reduction at 500 and 300 labels. Panel d shows the absolute error change for every policy in the two-empty-block condition. Positive changes mean increased error; negative changes mean reduced error. Panels c and d are post hoc secondary analyses with nominal two-sided paired $t$ tests and 95\% intervals. The count-policy error increase is specific to its block-uniform prior: the no-partition count policy has a negative mean change with an interval spanning zero. These contrasts distinguish changes in the comparator from changes in local-support performance.",
        r"\end{table}"]
    _write_table(tab_dir / "v10_tab46_his7_iso_spatial.tex",lines)


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=REPO / "outputs/reproduction")
    parser.add_argument("--derived-dir",type=Path,default=None,help="CSV directory from derive_v11_statistics.py")
    parser.add_argument("--derived-v12-dir",type=Path,default=None,help="CSV directory from derive_v12_statistics.py")
    args=parser.parse_args(argv)
    out=args.output_dir.expanduser().resolve()
    derived=args.derived_dir.expanduser().resolve() if args.derived_dir is not None else out / "data/v11"
    if not (derived / "derived_summary.json").exists():
        derive(derived)
    derived_v12=args.derived_v12_dir.expanduser().resolve() if args.derived_v12_dir is not None else out / "data/v12"
    if not (derived_v12 / "derived_summary.json").exists():
        derive_v12(derived_v12)
    build_fig6(out / "figures",derived)
    build_ed_fig5(out / "figures",derived)
    build_ed_fig6(out / "figures",derived)
    build_si_tables_42_to_46(out / "si/sections/tables",derived,derived_v12)
    print(f"Built current Fig6, ED_Fig5, ED_Fig6 and Supplementary Tables 42--46 in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
