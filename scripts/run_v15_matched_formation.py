#!/usr/bin/env python3
"""Anchor-only matching and physical-path evaluation of concentration.

The prepare stage observes only t=0 and symmetric, local physical probes.
The evaluate stage is deliberately separate and requires a frozen protocol.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import multiprocessing
import sys
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from scipy.optimize import linprog
from scipy.stats import kurtosis, skew
from scipy import stats

torch.set_num_threads(1)

SOURCE = REPO / "experiments/reproduction/_impl/run_physical_rf_local_moment_arrival.py"
SOURCE_HASH = "f450fc6c0b230f922beccfc039ddd6b91255e1b4eacbad0a70212b8cc4033660"
CLASSES = ["bpsk", "qpsk", "8psk", "16qam"]
THETA0 = np.array([0.015, 0.004, 0.160], dtype=np.float64)
SCHEDULE_NAME = "Pwr_2_Med_All"
SCHEDULE = np.array([0.0078, 0.0019, 0.0150], dtype=np.float64)
SEEDS = [2401, 2402, 2403, 2404, 2405]
N_PER_CLASS = 512
ANCHOR_BASE_SEED = 95100000
PROBE_DT = 0.05
VELOCITY_BINS = 5
WEIGHT_CAP_MULTIPLIER = 4.0
HORIZON = 24.0
GRID_STEP = 0.1


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def components():
    """Load the unchanged physical generator, features and model definitions."""
    if sha256(SOURCE) != SOURCE_HASH:
        raise RuntimeError("Original physical generator differs from the fixed source.")
    from vendor.torchsig_source_runtime import install_runtime
    install_runtime()
    from torchsig.signals.builders.constellation import constellation_modulator
    import torchsig.transforms.functional as tsf
    tree = ast.parse(SOURCE.read_text())
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    names = {"gen_iq_phys_power", "ext_f48", "FastMLP48"}
    nodes = [n for n in run.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    namespace = dict(np=np, torch=torch, nn=nn, F=F, spectral_norm=spectral_norm,
                     skew=skew, kurtosis=kurtosis,
                     constellation_modulator=constellation_modulator, tsf=tsf)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["gen_iq_phys_power"], namespace["ext_f48"], namespace["FastMLP48"]


def weighted_quantile(values, weights, probability):
    order = np.argsort(values, kind="stable")
    val, w = np.asarray(values)[order], np.asarray(weights)[order]
    positive = w > 1e-12
    val, w = val[positive], w[positive]
    return float(val[min(np.searchsorted(np.cumsum(w) / w.sum(), probability-1e-10), len(val)-1)])


def weighted_ks(values, wa, wb):
    order = np.argsort(values, kind="stable")
    a, b = np.asarray(wa)[order], np.asarray(wb)[order]
    # Equal values are evaluated after all atoms at their common location.
    ends = np.r_[np.diff(np.asarray(values)[order]) != 0, True]
    return float(np.max(np.abs(np.cumsum(a/a.sum())-np.cumsum(b/b.sum()))[ends]))


def geometry(model, X0, Xminus, Xplus, labels):
    x = torch.from_numpy(X0).requires_grad_(True)
    logits = model(x)
    iy = torch.arange(len(labels))
    yy = torch.from_numpy(labels)
    rival = logits.clone()
    rival[iy, yy] = -1e9
    margins = logits[iy, yy] - rival.max(1).values
    grad = torch.autograd.grad(margins.sum(), x)[0].detach().numpy().astype(np.float64)
    norm = np.linalg.norm(grad, axis=1)
    velocity_x = (Xplus.astype(np.float64)-Xminus.astype(np.float64))/(2*PROBE_DT)
    projected_velocity = -np.sum(grad*velocity_x, axis=1)/np.maximum(norm, 1e-12)
    margin = margins.detach().numpy().astype(np.float64)
    return margin, norm, margin/np.maximum(norm,1e-12), projected_velocity


def fit_cohorts(d, v, labels):
    """Two bounded, calibrated weight vectors from anchor geometry alone.

    Both vectors match class×velocity-bin mass, first and second velocity
    moments, conditional mean distance and class/global median side mass.
    Opposite linear objectives minimize/maximize standardized distance spread.
    """
    n = len(d)
    baseline = np.zeros(n)
    for c in range(4):
        use = labels == c
        if use.sum() < 30:
            raise RuntimeError(f"Only {use.sum()} eligible anchors in class {c}.")
        baseline[use] = 0.25/use.sum()
    A, b, names = [], [], []
    minimum_weights = np.zeros(n)
    bins = np.full(n, -1, dtype=int)
    cost = np.zeros(n)

    def add(row, name):
        scale = max(np.max(np.abs(row)), 1e-12)
        row = row/scale
        A.append(row)
        b.append(float(row@baseline))
        names.append(name)

    for c in range(4):
        mask = labels == c
        dc, vc = d[mask], v[mask]
        center, spread = np.mean(dc), max(np.std(dc), 1e-10)
        cost[mask] = ((dc-center)/spread)**2
        edges = np.quantile(vc, np.linspace(0,1,VELOCITY_BINS+1))
        bins[mask] = np.searchsorted(edges[1:-1],vc,side="right")
        median_c = weighted_quantile(d[mask], baseline[mask], .5)
        add((mask & (d <= median_c)).astype(float), f"class{c}_median_side")
        median_index = np.flatnonzero(mask & (d == median_c))[0]
        minimum_weights[median_index] = baseline[median_index]
        for k in range(VELOCITY_BINS):
            use = mask & (bins == k)
            indicator = use.astype(float)
            vm, vs = float(v[use].mean()), max(float(v[use].std()), 1e-10)
            vv = np.zeros(n); vv[use] = (v[use]-vm)/vs
            dd = np.zeros(n); dd[use] = (d[use]-center)/spread
            add(indicator, f"class{c}_vbin{k}_mass")
            add(vv, f"class{c}_vbin{k}_vmean")
            add(vv*vv, f"class{c}_vbin{k}_vsecond")
            add(dd, f"class{c}_vbin{k}_dmean")
    global_median = weighted_quantile(d,baseline,.5)
    add((d <= global_median).astype(float), "global_distance_median_side")
    median_index = np.flatnonzero(d == global_median)[0]
    minimum_weights[median_index] = baseline[median_index]
    A = np.asarray(A); b = np.asarray(b)
    cap = WEIGHT_CAP_MULTIPLIER*baseline
    result = {}
    for policy, direction in [("narrow", 1.0), ("broad", -1.0)]:
        lp = linprog(direction*cost, A_eq=A, b_eq=b,
                     bounds=np.c_[minimum_weights,cap], method="highs",
                     options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
        if not lp.success:
            raise RuntimeError(f"{policy} anchor matching failed: {lp.message}")
        weights = np.maximum(lp.x,0)
        weights /= weights.sum()
        if np.max(np.abs(A@weights-b)) > 1e-7:
            raise RuntimeError("Matching constraints exceeded tolerance.")
        result[policy] = weights
    result.update(baseline=baseline,velocity_bin=bins,
                  minimum_weights=minimum_weights,
                  constraint_matrix=A,constraint_target=b,
                  constraint_names=np.asarray(names),objective_cost=cost)
    return result


def describe(seed, d, v, labels, match):
    rows=[]
    for cohort in ["narrow","broad"]:
        w=match[cohort]
        md=float(w@d); mv=float(w@v)
        row=dict(seed=seed,cohort=cohort,n_eligible=len(d),n_positive_weights=int(np.sum(w>1e-12)),
                 effective_sample_size=float(1/np.sum(w*w)),maximum_weight=float(w.max()),
                 distance_mean=md,distance_median=weighted_quantile(d,w,.5),
                 distance_sd=float(np.sqrt(w@((d-md)**2))),
                 distance_q10=weighted_quantile(d,w,.1),distance_q90=weighted_quantile(d,w,.9),
                 distance_q40=weighted_quantile(d,w,.4),distance_q60=weighted_quantile(d,w,.6),
                 velocity_mean=mv,velocity_sd=float(np.sqrt(w@((v-mv)**2))),
                 velocity_median=weighted_quantile(v,w,.5),
                 predicted_t10=weighted_quantile(d/v,w,.1),
                 predicted_t25=weighted_quantile(d/v,w,.25),
                 predicted_t50=weighted_quantile(d/v,w,.5),
                 predicted_t90=weighted_quantile(d/v,w,.9))
        median=row["distance_median"]
        row["distance_cdf_before_median"]=float(w[d<median].sum())
        row["distance_cdf_at_median"]=float(w[d<=median].sum())
        row["predicted_width10_50"]=row["predicted_t50"]-row["predicted_t10"]
        row["predicted_relative_width10_50"]=row["predicted_width10_50"]/row["predicted_t25"]
        for c in range(4):
            row[f"class{c}_mass"]=float(w[labels==c].sum())
        rows.append(row)
    a,b=rows
    diagnosis=dict(seed=seed,n_eligible=len(d),
        class_eligible_counts=[int(np.sum(labels==c)) for c in range(4)],
        distance_mean_relative_difference=abs(a["distance_mean"]-b["distance_mean"])/max(a["distance_mean"],1e-12),
        distance_median_relative_difference=abs(a["distance_median"]-b["distance_median"])/max(a["distance_median"],1e-12),
        distance_sd_ratio_broad_over_narrow=b["distance_sd"]/a["distance_sd"],
        velocity_ks=weighted_ks(v,match["narrow"],match["broad"]),
        velocity_classwise_ks=[weighted_ks(v[labels==c],match["narrow"][labels==c],match["broad"][labels==c]) for c in range(4)],
        minimum_ess_fraction=min(a["effective_sample_size"],b["effective_sample_size"])/len(d),
        maximum_constraint_residual=max(float(np.max(np.abs(match["constraint_matrix"]@match[k]-match["constraint_target"]))) for k in ["narrow","broad"]))
    return rows,diagnosis


def prepare(output):
    if (output/"protocol_freeze.json").exists():
        raise RuntimeError("This output has a frozen protocol. Use a different output to prepare a separate design.")
    started=time.monotonic()
    output.mkdir(parents=True,exist_ok=True)
    (output/"models").mkdir(exist_ok=True)
    (output/"cohorts").mkdir(exist_ok=True)
    gen,features,Model=components()
    anchor_path=output/"anchor_inputs.npz"
    if anchor_path.exists():
        with np.load(anchor_path) as cache:
            arrays={k:cache[k] for k in cache.files}
        Xtrain, ytrain, mu, sd=(arrays[k] for k in ["Xtrain","ytrain","feature_mean","feature_sd"])
        X0,Xminus,Xplus,labels,waveform_seeds=(arrays[k] for k in ["X0","Xminus","Xplus","labels","waveform_seeds"])
    else:
        rng=np.random.default_rng(20262400)
        ytrain=np.repeat(np.arange(4),260); rng.shuffle(ytrain)
        Xtrain=np.array([features(gen(CLASSES[c],THETA0+rng.uniform(-.2,.4,3)*np.array([.010,.003,.04]),rng)) for c in ytrain],dtype=np.float32)
        mu=Xtrain.mean(0,keepdims=True); sd=Xtrain.std(0,keepdims=True)+1e-5
        labels=np.repeat(np.arange(4),N_PER_CLASS)
        waveform_seeds=ANCHOR_BASE_SEED+np.arange(len(labels))
        anchors=[]
        for tt in [0.0,-PROBE_DT,PROBE_DT]:
            raw=np.empty((len(labels),48),dtype=np.float32)
            for i,(c,rseed) in enumerate(zip(labels,waveform_seeds)):
                raw[i]=features(gen(CLASSES[c],THETA0+tt*SCHEDULE,np.random.default_rng(int(rseed))))
            anchors.append(((raw-mu)/sd).astype(np.float32))
            print(f"Prepared anchor-only physical features at local probe t={tt:g}",flush=True)
        X0,Xminus,Xplus=anchors
        np.savez_compressed(anchor_path,Xtrain=Xtrain,ytrain=ytrain,feature_mean=mu,feature_sd=sd,
                            X0=X0,Xminus=Xminus,Xplus=Xplus,labels=labels,waveform_seeds=waveform_seeds)
    rows,diagnoses=[],[]
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model=Model()
        optimizer=torch.optim.AdamW(model.parameters(),lr=4e-3,weight_decay=3e-4)
        xt=torch.from_numpy((Xtrain-mu)/sd); yt=torch.from_numpy(ytrain)
        model.train()
        for _ in range(30):
            optimizer.zero_grad(); F.cross_entropy(model(xt),yt,label_smoothing=.18).backward();optimizer.step()
        model.eval()
        torch.save(model.state_dict(),output/"models"/f"seed{seed}.pt")
        margin,norm,d,v=geometry(model,X0,Xminus,Xplus,labels)
        eligible=(margin>0)&(norm>1e-8)&(v>1e-7)&np.isfinite(d)&np.isfinite(v)
        index=np.flatnonzero(eligible)
        match=fit_cohorts(d[index],v[index],labels[index])
        np.savez_compressed(output/"cohorts"/f"seed{seed}.npz",index=index,
                            margin=margin[index],gradient_norm=norm[index],distance=d[index],
                            inward_velocity=v[index],labels=labels[index],**match)
        rr,diag=describe(seed,d[index],v[index],labels[index],match)
        rows.extend(rr);diagnoses.append(diag)
        print(json.dumps(diag),flush=True)
    pd.DataFrame(rows).to_csv(output/"anchor_cohort_summary.csv",index=False,float_format="%.12g")
    (output/"anchor_matching_diagnostics.json").write_text(json.dumps(diagnoses,indent=2)+"\n")
    record=dict(stage="anchor_only_preparation",source_sha256=sha256(SOURCE),
                script_sha256=sha256(__file__),model_seeds=SEEDS,
                waveform_seed_start=ANCHOR_BASE_SEED,waveforms_per_class=N_PER_CLASS,
                schedule=SCHEDULE_NAME,schedule_vector=SCHEDULE.tolist(),theta0=THETA0.tolist(),
                symmetric_probe_dt=PROBE_DT,class_composition=[.25]*4,
                eligibility="positive true signed anchor margin and positive projected inward speed",
                feature_scaling="training sample only",initial_class_labels_used=True,
                future_path_evaluated=False,velocity_bins=VELOCITY_BINS,
                max_weight_multiplier=WEIGHT_CAP_MULTIPLIER,
                matching="class-by-velocity-bin masses, first two velocity moments, conditional mean distance, class/global distance median-side masses and positive mass on the common median anchors",
                objectives="min/max mean class-standardized squared anchor distance deviation",
                elapsed_seconds=time.monotonic()-started,python=platform.python_version(),
                numpy=np.__version__,torch=torch.__version__)
    (output/"preparation.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2),flush=True)


def freeze(output):
    """Freeze inputs, weights, outcome definitions and predictor before paths."""
    if (output/"protocol_freeze.json").exists():
        raise RuntimeError("Protocol already frozen; it cannot be overwritten.")
    forbidden=["physical_paths.npz","risk_curves.csv","seed_metrics.csv","analysis_summary.json"]
    if any((output/name).exists() for name in forbidden) or (output/"_runtime_chunks").exists():
        raise RuntimeError("Future outcomes exist; a prospective freeze is no longer possible.")
    diagnostics=json.loads((output/"anchor_matching_diagnostics.json").read_text())
    if [x["seed"] for x in diagnostics]!=SEEDS:
        raise RuntimeError("The complete fixed seed set is required.")
    quality_thresholds=dict(relative_distance_mean_difference_max=1e-8,
                            relative_distance_median_difference_max=1e-8,
                            velocity_ks_max=.05,classwise_velocity_ks_max=.08,
                            minimum_effective_sample_size_fraction=.25,
                            distance_sd_ratio_broad_over_narrow_min=1.4,
                            max_constraint_residual=1e-7)
    for d in diagnostics:
        passed=(d["distance_mean_relative_difference"]<=1e-8 and
                d["distance_median_relative_difference"]<=1e-8 and
                d["velocity_ks"]<=.05 and max(d["velocity_classwise_ks"])<=.08 and
                d["minimum_ess_fraction"]>=.25 and
                d["distance_sd_ratio_broad_over_narrow"]>=1.4 and
                d["maximum_constraint_residual"]<=1e-7)
        if not passed:
            raise RuntimeError(f"Anchor-only quality threshold failed in seed {d['seed']}; do not evaluate future paths.")
    forecast_rows=[]
    forecast_times=np.linspace(0,HORIZON,int(round(HORIZON/GRID_STEP))+1)
    for seed in SEEDS:
        with np.load(output/"cohorts"/f"seed{seed}.npz") as z:
            distances=z["distance"];speeds=z["inward_velocity"]
            for cohort in ["narrow","broad"]:
                risks=(distances[None,:]-forecast_times[:,None]*speeds[None,:]<=0)@z[cohort]
                forecast_rows.extend(dict(seed=seed,cohort=cohort,time=float(t),predicted_local_risk=float(r))
                                     for t,r in zip(forecast_times,risks))
    pd.DataFrame(forecast_rows).to_csv(output/"frozen_local_risk_predictions.csv",index=False,float_format="%.12g")
    file_list=[output/"anchor_inputs.npz",output/"anchor_cohort_summary.csv",
               output/"anchor_matching_diagnostics.json",output/"preparation.json"]
    file_list.append(output/"frozen_local_risk_predictions.csv")
    file_list+=sorted((output/"models").glob("*.pt"))
    file_list+=sorted((output/"cohorts").glob("*.npz"))
    record=dict(protocol="Matched boundary-distance concentration under a fixed physical RF path",
                frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                source_sha256=sha256(SOURCE),script_sha256=sha256(__file__),
                preparation=json.loads((output/"preparation.json").read_text()),
                anchor_matching_quality_thresholds=quality_thresholds,
                anchor_matching_quality_origin="Fixed following anchor-only feasibility, before any future path risk.",
                anchor_only_refinement="The initial anchor-only feasibility fit constrained median-side mass but could leave a zero-weight plateau. Before any future-risk evaluation, positive minimum mass on each common median anchor was added; the resulting CDF crosses 0.5 at the shared anchor. Original anchor-only feasibility records are retained.",
                anchors_prepared=True,future_path_outcome_files_present=0,
                seeds=SEEDS,horizon=HORIZON,grid_step=GRID_STEP,
                risk="Weighted instantaneous classification error on the same physical-waveform identities; prediction state is recomputed at every time.",
                prediction="Anchor local first-order risk sum_i w_i 1[d_i-v_i t<=0]; no fitted future-risk parameters.",
                primary_estimand="Mean across five model seeds of broad minus narrow actual t50-t10 width.",
                positive_primary_direction="Broad cohort has a longer transition width.",
                crossing_rule="First upcrossing of each fixed 10%,25%,50% instantaneous-risk level; linear interpolation between adjacent 0.1-window samples.",
                censoring="A level not attained by 24 windows is right-censored. No substitution of 24 as a crossing. If any required endpoint is censored, no uncensored-five-seed primary t test is reported; available seed descriptions and censoring are retained.",
                secondary_estimands=["Actual t25 arrival and broad-minus-narrow arrival difference",
                                     "Absolute frozen-prediction error for each attained t10,t25,t50 and width",
                                     "Mean absolute error over all prespecified time points between local predicted risk and actual instantaneous risk",
                                     "Relative transition width (t50-t10)/t25"],
                inference="Five model seeds are the units; paired two-sided t interval and test for the single primary contrast, if all five widths are observed. Secondary analyses are descriptive; no independent waveform or window pseudo-replication.",
                information_access="True class labels used for correct-at-anchor eligibility and true-margin geometry. Matching observes only t=0 and the symmetric +/-0.05-window physical probes.",
                design_scope="The center, class composition and local speed moments/distributions are matched. The full distance-distribution shape and future curvature are not held invariant; the fixed-shape homogeneous-transport theorem is not thereby assumed to apply exactly.",
                stopping="All five fixed seeds and the complete fixed time grid are evaluated. No future-outcome filtering or alternative schedule selection.",
                hashes={str(p.relative_to(output)):sha256(p) for p in file_list})
    (output/"protocol_freeze.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":"frozen","sha256":sha256(output/"protocol_freeze.json"),
                      "input_files":len(file_list),"future_outcomes":0},indent=2),flush=True)


def verify_frozen(output,check_script=True):
    protocol=json.loads((output/"protocol_freeze.json").read_text())
    if protocol["source_sha256"]!=sha256(SOURCE):
        raise RuntimeError("Original source changed after freeze.")
    if check_script and protocol["script_sha256"]!=sha256(__file__):
        raise RuntimeError("Experiment script changed after freeze.")
    for name,expected in protocol["hashes"].items():
        if sha256(output/name)!=expected:
            raise RuntimeError(f"Frozen input changed: {name}")
    return protocol


_WORKER = None


def _init_physical_worker(mu,sd,labels,waveform_seeds):
    global _WORKER
    gen,features,_=components()
    _WORKER=(gen,features,mu,sd,labels,waveform_seeds)


def _physical_at_time(item):
    index,t=item
    gen,features,mu,sd,labels,waveform_seeds=_WORKER
    raw=np.empty((len(labels),48),dtype=np.float32)
    for i,(c,rseed) in enumerate(zip(labels,waveform_seeds)):
        raw[i]=features(gen(CLASSES[c],THETA0+float(t)*SCHEDULE,np.random.default_rng(int(rseed))))
    return index,((raw-mu)/sd).astype(np.float32)


def evaluate(output,workers):
    protocol=verify_frozen(output)
    if (output/"physical_paths.npz").exists():
        raise RuntimeError("Physical paths already exist. Use analyze for deterministic reanalysis.")
    started=time.monotonic()
    with np.load(output/"anchor_inputs.npz") as z:
        mu,sd,labels,waveform_seeds,X0=(z[k] for k in ["feature_mean","feature_sd","labels","waveform_seeds","X0"])
    _,_,Model=components()
    models=[]
    for seed in SEEDS:
        model=Model()
        model.load_state_dict(torch.load(output/"models"/f"seed{seed}.pt",weights_only=True,map_location="cpu"))
        model.eval();models.append(model)
    times=np.linspace(0,HORIZON,int(round(HORIZON/GRID_STEP))+1)
    shape=(len(SEEDS),len(times),len(labels))
    margins=np.empty(shape,dtype=np.float32)
    predictions=np.empty(shape,dtype=np.uint8)
    chunks=output/"_runtime_chunks";chunks.mkdir(exist_ok=True)
    initial_status=dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
                        protocol_sha256=sha256(output/"protocol_freeze.json"),
                        n_time_points=len(times),n_physical_identities=len(labels),workers=workers)
    (output/"evaluation_start.json").write_text(json.dumps(initial_status,indent=2)+"\n")
    iy=torch.arange(len(labels)); yy=torch.from_numpy(labels)

    def predict(index,X):
        with torch.no_grad():
            xt=torch.from_numpy(X)
            for j,model in enumerate(models):
                logits=model(xt)
                predictions[j,index]=logits.argmax(1).numpy().astype(np.uint8)
                other=logits.clone();other[iy,yy]=-1e9
                margins[j,index]=(logits[iy,yy]-other.max(1).values).numpy()
        np.savez_compressed(chunks/f"time{index:04d}.npz",margins=margins[:,index],predictions=predictions[:,index])

    pending=[]
    for i,t in enumerate(times):
        cache=chunks/f"time{i:04d}.npz"
        if cache.exists():
            with np.load(cache) as z:
                margins[:,i]=z["margins"];predictions[:,i]=z["predictions"]
        elif i==0:
            predict(i,X0)
        else:
            pending.append((i,float(t)))
    print(f"Evaluating {len(pending)} future times; protocol {initial_status['protocol_sha256']}",flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork"),
                             initializer=_init_physical_worker,initargs=(mu,sd,labels,waveform_seeds)) as pool:
        for finished,(index,X) in enumerate(pool.map(_physical_at_time,pending,chunksize=1),start=1):
            predict(index,X)
            if finished%20==0 or finished==len(pending):
                print(f"Physical path {finished}/{len(pending)} complete; elapsed {time.monotonic()-started:.1f}s",flush=True)
    np.savez_compressed(output/"physical_paths.npz",time=times,model_seeds=np.asarray(SEEDS),
                        labels=labels,waveform_seeds=waveform_seeds,
                        true_signed_margins=margins,predicted_class=predictions)
    import shutil
    shutil.rmtree(chunks)
    (output/"evaluation_completion.json").write_text(json.dumps(dict(
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-started,
        protocol_sha256=sha256(output/"protocol_freeze.json"),
        physical_paths_sha256=sha256(output/"physical_paths.npz"),
        physical_generator_calls=len(pending)*len(labels),
        n_time_points=len(times),n_physical_identities=len(labels),n_models=len(SEEDS)),indent=2)+"\n")
    print("All fixed physical-path outcomes saved.",flush=True)
    analyze(output)


def first_upcrossing(times,risks,level):
    indices=np.flatnonzero(risks>=level)
    if not len(indices):
        return float("nan"),True
    i=int(indices[0])
    if i==0:return float(times[0]),False
    fraction=(level-risks[i-1])/(risks[i]-risks[i-1])
    return float(times[i-1]+fraction*(times[i]-times[i-1])),False


def analyze(output):
    protocol=verify_frozen(output)
    with np.load(output/"physical_paths.npz") as z:
        times,labels,predictions=(z[k] for k in ["time","labels","predicted_class"])
    curve_rows=[];metric_rows=[]
    for j,seed in enumerate(SEEDS):
        with np.load(output/"cohorts"/f"seed{seed}.npz") as z:
            cohort={k:z[k] for k in z.files}
        indices=cohort["index"];d=cohort["distance"];v=cohort["inward_velocity"]
        errors=(predictions[j][:,indices]!=labels[indices]).astype(float)
        for name in ["narrow","broad"]:
            w=cohort[name]
            risk=errors@w
            predicted=(d[None,:]-times[:,None]*v[None,:]<=0)@w
            row=dict(seed=seed,cohort=name,risk_t0=float(risk[0]),risk_t24=float(risk[-1]),
                     maximum_instantaneous_risk=float(risk.max()),
                     risk_curve_mae=float(np.mean(np.abs(risk-predicted))),
                     risk_curve_rmse=float(np.sqrt(np.mean((risk-predicted)**2))))
            for percentile in [10,25,50]:
                level=percentile/100
                actual,censored=first_upcrossing(times,risk,level)
                forecast=weighted_quantile(d/v,w,level)
                row[f"actual_t{percentile}"]=actual
                row[f"censored_t{percentile}"]=censored
                row[f"predicted_t{percentile}"]=forecast
                row[f"arrival_abs_error_t{percentile}"]=abs(actual-forecast) if not censored else float("nan")
            observed=not (row["censored_t10"] or row["censored_t50"])
            row["actual_width10_50"]=row["actual_t50"]-row["actual_t10"] if observed else float("nan")
            row["censored_width10_50"]=not observed
            row["predicted_width10_50"]=row["predicted_t50"]-row["predicted_t10"]
            row["width_abs_prediction_error"]=abs(row["actual_width10_50"]-row["predicted_width10_50"]) if observed else float("nan")
            row["actual_relative_width10_50"]=row["actual_width10_50"]/row["actual_t25"] if observed else float("nan")
            metric_rows.append(row)
            for t,r,p in zip(times,risk,predicted):
                curve_rows.append(dict(seed=seed,cohort=name,time=float(t),actual_risk=float(r),predicted_local_risk=float(p)))
    metrics=pd.DataFrame(metric_rows)
    pd.DataFrame(curve_rows).to_csv(output/"risk_curves.csv",index=False,float_format="%.12g")
    metrics.to_csv(output/"seed_metrics.csv",index=False,float_format="%.12g")
    pairs=[]
    for seed in SEEDS:
        narrow=metrics[(metrics.seed==seed)&(metrics.cohort=="narrow")].iloc[0]
        broad=metrics[(metrics.seed==seed)&(metrics.cohort=="broad")].iloc[0]
        pairs.append(dict(seed=seed,
                          broad_minus_narrow_width=float(broad.actual_width10_50-narrow.actual_width10_50),
                          broad_minus_narrow_t25=float(broad.actual_t25-narrow.actual_t25),
                          predicted_broad_minus_narrow_width=float(broad.predicted_width10_50-narrow.predicted_width10_50),
                          broad_minus_narrow_relative_width=float(broad.actual_relative_width10_50-narrow.actual_relative_width10_50)))
    paired=pd.DataFrame(pairs);paired.to_csv(output/"paired_seed_contrasts.csv",index=False,float_format="%.12g")
    effect=paired.broad_minus_narrow_width.to_numpy()
    summary=dict(protocol_sha256=sha256(output/"protocol_freeze.json"),
                 primary_estimand=protocol["primary_estimand"],
                 model_seed_count=len(SEEDS),cohort_count=len(metrics),
                 all_widths_observed=bool(np.isfinite(effect).all()),
                 censored_t10=int(metrics.censored_t10.sum()),
                 censored_t25=int(metrics.censored_t25.sum()),
                 censored_t50=int(metrics.censored_t50.sum()),
                 actual_risk_definition=protocol["risk"],
                 local_prediction_is_not_an_observed_first_passage_curve=True,
                 group_means=metrics.groupby("cohort").mean(numeric_only=True).drop(columns="seed").to_dict(orient="index"))
    if np.isfinite(effect).all():
        mean=float(effect.mean());sd=float(effect.std(ddof=1));se=sd/np.sqrt(len(effect))
        half=float(stats.t.ppf(.975,len(effect)-1)*se)
        summary["primary_paired_test"]=dict(mean_broad_minus_narrow=mean,sd=sd,
            ci95_low=mean-half,ci95_high=mean+half,
            paired_t_two_sided_p=float(stats.ttest_1samp(effect,0).pvalue),
            positive_seed_count=int((effect>0).sum()),negative_seed_count=int((effect<0).sum()))
    else:
        summary["primary_paired_test"]=None
        summary["primary_inference_status"]="Not estimated across all five seeds because at least one width is censored."
    # JSON null represents an unavailable group summary when all values censor.
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):return None
        return value
    summary=clean(summary)
    (output/"analysis_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(metrics.to_string(index=False),flush=True)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","freeze","evaluate","analyze"])
    parser.add_argument("--output-dir",type=Path,default=REPO/"data/v15/matched_formation")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.stage=="prepare":prepare(args.output_dir.resolve())
    elif args.stage=="freeze":freeze(args.output_dir.resolve())
    elif args.stage=="evaluate":evaluate(args.output_dir.resolve(),args.workers)
    elif args.stage=="analyze":analyze(args.output_dir.resolve())


if __name__=="__main__":main()
