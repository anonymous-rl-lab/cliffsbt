#!/usr/bin/env python3
"""Read-only reanalysis of the frozen matched-formation inputs and paths.

Only derived CSV/JSON files are written to --output-dir. The simulation,
model checkpoints, weights, frozen forecasts and protocol are never changed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts/run_v15_matched_formation.py"
# Reuse only the frozen pure analysis helpers. Importing the experiment module
# would unnecessarily require PyTorch for a cache-only quick reproduction.
_TREE=ast.parse(RUNNER.read_text())
_HELPERS={"sha256","weighted_quantile","first_upcrossing","verify_frozen"}
_NODES=[n for n in _TREE.body if isinstance(n,ast.FunctionDef) and n.name in _HELPERS]
_GLOBALS=dict(np=np,json=json,hashlib=hashlib,Path=Path,__file__=str(RUNNER),
              SOURCE=REPO/"experiments/reproduction/_impl/run_physical_rf_local_moment_arrival.py")
exec(compile(ast.Module(body=_NODES,type_ignores=[]),str(RUNNER),"exec"),_GLOBALS)
runner=SimpleNamespace(**{name:_GLOBALS[name] for name in _HELPERS})


def derive(data_dir: Path, output_dir: Path) -> dict:
    data_dir,output_dir=data_dir.resolve(),output_dir.resolve()
    if data_dir==output_dir:
        raise ValueError("Reanalysis output must differ from the frozen data directory.")
    protocol=runner.verify_frozen(data_dir)
    completion=json.loads((data_dir/"evaluation_completion.json").read_text())
    if runner.sha256(data_dir/"physical_paths.npz")!=completion["physical_paths_sha256"]:
        raise ValueError("Physical path cache differs from the completed run.")
    with np.load(data_dir/"physical_paths.npz") as arrays:
        times=arrays["time"];labels=arrays["labels"]
        prediction=arrays["predicted_class"]
        seeds=arrays["model_seeds"].tolist()
    if seeds!=protocol["seeds"]:
        raise ValueError("Model seeds differ from the frozen protocol.")
    output_dir.mkdir(parents=True,exist_ok=True)
    curves=[];rows=[]
    for j,seed in enumerate(seeds):
        with np.load(data_dir/"cohorts"/f"seed{seed}.npz") as arrays:
            index=arrays["index"];distance=arrays["distance"];velocity=arrays["inward_velocity"]
            for name in ["narrow","broad"]:
                weights=arrays[name]
                errors=(prediction[j][:,index]!=labels[index]).astype(float)
                risk=errors@weights
                local=(distance[None,:]-times[:,None]*velocity[None,:]<=0)@weights
                row=dict(seed=seed,cohort=name,risk_t0=float(risk[0]),risk_t24=float(risk[-1]),
                         maximum_instantaneous_risk=float(risk.max()),
                         risk_curve_mae=float(np.mean(np.abs(risk-local))),
                         risk_curve_rmse=float(np.sqrt(np.mean((risk-local)**2))))
                for percentile in [10,25,50]:
                    observed,censored=runner.first_upcrossing(times,risk,percentile/100)
                    predicted=runner.weighted_quantile(distance/velocity,weights,percentile/100)
                    row[f"actual_t{percentile}"]=observed
                    row[f"censored_t{percentile}"]=censored
                    row[f"predicted_t{percentile}"]=predicted
                    row[f"arrival_abs_error_t{percentile}"]=abs(observed-predicted) if not censored else float("nan")
                attained=not(row["censored_t10"] or row["censored_t50"])
                row["actual_width10_50"]=row["actual_t50"]-row["actual_t10"] if attained else float("nan")
                row["censored_width10_50"]=not attained
                row["predicted_width10_50"]=row["predicted_t50"]-row["predicted_t10"]
                row["width_abs_prediction_error"]=abs(row["actual_width10_50"]-row["predicted_width10_50"]) if attained else float("nan")
                row["actual_relative_width10_50"]=row["actual_width10_50"]/row["actual_t25"] if attained else float("nan")
                rows.append(row)
                curves.extend(dict(seed=seed,cohort=name,time=float(t),actual_risk=float(r),predicted_local_risk=float(p))
                              for t,r,p in zip(times,risk,local))
    metrics=pd.DataFrame(rows);curve_table=pd.DataFrame(curves)
    metrics.to_csv(output_dir/"seed_metrics.csv",index=False,float_format="%.12g")
    curve_table.to_csv(output_dir/"risk_curves.csv",index=False,float_format="%.12g")
    comparisons=[]
    for seed in seeds:
        narrow=metrics[(metrics.seed==seed)&(metrics.cohort=="narrow")].iloc[0]
        broad=metrics[(metrics.seed==seed)&(metrics.cohort=="broad")].iloc[0]
        comparisons.append(dict(seed=seed,
            broad_minus_narrow_width=float(broad.actual_width10_50-narrow.actual_width10_50),
            broad_minus_narrow_t25=float(broad.actual_t25-narrow.actual_t25),
            predicted_broad_minus_narrow_width=float(broad.predicted_width10_50-narrow.predicted_width10_50),
            broad_minus_narrow_relative_width=float(broad.actual_relative_width10_50-narrow.actual_relative_width10_50)))
    pairs=pd.DataFrame(comparisons)
    pairs.to_csv(output_dir/"paired_seed_contrasts.csv",index=False,float_format="%.12g")
    effect=pairs.broad_minus_narrow_width.to_numpy()
    summary=dict(protocol_sha256=runner.sha256(data_dir/"protocol_freeze.json"),
                 primary_estimand=protocol["primary_estimand"],model_seed_count=len(seeds),
                 cohort_count=len(metrics),all_widths_observed=bool(np.isfinite(effect).all()),
                 censored_t10=int(metrics.censored_t10.sum()),
                 censored_t25=int(metrics.censored_t25.sum()),
                 censored_t50=int(metrics.censored_t50.sum()),
                 actual_risk_definition=protocol["risk"],
                 local_prediction_is_not_an_observed_first_passage_curve=True,
                 group_means=metrics.groupby("cohort").mean(numeric_only=True).drop(columns="seed").to_dict(orient="index"))
    if np.isfinite(effect).all():
        mean=float(effect.mean());sd=float(effect.std(ddof=1))
        se=sd/np.sqrt(len(effect))
        half=float(stats.t.ppf(.975,len(effect)-1)*se)
        summary["primary_paired_test"]=dict(mean_broad_minus_narrow=mean,sd=sd,
            ci95_low=mean-half,ci95_high=mean+half,
            paired_t_two_sided_p=float(stats.ttest_1samp(effect,0).pvalue),
            positive_seed_count=int((effect>0).sum()),negative_seed_count=int((effect<0).sum()))
    else:
        summary["primary_paired_test"]=None
        summary["primary_inference_status"]="Not estimated across all five seeds because at least one width is censored."
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):return None
        return value
    summary=clean(summary)
    (output_dir/"analysis_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    # The pre-evaluation forecast must be exactly the local prediction used here,
    # up to the declared CSV precision. This checks that reanalysis did not fit it.
    forecast=pd.read_csv(data_dir/"frozen_local_risk_predictions.csv")
    comparison=curve_table.copy()
    forecast["time_index"]=np.rint(forecast.time/protocol["grid_step"]).astype(int)
    comparison["time_index"]=np.rint(comparison.time/protocol["grid_step"]).astype(int)
    merged=forecast.merge(comparison,on=["seed","cohort","time_index"],suffixes=("_frozen","_recomputed"),validate="one_to_one")
    if len(merged)!=len(curve_table) or not np.allclose(merged.predicted_local_risk_frozen,
        merged.predicted_local_risk_recomputed,rtol=0,atol=6e-12):
        raise ValueError("Local predictions differ from the frozen pre-outcome forecast.")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=REPO/"data/v15/matched_formation")
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(derive(args.data_dir,args.output_dir),indent=2))
