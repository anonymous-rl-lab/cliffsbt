#!/usr/bin/env python3
"""Summarize recorded gated CURE repair effects, retaining the abstaining head."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from _common import RESULTS,parser,readiness,check_or_require,output_dir,write_json,sha

def main():
    p=parser(__doc__,'cure_repair_summary');p.add_argument('--input',type=Path,default=RESULTS/'cure_or_seed_level_results.csv');a=p.parse_args()
    if check_or_require(a,readiness('original_cure_repair_summary',[a.input],['pandas'],['Only seed-level effects are provided. Missing features.npz and blind_predictions.npz prevent reproducing per-path repair predictions or revalidating the historical commitment.'])):return
    import pandas as pd
    d=pd.read_csv(a.input);assert len(d)==5 and d.seed.nunique()==5
    out=output_dir(a.out);d.to_csv(out/'recorded_head_effects.csv',index=False)
    report={'status':'stored_results_summary','source_sha256':sha(a.input),'n_heads':len(d),'eligible_heads':int(d.repair_eligible.sum()),'abstaining_heads':d.loc[~d.repair_eligible,'seed'].tolist(),'mean_risk_gain_all_heads':float(d.repair_mean_risk_gain.mean()),'mean_event_time_gain_all_heads':float(d.repair_mean_event_time_gain.mean()),'not_recomputed':['base or updated heads','calibration gate decisions','per-path risk predictions','number of model-family cliffs removed','historical registration integrity']}
    write_json(out/'repair_summary.json',report);print(report)
if __name__=='__main__':main()
