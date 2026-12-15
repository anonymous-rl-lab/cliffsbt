#!/usr/bin/env python3
"""Summarize stored fixed-terminal RF order contrasts, or replay supplied original telemetry."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from _common import HERE,RESULTS,parser,readiness,check_or_require,output_dir,write_json,sha,call_main

def main():
    p=parser(__doc__,'temporal_order');p.add_argument('--input',type=Path,default=RESULTS/'torchsig_temporal_order_pairs.csv');p.add_argument('--telemetry-dir',type=Path,help='Optional original source run with sealed risk coordinates, outcomes and frozen pretarget gate; absent from the supplied deposit.');a=p.parse_args()
    if a.telemetry_dir:
        q=a.telemetry_dir;first=q/'sealed_all_time_risk_coordinates.csv';first=first if first.exists() else q/'sealed_online_predictions.csv';inputs=[first,q/'trajectory_outcomes.csv',q/'pretarget_formal_early_warning_gate.json']
    else:inputs=[a.input]
    report=readiness('original_temporal_order',inputs,['numpy','pandas','matplotlib'],['Default summarizes archived event-pair outcomes; it does not regenerate 28,800 permutations. Full permutation replay requires the three original telemetry inputs.'])
    if check_or_require(a,report):return
    if a.telemetry_dir:
        call_main(HERE/'rf/src/probe_precursor_order_knockout.py',['--config',HERE/'rf/configs/precursor_order_knockout_probe.json','--source-dir',a.telemetry_dir.resolve(),'--output-dir',a.out.resolve()]);return
    import pandas as pd
    d=pd.read_csv(a.input);out=output_dir(a.out);d.mean(numeric_only=True).rename('mean').to_csv(out/'stored_pair_means.csv');write_json(out/'run_report.json',{'status':'stored_results_summary','source_sha256':sha(a.input),'n_recorded_pairs':len(d),'columns':list(d),'permutations_executed':0,'scope':'Archived means over the original permutations; no independent replicate is created.'});print(d.mean(numeric_only=True).to_string())
if __name__=='__main__':main()
