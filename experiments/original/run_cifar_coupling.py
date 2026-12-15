#!/usr/bin/env python3
"""Recompute class-preserving coupling-null summaries from stored randomization arrays."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from _common import HERE,CACHE,parser,readiness,check_or_require,output_dir,write_json,sha,call_main

def main():
    p=parser(__doc__,'cifar_coupling');p.add_argument('--input',type=Path,default=CACHE/'cifar_coupling/all_null_metrics.npz');p.add_argument('--paired-outputs',type=Path,help='Optional full paired_outputs.npz to rerun the original 200-draw permutation analysis.');a=p.parse_args()
    if check_or_require(a,readiness('original_cifar_coupling_summary',[a.paired_outputs or a.input],['numpy','pandas'],['Reuses 200 stored null draws. Raw paired_outputs.npz is absent, so new identity permutations are not generated.'])):return
    if a.paired_outputs:
        call_main(HERE/'cifar/src/structure_repairing.py',['--input',a.paired_outputs.resolve(),'--out',output_dir(a.out)]);return
    import numpy as np
    import pandas as pd
    z=np.load(a.input,allow_pickle=False);null=z['null'];obs=z['observed'];expected=z['analytic'];names=z['metric_names'];assert obs.shape[0]==45 and null.shape[1:]==obs.shape
    rows=[]
    for si in range(4):
        ix=np.arange(si*15,(si+1)*15) if si<3 else np.arange(45)
        for j,name in enumerate(names):
            ob=obs[ix,j].mean();nv=null[:,ix,j].mean(axis=1);mu=expected[ix,j].mean();pv=(1+np.sum(np.abs(nv-mu)>=abs(ob-mu)))/(len(nv)+1)
            rows.append({'seed':[31,47,61,'all'][si],'metric':str(name),'observed':ob,'analytic_null':mu,'simulated_null_mean':nv.mean(),'null_q025':np.quantile(nv,.025),'null_q975':np.quantile(nv,.975),'observed_minus_analytic':ob-mu,'randomization_two_sided_p':pv})
    out=output_dir(a.out);pd.DataFrame(rows).to_csv(out/'seed_summary.csv',index=False);write_json(out/'run_report.json',{'status':'cached_randomization_array_summary','source_sha256':sha(a.input),'stored_randomization_draws':len(null),'new_randomization_draws':0,'n_classifier_seeds':3,'n_seed_corruption_cells':45,'scope':'Conditional coupling null, not new experiments or independent seed-population inference.'});print(pd.DataFrame(rows).query("seed=='all'").to_string(index=False))
if __name__=='__main__':main()
