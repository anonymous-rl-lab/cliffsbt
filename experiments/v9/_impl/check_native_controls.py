#!/usr/bin/env python3
"""Compare revision runner to untouched experiment entrypoints on diagnostic seeds."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import sys,importlib,json,time,argparse
import numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser()
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
p.add_argument('--dataset',choices=['rf','his7'],required=True)
a=p.parse_args();repo=a.repo.resolve();base=a.root.resolve()
sys.path[:0]=[str(repo),str(repo/'src')]
torch.set_num_threads(1);threadpool_limits(1)
out=base/'native_controls';out.mkdir(exist_ok=True)
ds=a.dataset
if ds=='rf':
    m=importlib.import_module('experiments.reproduction._impl.run_waveform_2d_phase_diagram')
    m._initialize_signal_runtime()
    cache=base/'results/rf/benchmark_arrays.npz'
    if not cache.exists():cache=base/'inputs/rf/benchmark_arrays.npz'
    d=np.load(cache)
    for k in d.files:setattr(m,k,d[k])
    r,_=m.run_one_seed(303);df=pd.DataFrame(r)
    df.to_csv(out/'rf_seed303_native.csv',index=False, lineterminator='\n')
    old=pd.read_csv(repo/'data/v5/waveform_phase_diagram_2d_rows.csv')
    cur=pd.read_csv(base/'results/rf/rows.csv')
    for n,c in [('Full','adap_v4_submodular'),('Fixed_mix','fixed_50_50_static_hybrid')]:
        j=df.merge(old,on=['seed','kappa_0','budget'],suffixes=('_native','_old'))
        j=j.merge(cur[cur.policy.eq(n)],on=['seed','kappa_0','budget'])
        print(n,'native vs old max_pp',100*(j[c+'_native']-j[c+'_old']).abs().max(),
              'native vs revision max_pp',(100*j[c+'_native']-j.test_err_pct).abs().max(),flush=True)
        print(j[['seed','kappa_0','budget',c+'_native',c+'_old','test_err_pct']].to_string(index=False),flush=True)
else:
    m=importlib.import_module('experiments.reproduction._impl.run_stage3_genetics_2x2_decodability_and_rotated_his7')
    cache=base/'results/his7/benchmark_arrays.npz'
    if not cache.exists():cache=base/'inputs/his7/benchmark_arrays.npz'
    d=np.load(cache)
    for k in ['X_in','y_bin','cells_all']:m._HIS7_SHARED[k]=d[k]
    df=pd.DataFrame([r for args in [(2,41),(6,59)] for r in m._run_his7_rotated_seed_worker(args)])
    df.to_csv(out/'his7_seed41_59_native.csv',index=False, lineterminator='\n')
    old=pd.read_csv(repo/'data/v5/stage3_his7_rotated_isobudget_and_fixed_mix.csv')
    cur=pd.read_csv(base/'results/his7/rows.csv')
    for n,c in [('Full','Lambda_Adaptive'),('Fixed_mix','Fixed_50_50_Static_Hybrid')]:
        j=df[df.policy.eq(c)].merge(old[old.policy.eq(c)],on=['seed','regime'],suffixes=('_native','_old'))
        j=j.merge(cur[cur.policy.eq(n)],on=['seed','regime'])
        print(n,'native vs old max_pp',(j.test_err_pct_native-j.test_err_pct_old).abs().max(),
              'native vs revision max_pp',(j.test_err_pct_native-j.test_err_pct).abs().max(),flush=True)
        print(j[['seed','regime','test_err_pct_native','test_err_pct_old','test_err_pct']].to_string(index=False),flush=True)
