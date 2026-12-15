#!/usr/bin/env python3
"""Reconstruct exact stage-3 split denominators; no model training or relabelling."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

SEEDS = [31,37,41,43,47]
PROTEINS = {'avGFP':'avGFP','AAV2_Capsid':'AAV2','GB1_Domain':'GB1','cgreGFP':'cgreGFP'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw-dir',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--factorial-csv',type=Path,required=True)
    args=ap.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    splits=[];shells=[];summary=[];indices={};sources=[]
    for benchmark,key in PROTEINS.items():
        p=args.raw_dir/f'proteingym_dms_{key}.parquet'
        raw=pd.read_parquet(p)
        raw['k']=raw.mutant.str.count(':')+1
        df=raw.loc[raw.k<=7].reset_index(drop=True)
        retained_before_cap=len(df)
        if len(df)>65000:
            rng=np.random.default_rng(2026)
            low=np.flatnonzero(df.k.to_numpy()<=2)
            hi=np.flatnonzero(df.k.to_numpy()>=3)
            keep=np.sort(np.r_[low,rng.choice(hi,size=50000,replace=False)])
            df=df.iloc[keep].reset_index(drop=True)
        y=df.DMS_score_bin.to_numpy(dtype=np.int64);k=df.k.to_numpy(dtype=np.int64)
        low=np.flatnonzero(k<=2);high=np.flatnonzero(k>=3)
        train_n=int(.80*len(low)); val_n=len(low)-train_n
        summary.append(dict(benchmark=benchmark,DMS_id=df.DMS_id.iloc[0],n_raw=len(raw),n_k_le7_before_cap=retained_before_cap,n_retained=len(df),n_low=len(low),n_train=train_n,n_validation=val_n,n_high=len(high),n_functional_retained=int(y.sum()),functional_fraction_retained=float(y.mean()),n_functional_high=int(y[high].sum()),functional_fraction_high=float(y[high].mean()),top20pct_budget=max(50,int(round(.2*len(high)))),top250_budget=min(250,len(high))))
        for kv,g in df.groupby('k',sort=True):
            yy=g.DMS_score_bin.to_numpy(dtype=np.int64)
            shells.append(dict(benchmark=benchmark,k=int(kv),n_sequences=len(g),n_functional=int(yy.sum()),functional_fraction=float(yy.mean())))
        for seed in SEEDS:
            rng=np.random.default_rng(seed);ix=low.copy();rng.shuffle(ix)
            for role,sel in [('training',ix[:train_n]),('validation',ix[train_n:]),('high_k_evaluation',high)]:
                yy=y[sel]
                mutsha=hashlib.sha256('\n'.join(df.mutant.iloc[sel]).encode()).hexdigest()
                splits.append(dict(benchmark=benchmark,seed=seed,split=role,n_sequences=len(sel),n_functional=int(yy.sum()),n_nonfunctional=int(len(sel)-yy.sum()),functional_fraction=float(yy.mean()),ordered_mutant_sha256=mutsha))
                indices[f'{key}_{seed}_{role}']=sel
        sources.append(dict(benchmark=benchmark,input_file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),DMS_id=df.DMS_id.iloc[0]))
    pd.DataFrame(summary).to_csv(args.out_dir/'protein_sample_counts.csv',index=False, lineterminator='\n')
    pd.DataFrame(splits).to_csv(args.out_dir/'protein_split_counts_by_seed.csv',index=False, lineterminator='\n')
    pd.DataFrame(shells).to_csv(args.out_dir/'protein_mutation_shell_counts.csv',index=False, lineterminator='\n')
    np.savez_compressed(args.out_dir/'protein_split_indices.npz',**indices)
    f=pd.read_csv(args.factorial_csv)
    sel=f[['benchmark','seed','arm','n_selected_p80']].rename(columns={'n_selected_p80':'n_selected_probability_ge_0p80'})
    sel.to_csv(args.out_dir/'protein_probability_threshold_selection_counts.csv',index=False, lineterminator='\n')
    (args.out_dir/'protein_counts_provenance.json').write_text(json.dumps({'analysis':'Deterministic denominator reconstruction under the existing stage-3 preprocessing and split rules','new_training':False,'source_dataset':'OATML-Markslab/ProteinGym_v1','revision':'1ea2aa10a328cc085b64328e790c54755fe32b10','binary_labels':'Original DMS_score_bin; no thresholds refitted','row_order':'Retained within the original five shards read in filename order','seeds':SEEDS,'cap_seed':2026,'filter':'k<=7; if more than 65000 retained, keep all k<=2 and a seed-2026 sample of 50000 higher-order rows','sources':sources,'probability_threshold_selection_count_source':args.factorial_csv.name,'probability_threshold_selection_count_note':'p80 means predicted functional probability >=0.80, not the top-20% ranking budget'},indent=2), encoding='utf-8', newline='\n')
    print(pd.DataFrame(summary).to_string(index=False))

if __name__=='__main__':main()
