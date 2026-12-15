#!/usr/bin/env python3
"""Reconstruct complete descriptive gate tables from the two retained batches.

No training. Pooled summaries have no p/q column and never replace confirmation.
Usage: python build_gate_tables.py --root . --out summary
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student_t

def interval(x):
    x=np.asarray(x,float);n=len(x);mu=float(x.mean());sd=float(x.std(ddof=1))
    hw=float(student_t.ppf(.975,n-1)*sd/np.sqrt(n))
    return {'mean':mu,'sd':sd,'n_seeds':n,'ci95_low':mu-hw,'ci95_high':mu+hw}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,default=None);a=p.parse_args();a.out=a.out or a.root/'summary';a.out.mkdir(parents=True,exist_ok=True)
    allrows=[];conditions=[];top=[];alloc=[];seedtables=[]
    for folder,stage in [('results','first_batch'),('confirmation','new_seed_confirmation')]:
        for ds in ['rf','his7']:
            d=pd.read_csv(a.root/folder/ds/'rows.csv');d['stage']=stage;allrows.append(d)
            condition='kappa_0' if ds=='rf' else 'regime'
            s=d.groupby([condition,'seed','policy']).test_err_pct.mean().unstack()
            for cv,g in s.groupby(level=0):
                for method in ['Full','Support_only']:
                    diff=g.Fixed_mix-g[method];v=interval(diff)
                    conditions.append({'dataset':ds.upper(),'stage':stage,'condition':str(cv),
                      'policy':method,'fixed_error_pct':float(g.Fixed_mix.mean()),'policy_error_pct':float(g[method].mean()),
                      'improvement_pp':v['mean'],'policy_minus_fixed_pp':-v['mean'],
                      'paired_sd_pp':v['sd'],'n_seeds':v['n_seeds'],
                      'descriptive_ci95_low_pp':v['ci95_low'],'descriptive_ci95_high_pp':v['ci95_high']})
            seed=d.groupby(['seed','policy']).test_err_pct.mean().reset_index();seed['dataset']=ds.upper();seed['stage']=stage;seedtables.append(seed)
            if ds=='his7':
                for endpoint in ['test_err_pct','top80_functional_hits']:
                    z=d.groupby(['seed','policy'])[endpoint].mean().unstack()
                    for pol in z:
                        v=interval(z[pol]);top.append({'stage':stage,'policy':pol,'endpoint':endpoint,**v})
            records=[]
            for f in sorted((a.root/folder/ds).glob('seed_*/selection_records.json')):records+=json.loads(f.read_text(encoding='utf-8'))
            bykey={}
            for r in records:
                key=(r['seed'],r[condition],r.get('budget',48),r['policy'])
                q=np.array(r['query_cell_counts']);n=np.array(r['initial_cell_counts'])
                bykey[key]={'min_final_cell_support':int(np.min(q+n)),'max_query_cell_fraction':float(q.max()/q.sum()),
                            'n_initial_empty_cells':int(np.sum(n==0)),'n_empty_cells_queried':int(np.sum((n==0)&(q>0))),
                            'n_unqueried_empty_cells':int(np.sum((n==0)&(q==0)))}
            for ix,row in d.iterrows():
                key=(row.seed,row[condition],row.budget,row.policy)
                for col,val in bykey[key].items():d.loc[ix,col]=val
            metrics=['g_shear','queried_cell_coverage','selected_boundary_mean','min_final_cell_support','max_query_cell_fraction',
                     'n_initial_empty_cells','n_empty_cells_queried','n_unqueried_empty_cells']
            metrics+=['shear_query_fraction'] if ds=='rf' else ['void_query_fraction']
            z=d.groupby([condition,'seed','policy'])[metrics].mean()
            for (cv,pol),g in z.groupby(level=[0,2]):
                for m in metrics:
                    x=g[m].dropna()
                    alloc.append({'dataset':ds.upper(),'stage':stage,'condition':str(cv),'policy':pol,'metric':m,
                                  'mean':float(x.mean()) if len(x) else np.nan,
                                  'seed_sd':float(x.std(ddof=1)) if len(x)>1 else np.nan,'n_seeds':len(x)})
    pd.DataFrame(conditions).to_csv(a.out/'gate_condition_vs_fixed.csv',index=False, lineterminator='\n')
    pd.DataFrame(top).to_csv(a.out/'his7_error_and_top80_by_stage.csv',index=False, lineterminator='\n')
    pd.DataFrame(alloc).to_csv(a.out/'gate_query_allocation_by_condition.csv',index=False, lineterminator='\n')
    seeds=pd.concat(seedtables,ignore_index=True);seeds.to_csv(a.out/'gate_all_seed_means.csv',index=False, lineterminator='\n')
    pools=[]
    for (ds,pol),g in seeds.groupby(['dataset','policy']):
        pools.append({'dataset':ds,'policy':pol,'mean_error_pct':float(g.test_err_pct.mean()),
                      'seed_sd_pct':float(g.test_err_pct.std(ddof=1)),'n_seeds':len(g),'interpretation':'pooled descriptive only'})
    pd.DataFrame(pools).to_csv(a.out/'gate_pooled_descriptive.csv',index=False, lineterminator='\n')
    print(pd.DataFrame(conditions).to_string(index=False))

if __name__=='__main__':main()
