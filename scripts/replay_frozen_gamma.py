#!/usr/bin/env python3
"""Existing-result replay of the frozen monitor choice; no training or threshold fitting.

The task-family interval treats the two conditions within each of four families as
paired repetitions. A separate seed-cluster bootstrap conditions on these eight
fixed environments. Neither interval establishes population-wide transfer.
"""
from pathlib import Path
import hashlib,json,argparse
import numpy as np
import pandas as pd
from scipy import stats
from derive_v13_warning import corrected_source, finite_interval, bootstrap_fixed_missingness
ROOT=Path(__file__).resolve().parents[1]
SD=ROOT
OUT=ROOT/'outputs/reproduction/data/v7'
PHCM='1Scalar_Stratified_OT_PHCM'; Q10='1Scalar_L3_Q10Drop'

def interval(values):
    return finite_interval(values)

def build(output_dir=None):
    global OUT
    if output_dir is not None: OUT=Path(output_dir).expanduser().resolve()/'data/v7'
    OUT.mkdir(parents=True,exist_ok=True)
    src=SD/'data/v5/stage2_blind_holdout_confirmation.csv';d=corrected_source(src.name,SD)
    a=d[d.monitor.eq(PHCM)].set_index(['environment','seed']);b=d[d.monitor.eq(Q10)].set_index(['environment','seed']).reindex(a.index)
    assert len(a)==40 and a.index.is_unique and len(a.index.get_level_values(0).unique())==8
    assert b.youden_J.notna().equals(a.youden_J.notna())
    assert d.groupby('environment').seed.nunique().eq(5).all()
    z=a[['pre_gamma_int','pre_gamma_strat','pre_composite_idx','n_event','n_control','n_valid']].copy()
    z['task_family']=z.index.get_level_values(0).str.split('_Holdout_').str[0]
    z['gamma_recomputed']=np.maximum(z.pre_gamma_int/1.25,z.pre_gamma_strat/1.75)
    assert np.array_equal(z.gamma_recomputed.ge(1),z.pre_composite_idx.ge(1))
    z['selected_monitor']=np.where(z.gamma_recomputed.ge(1),'PHCM','Raw_Q10')
    for field,tag in [('youden_J','J'),('timely_rate','recall'),('fa_rate','FA')]:
        z['always_PHCM_'+tag]=a[field];z['always_Q10_'+tag]=b[field]
        z['Gamma_choice_'+tag]=np.where(z.selected_monitor.eq('PHCM'),a[field],b[field])
    z['delta_J_vs_PHCM']=z.Gamma_choice_J-z.always_PHCM_J
    z['delta_J_vs_Q10']=z.Gamma_choice_J-z.always_Q10_J
    z.reset_index().to_csv(OUT/'gamma_selection_seed_rows.csv',index=False,float_format='%.12g', lineterminator='\n')
    env=[]
    for name,g in z.groupby(level='environment',sort=False):
        row={'environment':name,'task_family':g.task_family.iloc[0],'n_seeds':len(g),'n_event':int(g.n_event.sum()),'n_control':int(g.n_control.sum()),'n_valid':int(g.n_valid.sum()),'selected_monitor':','.join(sorted(g.selected_monitor.unique()))}
        for p in ['always_PHCM','always_Q10','Gamma_choice']:
            for f in ['J','recall','FA']:
                vals=g[p+'_'+f];row[p+'_'+f]=float(vals.mean());row[p+'_'+f+'_sd']=float(vals.std(ddof=1))
        for c in ['PHCM','Q10']:
            m=interval(g['delta_J_vs_'+c]);row.update({f'delta_J_vs_{c}_{k}':v for k,v in m.items()})
        env.append(row)
    pd.DataFrame(env).to_csv(OUT/'gamma_selection_environment_summary.csv',index=False,float_format='%.12g', lineterminator='\n')
    fam=z.reset_index().groupby(['task_family','environment'])[[x+'_J' for x in ['always_PHCM','always_Q10','Gamma_choice']]+['delta_J_vs_PHCM','delta_J_vs_Q10']].mean().groupby('task_family').mean()
    fam.reset_index().to_csv(OUT/'gamma_selection_family_summary.csv',index=False,float_format='%.12g', lineterminator='\n')
    policy=[]
    for pol in ['always_PHCM','always_Q10','Gamma_choice']:
        row={'policy':pol,'mean_J':float(z.groupby(level='environment')[pol+'_J'].mean().mean()),'mean_recall':float(z.groupby(level='environment')[pol+'_recall'].mean().mean()),'mean_FA':float(z.groupby(level='environment')[pol+'_FA'].mean().mean()),'n_valid_J':int(z[pol+'_J'].notna().sum())}
        row.update({'task_family_'+k:v for k,v in interval(fam[pol+'_J']).items()});policy.append(row)
    pd.DataFrame(policy).to_csv(OUT/'gamma_selection_strategy_summary.csv',index=False,float_format='%.12g', lineterminator='\n')
    # Fixed-environment uncertainty: resample the five shared classifier seeds
    # within each family, keeping both conditions and both comparators paired.
    rng=np.random.default_rng(20261214)
    boot=bootstrap_fixed_missingness(z.reset_index(),['delta_J_vs_PHCM','delta_J_vs_Q10'],rng)
    contrasts=[]
    for j,comp in enumerate(['PHCM','Q10']):
        vals=fam['delta_J_vs_'+comp];row={'contrast':'Gamma_choice_minus_always_'+comp,'n_families':4,'n_environments':8,'n_seed_environment_pairs':40,'n_valid_pairs':int(z['delta_J_vs_'+comp].notna().sum())}
        row.update({'family_'+k:v for k,v in interval(vals).items()})
        lo,hi=np.quantile(boot[:,j],[.025,.975]);row.update(fixed_environment_seed_bootstrap_low=float(lo),fixed_environment_seed_bootstrap_high=float(hi))
        contrasts.append(row)
    pd.DataFrame(contrasts).to_csv(OUT/'gamma_selection_contrasts.csv',index=False,float_format='%.12g', lineterminator='\n')
    meta={'analysis_status':'existing-result replay; no new training, outcome selection, or threshold fitting','source':str(src.relative_to(SD)),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'rule':'PHCM if max(gamma_int/1.25,gamma_strat/1.75)>=1; otherwise raw Q10','rounding_note':'Diagnostic components are available to four decimals; recomputing from them changes no selection versus supplied composite diagnostic.','estimand':'Equal-weight mean across all eight fixed held-out environments; five paired seeds per environment.','primary_interval':'Paired Student t interval on four task-family mean differences (cgreGFP, AAV2, RF, Vision2D), each retaining its two conditions; df=3. Descriptive small-family interval, not a calibrated population-transfer guarantee.','conditional_interval':'20,000 paired seed-cluster bootstrap draws within each of four fixed families; both conditions remain paired; conditions and families are not resampled. Conditional on this environment set.','multiplicity':'Exploratory replay with two declared comparisons; no new confirmation or study-wide adjusted significance claim.','scope':'Previously frozen diagnostics are reused to choose between already evaluated monitors. This is a post hoc policy replay, not a newly executed online selector. No output-based choice or abstention is introduced.','strategies':policy,'contrasts':contrasts}
    meta.update(estimand='Equal-weight mean of eight environment means; 38 estimable J seed-environment records. H5 has three valid J seeds, while recall retains all five.',
        conditional_interval='20,000 paired seed-cluster draws within four fixed families and observed estimability patterns; conditions retain equal weights and no missing J is imputed.',
        denominator_evidence='data/v13/warning/warning_seed_denominators.csv',
        missingness='Absent controls imply undefined FPR and J, while available event recall is retained.')
    (OUT/'gamma_selection_replay.json').write_text(json.dumps(meta,indent=2)+'\n', encoding='utf-8', newline='\n')
    from derive_v13_geometry_arrival import arrival_data, arrival_metric_row
    arrsrc=SD/'data/v5/physical_rf_local_moment_arrival.csv';a=arrival_data(SD);rows=[]
    for name,g,analysis in [('Full (capped)',a,'primary: 24-window cap'),('Gate passing (capped)',a[a.trusted],'primary: 24-window cap'),('Excluded (capped)',a[~a.trusted],'descriptive: 24-window cap'),('Observed crossings only',a[a.crossed_within_horizon],'crossing-only sensitivity'),('Gate-passing observed crossings',a[a.trusted&a.crossed_within_horizon],'crossing-only sensitivity')]:
        r=arrival_metric_row(g,name,analysis)
        rows.append({'set':name,'analysis':analysis,'n_evaluations':len(g),'n_trained_seeds':int(g.seed.nunique()),'n_observed_crossings':r['n_observed_crossings'],'n_right_censored':r['n_right_censored'],'horizon_windows':24,'SSE':r['SSE'],'SST_within_set':r['SST_within_set'],'MAE':r['mae'],'MSE':r['MSE'],'zero_fit_R2':r['zero_fit_r2'],'mean_observed_capped_arrival':r['mean_observed_capped_arrival']})
    pd.DataFrame(rows).to_csv(OUT/'physical_arrival_metric_audit.csv',index=False,float_format='%.12g', lineterminator='\n')
    metric={'analysis_status':'existing-result metric recomputation with explicit censoring','source':str(arrsrc.relative_to(SD)),'source_sha256':hashlib.sha256(arrsrc.read_bytes()).hexdigest(),'censoring_source':'data/v13/review_inputs/review_pa.csv','censoring_source_sha256':hashlib.sha256((SD/'data/v13/review_inputs/review_pa.csv').read_bytes()).hexdigest(),'sets':rows,'SSE_reduction_pct':100*(1-rows[1]['SSE']/rows[0]['SSE']),'SST_reduction_pct':100*(1-rows[1]['SST_within_set']/rows[0]['SST_within_set']),'interpretation':'The primary estimand caps predicted and observed arrival endpoints at the same 24-window horizon. PA-heavy seed 2404 remains below 25% throughout and is right censored for uncapped arrival. The 29 observed-crossing records form a conditional sensitivity analysis. Excluding phase-wrapping schedules reduces both SSE and absolute error but contracts the centered capped-time SST more, so R2 decreases; gated/full R2 use different subsets. Thirty schedule evaluations reuse five trained models.'}
    (OUT/'physical_arrival_metric_audit.json').write_text(json.dumps(metric,indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({'gamma_policy_J':{r['policy']:r['mean_J'] for r in policy},'contrasts':contrasts,'arrival':metric},indent=2))
    return meta

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/reproduction')
    args=parser.parse_args(argv)
    build(args.output_dir)

if __name__=='__main__':main()
