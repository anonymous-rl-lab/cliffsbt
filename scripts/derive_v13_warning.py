#!/usr/bin/env python3
"""Reanalyse archived warning records with explicit event/control denominators.

Historical inputs remain untouched. RF counts come from an unchanged-generator
re-execution. Other counts are uniquely reconstructed from all recorded rates
and the protocol's confirmation-path total, with that evidence labelled. No
new training, tuning, or confirmation experiment is part of this derivation.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]
INPUTS=[('stage2_controlled_2x2_phcm_vs_tail.csv','cell','Controlled_2x2__',40),
        ('stage2_rf_eulerian_warning.csv','regime','TorchSig_RF__',12),
        ('stage2_avgfp_raw_softmax_regime_warning.csv','benchmark','',40),
        ('stage2_blind_holdout_confirmation.csv','environment','',None)]
ALIASES={'Scalar_1Ch_OT_PHCM':'1Scalar_Stratified_OT_PHCM',
 'Scalar_1Ch_Unstratified_OT_PHCM':'1Scalar_Unstratified_OT_PHCM',
 'Scalar_1Ch_ClassStrat_ScaleNorm_Q15Drop':'1Scalar_ClassStrat_ScaleNorm_Q15Drop',
 'Scalar_1Ch_ScaleNorm_Q10Drop':'1Scalar_ScaleNorm_Q10Drop',
 'Scalar_1Ch_L3_Q10Drop':'1Scalar_L3_Q10Drop',
 'Amoukou_NeurIPS24_FDP_eCUSUM_Adaptation':'Amoukou_NeurIPS24_Faithful_FDP_eCUSUM'}
PHCM='1Scalar_Stratified_OT_PHCM';Q10='1Scalar_L3_Q10Drop'


def finite_interval(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)];n=len(a)
    mu=float(a.mean()) if n else np.nan;sd=float(a.std(ddof=1)) if n>1 else np.nan
    radius=float(stats.t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
    return dict(mean=mu,sd=sd,n=n,ci95_low=mu-radius,ci95_high=mu+radius)


def bootstrap_fixed_missingness(frame, columns, rng, draws=20000):
    """Seed bootstrap conditional on observed environment estimability patterns.

    Seeds are resampled within each family's shared missingness stratum. Both
    conditions remain paired where observed; every environment retains its
    original number of estimable seeds and equal weight. No absent rate is
    imputed. This conditional interval does not model denominator missingness.
    """
    result=np.zeros((draws,len(columns)))
    families=list(frame.groupby('task_family',sort=True))
    for _,g in families:
        envs=list(g.environment.unique());seeds=sorted(g.seed.unique())
        cube=np.stack([g.pivot(index='seed',columns='environment',values=c).reindex(index=seeds,columns=envs).to_numpy() for c in columns],axis=2)
        patterns={}
        for i in range(len(seeds)):
            patterns.setdefault(tuple(np.isfinite(cube[i]).ravel()),[]).append(i)
        resampled=[]
        for inds in patterns.values():
            inds=np.asarray(inds)
            resampled.append(cube[inds[rng.integers(0,len(inds),size=(draws,len(inds)))]] )
        sampled=np.concatenate(resampled,axis=1)
        n=np.isfinite(sampled).sum(axis=1)
        if (n==0).any():raise ValueError('No estimable seed for a bootstrap environment')
        environment_means=np.nansum(sampled,axis=1)/n
        result+=environment_means.mean(axis=1)/len(families)
    return result


@lru_cache(maxsize=4)
def load_sources(root: Path=ROOT):
    root=Path(root).resolve()
    evidence=root/'data/v13/warning/rf_warning_denominators.csv'
    if not evidence.is_file():
        raise FileNotFoundError(f'Missing RF denominator evidence: run scripts/recover_rf_warning_paths.py --output-dir {evidence.parent}')
    rf=pd.read_csv(evidence).set_index(['environment','seed'])
    rf_outcomes=pd.read_csv(evidence.parent/'rf_warning_seed_outcomes.csv')
    rf_cal=rf_outcomes[rf_outcomes.split.eq('calibration')].drop_duplicates(['environment','seed']).set_index(['environment','seed'])
    sources={};denominators=[]
    for filename,field,prefix,total in INPUTS:
        d=pd.read_csv(root/'data/v5'/filename);d['environment']=prefix+d[field]
        parts=[]
        for (env,seed),g in d.groupby(['environment','seed'],sort=False):
            n=total or (20 if env.startswith('RF_') else 32 if env.startswith('Vision') else 40)
            candidates=[]
            for ne in range(n+1):
                nc=n-ne;t=g.timely_rate.to_numpy();f=g.fa_rate.to_numpy()
                event_ok=np.allclose(t,0,atol=1e-8) if ne==0 else np.allclose(t*ne,np.rint(t*ne),atol=1e-8,rtol=0)
                control_ok=np.allclose(f,0,atol=1e-8) if nc==0 else np.allclose(f*nc,np.rint(f*nc),atol=1e-8,rtol=0)
                if event_ok and control_ok:candidates.append(ne)
            if (env,seed) in rf.index:
                ne=int(rf.loc[(env,seed),'n_event']);nc=int(rf.loc[(env,seed),'n_control'])
                status='unchanged_RF_generator_reexecution'
                if ne+nc != n or ne not in candidates:raise ValueError(f'RF evidence contradicts archived rates: {env} {seed}')
            elif len(candidates)==1:
                ne=candidates[0];nc=n-ne
                status='unique_integer_reconstruction_from_all_recorded_rates_and_protocol_path_total'
            else:
                raise ValueError(f'Ambiguous denominator; do not impute: {env} {seed}: {candidates}')
            record=dict(environment=env,seed=int(seed),n_event=ne,n_control=nc,n_confirmation_paths=n,
                        n_valid=int(ne>0 and nc>0),denominator_evidence=status,
                        source_file=filename,compatible_event_counts=';'.join(map(str,candidates)))
            record['n_cal_event']=int(rf_cal.loc[(env,seed),'n_event']) if (env,seed) in rf_cal.index else np.nan
            record['n_cal_control']=int(rf_cal.loc[(env,seed),'n_control']) if (env,seed) in rf_cal.index else np.nan
            record['calibration_count_evidence']='unchanged_RF_generator_reexecution' if (env,seed) in rf_cal.index else 'not_recovered'
            record['calibration_FPR_estimable']=bool(record['n_cal_control']>0) if (env,seed) in rf_cal.index else None
            denominators.append(record)
            z=g.copy()
            for c in ('timely_rate','fa_rate','youden_J'):z['archived_'+c]=z[c]
            z['n_event']=ne;z['n_control']=nc;z['n_valid']=record['n_valid'];z['denominator_evidence']=status
            for col in ('n_cal_event','n_cal_control','calibration_count_evidence','calibration_FPR_estimable'):
                z[col]=record[col]
            z['timely_hits']=np.rint(z.timely_rate*ne).astype(int)
            z['false_alarms']=np.rint(z.fa_rate*nc).astype(int)
            z['timely_rate']=z.timely_rate if ne>0 else np.nan
            z['fa_rate']=z.fa_rate if nc>0 else np.nan
            z['youden_J']=z.timely_rate-z.fa_rate
            z['J_estimable']=bool(record['n_valid'])
            parts.append(z)
        sources[filename]=pd.concat(parts,ignore_index=True)
    denom=pd.DataFrame(denominators)
    master=pd.read_csv(root/'data/v5/stage2_pre_outcome_regime_master_summary.csv')
    all_rows=pd.concat(sources.values(),ignore_index=True)
    all_rows['monitor']=all_rows.monitor.replace(ALIASES)
    for i,row in master.iterrows():
        if 'CURE' in row.environment:continue
        g=all_rows[all_rows.environment.eq(row.environment)]
        ph=g[g.monitor.eq(PHCM)].set_index('seed');q=g[g.monitor.eq(Q10)].set_index('seed')
        diff=(ph.youden_J-q.youden_J).dropna();sm=finite_interval(diff)
        for monitor,tag in [(PHCM,'phcm_1scalar'),(Q10,'q10drop_1scalar')]:
            m=g[g.monitor.eq(monitor)]
            for col,out in [('youden_J','J'),('timely_rate','timely'),('fa_rate','fa')]:
                master.loc[i,tag+'_'+out]=m[col].mean()
        master.loc[i,'cstrat_scalenorm_q15_J']=g[g.monitor.eq('1Scalar_ClassStrat_ScaleNorm_Q15Drop')].youden_J.mean()
        master.loc[i,'delta_J_phcm_minus_q10']=sm['mean']
        master.loc[i,'ci95_lo']=sm['ci95_low'];master.loc[i,'ci95_hi']=sm['ci95_high']
        master.loc[i,'paired_p']=1.0 if len(diff)>1 and np.max(np.abs(diff))<1e-12 else float(stats.ttest_1samp(diff,0).pvalue) if len(diff)>1 else np.nan
        mean=sm['mean'];master.loc[i,'symmetric_outcome_zone']='PHCM_ADVANTAGE' if mean>.05 else 'TAIL_ADVANTAGE' if mean<-.05 else 'PRACTICALLY_EQUIVALENT'
        master.loc[i,'symmetric_concordant']=bool(mean>.05) if row.pre_composite_idx>=1 else bool(mean<=.05)
        ds=denom[denom.environment.eq(row.environment)]
        master.loc[i,'n_event']=int(ds.n_event.sum());master.loc[i,'n_control']=int(ds.n_control.sum())
        master.loc[i,'n_valid']=int(ds.n_valid.sum());master.loc[i,'n_seeds']=len(ds)
    sources['stage2_pre_outcome_regime_master_summary.csv']=master
    return sources,denom


def corrected_source(name,root=ROOT):
    return load_sources(Path(root).resolve())[0][name].copy()


def corrected_calibration(root=ROOT):
    root=Path(root).resolve();d=pd.read_csv(root/'data/v10/v10_holdout8_zero_cliff_and_supervised_cal_rows.csv')
    source=corrected_source('stage2_blind_holdout_confirmation.csv',root)
    d['monitor']=d.monitor.replace(ALIASES)
    source['monitor']=source.monitor.replace(ALIASES)
    keys=['environment','seed','monitor']
    # Labelled-path rates match; denominator transfer to control-only columns is
    # conditional on the stated shared-confirmation-pool design. Missing path
    # identities prevent independent verification of that alignment.
    chk=d.merge(source[keys+['archived_timely_rate','archived_fa_rate']],on=keys,validate='one_to_one')
    if len(chk)!=len(d) or not np.allclose(chk.cnf_timely_labelled,chk.archived_timely_rate,atol=1e-10) or not np.allclose(chk.cnf_fa_labelled,chk.archived_fa_rate,atol=1e-10):
        raise ValueError('Cannot transfer confirmation-denominator evidence to unmatched v10 records')
    denom=load_sources(root)[1][['environment','seed','n_event','n_control','n_valid','denominator_evidence']]
    d=d.merge(denom,on=['environment','seed'],validate='many_to_one')
    for suffix in ('labelled','zero_cliff'):
        for col in ('J','timely','fa'):d['archived_cnf_'+col+'_'+suffix]=d['cnf_'+col+'_'+suffix]
        d.loc[d.n_event.eq(0),'cnf_timely_'+suffix]=np.nan
        d.loc[d.n_control.eq(0),'cnf_fa_'+suffix]=np.nan
        d['cnf_J_'+suffix]=d['cnf_timely_'+suffix]-d['cnf_fa_'+suffix]
    d['calibration_reexecution_status']='retained metrics; denominator transfer conditional on stated shared-confirmation-pool design; original control-only path identities and thresholds unavailable'
    return d


def derive(output: Path,root=ROOT):
    output=output.resolve();output.mkdir(parents=True,exist_ok=True)
    if output == Path(root)/'data/v5' or Path(root)/'data/v5' in output.parents:raise ValueError('Do not replace historical inputs')
    sources,denom=load_sources(Path(root).resolve())
    for name,d in sources.items():d.to_csv(output/name,index=False,lineterminator='\n')
    denom.to_csv(output/'warning_seed_denominators.csv',index=False)
    summary=denom.groupby('environment',sort=False).agg(n_seeds=('seed','nunique'),n_event=('n_event','sum'),n_control=('n_control','sum'),n_valid=('n_valid','sum')).reset_index()
    summary.to_csv(output/'warning_environment_denominators.csv',index=False)
    corrected_calibration(root).to_csv(output/'holdout_calibration_corrected_rows.csv',index=False)
    missing=denom[denom.n_valid.eq(0)]
    master=sources['stage2_pre_outcome_regime_master_summary.csv']
    raw=master[master.split_role.isin(['Development','Blind_Holdout'])]
    correlations={}
    for name,sub in [('Development_9Env',raw[raw.split_role.eq('Development')]),('Blind_Holdout_8Env',raw[raw.split_role.eq('Blind_Holdout')]),('Combined_17Env',raw)]:
        sr=stats.spearmanr(sub.pre_composite_idx,sub.delta_J_phcm_minus_q10.round(12))
        pr=stats.pearsonr(np.log(np.maximum(sub.pre_composite_idx,1e-6)),sub.delta_J_phcm_minus_q10)
        correlations[name]=dict(n_environments=len(sub),symmetric_eps0p05_concordant=int(sub.symmetric_concordant.sum()),spearman_rho_composite_vs_deltaJ=float(sr.statistic),spearman_p=float(sr.pvalue),pearson_r_log_composite_vs_deltaJ=float(pr.statistic),pearson_p=float(pr.pvalue))
    grid=[]
    for ti in [1.05,1.15,1.25,1.35,1.50]:
        for ts in [1.55,1.65,1.75,1.85,2.00]:
            agrees=((raw.pre_gamma_int>=ti)|(raw.pre_gamma_strat>=ts)).eq(raw.delta_J_phcm_minus_q10>.05)
            grid.append(dict(tau_int=ti,tau_strat=ts,dev_9_sym_concordant=int(agrees[raw.split_role.eq('Development')].sum()),holdout_8_sym_concordant=int(agrees[raw.split_role.eq('Blind_Holdout')].sum()),combined_17_sym_concordant=int(agrees.sum())))
    diagnostics=dict(frozen_tau_int=1.25,frozen_tau_strat=1.75,frozen_symmetric_equiv_margin_eps_J=.05,continuous_and_symmetric_concordance=correlations,threshold_sensitivity_grid_5x5=grid)
    (output/'stage2_regime_continuous_and_sensitivity_audit.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    meta=dict(analysis='Existing-result warning reanalysis with explicit denominator missingness',
        source_sha256={n:hashlib.sha256((Path(root)/'data/v5'/n).read_bytes()).hexdigest() for n,_,_,_ in INPUTS},
        missing_denominator_rows=missing.to_dict('records'),
        calibration_zero_controls=denom[denom.n_cal_control.eq(0)][['environment','seed','n_cal_event','n_cal_control']].to_dict('records'),
        calibration_scope='The five RF zero-control calibration seeds are also the five undefined-confirmation-J seeds. Their original fallback thresholds are preserved; the nominal 10% calibration FPR cap is unassessable. Calibration counts for other task families were not recovered.',
        aggregation='Finite J seeds within environment; then equal environment means, then equal family means. Recall retains event-only seeds; FPR excludes no-control seeds. Mean recall minus mean FPR can therefore differ from mean J.',
        counts='n_event/n_control are realised confirmation path counts summed once per seed, not independent model replications; n_valid counts seeds with both denominators.',
        denominator_recovery='RF: existing-generator re-execution. Others: unique integer solution using all monitor rates and unchanged generator confirmation-path totals. No per-path trajectories claimed for those rows.',
        control_only='Retained v10 metrics only. All labelled recall/FPR records match the earlier archive. Denominator transfer to the control-only columns is conditional on the stated shared-confirmation-pool design indicated by the schema; control-only path identities are unavailable to verify alignment independently. Original control-only generator, thresholds and calibration windows were not recovered; no new calibration execution is claimed.',
        bootstrap='Paired seed resampling within each family and observed estimability pattern; each environment remains equally weighted. Conditional on the fixed eight environments and missingness pattern.',
        agreement={role:int(g.symmetric_concordant.sum()) for role,g in master[master.split_role.isin(['Development','Blind_Holdout'])].groupby('split_role')})
    (output/'warning_reanalysis_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(summary.to_string(index=False));return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/reproduction/data/v13/warning')
    a=p.parse_args();derive(a.output_dir)
