#!/usr/bin/env python3
"""Rebuild transfer readouts from retained base predictions; export all cohorts.

No base-classifier training is performed. The canonical nine readouts and two
constant references are all recorded; inference uses the eight prespecified
contrasts per transfer task with five paired seeds.
"""
from pathlib import Path
import argparse,hashlib,json,sys,os
for _thread_key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_key]='1'
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel,t
try:
    from . import reexecute_transfer_with_cohorts as instrumentation
except ImportError:
    import reexecute_transfer_with_cohorts as instrumentation

TASKS=['avGFP_Pure_NHalf_to_Pure_CHalf_Natural','avGFP_Pure_NHalf_to_Pure_CHalf_PocketShear','FrozenReadout_avGFP_to_AAV2_All45','FrozenReadout_avGFP_to_AAV2_Fixed_k4']
MODELS=['G_L0_Bio_GE_Bounded','G_L1_Static_Neural_Bounded','G_L2_Mean_Dyn_Bounded','G_L3_TailQuant_Bounded','G_L4_Full_OT_PHCM_Bounded','Standalone_2D_Static_f1','Standalone_2D_TailQuant_f3','Standalone_2D_OT_PHCM_f4','Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4']
CONTRASTS=[('G_L1_Static_Neural_Bounded','G_L0_Bio_GE_Bounded'),('G_L4_Full_OT_PHCM_Bounded','G_L0_Bio_GE_Bounded'),('G_L4_Full_OT_PHCM_Bounded','G_L1_Static_Neural_Bounded'),('G_L4_Full_OT_PHCM_Bounded','G_L2_Mean_Dyn_Bounded'),('G_L4_Full_OT_PHCM_Bounded','G_L3_TailQuant_Bounded'),('G_L4_Full_OT_PHCM_Bounded','Source_Mean_Baseline'),('Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4','Standalone_2D_TailQuant_f3'),('Standalone_2D_OT_PHCM_f4','Standalone_2D_TailQuant_f3')]

def bh(p):
    p=np.asarray(p,float);ix=np.argsort(p);q=np.empty(len(p));q[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--raw-dir',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--cache-dir',type=Path);args=ap.parse_args();args.out_dir.mkdir(parents=True,exist_ok=True);cache_dir=args.cache_dir or args.out_dir
    sys.path[:0]=[str(args.repo),str(args.repo/'src')]
    import experiments.reproduction._impl.run_stage3_genetics_2x2_decodability_and_rotated_his7 as mod
    mod.SHARDS=[str(p) for p in sorted(args.raw_dir.glob('proteingym_dms_*.parquet'))]
    instrumentation.MOD=mod;instrumentation.ORIGINAL_NATURAL=mod._build_natural_cohorts;instrumentation.ORIGINAL_POCKET=mod._build_pocket_shear_cohorts
    mod._build_natural_cohorts=instrumentation.instrument_natural;mod._build_pocket_shear_cohorts=instrumentation.instrument_pocket
    def cached_fit(df,X,y,yc,k,sub,seed):
        z=np.load(cache_dir/'prediction_cache'/f'{df.DMS_id.iloc[0]}_seed{seed}.npz')
        assert np.array_equal(k,z['k']) and np.array_equal(y,z['y_binary'])
        return tuple(z[n] for n in ['p_mlp','p_ge','phi_ge','fragility','used_for_training_or_calibration'])
    mod._fit_ge_and_calibrated_mlp=cached_fit
    pred_calls=[]
    OriginalBounded=mod.BoundedLogitRegressor
    class CaptureBounded(OriginalBounded):
        def predict(self,X):
            pred=super().predict(X);pred_calls.append(pred.copy());return pred
    mod.BoundedLogitRegressor=CaptureBounded
    for key,dms in [('gfp','GFP_AEQVI_Sarkisyan_2016'),('aav','CAPSD_AAV2S_Sinai_2021')]:
        df=mod.load_dms_raw(dms,k_max_cap=7);mod._TRANSFER_SHARED[key]=(df,*mod.encode_discrete_sequences(df))
    predictions=[];denoms=[];allmetrics=[]
    for seed in [31,37,41,43,47]:
        instrumentation.CURRENT_SEED=seed;instrumentation.CAPTURE=[];pred_calls.clear()
        metrics=mod._run_transfer_seed_worker(seed);allmetrics.extend(metrics)
        assert len(pred_calls)==36
        c=pd.DataFrame(instrumentation.CAPTURE)
        ng=c.loc[c.protein.eq('GFP_AEQVI_Sarkisyan_2016')&c.cohort_kind.eq('natural')]
        pk=c.loc[c.protein.eq('GFP_AEQVI_Sarkisyan_2016')&c.cohort_kind.eq('pocket_shear')]
        aa=c.loc[c.protein.eq('CAPSD_AAV2S_Sinai_2021')]
        sets=[(ng.loc[ng.domain.eq('Pure_NHalf')],ng.loc[ng.domain.eq('Pure_CHalf')]),(pk.loc[pk.domain.eq('Pure_NHalf')],pk.loc[pk.domain.eq('Pure_CHalf')]),(ng,aa),(ng.loc[ng.k_current.eq(3)],aa.loc[aa.k_current.eq(4)])]
        for task_i,(task,(train,test)) in enumerate(zip(TASKS,sets)):
            for role,co in [('source',train),('target',test)]:
                denoms.append(dict(task=task,seed=seed,role=role,n_cohorts=len(co),sum_next_sequence_cohort_exposures=int(co.n_next.sum()),sum_selected_sequence_cohort_exposures=int(co.n_selected_functional_prediction.sum()),minimum_selected_per_cohort=int(co.n_selected_functional_prediction.min()),maximum_selected_per_cohort=int(co.n_selected_functional_prediction.max()),empty_selection_fallbacks=int(co.empty_selection_fallback.sum())))
            out=[('Const_0.50_Baseline',np.full(len(test),.5)),('Source_Mean_Baseline',np.full(len(test),train.screening_response.mean()))]+list(zip(MODELS,pred_calls[task_i*9:(task_i+1)*9]))
            for model,pred in out:
                assert len(pred)==len(test)
                for row,yhat in zip(test.to_dict('records'),pred):
                    predictions.append(dict(task=task,seed=seed,model=model,cohort_id=row['cohort_id'],k_current=row['k_current'],n_next=row['n_next'],n_selected_functional_prediction=row['n_selected_functional_prediction'],empty_selection_fallback=row['empty_selection_fallback'],observed_screening_risk=row['screening_response'],predicted_screening_risk=float(yhat)))
        print('replayed readouts',seed,flush=True)
    m=pd.DataFrame(allmetrics);published=pd.read_csv(cache_dir/'transfer_metrics_reexecuted.csv')
    check=m.merge(published,on=['task','seed','model'],suffixes=('_replay','_run'),validate='one_to_one')
    difference=float(np.max(abs(check.rmse_replay-check.rmse_run)))
    assert difference<1e-10,difference
    pd.DataFrame(predictions).to_csv(args.out_dir/'transfer_cohort_predictions.csv',index=False, lineterminator='\n')
    pd.DataFrame(denoms).to_csv(args.out_dir/'transfer_task_denominators.csv',index=False, lineterminator='\n')
    stats=[]
    for task in TASKS:
        df=m.loc[m.task.eq(task)].pivot(index='seed',columns='model',values='rmse')
        block=[]
        for a,b in CONTRASTS:
            diff=(df[a]-df[b]).to_numpy();se=np.std(diff,ddof=1)/np.sqrt(len(diff));crit=t.ppf(.975,len(diff)-1);tt,p=ttest_rel(df[a],df[b])
            block.append(dict(task=task,ref=a,comp=b,n_seed_pairs=len(diff),ref_rmse=float(df[a].mean()),comp_rmse=float(df[b].mean()),diff_rmse=float(diff.mean()),diff_sd=float(np.std(diff,ddof=1)),ci95_low=float(diff.mean()-crit*se),ci95_high=float(diff.mean()+crit*se),paired_t=float(tt),raw_p=float(p)))
        for row,q in zip(block,bh([r['raw_p'] for r in block])):row['bh_q']=float(q)
        stats.extend(block)
    st=pd.DataFrame(stats);st.to_csv(args.out_dir/'transfer_inference_reexecuted.csv',index=False, lineterminator='\n')
    m.groupby(['task','model'],sort=False).agg(mean_rmse=('rmse','mean'),sd_rmse=('rmse','std'),mean_spearman=('spearman_rho','mean'),n_seeds=('seed','nunique')).reset_index().to_csv(args.out_dir/'transfer_summary_reexecuted.csv',index=False, lineterminator='\n')
    (args.out_dir/'transfer_record_checks.json').write_text(json.dumps({'readout_replay_max_abs_rmse_difference':difference,'cohort_predictions':len(predictions),'task_denominator_rows':len(denoms),'local_tests':len(stats),'tests_per_task':8,'n_seed_pairs':5,'all_base_prediction_inputs_verified':True,'note':'Sequence exposures can repeat across tasks and seeds; these are not independent variant counts.'},indent=2), encoding='utf-8', newline='\n')
    print(st.loc[st.comp.eq('G_L3_TailQuant_Bounded')|st.ref.eq('Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4'),['task','ref','comp','diff_rmse','raw_p','bh_q']].to_string(index=False))

if __name__=='__main__':main()
