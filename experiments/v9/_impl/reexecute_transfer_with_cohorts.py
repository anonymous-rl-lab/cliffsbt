#!/usr/bin/env python3
"""Execute the published bounded-transfer protocol and retain cohort denominators.

The training/feature/readout code is imported unchanged from the supplied package.
Cohort instrumentation independently reconstructs the same indices and asserts
that every recorded screening response equals the response used by the model.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys, time
import multiprocessing as mp
for _thread_key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_key]='1'
import numpy as np
import pandas as pd

MOD=None; OUT=None; ORIGINAL_FIT=None; ORIGINAL_NATURAL=None; ORIGINAL_POCKET=None
CAPTURE=[]; CURRENT_SEED=None

def record_endpoint(df,y,pm,ip,ic,inx,dom,kc,cohort_id,kind):
    yp=np.argmax(pm[inx],axis=1); selected=yp==1
    err=float(np.mean(yp!=y[inx])); npos=int(selected.sum())
    response=float(np.mean(y[inx][selected]==0)) if npos else err
    return dict(run_id='v9_transfer_reexecution',seed=CURRENT_SEED,protein=df.DMS_id.iloc[0],cohort_kind=kind,cohort_id=cohort_id,domain=dom,k_previous=kc-1,k_current=kc,k_next=kc+1,n_previous=len(ip),n_current=len(ic),n_next=len(inx),n_next_functional=int(y[inx].sum()),n_selected_functional_prediction=npos,n_selected_true_nonfunctional=int(np.sum((y[inx]==0)&selected)),empty_selection_fallback=npos==0,screening_response=response,next_shell_classification_error=err,selected_nonfunctional_fraction=(response if npos else np.nan),next_mutant_sha256=hashlib.sha256('\n'.join(df.mutant.iloc[inx]).encode()).hexdigest())

def instrument_natural(dms_key,df,phys,y,k,pm,pg,phig,used):
    recs=ORIGINAL_NATURAL(dms_key,df,phys,y,k,pm,pg,phig,used)
    doms=[];subs=[]
    for i,ps in enumerate(df.positions):
        if used[i]:doms.append('USED');subs.append('USED')
        elif dms_key=='avgfp_pure_halves':
            if all(p<=119 for p in ps):doms.append('Pure_NHalf');subs.append(f'N_{ps[0]//12}')
            elif all(p>119 for p in ps):doms.append('Pure_CHalf');subs.append(f'C_{ps[0]//12}')
            else:doms.append('SKIP');subs.append('SKIP')
        else:doms.append('AAV2');subs.append(f'AAV_pos{ps[0]}')
    w=pd.DataFrame({'ix':np.arange(len(df)),'dom':doms,'sub':subs,'k':k})
    w=w.loc[~w.dom.isin(['USED','SKIP'])]
    steps=[(2,3,4),(3,4,5)] if dms_key!='aav2_natural' else [(3,4,5),(4,5,6)]
    minimum=8 if dms_key=='avgfp_pure_halves' else 15;rows=[]
    for (dom,sub),g in w.groupby(['dom','sub']):
        byk={kv:gg.ix.to_numpy() for kv,gg in g.groupby('k')}
        for kp,kc,kn in steps:
            if all(kv in byk and len(byk[kv])>=minimum for kv in [kp,kc,kn]):
                rows.append(record_endpoint(df,y,pm,byk[kp],byk[kc],byk[kn],dom,kc,f'{sub}_k{kc}','natural'))
    assert len(rows)==len(recs),(len(rows),len(recs))
    for row,rec in zip(rows,recs):
        assert row['domain']==rec['dom'] and row['k_current']==rec['k_curr']
        assert abs(row['screening_response']-rec['dud_next'])<1e-14
        CAPTURE.append(row)
    return recs

def instrument_pocket(df,phys,y,k,pm,pg,phig,frag,used,seed):
    recs=ORIGINAL_POCKET(df,phys,y,k,pm,pg,phig,frag,used,seed)
    rng=np.random.default_rng(seed);doms=[];rows=[]
    for i,ps in enumerate(df.positions):
        if used[i]:doms.append('USED')
        elif all(p<=119 for p in ps):doms.append('Pure_NHalf')
        elif all(p>119 for p in ps):doms.append('Pure_CHalf')
        else:doms.append('SKIP')
    for dom in ['Pure_CHalf','Pure_NHalf']:
        dix=np.flatnonzero(np.array(doms)==dom)
        for kp,kc,kn in [(2,3,4),(3,4,5)]:
            ipa,ica,ina=(dix[k[dix]==kv] for kv in [kp,kc,kn])
            nc=min(16,len(ipa)//24,len(ica)//24,len(ina)//24)
            if nc<4:continue
            def split(pool):
                med=np.median(frag[pool]);co=pool[frag[pool]<=med].copy();pk=pool[frag[pool]>med].copy()
                rng.shuffle(co);rng.shuffle(pk);return list(co),list(pk)
            cp,pp=split(ipa);cc,pc=split(ica);cn,pn=split(ina)
            wsize=min(40,len(ipa)//nc,len(ica)//nc,len(ina)//nc)
            for step,rpk in enumerate(np.linspace(.05,.85,nc)):
                npk=min(int(round(wsize*rpk)),len(pp),len(pc),len(pn));nco=min(wsize-npk,len(cp),len(cc),len(cn))
                if npk+nco<18:continue
                ip=np.array([pp.pop() for _ in range(npk)]+[cp.pop() for _ in range(nco)],int)
                ic=np.array([pc.pop() for _ in range(npk)]+[cc.pop() for _ in range(nco)],int)
                inx=np.array([pn.pop() for _ in range(npk)]+[cn.pop() for _ in range(nco)],int)
                rows.append(record_endpoint(df,y,pm,ip,ic,inx,dom,kc,f'{dom}_k{kc}_mixture{step}','pocket_shear'))
    assert len(rows)==len(recs),(len(rows),len(recs))
    for row,rec in zip(rows,recs):
        assert row['domain']==rec['dom'] and row['k_current']==rec['k_curr']
        assert abs(row['screening_response']-rec['dud_next'])<1e-14
        CAPTURE.append(row)
    return recs

def instrument_fit(df,X,y,yc,k,sub,seed):
    result=ORIGINAL_FIT(df,X,y,yc,k,sub,seed)
    name=df.DMS_id.iloc[0]
    pm,pg,phi,frag,used=result
    np.savez_compressed(OUT/'prediction_cache'/f'{name}_seed{seed}.npz',p_mlp=pm,p_ge=pg,phi_ge=phi,fragility=frag,used_for_training_or_calibration=used,k=k,y_binary=y)
    return result

def run_one(seed):
    global CAPTURE,CURRENT_SEED
    CURRENT_SEED=seed;CAPTURE=[];start=time.monotonic()
    rows=MOD._run_transfer_seed_worker(seed)
    pd.DataFrame(rows).to_csv(OUT/f'transfer_metrics_seed{seed}.csv',index=False, lineterminator='\n')
    pd.DataFrame(CAPTURE).to_csv(OUT/f'transfer_cohorts_seed{seed}.csv',index=False, lineterminator='\n')
    duration=time.monotonic()-start
    (OUT/f'timing_seed{seed}.json').write_text(json.dumps({'seed':seed,'seconds':duration,'cohorts':len(CAPTURE),'metric_rows':len(rows)},indent=2), encoding='utf-8', newline='\n')
    print(f'seed {seed}: {duration:.1f}s, {len(CAPTURE)} cohorts, {len(rows)} metrics',flush=True)
    return seed

def main():
    global MOD,OUT,ORIGINAL_FIT,ORIGINAL_NATURAL,ORIGINAL_POCKET
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--raw-dir',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--seeds',type=int,nargs='+',default=[31,37,41,43,47]);ap.add_argument('--workers',type=int,default=1)
    args=ap.parse_args();OUT=args.out_dir;OUT.mkdir(parents=True,exist_ok=True);(OUT/'prediction_cache').mkdir(exist_ok=True)
    sys.path.insert(0,str(args.repo));sys.path.insert(0,str(args.repo/'src'))
    import experiments.reproduction._impl.run_stage3_genetics_2x2_decodability_and_rotated_his7 as mod
    MOD=mod;MOD.SHARDS=[str(p) for p in sorted(args.raw_dir.glob('proteingym_dms_*.parquet'))]
    ORIGINAL_FIT=MOD._fit_ge_and_calibrated_mlp;ORIGINAL_NATURAL=MOD._build_natural_cohorts;ORIGINAL_POCKET=MOD._build_pocket_shear_cohorts
    MOD._fit_ge_and_calibrated_mlp=instrument_fit;MOD._build_natural_cohorts=instrument_natural;MOD._build_pocket_shear_cohorts=instrument_pocket
    for key,dms in [('gfp','GFP_AEQVI_Sarkisyan_2016'),('aav','CAPSD_AAV2S_Sinai_2021')]:
        df=MOD.load_dms_raw(dms,k_max_cap=7);enc=MOD.encode_discrete_sequences(df);MOD._TRANSFER_SHARED[key]=(df,*enc)
        print(key,'rows',len(df),'features',enc[0].shape[1],flush=True)
    if args.workers==1:
        for seed in args.seeds:run_one(seed)
    else:
        with mp.get_context('fork').Pool(args.workers) as pool:list(pool.imap_unordered(run_one,args.seeds))
    allm=pd.concat([pd.read_csv(OUT/f'transfer_metrics_seed{s}.csv') for s in args.seeds],ignore_index=True)
    allc=pd.concat([pd.read_csv(OUT/f'transfer_cohorts_seed{s}.csv') for s in args.seeds],ignore_index=True)
    allm.to_csv(OUT/'transfer_metrics_reexecuted.csv',index=False, lineterminator='\n');allc.to_csv(OUT/'transfer_cohort_metadata.csv',index=False, lineterminator='\n')
    info={'run_id':'v9_transfer_reexecution','seeds':args.seeds,'original_implementation':str(Path(MOD.__file__).relative_to(args.repo)),'original_implementation_sha256':hashlib.sha256(Path(MOD.__file__).read_bytes()).hexdigest(),'training_changes':None,'instrumentation':'Additional prediction caches and independently reconstructed cohort denominators; exact per-cohort screening-response assertions','input_revision':'1ea2aa10a328cc085b64328e790c54755fe32b10','new_execution':True}
    (OUT/'transfer_reexecution_manifest.json').write_text(json.dumps(info,indent=2), encoding='utf-8', newline='\n')

if __name__=='__main__':main()
