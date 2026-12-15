#!/usr/bin/env python3
"""Replay original registered and nested CURE warning readouts from archived telemetry/scores."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import sys,json
from _common import HERE,CACHE,parser,readiness,check_or_require,output_dir,write_json,load_typed_cache,sha

def main():
    p=parser(__doc__,'cure_warning');p.add_argument('--paths',type=Path,default=CACHE/'cure/reconstructed_paths.json.gz');p.add_argument('--scores',type=Path,default=CACHE/'cure/fitted_scores.json.gz');p.add_argument('--refit-readouts',action='store_true',help='Refit the archived logistic readouts on calibration telemetry; no base classifier training. This mode was not run during packaging.');a=p.parse_args()
    r=readiness('original_cure_warning',[a.paths,a.scores,HERE/'cure/config/hybrid25_warning_model_frozen.json'],['numpy','pandas','sklearn'],['Default reuses fitted scores, reselects thresholds on calibration only, and evaluates confirmation. Cache has 150 calibration and 150 confirmation paths; not raw images or per-instance logits.'])
    if check_or_require(a,r):return
    import numpy as np
    import pandas as pd
    sys.path.insert(0,str(HERE/'cure/src'));import nested_readouts as nr
    cal,conf=load_typed_cache(a.paths);scores=load_typed_cache(a.scores)
    assert len(cal)==len(conf)==150 and {x['role'] for x in cal}=={'calibration'} and {x['role'] for x in conf}=={'confirmation'}
    # Exact released threshold grid and tie-breaking, vectorized; this is threshold evaluation, not model fitting.
    def choose(paths,ss):
        vals=np.concatenate([np.asarray(v,float)[1:] for v in ss.values()]);grid=np.unique(np.quantile(vals,np.linspace(0,1,1001)));grid=np.r_[grid,np.nextafter(vals.max(),np.inf)]
        matrix=np.array([ss[q['id']][1:] for q in paths]);events=np.array([q['event'] if q['event'] is not None else -1 for q in paths]);cliff=events>=0;control=~cliff
        tr=matrix[None,:,:]>=grid[:,None,None];alarms=np.where(tr.any(axis=2),tr.argmax(axis=2)+1,999);timely=cliff[None,:]&(alarms<events[None,:]);false=control[None,:]&(alarms<999);nt=timely.sum(1);nf=false.sum(1);best=None
        for i in np.flatnonzero(nf/control.sum()<=.075+1e-12):
            lead=float(np.median((events[None,:]-alarms)[i,timely[i]])) if nt[i] else -1;key=(nt[i]/cliff.sum(),lead,-nf[i]/control.sum(),-grid[i])
            if best is None or key>best[0]:best=(key,i)
        thr=float(grid[best[1]]);return thr,nr.eval_paths(paths,ss,thr)
    nr.choose_threshold=choose
    out=output_dir(a.out);summary=[];pathrows=[];seedrows=[]
    variants=['static_state','static_plus_net','static_plus_persistence','current_state','full34']
    for kind in variants:
        if a.refit_readouts:
            model,thr,cm,selection=nr.fit_refit_logistic(cal,kind);cs=nr.score_logistic(cal,kind,model);ts=nr.score_logistic(conf,kind,model);selection.to_csv(out/(kind+'_readout_selection.csv'),index=False)
        else:cs,ts=scores[kind];thr,cm=choose(cal,cs)
        tm=nr.eval_paths(conf,ts,thr)
        summary.append({'kind':kind,'threshold':thr,**{'cal_'+k:cm[k] for k in ['timely','cliffs','false','controls','median_lead']},**{'conf_'+k:tm[k] for k in ['timely','cliffs','false','controls','median_lead']}})
        frame=pd.DataFrame(tm['rows']);pathrows.extend([{'kind':kind,**q} for q in tm['rows']])
        for seed,g in frame.groupby('seed'):
            c=g[g.event.notna()];co=g[g.event.isna()];seedrows.append({'kind':kind,'seed':seed,'cliffs':len(c),'timely':int(c.timely.sum()),'controls':len(co),'false':int(co.false_alarm.sum())})
    from common import score_hybrid
    model=json.loads((HERE/'cure/config/hybrid25_warning_model_frozen.json').read_text());thr=float(model['alarm_threshold']);rs={q['id']:np.asarray(score_hybrid(q['hybrid25'],model),dtype=float) for q in conf};registered_mismatch=max(float(np.max(abs(rs[q['id']]-q['registered_scores']))) for q in conf);assert registered_mismatch<1e-12;reg=nr.eval_paths(conf,rs,thr)
    summary.append({'kind':'original_registered','threshold':thr,**{'conf_'+k:reg[k] for k in ['timely','cliffs','false','controls','median_lead']}})
    pd.DataFrame(summary).to_csv(out/'warning_summary.csv',index=False);pd.DataFrame(pathrows).to_csv(out/'nested_confirmation_paths.csv',index=False);pd.DataFrame(seedrows).to_csv(out/'nested_head_seed_counts.csv',index=False)
    write_json(out/'run_report.json',{'status':'readout_refit_on_cached_telemetry' if a.refit_readouts else 'recomputed_from_archived_scores','paths_sha256':sha(a.paths),'scores_sha256':sha(a.scores),'n_calibration_paths':len(cal),'n_confirmation_paths':len(conf),'n_classifier_heads':len({q['seed'] for q in conf}),'base_classifier_trained':False,'registered_score_max_abs_mismatch':registered_mismatch,'historical_provenance_reverified':False,'scope':'Post hoc replay on previously opened confirmation data; no new preregistration, raw-image reconstruction, or independent confirmation.'})
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
