#!/usr/bin/env python3
"""Recompute identity-history readout metrics from archived out-of-fold predictions."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from _common import HERE,CACHE,parser,readiness,check_or_require,output_dir,write_json,sha

def main():
    p=parser(__doc__,'cifar_identity');p.add_argument('--cache-dir',type=Path,default=CACHE/'cifar_identity');p.add_argument('--paired-outputs',type=Path,help='Optional full original paired_outputs.npz; refits diagnostic readouts and replaces cache-only mode.');a=p.parse_args();files=[a.cache_dir/f'predictions_seed{s}.npz' for s in [31,47,61]]
    if a.paired_outputs:files=[a.paired_outputs]
    if check_or_require(a,readiness('original_cifar_identity_metrics',files,['numpy','pandas','sklearn'],['These NPZs contain binary targets and OOF readout predictions, not raw CIFAR logits or severity trajectories. Base classifiers and readouts are not fitted.'])):return
    if a.paired_outputs:
        import sys;sys.path.insert(0,str(HERE/'cifar/src'));from identity_readouts import run
        run(a.paired_outputs,output_dir(a.out));return
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
    rows=[]
    for seed,path in zip([31,47,61],files):
        z=np.load(path,allow_pickle=False);y=z['y'];families=z['family']
        for family in [-1,0,1,2,3]:
            mask=np.ones(len(y),dtype=bool) if family==-1 else families==family
            for model in ['base','base_history','full_margin','full_margin_history']:
                yp=z[model][mask];yt=y[mask];rows.append({'seed':seed,'family':'all' if family==-1 else ['noise','blur','weather','digital'][family],'model':model,'n':int(mask.sum()),'auc':roc_auc_score(yt,yp),'logloss':log_loss(yt,yp,labels=[False,True]),'brier':brier_score_loss(yt,yp)})
    d=pd.DataFrame(rows);out=output_dir(a.out);d.to_csv(out/'metrics.csv',index=False);d[d.family=='all'].groupby('model')[['auc','logloss','brier']].agg(['mean','min','max']).to_csv(out/'summary.csv');write_json(out/'run_report.json',{'status':'cached_oof_prediction_replay','sources':{p.name:sha(p) for p in files},'n_classifier_seeds':3,'readouts_refitted':False,'missing_for_full_diagnostic':['original paired_outputs.npz with predictions,margins,labels,seeds,corruptions']});print(d[d.family=='all'].to_string(index=False))
if __name__=='__main__':main()
