#!/usr/bin/env python3
"""Recompute future-risk readout errors from cached cross-validated predictions."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from _common import HERE,CACHE,parser,readiness,check_or_require,output_dir,write_json,sha

def main():
    p=parser(__doc__,'cifar_forecast');p.add_argument('--input',type=Path,default=CACHE/'cifar_forecast/predictions.csv');p.add_argument('--paired-outputs',type=Path,help='Optional full paired_outputs.npz to reconstruct features and refit the original ridge readouts.');a=p.parse_args()
    if check_or_require(a,readiness('original_cifar_forecast_summary',[a.paired_outputs or a.input],['numpy','pandas']+(['sklearn'] if a.paired_outputs else []),['Cached forecast outputs only; original base classifiers and ridge readouts are not refitted.'])):return
    if a.paired_outputs:
        import sys;sys.path.insert(0,str(HERE/'cifar/src'));from forecast_readouts import run
        run(a.paired_outputs,output_dir(a.out));return
    import numpy as np
    import pandas as pd
    d=pd.read_csv(a.input);d['sqerr']=(d.prediction-d.y)**2;d['abserr']=abs(d.prediction-d.y);rows=[]
    for keys,g in d.groupby(['t','cv','model']):rows.append(dict(zip(['t','cv','model'],keys))|{'rmse':float(np.sqrt(g.sqerr.mean())),'mae':float(g.abserr.mean())})
    out=output_dir(a.out);pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);s=d.groupby(['t','cv','model','seed'])[['sqerr','abserr']].mean().reset_index();s['rmse']=np.sqrt(s.sqerr);s.to_csv(out/'by_seed.csv',index=False);write_json(out/'run_report.json',{'status':'cached_cross_validated_prediction_summary','source_sha256':sha(a.input),'n_rows':len(d),'n_classifier_seeds':d.seed.nunique(),'readouts_refitted':False});print(pd.DataFrame(rows).query('t==3').to_string(index=False))
if __name__=='__main__':main()
