#!/usr/bin/env python3
"""Recompute shared-stream support effects and their descriptive gain decomposition."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from _common import RESULTS,parser,readiness,check_or_require,output_dir,write_json,sha

def main():
    p=parser(__doc__,'round10_summary');p.add_argument('--input',type=Path,default=RESULTS/'torchsig_round10_trajectory_summary.csv');a=p.parse_args()
    r=readiness('original_round10_summary',[a.input],['numpy','pandas'],['Uses 40 recorded seed–arm–path endpoints, not a new training run.'])
    if check_or_require(a,r):return
    import numpy as np
    import pandas as pd
    d=pd.read_csv(a.input);need=['replicate_seed','regime','path','start_risk','end_risk'];assert set(need)<=set(d)
    assert not d.duplicated(['replicate_seed','regime','path']).any()
    base=d[d.regime=='baseline'][['replicate_seed','path','start_risk','end_risk']]
    rows=[]
    for arm in ['random_broad','cliff_aware']:
        m=base.merge(d[d.regime==arm],on=['replicate_seed','path'],suffixes=('_base','_arm'),validate='one_to_one')
        for _,q in m.iterrows():
            terminal=q.end_risk_base-q.end_risk_arm;anchor=q.start_risk_base-q.start_risk_arm
            rows.append({'seed':q.replicate_seed,'path':q.path,'regime':arm,'terminal_gain':terminal,'anchor_gain':anchor,'future_sbt_suppression':terminal-anchor})
    e=pd.DataFrame(rows);s=e.groupby(['seed','regime'])[['terminal_gain','anchor_gain','future_sbt_suppression']].mean().reset_index()
    summary=s.groupby('regime')[['terminal_gain','anchor_gain','future_sbt_suppression']].mean().reset_index()
    assert np.max(abs(summary.terminal_gain-summary.anchor_gain-summary.future_sbt_suppression))<1e-12
    out=output_dir(a.out);e.to_csv(out/'pathwise_gain_decomposition.csv',index=False);s.to_csv(out/'seed_gain_decomposition.csv',index=False);summary.to_csv(out/'training_gain_decomposition.csv',index=False)
    d.groupby(['replicate_seed','regime'])[['start_risk','end_risk']].mean().reset_index().to_csv(out/'four_arm_seed_means.csv',index=False)
    report={'status':'recomputed_from_stored_endpoints','source_sha256':sha(a.input),'n_rows':len(d),'n_seeds':d.replicate_seed.nunique(),'n_arms':d.regime.nunique(),'n_paths_per_seed_arm':d.path.nunique(),'closure_max_error':float(np.max(abs(summary.terminal_gain-summary.anchor_gain-summary.future_sbt_suppression))),'note':'Decomposition is descriptive for this shared stream; it is not a temporal decomposition of the newer static acquisition benchmark.'}
    write_json(out/'run_report.json',report);print(summary.to_string(index=False))
if __name__=='__main__':main()
