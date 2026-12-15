import os
"""Exploratory audit of future aggregate-risk prediction from archived outputs.

No original classifier is fitted. All feature sets and the ridge strength below
are fixed before executing the audit; no performance-based feature selection.
"""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import Ridge


def run(SRC, OUT):
    SRC=Path(SRC); OUT=Path(OUT); OUT.mkdir(parents=True,exist_ok=True)
    tic=time.time()
    z=np.load(SRC)
    err=z['predictions'] != z['labels'][None,None,None,:]
    # One deterministic class-balanced identity split, reused at every window.
    rng=np.random.default_rng(2601001)
    side=np.zeros(err.shape[-1],bool)
    for c in np.unique(z['labels']):
        ids=np.flatnonzero(z['labels']==c); rng.shuffle(ids); side[ids[:len(ids)//2]]=True
    rows=[]; preds=[]
    # Primary is severity 3 -> 5; 2 and 4 are declared sensitivity checks.
    for t in (2,3,4):
        for split in (0,1):
            a=err[...,side if split==0 else ~side]
            b=err[...,~side if split==0 else side]
            for si,s in enumerate(z['seeds']):
                for ci,c in enumerate(z['corruptions']):
                    e=a[si,ci,:t+1]
                    risks=e.mean(-1)
                    gross=np.mean(e[1:]!=e[:-1],axis=1)
                    row={'t':t,'split':split,'seed':int(s),'family':str(c),
                         'y':float(b[si,ci,5].mean()-b[si,ci,t].mean()),
                         'gross_last':float(gross[-1]),'gross_mean':float(gross.mean()),
                         'ever_error':float(e.any(0).mean()),
                         'always_error':float(e.all(0).mean())}
                    row.update({f'r{k}':float(risks[k]) for k in range(t+1)})
                    rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(OUT/'features.csv',index=False)
    for t in (2,3,4):
        for split in (0,1):
            d=df[(df.t==t)&(df.split==split)].reset_index(drop=True)
            base=[f'r{k}' for k in range(t+1)]
            sets={'risk_history':base,
                  'risk_plus_gross':base+['gross_last'],
                  'risk_plus_ledger':base+['gross_last','gross_mean','ever_error','always_error']}
            for cv in ('family','seed_and_family'):
                for i,test in d.iterrows():
                    keep=d.family!=test.family
                    if cv=='seed_and_family': keep &= d.seed!=test.seed
                    for name,cols in sets.items():
                        m=make_pipeline(FunctionTransformer(lambda x: np.asarray(x)*10.0), StandardScaler(with_std=False), Ridge(alpha=10.0))
                        m.fit(d.loc[keep,cols],d.loc[keep,'y'])
                        yhat=float(m.predict(d.loc[[i],cols])[0])
                        preds.append({'t':t,'split':split,'cv':cv,'model':name,
                                      'seed':int(test.seed),'family':test.family,
                                      'y':test.y,'prediction':yhat})
    pr=pd.DataFrame(preds)
    pr['sqerr']=(pr.prediction-pr.y)**2
    pr['abserr']=abs(pr.prediction-pr.y)
    pr.to_csv(OUT/'predictions.csv',index=False)
    summary=[]
    for keys,g in pr.groupby(['t','cv','model']):
        summary.append(dict(zip(['t','cv','model'],keys))|{'rmse':float(np.sqrt(g.sqerr.mean())),'mae':float(g.abserr.mean())})
    sm=pd.DataFrame(summary); sm.to_csv(OUT/'summary.csv',index=False)
    se=pr.groupby(['t','cv','model','seed'])[['sqerr','abserr']].mean().reset_index()
    se['rmse']=np.sqrt(se.sqerr); se.to_csv(OUT/'by_seed.csv',index=False)
    # Family summaries keep common identities/seeds together; no iid row p-values.
    fa=pr.groupby(['t','cv','model','family'])[['sqerr','abserr']].mean().reset_index()
    fa.to_csv(OUT/'by_family.csv',index=False)
    (OUT/'design.json').write_text(json.dumps({'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),
       'primary':'severity3_to5 future risk increment on disjoint identities',
       'sensitivity_severities':[2,4], 'ridge_alpha':10.0,'feature_scale':'fixed common 0.1 fraction; centered only',
       'scale_audit':'Initial StandardScaler run retained in initial_standard_scaler. Near-constant clean-risk feature across two training seeds caused extreme extrapolation. Common physical fraction scale adopted without searching strengths or features.',
       'split_seed':2601001,
       'n_classifier_seeds':3,'n_families':15,'identity_panels':[int(side.sum()),int((~side).sum())],
       'cv':'leave corruption family out; additionally leave seed and family out',
       'full_past_risk_includes_all_its_first_differences':True,
       'status':'post hoc exploratory reuse of previously unblinded outputs',
       'elapsed_seconds':time.time()-tic},indent=2))
    print(sm.to_string(index=False))

