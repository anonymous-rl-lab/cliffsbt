"""Original identity-history analysis; explicit inputs, no import-time fitting."""
def run(input_path,output_dir):
    import os
    os.environ['OMP_NUM_THREADS']='2'
    os.environ['OPENBLAS_NUM_THREADS']='2'
    os.environ['MKL_NUM_THREADS']='2'
    import hashlib, json, time
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
    from pathlib import Path
    start=time.time()
    root=Path(output_dir); p=Path(input_path)
    root.mkdir(parents=True,exist_ok=True)
    a=np.load(p)
    pred=a['predictions']; margins=a['margins']; labels=a['labels']; errs=pred!=labels[None,None,None,:]
    print('sign_mismatches',int(((margins<0)!=errs).sum()),'zero_margins',int((margins==0).sum()),flush=True)
    family=np.array([0,0,0,1,1,1,1,2,2,2,2,3,3,3,3])
    family_names=['noise','blur','weather','digital']
    identity_half=np.array([int(hashlib.sha256(('cliff_identity_persistence_v1:'+str(i)).encode()).hexdigest()[:8],16)%2 for i in range(10000)])
    config=dict(landmark_level=3,target='errors at both levels 4 and 5, conditional on error at level 3',split='SHA256 identity halves crossed with leave-one-corruption-family-out; 2 reciprocal identity folds; train/test family and identity disjoint',models=['base','base_history','full_margin','full_margin_history'],estimator=dict(name='HistGradientBoostingClassifier',max_iter=60,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=1.0,learning_rate=.1,early_stopping=False,random_state=0),families=dict(zip(family_names,[[str(x) for x in a['corruptions'][family==f]] for f in range(4)])),selection='Fixed one estimator/one endpoint; no hyperparameter or landmark search',interpretation='Label-aware diagnostic, not an online label-free alarm experiment. Complete margin history determines error-sign history (absent exact ties).')
    (root/'config.json').write_text(json.dumps(config,indent=2))
    rows=[]; pred_rows=[]
    for si,seed in enumerate(a['seeds']):
        XX=[]; YY=[]; II=[]; FF=[]; CC=[]
        for ci,corr in enumerate(a['corruptions']):
            e=errs[si,ci]; m=margins[si,ci]; mask=e[3]; ix=np.flatnonzero(mask)
            prior=e[:4,ix].T
            run=np.ones(len(ix),int)
            alive=np.ones(len(ix),bool)
            for t in (2,1,0):
                alive=alive & prior[:,t]; run+=alive
            recovered=((prior[:,:-1]) & (~prior[:,1:])).sum(1)
            history=np.column_stack([run,prior[:,:3].sum(1),recovered,prior[:,0]])
            pop=e[:4].mean(1)
            # True class one-hot prevents imposing an ordinal class effect. All past population risk included in every model.
            nuisance=np.column_stack([np.eye(10)[labels[ix]], np.broadcast_to(pop,(len(ix),4))])
            base=np.column_stack([m[3,ix],m[3,ix]-m[2,ix],nuisance])
            full=np.column_stack([base,m[0,ix],m[1,ix],m[2,ix]])
            features={'base':base,'base_history':np.column_stack([base,history]),'full_margin':full,'full_margin_history':np.column_stack([full,history])}
            XX.append(features);YY.append(e[4,ix]&e[5,ix]);II.append(ix);FF.append(np.repeat(family[ci],len(ix)));CC.append(np.repeat(ci,len(ix)))
        X={k:np.concatenate([x[k] for x in XX]) for k in config['models']}; y=np.concatenate(YY); ids=np.concatenate(II); fs=np.concatenate(FF); cs=np.concatenate(CC); halves=identity_half[ids]
        out={k:np.full(len(y),np.nan) for k in X}
        for f in range(4):
          for test_half in (0,1):
            train=(fs!=f)&(halves!=test_half);test=(fs==f)&(halves==test_half)
            for name,x in X.items():
              clf=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=1.,learning_rate=.1,early_stopping=False,random_state=0)
              clf.fit(x[train],y[train]);out[name][test]=clf.predict_proba(x[test])[:,1]
        for f in [-1,0,1,2,3]:
          mask=np.ones(len(y),bool) if f==-1 else fs==f
          for name,yp in out.items():
            rows.append(dict(seed=int(seed),family='all' if f==-1 else family_names[f],model=name,n=int(mask.sum()),prevalence=float(y[mask].mean()),auc=roc_auc_score(y[mask],yp[mask]),logloss=log_loss(y[mask],yp[mask],labels=[False,True]),brier=brier_score_loss(y[mask],yp[mask])))
        for ci,corr in enumerate(a['corruptions']):
          mask=cs==ci
          for name,yp in out.items():
            rows.append(dict(seed=int(seed),family=str(corr),model=name,n=int(mask.sum()),prevalence=float(y[mask].mean()),auc=roc_auc_score(y[mask],yp[mask]),logloss=log_loss(y[mask],yp[mask],labels=[False,True]),brier=brier_score_loss(y[mask],yp[mask])))
        np.savez_compressed(root/f'predictions_seed{seed}.npz',y=y,identity=ids,family=fs,corruption=cs,**out)
        print('completed',seed,'elapsed',round(time.time()-start,1),flush=True)
    df=pd.DataFrame(rows);df.to_csv(root/'metrics.csv',index=False)
    summary=df[df.family=='all'].groupby('model')[['auc','logloss','brier']].agg(['mean','min','max'])
    print(summary.to_string());summary.to_csv(root/'summary.csv')
    for first,second in [('base','base_history'),('full_margin','full_margin_history'),('base','full_margin'),('base_history','full_margin')]:
        d=df[df.family.isin(family_names)].pivot(index=['seed','family'],columns='model',values=['auc','logloss','brier'])
        print(first,'->',second,'auc delta',(d['auc'][second]-d['auc'][first]).describe().to_dict(),'better logloss blocks',int((d['logloss'][second]<d['logloss'][first]).sum()),'/12')
    print('elapsed',time.time()-start)
