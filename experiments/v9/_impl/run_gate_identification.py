#!/usr/bin/env python3
"""Fixed-protocol gate and TypiClust comparisons; see PROTOCOL.md.

Example:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python run_gate_identification.py --repo /path/to/cliff-sbt-repro \
      --dataset rf --out /path/to/results --workers 5

HIS7 input is a CSV or parquet table with the original ProteinGym DMS columns,
in original order. No changes are made to the source repository or old results.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, multiprocessing as mp, os, platform
import sys, time
from collections import defaultdict
from pathlib import Path

for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import t as student_t, ttest_rel
from sklearn.cluster import KMeans, MiniBatchKMeans
from threadpoolctl import threadpool_limits

ARGS = None
RF = None
HIS = None
SBT = None
HIS_ARRAYS = None
POLICIES = ['Full','Binary_empty','Support_only','Fixed_mix','TypiClust_shared']

def _json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist() if isinstance(x,np.ndarray) else str(x))+'\n', encoding='utf-8', newline='\n')

def _hash_array(x):
    a=np.ascontiguousarray(x)
    h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def _file_hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def _gate(lam):
    return 0.0 if lam<=0 else 1.0/(1.0+(5.0/max(float(lam),1e-6))**3)

def typiclust_shared(X_candidates, X_existing, budget, seed):
    """Official query rule in task-shared features; no labels accepted here."""
    Xc=np.asarray(X_candidates,dtype=np.float32)
    Xb=np.asarray(X_existing,dtype=np.float32)
    Z=np.vstack([Xb,Xc]); nb=len(Xb); B=int(budget)
    K=min(nb+B,500,len(Z))
    if K<=50:
        km=KMeans(n_clusters=K,random_state=int(seed),n_init=10,max_iter=300)
    else:
        km=MiniBatchKMeans(n_clusters=K,batch_size=5000,random_state=int(seed),
                          n_init=3,max_iter=100,max_no_improvement=10,
                          reassignment_ratio=0.01,tol=0.0)
    lab=km.fit_predict(Z)
    ids,ct=np.unique(lab,return_counts=True)
    labelled=np.bincount(lab[:nb],minlength=K)
    priority=sorted([int(c) for c,n in zip(ids,ct) if n>5],
                    key=lambda c:(int(labelled[c]),-int(np.sum(lab==c)),c))
    small=sorted([int(c) for c,n in zip(ids,ct) if n<=5],
                 key=lambda c:(int(labelled[c]),-int(np.sum(lab==c)),c))
    available={int(c):np.flatnonzero(lab[nb:]==c).tolist() for c in ids}
    picks=[];cycle=0;small_fallback=0;empty_skips=0
    while len(picks)<B:
        active=[c for c in priority if len(available[c])]
        if not active:
            active=[c for c in small if len(available[c])]
            small_fallback+=1
        if not active:raise RuntimeError('TypiClust exhausted candidates')
        # Preserve the official fixed ordered cluster cycle; skip exhausted cells.
        order=priority if any(available[c] for c in priority) else small
        c=order[cycle % len(order)];cycle+=1
        if not available[c]:empty_skips+=1;continue
        ix=np.asarray(available[c],dtype=int); z=Xc[ix].astype(np.float64)
        nneigh=min(20,len(ix)//2)
        if nneigh==0:
            bi=int(ix[0])
        else:
            z2=np.sum(z*z,axis=1)
            d2=np.maximum(0.0,z2[:,None]+z2[None,:]-2*z@z.T)
            np.fill_diagonal(d2,np.inf)
            d=np.partition(d2,nneigh-1,axis=1)[:,:nneigh].mean(axis=1)
            bi=int(ix[np.argmin(d)])
        available[c].remove(bi);picks.append(bi)
    a=np.asarray(picks,int)
    assert len(a)==B and len(np.unique(a))==B and a.min()>=0 and a.max()<len(Xc)
    return a, {'n_clusters':int(K),'eligible_large_clusters':len(priority),
               'small_cluster_fallback_queries':small_fallback,
               'empty_cluster_skips':empty_skips,'cluster_labels_hash':_hash_array(lab)}

def gate_selectors(Zc,Zb,cells,counts,sf,nstar,max_budget):
    cm=np.array([sf[cells==c].mean() for c in range(len(counts))])
    heter=float(cm.max()/max(cm.mean(),1e-15))
    support=float(np.min(counts)/nstar)
    lam=support*heter
    gates={'Full':_gate(lam),'Binary_empty':float(np.min(counts)>0),
           'Support_only':_gate(support),'Fixed_mix':0.5}
    sels={}
    gatecache={}
    for k,g in gates.items():
        if g not in gatecache:
            gatecache[g]=SBT.lambda_adaptive_facility_select(
                Zc,Zb,cells,counts,sf,budget=max_budget,n_star=nstar,
                lambda_crit=5.0,gamma_shear=0.5,fixed_gshear=g)
        sels[k]=gatecache[g].copy()
    return sels,gates,{'lambda_hat':lam,'support_ratio':support,
                       'boundary_heterogeneity':heter,'min_cell_support':float(np.min(counts))}

def run_rf_seed(seed):
    torch.set_num_threads(1);threadpool_limits(1)
    t0=time.time(); out=Path(ARGS.out)/'rf'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(40000+seed)
    ysrc=np.repeat(np.arange(4),70);rng.shuffle(ysrc)
    Xsrc=np.zeros((len(ysrc),66),np.float32)
    for i,c in enumerate(ysrc):
        Xsrc[i,:48]=RF.ext_48d(RF.gen_iq(RF.CLASSES[c],rng.uniform(-.8,-.3,3),rng))
        Xsrc[i,64:]=rng.uniform(-1,1,2)
    ysrc=ysrc.astype(np.int64)
    np.savez_compressed(out/'source.npz',X_source=Xsrc,y_source=ysrc)
    rows=[];selectors=[];timings=[]
    kappas=[0,32,64,192,512] if ARGS.smoke is False else [64]
    budgets=[32,64,128,256] if ARGS.smoke is False else [32]
    for kap in kappas:
        Xb=Xsrc if kap==0 else np.vstack([Xsrc,RF.X_amb[:kap]])
        yb=ysrc if kap==0 else np.concatenate([ysrc,RF.y_amb[:kap]])
        t1=time.time();bn=RF.fit_fast(Xb,yb,seed);base_err=RF.eval_err(bn)*100
        Zb=(Xb-RF.RMU)/RF.RSD
        with torch.no_grad():
            prob=F.softmax(bn(torch.from_numpy(RF.Xpn)),-1).numpy()
        sf=np.exp(-SBT.top2_margin(prob)/.22)
        counts=np.array([np.sum(np.linalg.norm(Xb[:,48:64]-RF.STATION_CENTERS[c],axis=1)<.5) for c in range(16)],float)
        sels,gates,diag=gate_selectors(RF.Xpn,Zb,RF.c_pl,counts,sf,3.0,max(budgets))
        timings.append({'seed':seed,'kappa_0':kap,'step':'base_and_gate_selection','seconds':time.time()-t1})
        for B in budgets:
            tb=time.time()
            picks={k:v[:B] for k,v in sels.items()}
            picks['TypiClust_shared'],typi=typiclust_shared(RF.Xpn,Zb,B,seed)
            per_fit={};metrics={}
            for policy in POLICIES:
                ix=picks[policy];assert len(np.unique(ix))==B
                # Ordered identities matter: retain exact optimization sequence.
                token=_hash_array(ix)
                reused=token in per_fit
                if not reused:
                    net=RF.fit_fast(np.vstack([Xb,RF.X_pl[ix]]),np.concatenate([yb,RF.y_pl[ix]]),seed)
                    with torch.no_grad():pred=net(torch.from_numpy(RF.Xev_n_np)).argmax(1).numpy()
                    err=float(np.mean(pred!=RF.y_ev)*100)
                    bycell=[float(np.mean((pred!=RF.y_ev)[np.arange(len(pred))//120==c])*100) for c in range(16)]
                    per_fit[token]=(err,bycell,policy)
                err,bycell,first=per_fit[token]
                row={'dataset':'RF','seed':seed,'kappa_0':kap,'budget':B,'policy':policy,
                     'test_err_pct':err,'base_err_pct':base_err,'g_shear':gates.get(policy,np.nan),
                     **diag,'shear_query_fraction':float(np.mean(RF.c_pl[ix]>=12)),
                     'queried_cell_coverage':float(len(np.unique(RF.c_pl[ix]))/16),
                     'selected_boundary_mean':float(sf[ix].mean()),
                     'same_selection_as':first if reused else '',
                     'selected_index_hash':token,'initial_X_hash':_hash_array(Xb),
                     'initial_y_hash':_hash_array(yb)}
                rows.append(row)
                selectors.append({**{k:row[k] for k in ['seed','kappa_0','budget','policy','selected_index_hash']},
                    'selected_candidate_indices':ix.tolist(),'query_cell_counts':np.bincount(RF.c_pl[ix],minlength=16).tolist(),
                    'initial_cell_counts':counts.tolist(),'test_error_by_cell_pct':bycell,
                    'typiclust_diagnostics':typi if policy=='TypiClust_shared' else None})
            timings.append({'seed':seed,'kappa_0':kap,'budget':B,'step':'budget_queries_and_training','seconds':time.time()-tb})
            pd.DataFrame(rows).to_csv(out/'rows.csv',index=False, lineterminator='\n')
            _json(out/'selection_records.json',selectors);_json(out/'timings.json',timings)
            print(f'RF seed={seed} kappa={kap} B={B} sec={time.time()-tb:.1f} '+
                  ' '.join(f"{x['policy']}={x['test_err_pct']:.3f}" for x in rows[-5:]),flush=True)
    print(f'RF seed {seed} complete {time.time()-t0:.1f}s',flush=True)
    return rows

def init_his_arrays(path):
    p=Path(path)
    d=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p)
    if 'DMS_id' in d:d=d.loc[d.DMS_id.eq('HIS7_YEAST_Pokusaeva_2019')].reset_index(drop=True)
    assert len(d)==496137, len(d)
    muts=d.mutant.str.split(':').tolist()
    pos=[[int(x[1:-1]) for x in v] for v in muts]
    parent={}
    def find(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
    for v in pos:
        for a in v:parent.setdefault(a,a)
        for a in v[1:]:union(v[0],a)
    comps=defaultdict(set)
    for a in sorted(parent):comps[find(a)].add(a)
    counts={r:0 for r in comps}
    for v in pos:counts[find(v[0])]+=1
    roots=[r for r in sorted(comps) if counts[r]>=1000]
    assert len(roots)==5 and sum(counts[r] for r in roots)==496108
    p2c={a:c for c,r in enumerate(roots) for a in comps[r]}
    k=np.array([len(v) for v in muts]);cells=np.array([p2c.get(v[0],-1) for v in pos])
    keep0=np.flatnonzero((k<=7)&(cells>=0));cells0=cells[keep0]
    rng=np.random.default_rng(2026)
    subs=np.sort(np.concatenate([rng.choice(np.flatnonzero(cells0==c),2600,replace=False) for c in range(5)]))
    orig=keep0[subs];cc=cells[orig];ms=[muts[i] for i in orig]
    allsubs=sorted({m for v in ms for m in v});s2i={m:i for i,m in enumerate(allsubs)}
    xb=np.zeros((len(orig),len(allsubs)),np.float32);e=np.zeros((len(orig),15),np.float64)
    for i,v in enumerate(ms):
        c=cc[i]
        for m in v:
            xb[i,s2i[m]]=1
            e[i,c*3]+=1
            e[i,c*3+1]+=abs(HIS.KD_HYDRO.get(m[-1],0)-HIS.KD_HYDRO.get(m[0],0))/9
            e[i,c*3+2]+=abs(HIS.VOL_NORM.get(m[-1],.5)-HIS.VOL_NORM.get(m[0],.5))
    e=e/(np.std(e,axis=0,keepdims=True)+.15)
    xx=np.hstack([xb,.5*e.astype(np.float32)])
    yy=d.DMS_score_bin.to_numpy(np.int64)[orig]
    return {'X_in':xx,'y_bin':yy,'cells_all':cc,'original_row_indices':orig,
            'mutant_identifiers':d.mutant.to_numpy()[orig].astype(str),
            'source_hash':_file_hash(p),'substitutions':allsubs}

def run_his_seed(args):
    seedidx,seed=args
    torch.set_num_threads(1);threadpool_limits(1)
    t0=time.time();out=Path(ARGS.out)/'his7'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    X=HIS_ARRAYS['X_in'];y=HIS_ARRAYS['y_bin'];cells=HIS_ARRAYS['cells_all']
    def fit(ix):
        torch.manual_seed(seed);np.random.seed(seed)
        net=HIS.FastProteinALMLP(X.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.0004)
        xt=torch.from_numpy(X[ix]);yt=torch.from_numpy(y[ix]);net.train()
        for _ in range(28):
            opt.zero_grad();F.cross_entropy(net(xt),yt).backward();opt.step()
        net.eval();return net
    rot=seedidx%5
    regimes=[
        ('Iso300_4of5_Void_Rotated',[(150,150),(0,0),(0,0),(0,0),(0,0)]),
        ('Iso300_3of5_Void_Rotated',[(75,75),(0,0),(0,0),(0,0),(75,75)]),
        ('Iso300_1of5_Void_Rotated',[(38,38),(0,0),(37,37),(38,38),(37,37)]),
        ('Iso300_0Void_Skewed_Rotated',[(54,54),(6,6),(15,15),(37,37),(38,38)]),
        ('Iso300_0Void_Uniform',[(30,30)]*5)]
    if ARGS.smoke:regimes=regimes[3:4]
    rng=np.random.default_rng(seed);pp={};pn={};test=[];cand=[]
    for c in range(5):
        ix=np.flatnonzero(cells==c);rng.shuffle(ix)
        test.append(ix[:350]);cand.append(ix[350:700]);rem=ix[700:]
        pp[c]=rem[y[rem]==1];pn[c]=rem[y[rem]==0]
    te=np.concatenate(test);ca=np.concatenate(cand);c_ca=cells[ca]
    assert not np.intersect1d(te,ca).size
    np.savez_compressed(out/'split_indices.npz',test_indices=te,candidate_indices=ca,
                        original_test_rows=HIS_ARRAYS['original_row_indices'][te],
                        original_candidate_rows=HIS_ARRAYS['original_row_indices'][ca])
    rows=[];records=[]
    for regime,ba in regimes:
        t1=time.time();alloc=[ba[(c-rot)%5] for c in range(5)];init=[]
        for c,(np_c,nn_c) in enumerate(alloc):
            assert len(pp[c])>=np_c and len(pn[c])>=nn_c
            if np_c:init.append(pp[c][:np_c])
            if nn_c:init.append(pn[c][:nn_c])
        init=np.concatenate(init);counts=np.array([p+n for p,n in alloc],float)
        assert len(init)==300 and y[init].sum()==150
        assert not np.intersect1d(init,te).size and not np.intersect1d(init,ca).size
        bn=fit(init)
        with torch.no_grad():
            Hca=bn.feat(torch.from_numpy(X[ca])).numpy().astype(float)
            Hba=bn.feat(torch.from_numpy(X[init])).numpy().astype(float)
            prob=F.softmax(bn.hd(torch.from_numpy(Hca.astype(np.float32))),dim=-1).numpy()
            base_err=float(np.mean(bn(torch.from_numpy(X[te])).argmax(1).numpy()!=y[te])*100)
        sf=np.exp(-SBT.top2_margin(prob)/.25)
        Zc=np.hstack([X[ca,-15:].astype(float)*1.5,Hca*.25])
        Zb=np.hstack([X[init,-15:].astype(float)*1.5,Hba*.25])
        picks,gates,diag=gate_selectors(Zc,Zb,c_ca,counts,sf,12.,48)
        picks['TypiClust_shared'],typi=typiclust_shared(Zc,Zb,48,seed)
        void=np.flatnonzero(counts==0);per_fit={}
        for policy in POLICIES:
            ix=picks[policy];token=_hash_array(ix);reused=token in per_fit
            if not reused:
                net=fit(np.concatenate([init,ca[ix]]))
                with torch.no_grad():P=F.softmax(net(torch.from_numpy(X[te])),dim=-1).numpy()
                pred=P.argmax(1);err=float(np.mean(pred!=y[te])*100)
                top80=np.argsort(-P[:,1])[:80];hits=int(np.sum(y[te[top80]]==1))
                bycell=[float(np.mean((pred!=y[te])[cells[te]==c])*100) for c in range(5)]
                per_fit[token]=(err,hits,bycell,policy)
            err,hits,bycell,first=per_fit[token]
            row={'dataset':'HIS7','seed':seed,'rotation_offset':rot,'regime':regime,
                 'budget':48,'n_initial':300,'n_initial_positive':150,'policy':policy,
                 'test_err_pct':err,'base_err_pct':base_err,'top80_functional_hits':hits,
                 'g_shear':gates.get(policy,np.nan),**diag,
                 'void_query_fraction':float(np.mean(np.isin(c_ca[ix],void))) if len(void) else 0.,
                 'queried_cell_coverage':float(len(np.unique(c_ca[ix]))/5),
                 'selected_boundary_mean':float(sf[ix].mean()),
                 'same_selection_as':first if reused else '',
                 'selected_index_hash':token,'initial_X_hash':_hash_array(X[init]),
                 'initial_y_hash':_hash_array(y[init])}
            rows.append(row)
            records.append({**{k:row[k] for k in ['seed','regime','policy','selected_index_hash']},
                            'initial_indices':init.tolist(),'selected_candidate_indices':ix.tolist(),
                            'original_selected_rows':HIS_ARRAYS['original_row_indices'][ca[ix]].tolist(),
                            'query_cell_counts':np.bincount(c_ca[ix],minlength=5).tolist(),
                            'initial_cell_counts':counts.tolist(),'test_error_by_cell_pct':bycell,
                            'typiclust_diagnostics':typi if policy=='TypiClust_shared' else None})
        pd.DataFrame(rows).to_csv(out/'rows.csv',index=False, lineterminator='\n');_json(out/'selection_records.json',records)
        print(f'HIS7 seed={seed} {regime} sec={time.time()-t1:.1f} '+
              ' '.join(f"{x['policy']}={x['test_err_pct']:.3f}" for x in rows[-5:]),flush=True)
    print(f'HIS7 seed {seed} complete {time.time()-t0:.1f}s',flush=True)
    return rows

def summarize(df,out):
    out=Path(out);dataset=df.dataset.iloc[0]
    se=df.groupby(['seed','policy']).test_err_pct.mean().unstack()
    se.to_csv(out/'seed_means.csv', lineterminator='\n')
    grand=df.groupby('policy').test_err_pct.mean().reindex(POLICIES)
    ss=se.std(ddof=1).reindex(POLICIES)
    pd.DataFrame({'mean_error_pct':grand,'seed_sd_pct':ss,'n_seeds':len(se)}).to_csv(out/'policy_summary.csv', lineterminator='\n')
    rows=[]
    primary=ARGS.primary
    for comp in [x for x in POLICIES if x!=primary]:
        diff=se[comp]-se[primary];n=len(diff);sd=float(diff.std(ddof=1));mu=float(diff.mean())
        hw=float(student_t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
        p=float(ttest_rel(se[comp],se[primary]).pvalue) if n>1 and sd>0 else (1.0 if mu==0 else np.nan)
        rows.append({'dataset':dataset,'contrast':primary+' vs '+comp,'primary_policy':primary,'primary_error_pct':float(se[primary].mean()),
                     'comparator_error_pct':float(se[comp].mean()),'improvement_pp':mu,
                     'paired_sd_pp':sd,'ci95_low_pp':mu-hw,'ci95_high_pp':mu+hw,
                     'n_seeds':n,'n_primary_better':int((diff>0).sum()),'nominal_p':p})
    p=np.array([r['nominal_p'] for r in rows]);q=SBT.benjamini_hochberg_fdr(p)
    for r,qi in zip(rows,q):r['BH_q']=float(qi)
    pd.DataFrame(rows).to_csv(out/'paired_inference.csv',index=False, lineterminator='\n')
    group='kappa_0' if dataset=='RF' else 'regime'
    sub=df.groupby([group,'seed','policy']).test_err_pct.mean().unstack()
    desc=[]
    for regime,g in sub.groupby(level=0):
        for comp in [x for x in POLICIES if x!=primary]:
            d=g[comp]-g[primary];n=len(d);sd=float(d.std(ddof=1));mu=float(d.mean())
            hw=float(student_t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
            desc.append({group:regime,'primary_policy':primary,'comparator':comp,'improvement_pp':mu,'paired_sd_pp':sd,
                         'ci95_low_pp':mu-hw,'ci95_high_pp':mu+hw,'n_seeds':n})
    pd.DataFrame(desc).to_csv(out/'condition_effects.csv',index=False, lineterminator='\n')
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def main():
    global ARGS,RF,HIS,SBT,HIS_ARRAYS
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--dataset',choices=['rf','his7'],required=True)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--his7-input',type=Path);p.add_argument('--smoke',action='store_true')
    p.add_argument('--rf-cache',type=Path);p.add_argument('--seeds',type=str)
    p.add_argument('--his7-cache',type=Path)
    p.add_argument('--primary',choices=POLICIES,default='Full')
    ARGS=p.parse_args();ARGS.repo=ARGS.repo.resolve();ARGS.out=ARGS.out.resolve();ARGS.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);threadpool_limits(1)
    sys.path[:0]=[str(ARGS.repo),str(ARGS.repo/'src')]
    SBT=importlib.import_module('bt_monitor')
    RF=importlib.import_module('experiments.reproduction._impl.run_waveform_2d_phase_diagram')
    HIS=importlib.import_module('experiments.reproduction._impl.run_stage3_genetics_2x2_decodability_and_rotated_his7')
    dest=ARGS.out/ARGS.dataset;dest.mkdir(exist_ok=True)
    import scipy,sklearn
    manifest={'dataset':ARGS.dataset,'smoke':ARGS.smoke,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'script_sha256':_file_hash(__file__),'primary_policy':ARGS.primary,'repo':str(ARGS.repo),'python':platform.python_version(),
              'numpy':np.__version__,'torch':torch.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,
              'source_files':{str(Path(m.__file__).relative_to(ARGS.repo)):_file_hash(m.__file__) for m in [RF,HIS]},
              'sbt_phase_space_sha256':_file_hash(ARGS.repo/'src/bt_monitor/phase_space.py')}
    if ARGS.dataset=='rf':
        RF._initialize_signal_runtime()
        if ARGS.rf_cache and ARGS.rf_cache.exists():
            cache=np.load(ARGS.rf_cache)
            for k in cache.files:setattr(RF,k,cache[k])
        else:
            RF._initialize_waveform_arrays()
        names=['ST_BIAS','PROTO','X_ev','y_ev','X_pl','y_pl','c_pl','RMU','RSD','Xpn','Xev_n_np','X_amb','y_amb','STATION_CENTERS']
        manifest['arrays']={k:_hash_array(getattr(RF,k)) for k in names}
        np.savez_compressed(dest/'benchmark_arrays.npz',**{k:getattr(RF,k) for k in names})
        seeds=[301,302,303,304,305]
        if ARGS.seeds:seeds=[int(x) for x in ARGS.seeds.split(',')]
        if ARGS.smoke:seeds=seeds[:1]
        jobs=seeds;fn=run_rf_seed
    else:
        if ARGS.his7_cache:
            ca=np.load(ARGS.his7_cache,allow_pickle=False)
            HIS_ARRAYS={k:ca[k] for k in ca.files}
            HIS_ARRAYS['source_hash']=_file_hash(ARGS.his7_cache)
            HIS_ARRAYS['substitutions']=json.loads((ARGS.his7_cache.parent/'substitutions.json').read_text(encoding='utf-8'))
            manifest['input_mode']='frozen_array_cache'
            manifest['cache_source_manifest']=json.loads((ARGS.his7_cache.parent/'run_manifest.json').read_text(encoding='utf-8'))
        else:
            if not ARGS.his7_input:raise ValueError('--his7-input or --his7-cache required')
            HIS_ARRAYS=init_his_arrays(ARGS.his7_input)
            manifest['input_mode']='original_measured_table'
        manifest['input_file_hash']=HIS_ARRAYS['source_hash']
        manifest['arrays']={k:_hash_array(HIS_ARRAYS[k]) for k in ['X_in','y_bin','cells_all','original_row_indices']}
        manifest['feature_dim']=int(HIS_ARRAYS['X_in'].shape[1])
        np.savez_compressed(dest/'benchmark_arrays.npz',**{k:HIS_ARRAYS[k] for k in ['X_in','y_bin','cells_all','original_row_indices','mutant_identifiers']})
        (dest/'substitutions.json').write_text(json.dumps(HIS_ARRAYS['substitutions']), encoding='utf-8', newline='\n')
        seeds=[31,37,41,43,47,53,59,61,67,71]
        if ARGS.seeds:
            seeds=[int(x) for x in ARGS.seeds.split(',')]
        jobs=list(enumerate(seeds))
        if ARGS.smoke:jobs=jobs[:1]
        fn=run_his_seed
    manifest['jobs']=jobs;_json(dest/'run_manifest.json',manifest)
    t0=time.time()
    if ARGS.workers==1:res=[fn(x) for x in jobs]
    else:
        with mp.get_context('fork').Pool(min(ARGS.workers,len(jobs))) as pool:res=pool.map(fn,jobs)
    df=pd.DataFrame([r for rows in res for r in rows]);df.to_csv(dest/'rows.csv',index=False, lineterminator='\n')
    summarize(df,dest)
    manifest['elapsed_seconds']=time.time()-t0;manifest['rows']=len(df)
    manifest['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    _json(dest/'run_manifest.json',manifest)

if __name__=='__main__':main()
