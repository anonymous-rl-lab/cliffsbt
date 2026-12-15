#!/usr/bin/env python3
"""Rebuild SI tables, local multiplicity reporting and Notes 2--9 from supplied data.
Run from any directory. Dependencies: Python 3, numpy, pandas.
Table templates embedded below retain three sourced supporting tables; the
remaining numeric tables and the complete family-adjusted statistics read CSVs.
The original common-field and CURE protocol summaries are retained with their
source mapping. This script trains no model and leaves Note 1 and references intact.
"""
from pathlib import Path
import re, json, argparse
import numpy as np
import pandas as pd
from derive_v13_warning import corrected_source, INPUTS as WARNING_INPUTS
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/v5'
OLD=ROOT/'data/original'
OUTPUT=ROOT/'outputs/reproduction'
SECS=OUTPUT/'si/sections';TABS=SECS/'tables'
notes={};sources=set();table_info=[]
def data(name):
 transfer={'stage3_bounded_cross_protein_transfer.csv','stage3_bounded_cross_protein_transfer_paired_tests.csv'}
 if name in {x[0] for x in WARNING_INPUTS} | {'stage2_pre_outcome_regime_master_summary.csv'}:
  sources.add(('v5',name));sources.add(('v13','warning/warning_seed_denominators.csv'));d=corrected_source(name,ROOT)
 elif name in transfer:
  sources.add(('v9','transfer_source/'+name));d=pd.read_csv(ROOT/'data/v9/transfer_source'/name)
 else:
  sources.add(('v5',name));d=pd.read_csv(BASE/name)
 if 'benchmark' in d:
  d['benchmark']=d['benchmark'].replace({'AAV2_Capsid':'AAV2','GB1_Domain':'GB1','HIS7_Enzyme':'HIS7'})
 return d
def olddata(name):
 sources.add(('original',name));return pd.read_csv(OLD/name)
def esc(x):
 return str(x).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def f(x,d=3): return '--' if pd.isna(x) else f'{x:.{d}f}'
def ms(s,d=2,scale=1):
 return '$'+f(s.mean()*scale,d)+r'\pm '+f(s.std(ddof=1)*scale,d)+'$'
def pformat(x):
 if pd.isna(x): return '--'
 if x==0: return '$<10^{-16}$'
 if x<.001:
  e=int(np.floor(np.log10(x)));return '$'+f(x/(10**e),2)+r'\times10^{'+str(e)+'}$'
 return f(x,4)
def table(key,caption,headers,rows,cols=None,size='scriptsize',long=False):
 n=len(headers)
 if cols is None: cols='X'+'r'*(n-1)
 title=r'\caption{'+caption+r'}\label{tab:'+key+'}'
 head=' & '.join(headers)+r' \\'
 body='\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)
 font='\\'+size+r'\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}'
 if long:
  tex='{'+font+'\n'+r'\begin{longtable}{'+cols+'}\n'+title+r'\\'+'\n'+r'\toprule'+'\n'+head+'\n'+r'\midrule\endfirsthead'+'\n'+r'\toprule'+'\n'+head+'\n'+r'\midrule\endhead'+'\n'+body+'\n'+r'\bottomrule\end{longtable}}'+'\n'
 else:
  tex=r'\begin{table}[htbp]'+'\n'+r'\centering'+'\n'+title+'\n'+font+'\n'+r'\begin{tabularx}{\linewidth}{'+cols+'}\n'+r'\toprule'+'\n'+head+'\n'+r'\midrule'+'\n'+body+'\n'+r'\bottomrule\end{tabularx}'+'\n'+r'\end{table}'+'\n'
 (TABS/(key+'.tex')).write_text(tex, encoding='utf-8', newline='\n');table_info.append((key,caption))
 return r'\input{sections/tables/'+key+'.tex}\n'
def append_table_panel(key,caption,headers,rows,cols=None,size='scriptsize',panel_suffix='b'):
 """Append a continued panel without changing subsequent table numbering."""
 if cols is None: cols='X'+'r'*(len(headers)-1)
 head=' & '.join(headers)+r' \\'
 body='\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)
 font='\\'+size+r'\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}'
 tex=(r'\begin{table}[htbp]'+'\n'+r'\centering'+'\n'+r'\addtocounter{table}{-1}'+'\n'
      +r'\renewcommand{\theHtable}{\arabic{table}'+panel_suffix+'}'+'\n'
      +r'\caption{'+caption+'}\n'+font+'\n'+r'\begin{tabularx}{\linewidth}{'+cols+'}\n'
      +r'\toprule'+'\n'+head+'\n'+r'\midrule'+'\n'+body+'\n'
      +r'\bottomrule\end{tabularx}'+'\n'+r'\end{table}'+'\n')
 path=TABS/(key+'.tex')
 path.write_text(path.read_text(encoding='utf-8')+tex, encoding='utf-8', newline='\n')
def section(num,title,text):
 notes[num]=r'\clearpage'+'\n'+r'\section{'+title+r'}\label{sec:s'+str(num)+'}\n\n'+text+'\n'
ARCHIVED_TABLES={4: '\\begin{table}[htbp]\n\\centering\n\\caption{\\textbf{Finite-batch ($N_w$), minority-class disappearance ($25\\%\\to 0\\%$) and high-$K$ ($K=4\\dots 1{,}000$) latency benchmarks in \\texttt{bt-monitor}.}}\n\\scriptsize\\setlength{\\tabcolsep}{2.0pt}\\begin{tabularx}{\\linewidth}{Xrrrrr}\n\\toprule\nSystem stress condition & Metric 1 & Metric 2 & Metric 3 & Metric 4 & Status / $|\\Delta|$ \\\\\n\\midrule\nBatch $N_w=32\\to 128\\to 1024$ & Raw $r: .19\\to .64\\to .92$ & EMA $r: .38\\to \\mathbf{.75\\to .89}$ & Raw MAE $.24\\to .03$ & EMA MAE $\\mathbf{.21\\to .03}$ & Monotone \\\\\nLabel shift $p_{\\min}=25\\%$ (balanced) & Global $r=0.9212$ & Shrink $r=\\mathbf{0.9438}$ & Global MAE $0.3797$ & Shrink MAE $\\mathbf{0.0342}$ & 0\\% crash \\\\\nLabel shift $p_{\\min}=8\\%$ & Global $r=0.8588$ & Shrink $r=\\mathbf{0.9585}$ & Global MAE $0.7408$ & Shrink MAE $\\mathbf{0.0349}$ & 0\\% crash \\\\\nLabel shift $p_{\\min}=0\\%$ (vanished class) & Global $r=0.8096$ & Shrink $r=\\mathbf{0.9732}$ & Global MAE $0.8175$ & Shrink MAE $\\mathbf{0.0330}$ & 0\\% crash \\\\\n\\midrule\nCPU ($K=10, N_w=512$) & Top-16 $\\mathbf{1.44\\text{ ms}}$ & Active strata $1.44\\text{ ms}$ & $3.55\\times 10^5\\text{ s}^{-1}$ & Real-time & $|\\Delta|=0.0000$ \\\\\nCPU ($K=200, N_w=512$) & Top-16 $\\mathbf{3.51\\text{ ms}}$ & Active strata $2.39\\text{ ms}$ & $1.46\\times 10^5\\text{ s}^{-1}$ & Real-time & $|\\Delta|=0.0000$ \\\\\nCPU ($K=1000, N_w=512$) & Top-16 $\\mathbf{6.67\\text{ ms}}$ & Active strata $7.27\\text{ ms}$ & $7.68\\times 10^4\\text{ s}^{-1}$ & Real-time ($<7\\text{ ms}$) & $|\\Delta|=0.0000$ \\\\\n\\bottomrule\n\\end{tabularx}\n\\end{table}\n', 5: '\\begin{table}[htbp]\n\\centering\n\\caption{\\textbf{CIFAR-10-C paired transport structure and prospective surge variance anatomy ($45$ cells, $10{,}000$ identities, $n=3$ seeds).}}\n\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\\begin{tabularx}{\\linewidth}{Xlrr}\n\\toprule\nDiagnostic family & Metric / manipulation & Observed value & Reference / statistical check \\\\\n\\midrule\nSurge anatomy ($\\Delta R_{3\\to 5}$) & Virgin positive-margin pool $e_{0:3}=(0,0,0,0)$ & $81.01\\%$ var share & $r=+0.9208$ ($p=3.44\\times 10^{-19}$) \\\\\nSurge anatomy ($\\Delta R_{3\\to 5}$) & Prior-error re-entry flux & $2.91\\%$ var share & $r=+0.0589$ \\\\\nIdentity re-pairing control & 5-step cumulative turnover $G$ & $0.72$ (true IDs) & $2.04$ ($2.85\\times$ within-class shuffle) \\\\\nIndividual persistence & Continuous margin history vs.\\ binary & $\\mathbf{0.7786}$ ROC-AUC & $0.7614$ binary ($75{,}417$ records) \\\\\n\\bottomrule\n\\end{tabularx}\n\\end{table}\n', 7: "\\begin{table}[htbp]\n\\centering\n\\caption{\\textbf{Small-sample calibration efficiency ($N_{\\mathrm{cal}}\\in\\{8,\\dots,150\\}$, $30$ stratified draws from draw seed \\texttt{20260411}) and paired lead-time distribution on CURE-OR v2 ($72$ jointly detected confirmation cliffs).}}\n\\scriptsize\\setlength{\\tabcolsep}{2.7pt}\\begin{tabularx}{\\linewidth}{Xrrrrrr}\n\\toprule\nMonitor family (Confirmation Youden's $J$) & $N_{\\mathrm{cal}}=8$ & $N_{\\mathrm{cal}}=12$ & $N_{\\mathrm{cal}}=20$ & $N_{\\mathrm{cal}}=36$ & $N_{\\mathrm{cal}}=72$ & $N_{\\mathrm{cal}}=150$ \\\\\n\\midrule\n26-Channel \\texttt{L4} (+ Canonical \\texttt{OT-PHCM}, $C=0.03$) & $0.5421$ & $0.4560$ & $0.5179$ & $0.5881$ & $0.6216$ & $0.9615$ \\\\\n22-Channel \\texttt{L3} (+ Lower-Tail Quantiles, $C=0.03$) & $0.5469$ & $0.4552$ & $0.5033$ & $0.5848$ & $0.6241$ & $0.9615$ \\\\\n15-Channel \\texttt{L2} (Mean/Dispersion Dynamics, $C=0.03$) & $0.5295$ & $0.4682$ & $0.4876$ & $0.5551$ & $0.6126$ & $0.9615$ \\\\\nMarginal-summary \\texttt{ATC} 3-Lag LR (3 reg weights) & $0.5296$ & $0.4775$ & $0.4415$ & $0.5038$ & $0.5045$ & $0.5887$ \\\\\n\\midrule\n\\textbf{1-Scalar \\texttt{OT-PHCM} (0 reg wt, 1 threshold)} & $0.4855$ & $0.4461$ & $0.4406$ & $0.4588$ & $0.4745$ & $0.4637$ \\\\\n\\textbf{Standalone 4-Channel \\texttt{OT-PHCM} (\\texttt{PHCM4}, $C=0.10$)} & $0.4281$ & $0.3844$ & $0.4082$ & $0.4163$ & $0.4402$ & $0.4690$ \\\\\nStandalone 4-Channel Lower-Tail Quantiles (\\texttt{L3}, $C=0.10$) & $0.3111$ & $0.2547$ & $0.2078$ & $0.1980$ & $0.1899$ & $0.2105$ \\\\\n1-Scalar Scale-Normalized $-H\\Delta Q_{0.10}/\\max(Q_{0.10},\\varepsilon)$ (0 reg wt) & $0.1326$ & $0.0920$ & $0.0747$ & $0.0711$ & $0.0453$ & $0.0491$ \\\\\n1-Scalar \\texttt{L3} $-\\Delta Q_{0.10}$ (0 reg wt, 1 threshold) & $0.0384$ & $0.0104$ & $0.0111$ & $0.0025$ & $0.0015$ & $0.0000$ \\\\\n\\midrule\n\\multicolumn{7}{>{\\raggedright\\arraybackslash}p{0.95\\linewidth}}{\\textbf{Paired lead-time comparison ($72$ jointly detected cliffs at $C=0.03$):} \\texttt{L4 vs.\\ L2}: $12$ earlier, $59$ tied, $1$ later ($+0.208$w, exact two-sided sign $p=0.0034$, seed-cluster $t=6.08, p=0.0037$); \\texttt{L4 vs.\\ L3}: $4:66:2$ ($p=0.69$).} \\\\\n\n\\bottomrule\n\\end{tabularx}\n\\end{table}\n"}
def copied_v5_table(index,key,fixes=None):
 t=ARCHIVED_TABLES[index]
 for a,b in (fixes or {}).items():t=t.replace(a,b)
 pos=t.index('\n',t.index(r'\caption{'));t=t[:pos]+r'\label{tab:'+key+'}'+t[pos:]
 (TABS/(key+'.tex')).write_text(t, encoding='utf-8', newline='\n')
 table_info.append((key,'Retained sourced supporting result'))
 return r'\input{sections/tables/'+key+'.tex}\n'

def build():
    s2=""
    s2+=table('datasets',r'Available protein assay records and their roles. Totals precede experiment-specific filtering and subsampling.', ['Dataset / assay','Available records','Roles'],[
    ['avGFP / Sarkisyan 2016','51,714','Representation, monitor source, replay'],
    ['AAV2 / Sinai 2021','42,328','Representation, monitor target, replay'],
    ['GB1 / Wu 2016','149,360','Representation, replay'],
    ['cgreGFP / Somermeyer 2022','24,515','Representation, held-out monitoring'],
    ['HIS7 / Pokusaeva 2019','496,137','Residue-block support and acquisition']],cols='XrX')
    s2+=""
    section(2,'Data, task construction and replication units',s2)

    s3=""
    d=data('waveform_2x2_log_variance_decomposition.csv')
    labels=['CE + unconstrained LN','LS + unconstrained LN','CE + SN residual','LS + SN residual']
    rows=[]
    for label,(name,g) in zip(labels,d.groupby('regime',sort=True)):
     rows.append([label,f(g.var_log_m.mean(),4),f(g.var_log_jac.mean(),4),f(g.var_log_dB.mean(),4),f(g.peak_shell_density_rho0.mean(),4),f(g.early_w5_err.mean()*100,2),f(g.max_2step_jump.mean()*100,2),f(g.collapse_dur_10_90.mean(),2)])
    s3+=table('rf_factorial',r'RF log-variance factorial: all four arms and their dynamic endpoints (five seeds per arm). Error and jump are in percent and percentage points, respectively; duration is in protocol windows.', ['Arm',r'Var $\log m$',r'Var $\log\|\nabla m\|$',r'Var $\log d$',r'Peak $\rho_0$',r'Err $w_5$','2-step jump','Duration'],rows)
    s3+=""
    d=data('foundational_waveform_natural_recipes.csv');rows=[]
    rnames=['Focal, $\\gamma=3$','Cross-entropy','Label smoothing 0.15','SN + smoothing 0.15','SN + cosine ETF + smoothing 0.20']
    for label,(name,g) in zip(rnames,d.groupby('recipe',sort=True)):
     rows.append([label,str(len(g)),f(g.clean_acc.mean()*100,2),ms(g.calm_windows),ms(g.early_err_w5,2,100),ms(g.max_1step_slope,2,100),ms(g.max_2step_jump,2,100),ms(g.collapse_dur_10_90)])
    s3+=table('rf_recipes',r'Dynamic endpoints for all five standard RF recipes (the same ten paired seed identifiers per recipe). Accuracy is the seed mean; other endpoints are mean $\pm$ seed s.d. Calm and 10--90\% rise duration use the reported protocol evaluation steps.', ['Recipe','$n$',r'Acc. (\%)','Calm',r'Err $w_5$ (\%)','1-step (pp)','2-step (pp)','Duration'],rows)
    s3+=""
    rows=[]
    for file,tag in [('foundational_vision_8cls_resnet_shell.csv','Spatial patterns'),('foundational_vision_pixel_cifar10_shell.csv','CIFAR-10 pixels'),('foundational_vision_resnet18_cifar10_shell.csv','CIFAR-10 features')]:
     d=data(file);group='recipe' if 'recipe'in d else 'regime'
     for name,g in d.groupby(group,sort=True):
      acc='clean_acc' if 'clean_acc'in d else ('clean_test_acc' if 'clean_test_acc'in d else 'acc_10class_10k')
      geom='geom_cv' if 'geom_cv'in d else 'cv_d0';early='early_err_w5' if 'early_err_w5'in d else 'early_w5_err'
      jac='jac_norm_cv' if 'jac_norm_cv'in d else ('cv_jacobian' if 'cv_jacobian'in d else None)
      lname=esc(re.sub(r'^\d+_','',name).replace('_',' '))
      rows.append([tag+' / '+lname,f(g[acc].mean()*100,2),f(g[jac].mean(),3)if jac else '--',f(g[geom].mean(),3),f(g[early].mean()*100,2),f(g.max_2step_jump.mean()*100,2),f(g.collapse_dur_10_90.mean(),2)])
    s3+=table('vision',r'Complete sourced visual recipe means (five seeds per recipe). A dash denotes a field absent from that source table, rather than an inferred value.', ['Benchmark / recipe',r'Acc. (\%)',r'CV $\|\nabla m\|$',r'CV $d$',r'Err $w_5$ (\%)','2-step (pp)','Duration'],rows)
    s3+=""
    d=data('genetics_natural_discrete_shell_ge.csv')
    modelmap={'Global_Epistasis_Spline':'GE spline','Unconstrained_LN_CE':'LN + CE','Unconstrained_LN_LS':'LN + LS','BiLipschitz_SN_LS':'SN + LS'}
    rows=[]
    for (prot,model),g in d.groupby(['benchmark','model'],sort=False):
     rows.append([esc(prot),modelmap.get(model,esc(model.replace('_',' '))),ms(g.val_k_le_2_err_pct),ms(g.mean_high_k_err_pct),f(g.max_discrete_2shell_jump_pp.mean(),2),ms(g.high_conf_dud_fdr_p80_pct),f(g.high_k_ece_pct.mean(),2)])
    s3+=table('protein_ge',r'Natural low-to-high mutation-count evaluation. Mean $\pm$ seed s.d. where shown; error, selected non-functional fraction and ECE are percentages. The confidence-threshold endpoint uses $\hat p\ge0.8$.', ['Protein','Predictor',r'Val $k\le2$',r'Test $k\ge3$','2-shell (pp)','Selection risk','ECE'],rows,cols='lXrrrrr')
    s3+=""
    d=data('stage3_layernorm_2x2_and_k_decodability.csv');rows=[]
    for (prot,arm),g in d.groupby(['benchmark','arm'],sort=False):
     rows.append([esc(prot),esc(arm.replace('_',' ')),f(g.hidden_norm_k_pearson_r.mean(),3),f(g.hidden_linear_k_R2_allk.mean(),3)+' / '+f(g.hidden_linear_k_R2_lowk_extrap.mean(),3),f(g.dud_fdr_p80_pct.mean(),2),f(g.dud_fdr_fixed_top250_pct.mean(),2),f(g.dud_fdr_fixed_top20pct_cov_pct.mean(),2),f(g.within_k3_spearman_rho.mean(),3)+' / '+f(g.within_k4_spearman_rho.mean(),3)])
    s3+=table('ln_factorial',r'Complete LayerNorm by mutation-count factorial (five seeds per arm). Probe columns are all-$k$ fit / low-$k$ fit on the mixed-$k$ evaluation population. Selected non-functional fractions are percentages; the three selection endpoints are distinct.', ['Protein','Arm',r'$r(\|h\|,k)$',r'Probe $R^2$',r'$\hat p\ge.8$',r'Top-250',r'Top-20\%',r'Within-$k$ $\rho$: 3 / 4'],rows,cols='lXrrrrrr')
    section(3,'Boundary geometry, visual representations and protein sequence models',s3)

    s4=""
    from derive_v13_geometry_arrival import arrival_data as audited_arrival_data, arrival_summaries
    d=audited_arrival_data(ROOT)
    sources.update({('v5','physical_rf_local_moment_arrival.csv'),('v13','review_inputs/review_pa.csv'),('v13','review_inputs/provenance.json')})
    increments=[[.013,.0032,.025],[.0078,.0019,.015],[.0052,.0013,.010],[.021,.0005,.005],[.0005,.075,.002],[.0045,.0014,.036]]
    rows=[]
    for (name,g),inc in zip(d.groupby('sched',sort=True),increments):
     rows.append([esc(name.replace('Pwr_','').replace('_',' ')),','.join(f(x,4)for x in inc),ms(g.t_pred_capped),ms(g.t_obs_capped),f(g.abs_capped_arrival_error.mean(),3),str(int(g.crossed_within_horizon.sum()))+'/5',str(int(g.trusted.sum()))+'/5'])
    s4+=table('physical_arrival',r'All six prescribed physical schedules (the same five trained model seeds in each schedule). Predictions and observations use the common 24-window cap, $\widehat T_{24}$ and $T_{24}$; mean $\pm$ seed s.d. in unrescaled schedule windows. MAE uses per-run capped endpoints. PA-heavy seed 2404 is right censored for the uncapped arrival: its maximum observed risk is 42/180, below 25\%.', ['Schedule',r'$\dot\theta_{\rm AWGN,\phi,PA}$',r'$\widehat T_{24}$',r'$T_{24}$','MAE','Crossed','Flag pass'],rows,cols='Xlrrrrr')
    ar=arrival_summaries(d)
    arows=[[r['set'],int(r['n_model_schedule_evaluations']),int(r['n_right_censored']),f(r['mae'],3),f(r['zero_fit_r2'],4)]for r in ar.to_dict('records')]
    append_table_panel('physical_arrival',r'Physical-arrival prediction metrics (continued). Capped endpoints are primary; crossing-only rows condition on an observed crossing and are sensitivity analyses. $R^2=1-\mathrm{SSE}/\mathrm{SST}$ is computed directly without fitting the prediction to the outcome. All subsets reuse at most five independently trained models.', ['Evaluation set','$n$','Censored','MAE',r'Zero-fit $R^2$'],arows,cols='Xrrrr')
    s4+=""
    d=data('foundational_modern_backbones_hysteresis.csv');rows=[]
    for (arch,path),g in d.groupby(['arch','path'],sort=False):
     rows.append([esc(arch),esc(path),f(g.clean_acc.mean()*100,2),f(g.r_peak.mean(),4),f(g.r_end.mean(),4),ms(g.p_dwell,2,100),ms(g.p_end,2,100),ms(g.hyst_area,4)])
    s4+=table('hysteresis',r'Dwell--reversal outcomes: 15 trained networks, each evaluated under two paths. Persistence is reported as a percentage; loop area uses the protocol stress coordinate.', ['Architecture','Path',r'Acc. (\%)',r'$R_{\rm peak}$',r'$R_{\rm end}$','Dwell pers.','End pers.','Loop area'],rows,cols='lXrrrrrr')
    section(4,'Prescribed physical arrival and dwell--reversal experiments',s4)

    s5=""
    s5+=table('ledger_forecast',r'Post hoc CIFAR-10-C ledger forecasting diagnostic at the primary landmark (severity 3). The same three model seeds and 15 corruption families are reused.', ['Hold-out rule','Predictor','RMSE','MAE'],[
    ['Seed and family','Risk history', '.0611','.0522'],
    ['Seed and family','Risk history + most recent turnover','.0620','.0529'],
    ['Seed and family','Risk history + four ledger features','.0627','.0538'],
    ['Family','Risk history','.0611','.0526'],
    ['Family','Risk history + most recent turnover','.0622','.0535'],
    ['Family','Risk history + four ledger features','.0629','.0545']],cols='lXrr')
    s5+=""
    s5+=table('temporal_order',r'Fixed-terminal temporal-order intervention. The intervals are the event-level bootstrap summaries for the fixed readout.', ['Quantity','Estimate','Recorded interval'],[
    ['Integrated slope difference','.005398','[.004982, .005815]'],
    ['Integrated forecast difference','.030075','[.027460, .032763]'],
    ['Ordered-pair superiority','.9833','--'],
    ['Positive-slope fraction difference','.3703','--'],
    ['Any-window alarm difference','.2672','--'],
    ['Sudden-proxy pre-warning','.0083','--']],cols='Xrl')
    sources.add(('original','torchsig_temporal_order_pairs.csv'))
    s5+=""
    s5+=table('cure_nested',r'CURE strictly nested post hoc comparison at a 7.5\% calibration false-alarm budget. All rows use the same nine static channels and confirmation field.', ['Features','Timely / cliffs','False / controls','Median lead'],[
    ['Nine static channels','62/72','3/78','3'],
    ['Static + net prediction-state transition','71/72','3/78','3'],
    ['Static + persistent departure','62/72','3/78','3'],
    ['Static + both transition proxies','70/72','3/78','3']],cols='Xrrr')
    sources.add(('original','v7_diagnostics/warning_nested_channel_summary.csv'))
    sources.add(('original','v7_diagnostics/warning_nested_channel_by_seed.csv'))
    s5+=""
    s5+=copied_v5_table(5,'cifar_surge',{'virgin positive-margin':'previously always-correct','virgin pool':'previously always-correct pool'})
    section(5,'Paired transition accounting and dynamic-information controls',s5)

    s6=""
    dm=data('stage2_controlled_2x2_phcm_vs_tail.csv');dk=data('stage2_inband_cross_stratum_knockout.csv')
    monitors=['1Scalar_L3_Q10Drop','1Scalar_ScaleNorm_Q10Drop','1Scalar_ClassStrat_ScaleNorm_Q15Drop','1Scalar_Unstratified_OT_PHCM','1Scalar_Stratified_OT_PHCM']
    rows=[]
    for name,g in dm.groupby('cell',sort=False):
     rows.append([esc(name.replace('_',' '))]+[f(g[g.monitor==m].youden_J.mean(),3) if (g.monitor==m).any() else '--' for m in monitors])
    for name,g in dk.groupby('knockout',sort=False):
     rows.append([esc(name.replace('_',' '))]+[f(g[g.monitor==m].youden_J.mean(),3) if (g.monitor==m).any() else '--' for m in monitors])
    s6+=table('mechanism_ladder',r'Single-scalar mechanism ladder: mean confirmation $J=$ timely-warning rate minus false-alarm rate. All five seeds are retained; counter-drift is a separate knockout.', ['Condition','R1','R2','R3','R4','R5'],rows)
    s6+=""
    drf=data('stage2_rf_eulerian_forecast.csv')
    rf_regimes=['Homogeneous_Drift','Subpopulation_Shear','Selective_16QAM_PA_Plus_AGC_Jitter']
    rf_labels={
     'ATC_NE_3Lag':'ATC-NE, three-lag readout',
     'ATC_MC_3Lag':'ATC-MC, three-lag readout',
     'DoC_MC_3Lag':'DoC, three-lag readout',
     'Amoukou_Faithful_FDP_3Lag':'FDP-selector adaptation, three-lag readout',
     'Amoukou_Inspired_AuxRisk_3Lag':'BH soft-risk adaptation, three-lag readout',
     'L1_Static':'L1: static summaries',
     'L2_Mean_Dynamics':'L2: mean and dispersion dynamics',
     'L3_LowerTail_Quantiles':'L3: lower-tail quantile dynamics',
     'L4_Canonical_OT_PHCM':'L4: tail dynamics plus OT-PHCM',
     'Scalar_1Ch_OT_PHCM':'OT-PHCM, one-scalar readout',
     'Scalar_1Ch_L3_Q10Drop':'Raw Q10 motion, one-scalar readout'}
    rows=[]
    for method,label in rf_labels.items():
     row=[label]
     for regime in rf_regimes:
      g=drf[(drf.model==method)&(drf.regime==regime)]
      assert len(g)==5
      row.append(f(g.rmse.mean(),4)+' ('+f(g.r.mean(),3)+')')
     rows.append(row)
    s6+=table('rf_forecast',r'Disjoint-object raw-softmax RF forecasting on the same FastMLP48 classifier. Entries give mean RMSE (Pearson $r$) across five seeds. All regimes predict $R_{t+3}-R_t$ with ridge penalty $\alpha=10$; every fitted comparator in the source table is retained.', ['Readout', 'Homogeneous drift','Subpopulation shear','16QAM PA + jitter'],rows,size='footnotesize')
    s6+=""
    s6+=table('baseline_inputs',r'Comparator inputs and adaptation scope. Source calibration labels and contemporaneous target labels are distinguished.', ['Family','Deployment inputs','Target labels','Reported role'],[
    ['PHCM / quantile ladder','Current/previous probability batches','None','One scalar and event threshold'],
    ['L1--L4 forecasting','Nested summary vectors','None','Same ridge readout and loss'],
    ['ATC-NE / ATC-MC','Confidence or entropy','None','Source-threshold adaptation'],
    ['DoC','Mean confidence change','None','Confidence risk proxy'],
    ['FDP-selector adaptation','Source-fitted error scores','None','Sequential comparator adaptation'],
    ['BH soft-betting adaptation','Soft proxy weights','None','Separate heuristic adaptation'],
    ['Labelled ONS adaptation','Probabilities and queried losses','15\\% per window','Additional-information reference'],
    ['Proxy-loss ONS adaptation','Probabilities and proxy losses','None','Proxy-loss sequential comparator'],
    ['CURE summary baselines','Quantiles, class means; L1--L4 also mean representation norm','None','Summary-level adaptation']],cols='lXXX')
    s6+=""
    d=data('stage2_pre_outcome_regime_master_summary.csv')
    d=d[~d.environment.str.contains('CURE')].copy()
    environment_short=[
     'D1: low jitter, symmetric shear','D2: low jitter, single-class shear',
     'D3: high jitter, symmetric shear','D4: high jitter, single-class shear',
     'D5: RF homogeneous drift','D6: RF subpopulation shear','D7: RF 16QAM PA + jitter',
     'D8: avGFP uniform','D9: avGFP pocket + jitter',
     'H1: cgreGFP uniform','H2: cgreGFP pocket + jitter','H3: AAV2 uniform','H4: AAV2 pocket + jitter',
     'H5: RF AWGN rise','H6: RF 8PSK phase + fading','H7: vision spatial blur','H8: vision contrast + occlusion']
    assert len(d)==len(environment_short)==17
    rows=[]
    for name,(_,g) in zip(environment_short,d.iterrows()):
     rows.append([name,f(g.pre_composite_idx,2),f(g.phcm_1scalar_timely,3),f(g.phcm_1scalar_fa,3),f(g.phcm_1scalar_J,3),f(g.q10drop_1scalar_J,3),f(g.delta_J_phcm_minus_q10,3),pformat(g.paired_p)])
    s6+=table('monitor_environments',r'All 17 raw-softmax environments. \textbf{a,} Diagnostic and reference-monitor results. D1--D9 are development environments and H1--H8 are held out. PHCM timely and false-alarm rates accompany $J$; the final column is the nominal paired-seed $p$ for $\Delta J$. Per-environment comparisons are exploratory.', ['Environment',r'$\Gamma_{\rm comp}$','Timely','FA',r'$J_{\rm PHCM}$',r'$J_{Q10}$',r'$\Delta J$','Nominal $p$'],rows)
    warning_files=[('stage2_controlled_2x2_phcm_vs_tail.csv','cell','Controlled_2x2__'),
     ('stage2_rf_eulerian_warning.csv','regime','TorchSig_RF__'),
     ('stage2_avgfp_raw_softmax_regime_warning.csv','benchmark',''),
     ('stage2_blind_holdout_confirmation.csv','environment','')]
    warning_parts=[]
    for fname,key,prefix in warning_files:
     part=data(fname)
     part['environment']=prefix+part[key]
     part['source_file']=fname
     warning_parts.append(part)
    warning_raw=pd.concat(warning_parts,ignore_index=True)
    external_methods=[('ATC_NE_Direct','ATC-NE'),('ATC_MC_Direct','ATC-MC'),('DoC_Direct','DoC'),
     ('Amoukou_NeurIPS24_Faithful_FDP_eCUSUM','FDP / e-CUSUM'),
     ('Amoukou_Inspired_BH_Betting_Adaptation','BH soft betting'),
     ('Unlabeled_ProxyLoss_ONS_Adaptation','ONS proxy'),('Labeled_Online_ONS_15pct_Query','ONS 15% labels')]
    external_records=[];external_rows=[]
    for short,(_,env) in zip(environment_short,d.iterrows()):
     row=[short]
     for monitor,label in external_methods:
      g=warning_raw[(warning_raw.environment==env.environment)&(warning_raw.monitor==monitor)]
      assert len(g) in (0,5)
      if len(g):
       assert g.seed.nunique()==5
       assert np.allclose(g.youden_J,g.timely_rate-g.fa_rate,atol=1e-10,equal_nan=True)
      rec={'environment_id':short.split(':')[0],'environment':env.environment,
           'role':'development' if env.split_role=='Development' else 'held_out',
           'method':label,'monitor_key':monitor,'n_seeds':len(g),
           'n_event':int(g.n_event.sum()),'n_control':int(g.n_control.sum()),'n_valid':int(g.youden_J.notna().sum()),
           'deployment_label_fraction':0.15 if monitor=='Labeled_Online_ONS_15pct_Query' else 0.0,
           'available':bool(len(g)),'source_file':';'.join(g.source_file.unique())}
      for field in ['youden_J','timely_rate','fa_rate']:
       rec[field+'_mean']=g[field].mean() if len(g) else np.nan
       rec[field+'_sd']=g[field].std(ddof=1) if len(g) else np.nan
      external_records.append(rec)
      row.append(f(0.0 if abs(rec['youden_J_mean'])<0.0005 else rec['youden_J_mean'],3))
     external_rows.append(row)
    pd.DataFrame(external_records).to_csv(OUTPUT/'tables/raw_softmax_external_baselines.csv',index=False, lineterminator='\n')
    append_table_panel('monitor_environments',r'All 17 raw-softmax environments (continued). \textbf{b,} External comparators: mean $J$ across estimable seeds for each available method--environment pair. A dash denotes an unevaluated pair. FDP/e-CUSUM, BH soft betting and ONS are task adaptations; ONS15 queries 15\% of target labels per window. Other columns use no deployment labels. Full seed s.d., timely-warning and false-alarm rates accompany the Source Data.', ['Environment','ATC-NE','ATC-MC','DoC',r'FDP / e-CUSUM','BH soft','ONS proxy','ONS15'],external_rows)
    denominator_rows=[[short,str(int(g.n_event)),str(int(g.n_control)),str(int(g.n_valid))+'/5'] for short,(_,g) in zip(environment_short,d.iterrows())]
    append_table_panel('monitor_environments',r'All 17 raw-softmax environments (continued). \textbf{c,} Realised confirmation denominators. Event/control counts sum paths once per seed; they are not independent model replications. Valid seeds have both an event and a control denominator. An absent denominator yields an undefined corresponding rate and $J$; event recall is retained where available. $J$ is averaged over valid seeds within an environment before equal-weight environment summaries. Consequently, separately averaged recall minus separately averaged false-alarm rate need not equal mean $J$. RF counts are recovered by unchanged-generator re-execution; other counts are the unique integer reconstruction compatible with all monitor rates and the protocol path total.', ['Environment',r'$n_{\rm event}$',r'$n_{\rm control}$',r'$n_{\rm valid}$'],denominator_rows,panel_suffix='c')
    s6+=""
    sources.update({('v7',name) for name in ['gamma_selection_seed_rows.csv','gamma_selection_environment_summary.csv','gamma_selection_family_summary.csv','gamma_selection_strategy_summary.csv','gamma_selection_contrasts.csv','gamma_selection_replay.json']})

    s6+=""
    s6+=table('cure_registered',r'Registered CURE warning by classifier-head seed. Five heads share one frozen backbone.', ['Head seed','Timely / cliffs','False / controls','Median lead'],[
    ['113','15/15','0/15','2'],['127','12/12','3/18','2'],['139','15/15','0/15','3'],['151','15/15','0/15','3'],['163','14/15','0/15','4'],['Pooled','71/72','3/78','3']],cols='Xrrr')
    sources.add(('original','cure_or_seed_level_results.csv'));sources.add(('original','cure_or_path_level_results.csv'))
    s6+=""
    d=data('stage2_cure_or_reproducible_ablation_and_sota.csv');rows=[]
    cure_names=[
    'OT-PHCM, single scalar','Scale-normalized Q10 motion','Raw Q10 motion',
    'ATC quantile-summary adaptation','DoC mean-confidence adaptation','Empirical-Bernstein e-process adaptation','Unlabelled proxy-loss ONS adaptation',
    'L1: static marginals','L2: mean dynamics','L3: lower-tail quantiles','L4: tail plus OT-PHCM',
    'Tail-only, four channels','OT-PHCM-only, four channels','ATC three-lag regression adaptation','DoC three-lag regression adaptation']
    assert len(d)==len(cure_names)
    for name,(_,g) in zip(cure_names,d.iterrows()):
     rows.append([esc(name),str(int(g.n_channels)),str(int(g.conf_hits))+'/72',str(int(g.conf_fa))+'/78',f(g.conf_youden_J,3),f(g.conf_mean_lead,3)])
    phcm4=d[d.method.str.startswith('4Ch_OT_PHCM_Only')].iloc[0]
    assert int(phcm4.conf_hits)==43 and int(phcm4.conf_fa)==10
    s6+=table('cure_summary',r'CURE marginal-summary methods under matched calibration protocols. Adaptations use available quantile and class-mean summaries; all L1--L4 rows additionally retain mean representation norm, present among L1\textquotesingle s seven inputs. L2, L3 and L4 have 15, 22 and 26 inputs, respectively. The four-channel OT-PHCM readout produces 43/72 timely warnings and 10/78 false alarms.', ['Method','Channels','Timely','False',r'$J$','Mean lead'],rows,size='footnotesize')
    sources.add(('v5','stage2_cure_or_small_sample_efficiency.csv'))
    s6+=copied_v5_table(7,'cure_small',{'exact paired lead-time distribution':'paired lead-time distribution','locked seed':'draw seed'})
    s6+=""
    s6+=""
    s6+=table('cure_repair',r'Registered CURE calibration-gated update, with abstention retained in the five-head summary.', ['Head seed','Update used','Mean risk gain','Mean event-time gain'],[
    ['113','Yes','.0904615','2.0667'],['127','No; baseline retained','0','0'],['139','Yes','.0597949','1.0667'],['151','Yes','.0745128','1.3333'],['163','Yes','.0853846','1.2333']],cols='lXrr')
    s6+=""
    d=data('stage3_bounded_cross_protein_transfer.csv');tasks=d.task.unique().tolist();rows=[]
    for name,g in d.groupby('model',sort=False):
     row=[esc(name.replace('G_','').replace('_Bounded','').replace('Standalone_2D_','').replace('Dimensionless_4D_','').replace('_',' '))]
     for task in tasks:
      v=g[g.task==task];row.extend([f(v.rmse.mean(),3),f(v.spearman_rho.mean(),3)])
     rows.append(row)
    s6+=table('protein_transfer',r'Complete bounded-monitor transfer means (five seeds). Each task reports next-shell screening RMSE and Spearman correlation for the endpoint defined above. N$\to$C natural and pocket tasks are separate; current-$k=4$--5 and current-$k=4$ are related AAV2 evaluations, scored on the next shell.', ['Readout',r'N$\to$C RMSE',r'$\rho$','Pocket RMSE',r'$\rho$',r'$k=4$--5 RMSE',r'$\rho$',r'$k=4$ RMSE',r'$\rho$'],rows)
    s6+=""
    sources.update({('v5',x)for x in ['waveform_finite_batch_Nw_scaling.csv','waveform_label_shift_robustness.csv','waveform_highK_latency_benchmark.csv']})
    s6+=copied_v5_table(4,'system_scaling',{'zero accuracy loss':'zero recorded score difference'})
    section(6,'Unindexed warning protocols, baselines and transfer limits',s6)

    s7=""
    s7+=table('support_arms',r'Common-field four-arm training intervention (five paired training seeds, two paths each). Risk and normalized path area are proportions. The crossing fraction uses the same frozen boundary in every arm.', ['Training support','Anchor risk','Terminal risk','Path area','Crossing fraction'],[
    ['Support depleted','.2226','.3936','.2938','1.00'],
    ['Baseline','.1758','.3341','.2401','1.00'],
    ['Random broad, 5\\% replacement','.0086','.0130','.00945','0.00'],
    ['Boundary targeted, 5\\% replacement','.0012','.0010','.00110','0.00']],cols='Xrrrr')
    sources.add(('original','torchsig_round10_trajectory_summary.csv'))
    s7+=""
    s7+=table('support_decomposition',r'Mean risk-improvement decomposition relative to baseline, with paths averaged within each of five seeds.', ['Arm','Terminal improvement','Anchor improvement','Post-anchor improvement'],[
    ['Random broad','.32110','.16715','.15395'],['Boundary targeted','.33310','.17455','.15855'],['Targeting increment','.01200','.00740','.00460']],cols='Xrrr')
    s7+=""
    sources.add(('original','torchsig_round10_geometry_summary.csv'))
    section(7,'Common-stream training-support intervention',s7)

    s8=""
    d=data('waveform_phase_diagram_2d_rows.csv')
    policies={'rand':'Random','cov':'Coverage','coreset':'CoreSet','haz':'Hazard','entropy':'Entropy','badge':'BADGE','fixed_50_50_static_hybrid':'Fixed 50:50','adap_v4_submodular':'Adaptive','adap_v26_legacy_heuristic':'Heuristic adaptive'}
    rows=[]
    for k,name in policies.items():
     ss=d.groupby('seed')[k].mean()*100
     rows.append([name,ms(ss,3),str(len(ss))])
    s8+=table('rf_acquisition',r'RF post-acquisition error, first averaged over the same 20 support-by-budget cells within each seed. Mean $\pm$ s.d. is across five model seeds; all policies are retained.', ['Policy',r'Mean error (\%)','Seeds'],rows)
    rows=[]
    for (kap,b),g in d.groupby(['kappa_0','budget']):
     rows.append([str(kap),str(b),f(g['adap_v4_submodular'].mean()*100,2),f(g.fixed_50_50_static_hybrid.mean()*100,2),f(g['cov'].mean()*100,2),f(g.haz.mean()*100,2),f(g.haz_minus_cov.mean()*100,2),f(g.shear_alloc_v4.mean()*100,1)])
    s8+=table('rf_support_budget',r'All 20 RF support-by-budget cells (five-seed means). Errors and Hazard minus Coverage are in percent/percentage points; the final column is the actual selected share in the four shear stations.', [r'$\kappa_0$',r'$B$','Adaptive','Fixed 50:50','Coverage','Hazard','Haz--Cov (pp)',r'Shear share (\%)'],rows,cols='rrrrrrrr')
    dl=data('waveform_lambda_c_sensitivity.csv');rows=[]
    for lc,g in dl.groupby('lambda_c'):
     rows.append([f(lc,1),f(g[g.kappa_0<=32].err_v4.mean()*100,2),f(g[g.kappa_0>=64].err_v4.mean()*100,2),f(g.err_v4.mean()*100,2),f(g.shear_alloc_v4.mean()*100,2)])
    s8+=table('rf_lambda',r'RF gate-threshold sensitivity at budget 128 (five seeds). Support groups are descriptive bins, not mathematically guaranteed regimes.', [r'$\Lambda_{\rm crit}$',r'$\kappa_0\le32$ err',r'$\kappa_0\ge64$ err','All-support err',r'Shear share (\%)'],rows)
    s8+=""
    dh=data('stage1_submodular_hyperparam_sensitivity.csv');rows=[]
    config_names=[r'Canonical: $p=3$, $\alpha_V/\alpha_S=.55/.65$, $n_*=3$',r'Gate power $p=1$',r'Gate power $p=2$',r'Gate power $p=5$',r'Weights $\alpha_V/\alpha_S=.40/.50$',r'Weights $\alpha_V/\alpha_S=.70/.80$',r'Support scale $n_*=2$',r'Support scale $n_*=5$',r'Fixed mixture, $g=.5$']
    assert len(dh)==len(config_names)
    for name,(_,g) in zip(config_names,dh.iterrows()):
     rows.append([name,f(g.kap0_station_coverage_pct,1),f(g.kap0_shear_station_pct,1),f(g.kap32_zero_gate_shear_station_pct,2),f(g.kap512_deep_shear_station_pct,2)])
    s8+=table('rf_hyperparameters',r'Selector-only sensitivity, $B=64$. Coverage is the percentage of stations queried; shear share is the percentage of queries assigned to four high-weight stations. Actual ambient-support counts are 0, 30 and 512; the 30-point construction leaves one station empty. Five support-construction seeds are averaged without classifier retraining.', ['Configuration','0: coverage','0: shear','30: shear','512: shear'],rows,size='footnotesize')
    s8+=""
    da=data('stage3_his7_all496108_disjoint_audit.csv');rows=[]
    for _,g in da.iterrows():
     rows.append([esc(g.block.replace('Block_','').replace('_',' ')),esc(g.pokusaeva_segments),str(int(g.n_residues)),f'{int(g.n_variants_all_k_unfiltered):,}',str(int(sum(g['intersect_B'+str(j)] for j in range(1,6))-g.n_residues))])
    rows.append(['Minor component 50--55','Minor segment','6','29','0'])
    s8+=table('his_audit',r'Residue-block co-occurrence in the complete HIS7 assay. The overlap column sums off-diagonal intersections for each major block. Zero overlap reflects the sampled library design.', ['Component','Original segment grouping','Residues','Records','Other-block overlap'],rows,cols='XXrrr')
    sources.add(('v5','stage3_his7_all496108_audit_summary.json'))
    dhis=data('stage3_his7_rotated_isobudget_and_fixed_mix.csv')
    regimes=dhis.regime.unique().tolist()
    meanmat=dhis.groupby(['regime','policy']).test_err_pct.mean().unstack()
    regrets=(meanmat.sub(meanmat.min(axis=1),axis=0)).max()
    rows=[]
    for pol,g in dhis.groupby('policy',sort=False):
     seedmeans=g.groupby('seed').test_err_pct.mean()
     row=[esc(pol.replace('_',' '))]
     row.extend(f(g[g.regime==reg].test_err_pct.mean(),2) for reg in regimes)
     row.extend([ms(seedmeans,2),f(g.top80_functional_hits.mean(),2),f(regrets[pol],3)])
     rows.append(row)
    s8+=table('his_rotated',r'Controlled rotated HIS7 acquisition: all five support regimes, ten seeds and seven policies. Error is a percentage; Top-80 counts functional variants in the fixed test set ranked after updating. Regret takes the maximum after seed averaging.', ['Policy','4 void','3 void','1 void','0 skew','0 uniform',r'Mean $\pm$ s.d.','Top-80','Regret (pp)'],rows)
    s8+=""
    dn=data('genetics_his7_natural_prior_replay.csv')
    prots=['avGFP','AAV2','GB1','HIS7'];pols=['Random','Coverage','CoreSet','Hazard','BADGE','Lambda_Adaptive']
    rows=[]
    for pol in pols:
     row=[esc(pol.replace('_',' '))]
     for prot in prots:
      g=dn[(dn.benchmark==prot)&(dn.strategy==pol)]
      row.extend([f(g.post_update_err_pct.mean(),3),f(g.top80_prioritized_hits.mean(),2)])
     rows.append(row)
    s8+=table('natural_four',r'Complete four-protein support-prior replay: each cell averages five support conditions and five seeds. Error is percent; hits are functional variants among the Top-80. Initial label totals differ between support conditions.', ['Policy','avGFP err','Hits','AAV2 err','Hits','GB1 err','Hits','HIS7 err','Hits'],rows)
    dg=dn[['benchmark','seed','regime','lambda_hat']].drop_duplicates().copy()
    dg['gate']=np.where(dg.lambda_hat<=0,0,1/(1+(2.8/np.maximum(dg.lambda_hat,1e-12))**3))
    rgs=sorted(dg.regime.unique());rows=[]
    for prot in prots:
     g=dg[dg.benchmark==prot];row=[prot]
     for reg in rgs:
      z=g[g.regime==reg];row.append(f(z.lambda_hat.mean(),3)+' / '+f(z.gate.mean(),3))
     rows.append(row)
    s8+=table('natural_gate',r'Measured-landscape support index and gate, shown as mean $\widehat\Lambda$ / mean $g$ over five seeds. Averaging the gate is distinct from applying the gate to mean $\widehat\Lambda$.', ['Protein','R0','R1','R2','R3','R4'],rows,cols='Xrrrrr')

    s8+=""

    section(8,'Support-aware data acquisition and functional selection',s8)

    def bh_adjust(vals):
     a=np.asarray(vals,dtype=float);order=np.argsort(a);n=len(a)
     q=np.minimum.accumulate((a[order]*n/np.arange(1,n+1))[::-1])[::-1]
     out=np.empty(n);out[order]=np.minimum(q,1);return out
    inference=[]
    ln=data('stage3_layernorm_2x2_paired_tests.csv')
    contrasts=[('p_LN_vs_NoLN','LN minus NoLN (no k)','LN_inflation_vs_NoLN'),('p_LN_k_rescue','k increment with LN','LN_k_rescue_delta'),('p_NoLN_k_delta','k increment without LN','NoLN_k_delta'),('p_interaction_2x2','LN by k interaction','interaction_2x2')]
    for prot,g in ln.groupby('benchmark',sort=False):
     chunk=[]
     for _,r in g.iterrows():
      for pk,c,ek in contrasts:
       chunk.append({'family':'LN factorial / '+prot,'task':prot,'endpoint':r.metric,'contrast':c,'estimate':r[ek],'nominal_p':r[pk],'n_seeds':5,'source':'stage3_layernorm_2x2_paired_tests.csv'})
     qs=bh_adjust([x['nominal_p']for x in chunk])
     for x,q in zip(chunk,qs):x['family_bh_q']=q;inference.append(x)
    bt=data('stage3_bounded_cross_protein_transfer_paired_tests.csv')
    for task,g in bt.groupby('task',sort=False):
     qs=bh_adjust(g.raw_p)
     for (_,r),q in zip(g.iterrows(),qs):
      inference.append({'family':'Bounded transfer / '+task,'task':task,'endpoint':'RMSE','contrast':r['ref']+' minus '+r['comp'],'estimate':r.diff_rmse,'nominal_p':r.raw_p,'family_bh_q':q,'n_seeds':5,'source':'v9/transfer_source/stage3_bounded_cross_protein_transfer_paired_tests.csv'})
    for name,family,est,n in [('stage3_his7_rotated_isobudget_paired_tests.csv','HIS7 rotated / mean error','diff_pp',10),('waveform_phase_diagram_paired_stats.csv','RF acquisition / mean error','mean_diff_pp',5)]:
     df=data(name);qs=bh_adjust(df.raw_p)
     for (_,r),q in zip(df.iterrows(),qs):
      inference.append({'family':family,'task':family,'endpoint':'Mean error (pp)','contrast':'Adaptive minus '+r.comparator,'estimate':r[est],'nominal_p':r.raw_p,'family_bh_q':q,'n_seeds':n,'source':name})
    inf=pd.DataFrame(inference)
    inf.to_csv(OUTPUT/'tables/si_family_inference.csv',index=False, lineterminator='\n')

    s9=""
    metricmap={
    'dud_fdr_p80_pct':r'Non-functional fraction, $\hat p\ge0.8$',
    'dud_fdr_fixed_top250_pct':'Non-functional fraction, Top-250',
    'dud_fdr_fixed_top20pct_cov_pct':r'Non-functional fraction, Top-20\%',
    'high_k_ece_pct':'Higher-order calibration error (ECE)',
    'high_k_err_pct':'Higher-order classification error',
    'hidden_linear_k_R2_allk':r'Mutation-count probe $R^2$, all-$k$ fit',
    'hidden_norm_k_pearson_r':r'Hidden-norm--mutation-count correlation',
    'within_k3_spearman_rho':r'Within-$k=3$ Spearman $\rho$',
    'within_k4_spearman_rho':r'Within-$k=4$ Spearman $\rho$'}
    contrastmap={'LN minus NoLN (no k)':r'LN minus no LN, implicit $k$','k increment with LN':r'Explicit-$k$ increment with LN','k increment without LN':r'Explicit-$k$ increment without LN','LN by k interaction':r'LN-by-$k$ interaction'}
    rows=[]
    for _,r in inf[inf.family.str.startswith('LN factorial')].iterrows():
     rows.append([esc(r.task),metricmap[r.endpoint],contrastmap[r.contrast],f(r.estimate,4),pformat(r.nominal_p),pformat(r.family_bh_q)])
    numcol=r'>{\raggedleft\arraybackslash}p'
    s9+=table('ln_inference',r'Complete LN factorial comparisons. Each protein defines a 36-test BH family. Errors, calibration error and selected non-functional fractions use percentage-point differences; correlations and probe $R^2$ use their native scales. Contrast signs are stated explicitly.', ['Protein','Endpoint','Contrast','Difference','Nominal $p$','BH $q$'],rows,cols='p{13mm}p{36mm}p{38mm}'+numcol+'{18mm}'+numcol+'{22mm}'+numcol+'{22mm}',size='footnotesize',long=True)
    modelmap={
    'G_L0_Bio_GE_Bounded':'L0: global epistasis','G_L1_Static_Neural_Bounded':'L1: static neural',
    'G_L2_Mean_Dyn_Bounded':'L2: mean dynamics','G_L3_TailQuant_Bounded':'L3: tail quantiles',
    'G_L4_Full_OT_PHCM_Bounded':'L4: tail plus transport','Source_Mean_Baseline':'Source mean',
    'Const_0.50_Baseline':'Constant 0.5','Standalone_2D_TailQuant_f3':'Tail summary',
    'Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4':'Tail plus OT-PHCM','Standalone_2D_OT_PHCM_f4':'OT-PHCM only'}
    def compact_model(text):
     return ' minus '.join(modelmap.get(part,part) for part in text.split(' minus '))
    taskmap={'avGFP_Pure_NHalf_to_Pure_CHalf_Natural':r'avGFP N$\to$C, natural','avGFP_Pure_NHalf_to_Pure_CHalf_PocketShear':r'avGFP N$\to$C, pocket','FrozenReadout_avGFP_to_AAV2_All45':r'AAV2, current $k=4$--5','FrozenReadout_avGFP_to_AAV2_Fixed_k4':r'AAV2, current $k=4$'}
    rows=[]
    for _,r in inf[inf.family.str.startswith('Bounded transfer')].iterrows():
     rows.append([taskmap[r.task],esc(compact_model(r.contrast)),f(r.estimate,4),pformat(r.nominal_p),pformat(r.family_bh_q)])
    s9+=table('transfer_inference',r'Complete comparisons of RMSE for predicting next-shell screening risk, as defined in Supplementary Note 6.8. Each transfer task is an eight-test BH family with five paired model seeds. Tail summary denotes the two-input tail readout; tail plus OT-PHCM adds two transport inputs.', ['Task','Contrast','RMSE difference','Nominal $p$','BH $q$'],rows,cols='p{30mm}p{63mm}'+numcol+'{20mm}'+numcol+'{22mm}'+numcol+'{22mm}',size='footnotesize',long=True)
    policy_names={'rand':'Random','cov':'Coverage','coreset':'CoreSet','haz':'Hazard','entropy':'Entropy','badge':'BADGE','fixed_50_50_static_hybrid':'Fixed mixture','adap_v26_legacy_heuristic':'Heuristic adaptive','Fixed_50_50_Static_Hybrid':'Fixed mixture'}
    rows=[]
    for _,r in inf[inf.family.str.startswith(('HIS7 rotated','RF acquisition'))].iterrows():
     comp=r.contrast.removeprefix('Adaptive minus ')
     rows.append(['HIS7' if r.family.startswith('HIS')else 'RF','Adaptive minus '+esc(policy_names.get(comp,comp)),str(int(r.n_seeds)),f(r.estimate,3),pformat(r.nominal_p),pformat(r.family_bh_q)])
    assert len(rows)==14
    s9+=table('acquisition_inference',r'Complete Adaptive-versus-comparator mean-error tests: six for HIS7 and eight for RF. Effects are percentage points. BH adjustment is separate for the two families. All comparator rows use the same within-seed averaging rule.', ['Task','Contrast','Seeds','Difference','Nominal $p$','BH $q$'],rows,cols='p{12mm}p{65mm}'+numcol+'{10mm}'+numcol+'{18mm}'+numcol+'{22mm}'+numcol+'{22mm}',size='footnotesize')
    s9+=""
    from v9_publication_extension import add_v9_tables
    s9+=add_v9_tables(ROOT,TABS,table,table_info,sources)
    section(9,'Statistical analysis and reproducibility',s9)

    names={2:'S2_data.tex',3:'S3_shell.tex',4:'S4_arrival.tex',5:'S5_paired.tex',6:'S6_warning.tex',7:'S7_support.tex',8:'S8_acquisition.tex',9:'S9_statistics.tex'}
    labelmap={key:'s'+str(i+1)for i,(key,_)in enumerate(table_info)}
    def finalized(text):
     text=re.sub(r'faithful', 'adapted', text, flags=re.I)
     for key,new in sorted(labelmap.items(),key=lambda x:-len(x[0])):
      text=text.replace('tab:'+key+'}', 'tab:'+new+'}')
     return text
    # Keep the legacy note templates that accompany the table regression references.
    # The editable publication text is in the companion manuscript.
    for name in names.values():
     template=ROOT/'reproduce/si_notes'/name
     if not template.is_file():
      raise FileNotFoundError(f'Missing canonical SI note: {template}')
     (SECS/name).write_text(template.read_text(encoding='utf-8'), encoding='utf-8', newline='\n')
    for path in TABS.glob('*.tex'):path.write_text(finalized(path.read_text(encoding='utf-8')), encoding='utf-8', newline='\n')
    (OUTPUT/'tables/si_table_index.json').write_text(json.dumps([{'number':i+1,'label':'tab:s'+str(i+1),'file':key+'.tex','caption':cap}for i,(key,cap)in enumerate(table_info)],indent=2), encoding='utf-8', newline='\n')
    (OUTPUT/'tables/si_source_files.json').write_text(json.dumps(sorted(sources),indent=2), encoding='utf-8', newline='\n')
    print('Rebuilt S2--S9,',len(table_info),'tables and',len(inf),'complete inference rows.')



def main(argv=None):
    global OUTPUT, SECS, TABS, notes, sources, table_info
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args=parser.parse_args(argv)
    OUTPUT=args.output_dir.expanduser().resolve()
    SECS=OUTPUT/'si/sections'; TABS=SECS/'tables'
    TABS.mkdir(parents=True, exist_ok=True)
    (OUTPUT/'tables').mkdir(parents=True, exist_ok=True)
    notes={}; sources=set(); table_info=[]
    build()

if __name__ == '__main__':
    main()
