#!/usr/bin/env python3
"""Rebuild publication figures and tables from source numeric results only.

Run from any directory: python scripts/rebuild_figures.py
No training, network, original consolidator, or hidden workspace path is used.
"""
from __future__ import annotations
import json, hashlib, math, argparse, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from derive_v13_warning import corrected_source, INPUTS as WARNING_INPUTS

ROOT = Path(__file__).resolve().parents[1]
SD = ROOT
OUTPUT = ROOT / 'outputs' / 'reproduction'
FIG = OUTPUT / 'figures'
TAB = OUTPUT / 'tables'
TEX = OUTPUT / 'generated_tables'


def configure_output(output_dir):
    global OUTPUT, FIG, TAB, TEX, CURRENT, ASSETS, DERIVED
    OUTPUT = Path(output_dir).expanduser().resolve()
    FIG, TAB, TEX = OUTPUT / 'figures', OUTPUT / 'tables', OUTPUT / 'generated_tables'
    for directory in (FIG, TAB, TEX):
        directory.mkdir(parents=True, exist_ok=True)
    CURRENT, ASSETS, DERIVED = '', {}, []

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,
    'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.7,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'lines.linewidth':1.3,'lines.markersize':3.4,'pdf.fonttype':42,'ps.fonttype':42,
    'savefig.facecolor':'white','figure.facecolor':'white','axes.titleweight':'normal',
    'axes.titlepad':9, 'legend.frameon':False})
COLORS = ['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#6A6A6A','#332288']
CURRENT=''; ASSETS={}; DERIVED=[]

def rd(name, original=False):
    if not original and name in {x[0] for x in WARNING_INPUTS} | {'stage2_pre_outcome_regime_master_summary.csv'}:
        ASSETS.setdefault(CURRENT,set()).update(['data/v5/'+name,'data/v13/warning/warning_seed_denominators.csv'])
        return corrected_source(name,SD)
    if not original and name=='stage3_bounded_cross_protein_transfer.csv':
        rel='v9/transfer_source/'+name
    else:
        rel = ('original/' if original else 'v5/') + name
    ASSETS.setdefault(CURRENT, set()).add('data/'+rel)
    return pd.read_csv(SD/'data'/rel)

def r9(rel):
    path=('data/v13/' if rel.startswith('monitor/') else 'data/v9/')+rel
    ASSETS.setdefault(CURRENT,set()).add(path)
    base=OUTPUT if rel.startswith('monitor/') and (OUTPUT/path).is_file() else SD
    return pd.read_csv(base/path)

def out_table(df,name):
    target=TAB/(name+'.csv'); df.to_csv(target,index=False,float_format='%.10g', lineterminator='\n')
    DERIVED.append({'path':str(target.relative_to(OUTPUT)),'asset':CURRENT,
                    'inputs':sorted(ASSETS.get(CURRENT,[]))})
    return df

def aggregate(df,groups,values,name):
    z=df.groupby(groups,sort=False)[values].agg(['mean','std','count']).reset_index()
    z.columns=['_'.join([str(x) for x in c if str(x)]) if isinstance(c,tuple) else c for c in z.columns]
    return out_table(z,name)

def init(name, rows=1, cols=1, size=(7.2,3.0)):
    global CURRENT
    CURRENT=name; ASSETS.setdefault(name,set())
    f,a=plt.subplots(rows,cols,figsize=size,layout='constrained',squeeze=False)
    f.set_constrained_layout_pads(w_pad=.08,h_pad=.08,hspace=.12,wspace=.10)
    return f,a

def panel(ax, letter, title):
    ncols=ax.get_subplotspec().get_gridspec().ncols
    title='\n'.join(textwrap.wrap(title,width=25 if ncols==3 else 32))
    ax.set_title(title,loc='left',pad=10)
    ax.text(-.13,1.07,letter,transform=ax.transAxes,fontweight='bold',fontsize=11,va='bottom')

def save(f,name):
    for ext in ('pdf','png'):
        f.savefig(FIG/(name+'.'+ext),dpi=220 if ext=='png' else None)
    plt.close(f)

def grouped(ax,df,key,order,cols,labels,ylab,scale=1,colors=None,points=False,rotation=0):
    xs=np.arange(len(order)); w=.74/max(1,len(cols)); colors=colors or COLORS
    for j,(col,label) in enumerate(zip(cols,labels)):
        offset=(j-(len(cols)-1)/2)*w
        vals=[df.loc[df[key]==x,col].dropna().to_numpy()*scale for x in order]
        mu=[np.mean(v) if len(v) else np.nan for v in vals]
        sd=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals]
        ax.bar(xs+offset,mu,w*.85,color=colors[j],alpha=.84,label=label,zorder=2)
        ax.errorbar(xs+offset,mu,yerr=sd,fmt='none',ecolor='#333333',elinewidth=.7,capsize=2,zorder=4)
        if points:
            for i,v in enumerate(vals):
                jitter=np.linspace(-w*.18,w*.18,len(v)) if len(v)>1 else [0]
                ax.scatter(xs[i]+offset+np.asarray(jitter),v,s=9,color='#222222',alpha=.48,zorder=5,linewidths=0)
    ax.set_xticks(xs);ax.set_xticklabels(order,rotation=rotation,ha='right' if rotation else 'center')
    ax.set_ylabel(ylab); ax.grid(axis='y',alpha=.15,zorder=0)
    return ax

def matrix(ax,values,rows,cols,cmap='viridis',fmt='.2f',vmin=None,vmax=None,zero=False,cbarlabel=None):
    a=np.asarray(values,dtype=float)
    if zero:
        mm=max(abs(np.nanmin(a)),abs(np.nanmax(a)));vmin,vmax=-mm,mm
    im=ax.imshow(a,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_xticks(range(len(cols)));ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows)));ax.set_yticklabels(rows)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isfinite(a[i,j]): continue
            rgba=im.cmap(im.norm(a[i,j])); lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j,i,format(a[i,j],fmt),ha='center',va='center',fontsize=7,color='white' if lum<.48 else '#111111')
    ax.tick_params(length=0); ax.spines['left'].set_visible(False);ax.spines['bottom'].set_visible(False)
    if cbarlabel:
        cb=ax.figure.colorbar(im,ax=ax,fraction=.035,pad=.03);cb.set_label(cbarlabel,fontsize=7)
    return im

ARMS=['1_UnconstrLogit_UnconstrLN','2_SmoothedLogit_UnconstrLN','3_UnconstrLogit_BiLipSN','4_SmoothedLogit_BiLipSN']
ARM_LABELS=['LN\nCE','LN\nLS','BiLip-SN\nCE','BiLip-SN\nLS']
RECIPES=['1_Focal_g3.0','2_Standard_CE','3_Unconstrained_LS0.15','4_SpectralNorm_LS0.15','5_SN_CosineETF_LS0.20']
RECIPE_LABELS=['Focal','CE','LS','SN+LS','SN+ETF\n+LS']
RF_METHODS=['rand','cov','coreset','haz','entropy','badge','fixed_50_50_static_hybrid','adap_v4_submodular']
RF_NAMES=['Random','Coverage','CoreSet','Hazard','Entropy','BADGE','Fixed mix','Adaptive']
POLICIES=['Random','Coverage','CoreSet','Hazard','BADGE','Fixed_50_50_Static_Hybrid','Lambda_Adaptive']
POLICY_NAMES=['Random','Coverage','CoreSet','Hazard','BADGE','Fixed mix','Adaptive']
PROTEINS=['avGFP','HIS7_Enzyme','GB1_Domain','AAV2_Capsid']
PROTEIN_LABELS=['avGFP','HIS7','GB1','AAV2']
NAT_METHODS=['Random','Coverage','CoreSet','Hazard','BADGE','Lambda_Adaptive']
CELL_ORDER=['Low_Interior_Jitter__Symmetric_AllClass_Shear','Low_Interior_Jitter__Asymmetric_SingleClass_Cliff','High_Interior_Jitter__Symmetric_AllClass_Shear','High_Interior_Jitter__Asymmetric_SingleClass_Cliff']
CELL_LABELS=['Low jitter / all classes','Low jitter / one class','High jitter / all classes','High jitter / one class']
LADDER=['1Scalar_L3_Q10Drop','1Scalar_ScaleNorm_Q10Drop','1Scalar_ClassStrat_ScaleNorm_Q15Drop','1Scalar_Unstratified_OT_PHCM','1Scalar_Stratified_OT_PHCM']
LADDER_LABELS=['Raw\nQ10','Norm.\nQ10','Class\nQ15','Global\nOT','Strat.\nOT']
RF_REGIMES=['Homogeneous_Drift','Subpopulation_Shear','Selective_16QAM_PA_Plus_AGC_Jitter']
RF_REGIME_LABELS=['Homogeneous','Subpopulation','Selective + jitter']
TASKS=['avGFP_Pure_NHalf_to_Pure_CHalf_Natural','avGFP_Pure_NHalf_to_Pure_CHalf_PocketShear','FrozenReadout_avGFP_to_AAV2_All45','FrozenReadout_avGFP_to_AAV2_Fixed_k4']
TASK_LABELS=['avGFP N → C\n(natural)','avGFP N → C\n(pocket shift)','avGFP → AAV2\n(current k = 4–5)','avGFP → AAV2\n(current k = 4)']
ENV_LABELS={
'Controlled_2x2__Low_Interior_Jitter__Symmetric_AllClass_Shear':'Control: low / all',
'Controlled_2x2__Low_Interior_Jitter__Asymmetric_SingleClass_Cliff':'Control: low / one',
'Controlled_2x2__High_Interior_Jitter__Symmetric_AllClass_Shear':'Control: high / all',
'Controlled_2x2__High_Interior_Jitter__Asymmetric_SingleClass_Cliff':'Control: high / one',
'TorchSig_RF__Homogeneous_Drift':'RF: homogeneous',
'TorchSig_RF__Subpopulation_Shear':'RF: subpopulation',
'TorchSig_RF__Selective_16QAM_PA_Plus_AGC_Jitter':'RF: selective + jitter',
'avGFP_Uniform_Shear_LowJitter':'avGFP: uniform',
'avGFP_PocketSelective_Plus_AssayGainJitter':'avGFP: pocket + jitter',
'cgreGFP_Holdout_Uniform_Shear_LowJitter':'cgreGFP: uniform',
'cgreGFP_Holdout_PocketSelective_Plus_AssayGainJitter':'cgreGFP: pocket + jitter',
'AAV2_Capsid_Holdout_Uniform_Shear_LowJitter':'AAV2: uniform',
'AAV2_Capsid_Holdout_PocketSelective_Plus_AssayGainJitter':'AAV2: pocket + jitter',
'RF_Holdout_Pure_AWGN_FloorRise':'RF: AWGN rise',
'RF_Holdout_8PSK_PhaseNoise_Plus_FadingJitter':'RF: phase + fading',
'Vision2D_Holdout_Uniform_SpatialBlur':'Vision: blur',
'Vision2D_Holdout_ContrastJitter_Plus_2Class_Occlusion':'Vision: contrast + occlusion'}

def fig1():
    f,a=init('Fig1',2,2,(7.2,5.5)); d=rd('waveform_2x2_log_variance_decomposition.csv');n=rd('foundational_waveform_natural_recipes.csv')
    d['arm_label']=d.regime.map(dict(zip(ARMS,ARM_LABELS)));n['recipe_label']=n.recipe.map(dict(zip(RECIPES,RECIPE_LABELS)))
    grouped(a[0,0],d,'arm_label',ARM_LABELS,['var_log_m','var_log_jac','neg2_cov_log_m_jac','var_log_dB'],['Margin','Jacobian','−2 covariance','Distance'],'Log-scale variance')
    a[0,0].legend(ncol=2,loc='upper right');panel(a[0,0],'a','Factorial geometry control')
    for i,r in enumerate(ARMS):
        z=d[d.regime==r];a[0,1].scatter(z.var_log_dB,z.peak_shell_density_rho0,c=COLORS[i],label=ARM_LABELS[i].replace('\n',' '),s=27,edgecolors='white',linewidths=.4)
    a[0,1].set(xlabel='Variance of log boundary distance',ylabel='Estimated peak shell density');a[0,1].legend(fontsize=6.5);panel(a[0,1],'b','Concentration and boundary density')
    grouped(a[1,0],n,'recipe_label',RECIPE_LABELS,['early_err_w5','max_2step_jump'],['Early-window error','Largest two-window rise'],'Early error (%) / rise (pp)',100)
    a[1,0].legend(ncol=1,loc='upper left');panel(a[1,0],'c','Training-recipe dynamics')
    grouped(a[1,1],n,'recipe_label',RECIPE_LABELS,['calm_windows','collapse_dur_10_90'],['Calm duration','10–90% rise duration'],'Evaluation windows')
    a[1,1].legend(ncol=1,loc='upper right');panel(a[1,1],'d','Delay and transition duration')
    aggregate(d,['regime'],[c for c in d if pd.api.types.is_numeric_dtype(d[c]) and c!='seed'],'Fig1_factorial_all_metrics')
    aggregate(n,['recipe'],['clean_acc','calm_windows','early_err_w5','max_1step_slope','max_2step_jump','collapse_dur_10_90','end_err'],'Fig1_recipe_all_metrics')
    save(f,'Fig1')

def arrival_data():
    from derive_v13_geometry_arrival import arrival_data as audited_arrival_data
    ASSETS.setdefault(CURRENT,set()).update(['data/v5/physical_rf_local_moment_arrival.csv',
        'data/v13/review_inputs/review_pa.csv','data/v13/review_inputs/provenance.json'])
    return audited_arrival_data(SD)

def fig2():
    from derive_v13_geometry_arrival import arrival_schedule_summary, arrival_summaries
    f,a=init('Fig2',1,3,(7.2,2.95));d=arrival_data();sched=list(d.sched.unique());names=['Fast','Medium','Slow','AWGN','Phase wrap','PA']
    for i,s in enumerate(sched):
        z=d[(d.sched==s)&~d.right_censored]
        a[0,0].scatter(z.t_obs_capped,z.t_pred_capped,s=29,color=COLORS[i],marker='x' if not z.trusted.all() else 'o',linewidths=1,label=names[i])
        for row in d[(d.sched==s)&d.right_censored].itertuples():
            a[0,0].scatter([row.t_obs_capped],[row.t_pred_capped],s=46,facecolors='none',edgecolors=COLORS[i],marker='>',linewidths=1.3,zorder=6)
            a[0,0].annotate('',xy=(25.4,row.t_pred_capped),xytext=(24.3,row.t_pred_capped),arrowprops=dict(arrowstyle='->',color=COLORS[i],lw=1.1))
            a[0,0].annotate('PA: right censored',(24,row.t_pred_capped),xytext=(-3,-13),textcoords='offset points',ha='right',fontsize=6)
    a[0,0].plot([0,24],[0,24],'--',color='#666666',lw=.8)
    a[0,0].set(xlabel=r'Observed endpoint $T_{24}$ (windows)',ylabel=r'Prediction $\widehat T_{24}$ (windows)',xlim=(0,26),ylim=(0,26),xticks=[0,6,12,18,24],yticks=[0,6,12,18,24])
    a[0,0].text(.03,.97,'29 crossings; 1 right censored\nCommon horizon: 24 windows',transform=a[0,0].transAxes,va='top',fontsize=6.2)
    panel(a[0,0],'a','Initial-domain capped prediction')
    d['schedule_label']=d.sched.map(dict(zip(sched,names)))
    grouped(a[0,1],d,'schedule_label',names,['t_pred_capped','t_obs_capped'],['Predicted','Observed / capped'],'Capped arrival (windows)',points=False,rotation=38)
    a[0,1].axhline(24,color='#999999',ls=':',lw=.8);a[0,1].set_ylim(0,26)
    a[0,1].legend(fontsize=6,loc='upper left');panel(a[0,1],'b','Schedule-specific capped endpoints')
    for i,s in enumerate(sched):
        z=d[(d.sched==s)&~d.right_censored];a[0,2].scatter(z.theta_wrap_t0,z.abs_capped_arrival_error,s=26,color=COLORS[i],marker='x' if not z.trusted.all() else 'o',label=names[i])
        z=d[(d.sched==s)&d.right_censored]
        if len(z):a[0,2].scatter(z.theta_wrap_t0,z.abs_capped_arrival_error,s=46,facecolors='none',edgecolors=COLORS[i],marker='>',linewidths=1.2,zorder=6)
    a[0,2].axvline(1,color='#555555',ls='--',lw=.8);a[0,2].set(xlabel='Initial phase-wrap indicator',ylabel='Absolute capped error (windows)');a[0,2].legend(ncol=1,fontsize=6,loc='upper right');panel(a[0,2],'c','Capped error and phase wrapping')
    out_table(d,'Fig2_physical_arrival_rows');out_table(arrival_schedule_summary(d),'Fig2_physical_arrival_summary');out_table(arrival_summaries(d),'Fig2_physical_arrival_metrics')
    save(f,'Fig2')

def fig3():
    f,a=init('Fig3',2,2,(7.2,5.7));d=rd('stage2_controlled_2x2_phcm_vs_tail.csv')
    m=d.pivot_table(index='cell',columns='monitor',values='youden_J').reindex(index=CELL_ORDER,columns=LADDER)
    matrix(a[0,0],m,CELL_LABELS,LADDER_LABELS,vmin=0,vmax=1,cmap='Blues',cbarlabel='Youden J');panel(a[0,0],'a','A five-rung single-scalar mechanism ladder')
    out_table(m.reset_index(),'Fig3_mechanism_ladder')
    d=rd('stage2_rf_eulerian_forecast.csv');mods=['L1_Static','L2_Mean_Dynamics','L3_LowerTail_Quantiles','L4_Canonical_OT_PHCM'];labs=['L1: state','L2: mean motion','L3: lower tail','L4: OT-PHCM']
    for i,(m,l) in enumerate(zip(mods,labs)):
        z=d[d.model==m].groupby('regime').rmse.agg(['mean','std']).reindex(RF_REGIMES)
        a[0,1].errorbar(np.arange(3)+(i-1.5)*.10,z['mean'],z['std'],fmt='o-',label=l,color=COLORS[i],capsize=2,lw=1)
    a[0,1].set_xticks(range(3),RF_REGIME_LABELS,rotation=15,ha='right');a[0,1].set_ylabel('Forecast RMSE');a[0,1].legend(ncol=2,fontsize=6.3);panel(a[0,1],'b','Nested forecasting on unpaired RF streams')
    aggregate(d,['regime','model'],['rmse','r'],'Fig3_RF_forecasts_all_models')
    d=rd('stage2_rf_eulerian_warning.csv');mods=['Scalar_1Ch_L3_Q10Drop','Scalar_1Ch_ScaleNorm_Q10Drop','Scalar_1Ch_Unstratified_OT_PHCM','Scalar_1Ch_OT_PHCM','ATC_MC_Direct'];labs=['Raw Q10','Scale-norm Q10','Global OT','Stratified OT','ATC-MC adaptation']
    for i,(m,l) in enumerate(zip(mods,labs)):
        z=d[d.monitor==m].groupby('regime').youden_J.agg(['mean','std']).reindex(RF_REGIMES)
        a[1,0].errorbar(np.arange(3)+(i-2)*.09,z['mean'],z['std'],fmt='o-',label=l,color=COLORS[i],capsize=2,lw=1)
    a[1,0].set_xticks(range(3),RF_REGIME_LABELS,rotation=15,ha='right');a[1,0].set_ylabel('Youden J');a[1,0].legend(ncol=2,fontsize=6.3);panel(a[1,0],'c','Warning gains depend on the RF regime')
    aggregate(d,['regime','monitor'],['timely_rate','fa_rate','youden_J','mean_lead'],'Fig3_RF_warning_all_monitors')
    d=rd('v7_diagnostics/warning_nested_channel_by_seed.csv',True);kinds=['static_state','static_plus_net'];p=d[d.kind.isin(kinds)].pivot(index='seed',columns='kind',values='timely_rate')
    for _,r in p.iterrows():a[1,1].plot([0,1],r[kinds]*100,'o-',color='#999999',alpha=.75,lw=.9)
    means=d[d.kind.isin(kinds)].groupby('kind')[['timely','cliffs','false','controls']].sum().reindex(kinds)
    a[1,1].plot([0,1],100*means.timely/means.cliffs,'s-',color=COLORS[0],lw=2,ms=6,label='Pooled path counts')
    for i,k in enumerate(kinds):a[1,1].annotate(f"{means.loc[k,'timely']:.0f}/{means.loc[k,'cliffs']:.0f}",(i,100*means.loc[k,'timely']/means.loc[k,'cliffs']),xytext=(4,-14),textcoords='offset points',fontweight='bold')
    a[1,1].set_xticks([0,1],['Static state','Static + signed flux']);a[1,1].set(xlim=(-.25,1.35),ylim=(65,103),ylabel='Timely warning (%)');panel(a[1,1],'d','Identity-anchored CURE-OR reanalysis')
    out_table(d,'Fig3_CURE_nested_seed_results');out_table(means.reset_index(),'Fig3_CURE_nested_pooled_counts');save(f,'Fig3')

def fig4():
    f,a=init('Fig4',2,2,(7.2,6.0));d=rd('stage2_pre_outcome_regime_master_summary.csv')
    for ax,role,letter,title in [(a[0,0],'Development','a','Nine development environments'),(a[0,1],'Blind_Holdout','b','Eight frozen holdout environments')]:
        z=d[d.split_role==role].copy();z['short_environment']=z.environment.map(ENV_LABELS)
        ax.axhspan(-.05,.05,color='#EEEEEE',zorder=0);ax.axvline(1,color='#777777',ls='--',lw=.8);ax.axhline(0,color='#777777',lw=.6)
        for i,(_,r) in enumerate(z.iterrows()):
            color=COLORS[0] if r.symmetric_concordant else COLORS[1]
            ax.errorbar(r.pre_composite_idx,r.delta_J_phcm_minus_q10,yerr=[[r.delta_J_phcm_minus_q10-r.ci95_lo],[r.ci95_hi-r.delta_J_phcm_minus_q10]],fmt='o' if role=='Development' else 'D',color=color,capsize=2,ms=4)
        ax.set(xscale='log',xlabel=r'Frozen diagnostic $\Gamma_{\rm comp}$',ylabel=r'$J_{\rm PHCM}-J_{\rm raw\ Q10}$');panel(ax,letter,title)
        if role=='Development':
            ax.legend(handles=[Line2D([0],[0],marker='o',color='w',markerfacecolor=COLORS[0],label='Direction agrees'),Line2D([0],[0],marker='o',color='w',markerfacecolor=COLORS[1],label='Direction disagrees')],fontsize=6.3,loc='upper left')
        out_table(z,'Fig4_'+role+'_diagnostics')
    replay_path='data/v7/gamma_selection_strategy_summary.csv'
    family_path='data/v7/gamma_selection_family_summary.csv'
    replay=pd.read_csv(OUTPUT/replay_path).set_index('policy')
    family=pd.read_csv(OUTPUT/family_path)
    ASSETS[CURRENT].update([replay_path,family_path,'data/v5/stage2_blind_holdout_confirmation.csv'])
    scope=r9('monitor/monitor_scope_summary.csv'); mh=scope[scope.split.eq('held_out')].set_index('method')
    a[0,1].text(.98,.025, r'Mean $J$: $\Gamma$ choice '+f"{replay.loc['Gamma_choice','mean_J']:.3f}\nGlobal {mh.loc['phcm_global','mean_J']:.3f}; strat. {mh.loc['phcm_stratified','mean_J']:.3f}\nQ10 {mh.loc['q10_raw','mean_J']:.3f}; ATC-NE {mh.loc['atc_ne','mean_J']:.3f}",transform=a[0,1].transAxes,ha='right',va='bottom',fontsize=5.8,bbox=dict(facecolor='white',alpha=.98,edgecolor='none',pad=1))
    comparisons=r9('monitor/monitor_complete_family_differences.csv')
    p=comparisons.pivot(index='task_family',columns='method',values='gamma_minus_comparator_J')
    global_key=[c for c in p if 'global' in c][0]
    q_key='q10_raw'
    if q_key not in p: q_key=[c for c in p if 'q10' in c and 'norm' not in c][0]
    cells=[[str(name).replace('spatial vision','Vision'),f'{row[global_key]:+.3f}',f'{row[q_key]:+.3f}'] for name,row in p.iterrows()]
    tab=a[0,1].table(cellText=cells,colLabels=['Family','Global','Q10'],cellLoc='right',colLoc='right',bbox=[.40,.30,.60,.30],colWidths=[.38,.31,.31])
    tab.auto_set_font_size(False);tab.set_fontsize(6.0)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('white');cell.set_linewidth(0)
        cell.set_facecolor('#F0F0F0' if i==0 else 'white')
        if j==0:cell.set_text_props(ha='left')
    a[0,1].text(.40,.62,r'Choice gain $\Delta J$',transform=a[0,1].transAxes,fontsize=6.3,ha='left',va='bottom')
    out_table(comparisons,'Fig4_frozen_choice_family_gains')
    h=d[d.split_role=='Blind_Holdout'].copy();names=h.environment.map(ENV_LABELS).tolist();y=np.arange(len(h))
    for offset,col,lab,color,marker in [(-.18,'phcm_1scalar_timely','Stratified PHCM recall',COLORS[0],'o'),(-.06,'q10drop_1scalar_timely','Raw Q10 recall',COLORS[1],'o'),(.06,'phcm_1scalar_fa','Stratified PHCM false alarm',COLORS[0],'x'),(.18,'q10drop_1scalar_fa','Raw Q10 false alarm',COLORS[1],'x')]:
        a[1,0].scatter(h[col]*100,y+offset,label=lab,c=color,marker=marker,s=20)
    a[1,0].set_yticks(y,names,fontsize=6.5);a[1,0].invert_yaxis();a[1,0].set(xlabel='Confirmation paths (%)',xlim=(-3,104));a[1,0].legend(ncol=2,fontsize=6.0,loc='lower left',bbox_to_anchor=(-.02,-.47));panel(a[1,0],'c','Held-out warning operating characteristics')
    d=rd('stage3_bounded_cross_protein_transfer.csv')
    mods=['Standalone_2D_TailQuant_f3','Dimensionless_4D_Tail_Plus_OT_PHCM_f3f4','Const_0.50_Baseline']
    for i,(m,l,marker) in enumerate(zip(mods,['Tail: two inputs','Tail + OT: four inputs','Constant 0.5'],['o','o','s'])):
        z=d[d.model==m].groupby('task').rmse.agg(['mean','std']).reindex(TASKS)
        a[1,1].errorbar(z['mean'],np.arange(4)+(i-1)*.19,xerr=z['std'],fmt=marker,color=COLORS[i],label=l,capsize=2,ms=3.6)
    a[1,1].set_yticks(range(4),TASK_LABELS,fontsize=6.5);a[1,1].invert_yaxis();a[1,1].set_xlabel('Next-shell screening RMSE');a[1,1].legend(fontsize=6.1,loc='upper right',bbox_to_anchor=(1,-.27));panel(a[1,1],'d','Transfer of next-shell screening risk')
    aggregate(d,['task','model'],['rmse','spearman_rho'],'Fig4_protein_transfer_all_models');save(f,'Fig4')

def fig5():
    f,a=init('Fig5',2,2,(7.2,5.6));d=rd('torchsig_round10_trajectory_summary.csv',True)
    regimes=['support_depleted','baseline','random_broad','cliff_aware'];names=['Depleted','Baseline','Broad\nrepair','Targeted\nrepair']
    z=d.groupby(['replicate_seed','regime'])[['start_risk','end_risk']].mean().reset_index();z['arm']=z.regime.map(dict(zip(regimes,names)))
    grouped(a[0,0],z,'arm',names,['start_risk','end_risk'],['Anchor risk','Terminal risk'],'Classification error (%)',100,points=True)
    a[0,0].legend(ncol=2);panel(a[0,0],'a','Training support under a shared RF stream');out_table(z,'Fig5_original_support_seed_means')
    q=rd('training_gain_decomposition.csv',True);xs=np.arange(2)
    a[0,1].bar(xs,q.anchor_gain*100,.6,color=COLORS[0],label='Anchor advantage');a[0,1].bar(xs,q.future_sbt_suppression*100,.6,bottom=q.anchor_gain*100,color=COLORS[2],label='Reduced subsequent risk rise')
    for i,r in q.iterrows():a[0,1].text(i,r.terminal_gain*100+.5,f'{r.terminal_gain*100:.2f}',ha='center',fontsize=8)
    a[0,1].set_xticks(xs,['Broad repair','Targeted repair']);a[0,1].set(ylabel='Terminal improvement (pp)',ylim=(0,46));a[0,1].legend(fontsize=6.4);panel(a[0,1],'b','Initial and subsequent risk reduction')
    out_table(q,'Fig5_original_gain_decomposition')
    d=rd('waveform_phase_diagram_2d_rows.csv');m=d.pivot_table(index='kappa_0',columns='budget',values='haz_minus_cov')*100
    matrix(a[1,0],m,m.index.astype(str).tolist(),m.columns.astype(str).tolist(),cmap='RdBu_r',fmt='.1f',zero=True,cbarlabel='Hazard − coverage error (pp)');a[1,0].set(xlabel='Acquisition budget',ylabel=r'Prior ambient support $\kappa_0$');panel(a[1,0],'c','Where each specialist fails')
    out_table(m.reset_index(),'Fig5_RF_hazard_minus_coverage')
    z=d.groupby(['seed','kappa_0'])[['shear_alloc_v4','shear_alloc_fixed50','lambda_hat_v4']].mean().reset_index()
    for col,lab,c in [('shear_alloc_v4','Adaptive',COLORS[0]),('shear_alloc_fixed50','Fixed objective weight 0.5',COLORS[1])]:
        g=z.groupby('kappa_0')[col].agg(['mean','std']);a[1,1].errorbar(np.arange(len(g)),g['mean']*100,g['std']*100,fmt='o-',label=lab,c=c,capsize=2)
    a[1,1].axhline(25,color='#888888',ls=':',lw=.8);a[1,1].set_xticks(range(5),['0','32','64','192','512']);a[1,1].set(xlabel=r'Prior ambient support $\kappa_0$',ylabel='Queries to four shear stations (%)',ylim=(0,106));a[1,1].legend(fontsize=6.2);panel(a[1,1],'d','Support changes query allocation')
    out_table(z,'Fig5_RF_allocation_seed_means');save(f,'Fig5')

def fig6():
    f,a=init('Fig6',2,2,(7.2,5.7))
    policies=['Full','Binary_empty','Support_only','Fixed_mix','TypiClust_shared']
    labels=['Full gate','Binary','Support-only','Fixed mix','TypiClust']
    ax=a[0,0]
    for j,(stage,lab,color,marker) in enumerate([('results','Component',COLORS[0],'o'),('confirmation','Fresh seeds',COLORS[1],'s')]):
        d=r9(f'gate/{stage}/rf/rows.csv')
        seed=d.groupby(['seed','policy']).test_err_pct.mean().unstack().reindex(columns=policies)
        x=np.arange(5)+(j-.5)*.18
        ax.errorbar(x,seed.mean(),yerr=seed.std(ddof=1),fmt=marker,c=color,label=lab,capsize=2,ms=4,lw=.9)
        for k,policy in enumerate(policies):
            vals=seed[policy].to_numpy()
            ax.scatter(x[k]+np.linspace(-.045,.045,len(vals)),vals,s=6,color=color,alpha=.24,linewidths=0)
        out_table(seed.reset_index(),f'Fig6_rf_{stage}_seed_means')
        out_table(d,f'Fig6_rf_{stage}_all_rows')
    ax.set_xticks(range(5),labels,rotation=28,ha='right');ax.set_ylabel('Test error (%)');ax.grid(axis='y',alpha=.14)
    ax.legend(ncol=2,fontsize=6.2,loc='center left');panel(ax,'a','RF: component and fresh-seed tests')
    d=r9('gate/confirmation/rf/rows.csv');ax=a[0,1]
    for j,(policy,label,color) in enumerate([('Support_only','Support-only',COLORS[2]),('Fixed_mix','Fixed mixture',COLORS[1]),('TypiClust_shared','TypiClust',COLORS[0])]):
        z=d[d.policy.eq(policy)].groupby(['seed','kappa_0']).test_err_pct.mean().unstack()
        ax.errorbar(np.arange(5)+(j-1)*.045,z.mean(),yerr=z.std(ddof=1),fmt='o-',c=color,label=label,capsize=2,ms=3.5,lw=.9)
        out_table(z.reset_index(),f'Fig6_RF_fresh_support_{policy}')
    ax.set_xticks(range(5),['0','32','64','192','512']);ax.set(xlabel=r'Prior ambient support $\kappa_0$',ylabel='Test error (%)');ax.legend(fontsize=6.4);ax.grid(axis='y',alpha=.14);panel(ax,'b','Support-dependent RF performance')
    comparisons=['Full','Binary_empty','Fixed_mix','TypiClust_shared'];ax=a[1,0]
    ax.axvline(0,color='#777777',ls='--',lw=.8)
    d=r9('gate/confirmation/rf/paired_inference.csv').copy()
    d['comparator']=d.contrast.str.split(' vs ').str[1];d=d.set_index('comparator').reindex(comparisons)
    x=d.improvement_pp.to_numpy();lo=d.ci95_low_pp.to_numpy();hi=d.ci95_high_pp.to_numpy()
    ax.errorbar(x,np.arange(4),xerr=np.vstack([x-lo,hi-x]),fmt='o',c=COLORS[2],capsize=3,ms=5,lw=1)
    for i,(v,l,h) in enumerate(zip(x,lo,hi)):
        ax.text(v,i+.21,f'{v:.3f} [{l:.3f}, {h:.3f}]',ha='center',va='top',fontsize=6.3)
    ax.set_yticks(range(4),['Full gate','Binary empty-cell','Fixed mixture','TypiClust']);ax.invert_yaxis();ax.set_ylim(3.5,-.4)
    ax.set(xlabel='Comparator − Support-only error (pp)',xlim=(-.8,5.9));panel(ax,'c','Frozen RF gate: paired 95% intervals')
    out_table(d.reset_index(),'Fig6_rf_fresh_paired_contrasts')
    n=rd('genetics_his7_natural_prior_replay.csv');m=n.pivot_table(index='benchmark',columns='strategy',values='post_update_err_pct').reindex(index=PROTEINS,columns=NAT_METHODS)
    delta=m.iloc[:,:-1].subtract(m['Lambda_Adaptive'],axis=0)
    matrix(a[1,1],delta,PROTEIN_LABELS,['Random','Coverage','CoreSet','Hazard','BADGE'],cmap='RdBu_r',fmt='.1f',zero=True,cbarlabel='Comparator − full-gate error (pp)');a[1,1].tick_params(axis='x',labelrotation=35);panel(a[1,1],'d','Full gate on measured landscapes')
    out_table(m.reset_index(),'Fig6_measured_landscape_absolute_errors');out_table(delta.reset_index(),'Fig6_measured_landscape_error_differences');save(f,'Fig6')

def ed1():
    from derive_v13_geometry_arrival import recipe_audit, RECIPE_GEOMETRY_FIELDS
    f,a=init('ED_Fig1',2,3,(7.2,5.5));n=rd('foundational_waveform_natural_recipes.csv');n['label']=n.recipe.map(dict(zip(RECIPES,RECIPE_LABELS)))
    _,_,pairs,contrasts=recipe_audit(SD)
    specs=[('early_err_w5','a','Recipe early errors','Window-5 error (%)','pp'),
           ('max_2step_jump','b','Recipe largest rises','Largest two-window rise (pp)','pp'),
           ('collapse_dur_10_90','c','Recipe transition duration','10–90% rise (protocol windows)','windows')]
    for ax,(endpoint,letter,title,ylabel,unit) in zip(a[0],specs):
        p=pairs[pairs.endpoint.eq(endpoint)];s=contrasts[contrasts.endpoint.eq(endpoint)].iloc[0]
        for r in p.itertuples():ax.plot([0,1],[r.CE,r.SN_ETF_LS],'o-',color='#929292',alpha=.72,lw=.8,ms=3)
        ax.plot([0,1],[s.CE_mean,s.SN_ETF_LS_mean],'s-',color=COLORS[0],lw=2,ms=5,zorder=5)
        ymax=float(p[['CE','SN_ETF_LS']].to_numpy().max())
        ymin=float(p[['CE','SN_ETF_LS']].to_numpy().min())
        ax.set(xlim=(-.28,1.28),ylim=(max(0,ymin-.15*(ymax-ymin)),ymax+.48*(ymax-ymin)),ylabel=ylabel)
        ax.set_xticks([0,1],['CE','SN+ETF\n+LS']);ax.grid(axis='y',alpha=.15)
        ax.text(.97,.97,f'$\\Delta$ = {s.mean_difference:+.2f} {unit}\n95% CI [{s.ci95_low:+.2f}, {s.ci95_high:+.2f}]',transform=ax.transAxes,ha='right',va='top',fontsize=6.1)
        panel(ax,letter,title)
    d=rd('waveform_2x2_log_variance_decomposition.csv');d['label']=d.regime.map(dict(zip(ARMS,ARM_LABELS)))
    for ax,col,letter,title,ylabel,scale in [(a[1,0],'early_w5_err','d','Factorial early errors','Early-window error (%)',100),(a[1,1],'max_2step_jump','e','Factorial largest rises','Largest two-window rise (pp)',100),(a[1,2],'collapse_dur_10_90','f','Factorial rise duration','10–90% rise (windows)',1)]:
        grouped(ax,d,'label',ARM_LABELS,[col],[''],ylabel,scale,points=True);panel(ax,letter,title)
    out_table(n.drop(columns=list(RECIPE_GEOMETRY_FIELDS)),'ED1_natural_recipe_seed_rows');out_table(pairs,'ED1_recipe_paired_rows');out_table(contrasts,'ED1_recipe_paired_contrasts');out_table(d,'ED1_factorial_seed_rows');save(f,'ED_Fig1')

def ed2():
    f,a=init('ED_Fig2',2,3,(7.2,5.0))
    specs=[('foundational_vision_8cls_resnet_shell.csv','regime','geom_cv','early_err_w5','max_2step_jump','Eight-class spatial model'),('foundational_vision_pixel_cifar10_shell.csv','recipe','geom_cv','early_err_w5','max_2step_jump','CIFAR-10: pixel-space ConvNet'),('foundational_vision_resnet18_cifar10_shell.csv','recipe','cv_d0','early_w5_err','max_2step_jump','CIFAR-10: ResNet-18 features')]
    for j,(name,key,cv,err,jump,title) in enumerate(specs):
        d=rd(name);order=list(d[key].unique());labels=['Diffuse','Broad','Sharp','Collapsed'] if j==0 else ['CE','Focal','LS','BiLip\nSN+LS'];d['label']=d[key].map(dict(zip(order,labels)))
        grouped(a[0,j],d,'label',labels,[cv],[''],'Distance coefficient of variation',points=True);panel(a[0,j],chr(97+j),title)
        grouped(a[1,j],d,'label',labels,[err,jump],['Early error','Two-window rise'],'Error / rise (%)',100);a[1,j].legend(fontsize=6);panel(a[1,j],chr(100+j),'Risk dynamics')
        aggregate(d,[key],[c for c in d if pd.api.types.is_numeric_dtype(d[c]) and c!='seed'],'ED2_'+str(j+1)+'_summary')
    save(f,'ED_Fig2')

def ed3():
    f,a=init('ED_Fig3',2,2,(7.2,5.1));d=rd('foundational_modern_backbones_hysteresis.csv');arch=['ResNet1D','ConvNeXt1D','SwiGLU_ResMLP'];paths=['Elastic','Thermal_Hysteresis']
    for ax,col,letter,title,ylabel in [(a[0,0],'r_end','a','Residual error after reversal','Endpoint error (%)'),(a[0,1],'hyst_area','b','Hysteresis area','Hysteresis area'),(a[1,0],'p_dwell','c','Dwell persistence','Persistence at dwell'),(a[1,1],'p_end','d','Endpoint persistence','Persistence after reversal')]:
        x=np.arange(3)
        for j,p in enumerate(paths):
            vals=[d[(d.arch==ar)&(d.path==p)][col].to_numpy()*(100 if col=='r_end' else 1) for ar in arch];mu=[v.mean() for v in vals];sd=[v.std(ddof=1) for v in vals]
            ax.bar(x+(j-.5)*.3,mu,.26,color=COLORS[j],alpha=.85,label=p.replace('_',' '));ax.errorbar(x+(j-.5)*.3,mu,yerr=sd,fmt='none',ecolor='#333333',capsize=2,elinewidth=.7)
            for i,v in enumerate(vals):ax.scatter(i+(j-.5)*.3+np.linspace(-.04,.04,len(v)),v,s=8,c='#222222',alpha=.5)
        ax.set_xticks(x,['ResNet1D','ConvNeXt1D','SwiGLU MLP']);ax.set_ylabel(ylabel);ax.legend(fontsize=6.5);panel(ax,letter,title)
    aggregate(d,['arch','path'],['r0','r_peak','r_end','hyst_area','p_dwell','p_end','phcm_r'],'ED3_architecture_path_summary');save(f,'ED_Fig3')

def ed4():
    f,placeholder=init('ED_Fig4',2,1,(7.2,5.7))
    top_spec=placeholder[0,0].get_subplotspec();bottom_spec=placeholder[1,0].get_subplotspec()
    for ax in placeholder.flat:ax.remove()
    top=top_spec.subgridspec(1,2);bottom=bottom_spec.subgridspec(1,3)
    axes=[f.add_subplot(top[i]) for i in range(2)]+[f.add_subplot(bottom[i]) for i in range(3)]
    d=rd('stage3_layernorm_2x2_and_k_decodability.csv');prot=list(d.benchmark.unique())
    arms=['NoLN_NoK','NoLN_PlusK','WithLN_NoK','WithLN_PlusK'];labs=['No LN\nNo k','No LN\n+k','LN\nNo k','LN\n+k'];pl=[x.replace('_Capsid','').replace('_Domain','') for x in prot]
    specs=[('dud_fdr_fixed_top250_pct','a','Selected non-functional fraction: top 250','Non-functional (%)','Blues',None,None),
           ('dud_fdr_fixed_top20pct_cov_pct','b','Selected non-functional fraction: top 20%','Non-functional (%)','Blues',None,None),
           ('hidden_norm_k_pearson_r','c','Hidden norm and mutation count','Pearson r','RdBu_r',-.5,.5),
           ('hidden_linear_k_R2_allk','d','All-k linear probe',r'Probe $R^2$','Blues',0,1),
           ('hidden_linear_k_R2_lowk_extrap','e','Low-k fit: mixed-k evaluation',r'Probe $R^2$','Blues_r',-8,0)]
    for ax,(col,letter,title,cbl,cmap,vmin,vmax) in zip(axes,specs):
        m=d.pivot_table(index='benchmark',columns='arm',values=col).reindex(index=prot,columns=arms)
        matrix(ax,m,pl,labs,cmap=cmap,fmt='.1f' if 'dud_' in col else '.2f',vmin=vmin,vmax=vmax,cbarlabel=cbl);panel(ax,letter,title)
        if letter in ['c','d','e']:
            ax.tick_params(axis='both',labelsize=6.2)
            for t in ax.texts:
                if t.get_text()!=letter:t.set_fontsize(6.2)
    aggregate(d,['benchmark','arm'],[c for c in d if pd.api.types.is_numeric_dtype(d[c]) and c not in ['seed']],'ED4_protein_factorial_all_metrics');save(f,'ED_Fig4')

def ed5():
    f,a=init('ED_Fig5',1,3,(7.2,2.7));d=rd('waveform_finite_batch_Nw_scaling.csv')
    for col,lab,c in [('raw_r','Raw',COLORS[1]),('causal_ema_r','Causal EMA',COLORS[0])]:a[0,0].plot(d.N_w,d[col],'o-',c=c,label=lab)
    a[0,0].set(xscale='log',xlabel='Window batch size',ylabel='Correlation with population reference');a[0,0].legend();panel(a[0,0],'a','Finite-batch estimation')
    d=rd('waveform_label_shift_robustness.csv')
    for col,lab,c in [('global_1d_ot_mae','Global OT',COLORS[1]),('shrinkage_stratified_mae','Stratified OT',COLORS[0])]:a[0,1].plot(d.minority_prop*100,d[col],'o-',c=c,label=lab)
    a[0,1].set(xlabel='Minority-class proportion (%)',ylabel='PHCM mean absolute error');a[0,1].legend();panel(a[0,1],'b','Changing class prevalence')
    d=rd('waveform_highK_latency_benchmark.csv')
    for col,lab,c in [('ms_full_unpruned_v4','All strata',COLORS[1]),('ms_top16_v4','Top 16 strata',COLORS[0])]:a[0,2].plot(d.K_classes,d[col],'o-',c=c,label=lab)
    a[0,2].set(xscale='log',yscale='log',xlabel='Number of classes',ylabel='CPU latency (ms / window)');a[0,2].legend();panel(a[0,2],'c','Computational scaling');save(f,'ED_Fig5')

def ed6():
    f,a=init('ED_Fig6',3,2,(7.2,7.1));d=rd('waveform_lambda_c_sensitivity.csv');z=d.groupby(['seed','lambda_c']).err_v4.mean().reset_index();g=z.groupby('lambda_c').err_v4.agg(['mean','std'])
    a[0,0].errorbar(g.index,g['mean']*100,g['std']*100,fmt='o-',c=COLORS[0],capsize=3);a[0,0].set(xlabel=r'Gate scale $\Lambda_{\rm crit}$',ylabel='RF test error (%)');panel(a[0,0],'a','Gate-scale sensitivity at budget 128');out_table(z,'ED6_gate_scale_seed_means')
    policies=['Full','Binary_empty','Support_only','Fixed_mix','TypiClust_shared'];names=['Full','Binary','Support','Fixed','TypiClust']
    for j,(stage,lab,color,marker) in enumerate([('results','Component',COLORS[0],'o'),('confirmation','Fresh seeds',COLORS[1],'s')]):
        h=r9(f'gate/{stage}/his7/rows.csv');seed=h.groupby(['seed','policy']).test_err_pct.mean().unstack().reindex(columns=policies)
        x=np.arange(5)+(j-.5)*.18
        a[0,1].errorbar(x,seed.mean(),yerr=seed.std(ddof=1),fmt=marker,c=color,label=lab,capsize=2,ms=4,lw=.9)
        for k,policy in enumerate(policies):
            vals=seed[policy].to_numpy();a[0,1].scatter(x[k]+np.linspace(-.045,.045,len(vals)),vals,s=5,color=color,alpha=.25,linewidths=0)
        out_table(seed.reset_index(),f'ED6_HIS7_{stage}_error_seed_means');out_table(h,f'ED6_HIS7_{stage}_all_rows')
    a[0,1].set_xticks(range(5),names,rotation=30,ha='right');a[0,1].set_ylabel('Test error (%)');a[0,1].legend(ncol=2,fontsize=6.2);panel(a[0,1],'b','HIS7: matched policy comparisons')
    d=rd('stage3_his7_rotated_isobudget_and_fixed_mix.csv');reg=list(d.regime.unique());rl=['4/5 void','3/5 void','1/5 void','No void\nskewed','No void\nuniform']
    for i,p in enumerate(['Coverage','Hazard','Fixed_50_50_Static_Hybrid','Lambda_Adaptive']):
        z=d[d.policy==p].groupby('regime').void_alloc_frac.agg(['mean','std']).reindex(reg);a[1,0].errorbar(np.arange(5)+(i-1.5)*.08,z['mean']*100,z['std']*100,fmt='o-',label={'Fixed_50_50_Static_Hybrid':'Fixed mix','Lambda_Adaptive':'Adaptive'}.get(p,p),c=COLORS[i],capsize=1.5,lw=1)
    a[1,0].set_xticks(range(5),rl);a[1,0].set_ylabel('Queries to designated void blocks (%)');a[1,0].legend(ncol=2,fontsize=6.2);panel(a[1,0],'c','HIS7: support-dependent allocation')
    d=rd('genetics_his7_natural_prior_replay.csv');m=d.pivot_table(index='benchmark',columns='regime',values='post_update_err_pct',aggfunc='mean')
    adaptive=d[d.strategy=='Lambda_Adaptive'].pivot_table(index='benchmark',columns='regime',values='post_update_err_pct').reindex(PROTEINS)
    best=d.groupby(['benchmark','regime','strategy']).post_update_err_pct.mean().groupby(['benchmark','regime']).min().unstack().reindex(PROTEINS)
    gap=adaptive-best
    matrix(a[1,1],gap,PROTEIN_LABELS,['Severe\nvoid','Moderate\nvoid','Transition','Moderate\nshear','Dense\nshear'],cmap='Reds',fmt='.1f',vmin=0,cbarlabel='Adaptive − best policy (pp)');panel(a[1,1],'d','Measured-landscape cellwise regret');out_table(gap.reset_index(),'ED6_natural_cellwise_regret')
    policies=['Full','Binary_empty','Support_only','Fixed_mix','TypiClust_shared'];names=['Full','Binary','Support','Fixed','TypiClust']
    for j,(stage,label,color) in enumerate([('results','Component',COLORS[0]),('confirmation','Fresh seeds',COLORS[1])]):
        h=r9(f'gate/{stage}/his7/rows.csv');z=h.groupby(['seed','policy']).top80_functional_hits.mean().unstack().reindex(columns=policies)
        a[2,0].errorbar(np.arange(5)+(j-.5)*.14,z.mean(),yerr=z.std(ddof=1),fmt='o-',c=color,capsize=2,label=label,lw=.9)
        out_table(z.reset_index(),f'ED6_HIS7_{stage}_top80')
    a[2,0].set_xticks(range(5),names,rotation=30,ha='right');a[2,0].set_ylabel('Functional hits (top 80)');a[2,0].legend(fontsize=6.3);panel(a[2,0],'e','Functional enrichment is a separate endpoint')
    h=r9('gate/confirmation/rf/rows.csv')
    for i,(policy,label) in enumerate([('Full','Full gate'),('Support_only','Support-only'),('Binary_empty','Binary')]):
        z=h[h.policy.eq(policy)].groupby(['seed','kappa_0']).g_shear.mean().unstack();g=z.mean();sd=z.std(ddof=1)
        a[2,1].errorbar(np.arange(5),g,yerr=sd,fmt='o-',c=COLORS[i],label=label,capsize=2,lw=.9)
    a[2,1].set_xticks(range(5),['0','32','64','192','512']);a[2,1].set(xlabel=r'Prior ambient support $\kappa_0$',ylabel=r'Boundary weight $g$',ylim=(-.04,1.05));a[2,1].legend(fontsize=6.3);panel(a[2,1],'f','Support and heterogeneity set distinct weights')
    save(f,'ED_Fig6')

# Tables and captions are generated below; original CSV field names remain unchanged.
def esc(s):
    return str(s).replace('\\','\\textbackslash{}').replace('&','\\&').replace('%','\\%').replace('_','\\_').replace('#','\\#')
def pm(mu,sd,d=2):return f'{mu:.{d}f} $\\pm$ {sd:.{d}f}'
def tex_table(headers,rows,align=None):
    align=align or ('l'+'r'*(len(headers)-1))
    lines=['\\begin{tabular}{'+align+'}','\\toprule',' & '.join(headers)+r' \\',r'\midrule']
    lines += [' & '.join(str(x) for x in r)+r' \\' for r in rows]
    lines += [r'\bottomrule',r'\end{tabular}']
    return '\n'.join(lines)+'\n'

def edtables_and_macros():
    global CURRENT
    from derive_v13_geometry_arrival import arrival_schedule_summary, arrival_summaries
    macros={}
    CURRENT='ED_Table1';d=arrival_data();rows=[]
    names=['Fast all','Medium all','Slow all','AWGN-heavy','Phase wrapping','PA-heavy']
    for (s,z),name in zip(d.groupby('sched',sort=False),names):
        rows.append([name,f'{z.crossed_within_horizon.sum()}/5',str(int(z.right_censored.sum())),pm(z.t_pred_capped.mean(),z.t_pred_capped.std()),pm(z.t_obs_capped.mean(),z.t_obs_capped.std()),f'{z.abs_capped_arrival_error.mean():.3f}',f'{z.trusted.sum()}/5'])
    summaries=arrival_summaries(d)
    for (_,r),prefix in zip(summaries.iterrows(),['All','Gate','Crossed','GateCrossed']):
        macros['defIto'+prefix+'Rsq']=f'{r.zero_fit_r2:.4f}';macros['defIto'+prefix+'MAE']=f'{r.mae:.3f}'
        macros['defIto'+prefix+'N']=str(int(r.n_model_schedule_evaluations));macros['defIto'+prefix+'CensoredN']=str(int(r.n_right_censored))
    out_table(arrival_schedule_summary(d),'ED_Table1_schedule_arrival');out_table(summaries,'ED_Table1_overall_arrival')
    t=tex_table(['Schedule','Crossed / $n$','Censored',r'$\widehat T_{24}$',r'$T_{24}$','MAE','Flag pass'],rows)
    t+='\n\\medskip\n'+tex_table(['Evaluation set','$n$','Censored','MAE','Zero-fit $R^2$','Pearson $r$'],[[r['set'],r['n_model_schedule_evaluations'],r['n_right_censored'],f"{r['mae']:.3f}",f"{r['zero_fit_r2']:.4f}",f"{r['pearson_r']:.4f}"] for r in summaries.to_dict('records')])
    t+='\n\\par\\smallskip\\footnotesize Both arrival endpoints use the 24-window cap. PA-heavy seed 2404 never reaches 25\\% error (maximum 42/180); its uncapped arrival is right censored. Crossing-only rows are sensitivity analyses. The same five trained models recur across six schedules.\n'
    (TEX/'ED_Table1.tex').write_text(t, encoding='utf-8', newline='\n')
    CURRENT='ED_Table2';d=rd('v7_diagnostics/warning_nested_channel_summary.csv',True);reg=rd('cure_or_seed_level_results.csv',True);path=rd('cure_or_path_level_results.csv',True);lead=(path.loc[path.timely,'event']-path.loc[path.timely,'hybrid25_alarm']).median();rows=[['Original registered readout',f'{reg.timely.sum()}/{reg.cliffs.sum()}',f'{reg.false.sum()}/{reg.noncliffs.sum()}',f'{lead:g}']];out_table(reg,'ED_Table2_original_registered_seed_results')
    for _,r in d.iterrows():rows.append([esc(r['method']),f"{r.conf_timely}/{r.conf_cliffs}",f"{r.conf_false}/{r.conf_controls}",f'{r.conf_median_lead:g}'])
    out_table(d,'ED_Table2_original_nested_warning');t='\\textbf{a. Identity-anchored nested reanalysis}\\par\\smallskip\n'+tex_table(['Readout','Timely / cliffs','FA / controls','Median lead'],rows)
    d=rd('stage2_cure_or_reproducible_ablation_and_sota.csv');rows=[]
    names=['Single-scalar OT-PHCM','Scale-normalized Q10','Raw Q10','ATC adaptation','DoC adaptation','e-process adaptation','Proxy-loss adaptation','L1: static state','L2: mean dynamics','L3: lower-tail quantiles','L4: OT-PHCM','Four-channel tail','Four-channel OT','ATC three-lag adaptation','DoC three-lag adaptation']
    for (_,r),name in zip(d.iterrows(),names):rows.append([name,int(r.n_channels),r.cal_fa,f'{r.conf_hits}/72',f'{r.conf_fa}/78',f'{r.conf_youden_J:.3f}',f'{r.conf_median_lead:g}'])
    d=d.copy();d['display_name']=names;out_table(d,'ED_Table2_archived_summary_warning')
    t+='\n\\medskip\n\\textbf{b. Monitors reconstructed from quantiles and class means}\\par\\smallskip\n'+tex_table(['Monitor','Inputs','Cal. FA','Timely','Conf. FA','$J$','Lead'],rows)
    (TEX/'ED_Table2.tex').write_text(t, encoding='utf-8', newline='\n')
    CURRENT='ED_Table3';d=rd('stage2_pre_outcome_regime_master_summary.csv');d=d[d.split_role.isin(['Development','Blind_Holdout'])].copy();d['short_environment']=d.environment.map(ENV_LABELS);d['display_outcome_zone']=d.symmetric_outcome_zone.replace({'PRACTICALLY_EQUIVALENT':'within preset difference band'})
    out_table(d,'ED_Table3_development_and_holdout');parts=[]
    for role,title in [('Development','a. Development environments'),('Blind_Holdout','b. Frozen holdout environments')]:
        rows=[]
        for _,r in d[d.split_role==role].iterrows():rows.append([esc(r.short_environment),f'{int(r.n_event)}/{int(r.n_control)}; {int(r.n_valid)}/5',f'{r.pre_composite_idx:.2f}',f'{r.phcm_1scalar_J:.2f}',f'{r.q10drop_1scalar_J:.2f}',f'{r.cstrat_scalenorm_q15_J:.2f}',f'{r.delta_J_phcm_minus_q10:+.2f}',f'[{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}]'])
        parts += ['\\textbf{'+title+'}\\par\\smallskip',tex_table(['Environment','Events/controls; valid seeds','$\\Gamma$','$J_{\\rm OT}$','$J_{\\rm Q10}$','$J_{\\rm CQ15}$','$\\Delta J$','95\\% interval'],rows)]
    (TEX/'ED_Table3.tex').write_text('\n\\medskip\n'.join(parts), encoding='utf-8', newline='\n')
    CURRENT='ED_Table4';d=rd('waveform_phase_diagram_2d_rows.csv');seed=d.groupby('seed')[RF_METHODS].mean()*100;cells=d.groupby(['kappa_0','budget'])[RF_METHODS].mean()*100;regret=cells.subtract(cells.min(axis=1),axis=0).max();rows=[];rec=[]
    for m,name in zip(RF_METHODS,RF_NAMES):
        rows.append([name,pm(seed[m].mean(),seed[m].std(),3),f'{regret[m]:.3f}']);rec.append({'method':m,'display_name':name,'n_seeds':5,'n_cells_per_seed':20,'mean_error_pct':seed[m].mean(),'seed_mean_sd':seed[m].std(),'max_cell_regret_pp':regret[m]})
        macros['vSixRF'+{'adap_v4_submodular':'Adaptive','fixed_50_50_static_hybrid':'Fixed','coreset':'CoreSet'}.get(m,name.replace(' ',''))+'Mean']=f'{seed[m].mean():.3f}'
    out_table(pd.DataFrame(rec),'ED_Table4_RF_policies');parts=['\\textbf{a. RF: five seed means over 20 support--budget cells}\\par\\smallskip',tex_table(['Policy','Mean test error (\\%)','Max. cell regret (pp)'],rows)]
    d=rd('stage3_his7_rotated_isobudget_and_fixed_mix.csv');s=d.groupby(['seed','policy'])[['test_err_pct','top80_functional_hits']].mean();c=d.groupby(['regime','policy']).test_err_pct.mean().unstack().reindex(columns=POLICIES);regret=c.subtract(c.min(axis=1),axis=0).max();rows=[];rec=[]
    for p,name in zip(POLICIES,POLICY_NAMES):
        z=s.xs(p,level='policy');rows.append([name,pm(z.test_err_pct.mean(),z.test_err_pct.std()),pm(z.top80_functional_hits.mean(),z.top80_functional_hits.std()),f'{regret[p]:.2f}']);rec.append({'policy':p,'n_seeds':10,'n_regimes_per_seed':5,'error_pct_mean':z.test_err_pct.mean(),'error_pct_seed_sd':z.test_err_pct.std(),'top80_hits_mean':z.top80_functional_hits.mean(),'top80_hits_seed_sd':z.top80_functional_hits.std(),'max_regime_regret_pp':regret[p]})
    out_table(pd.DataFrame(rec),'ED_Table4_HIS7_policies');parts+=['\\textbf{b. HIS7: ten seed means over five rotated regimes}\\par\\smallskip',tex_table(['Policy','Test error (\\%)','Top-80 functional hits','Max. regret (pp)'],rows)]
    d=rd('genetics_his7_natural_prior_replay.csv');s=d.groupby(['benchmark','seed','strategy'])[['post_update_err_pct','top80_prioritized_hits']].mean().reset_index();out_table(s,'ED_Table4_natural_seed_means')
    for col,title in [('post_update_err_pct','c. Measured-landscape replay: mean test error (\\%)'),('top80_prioritized_hits','d. Measured-landscape replay: mean functional hits among top 80')]:
        m=s.pivot_table(index='benchmark',columns='strategy',values=col).reindex(index=PROTEINS,columns=NAT_METHODS);rows=[[name]+[f'{v:.2f}' for v in m.loc[p]] for p,name in zip(PROTEINS,PROTEIN_LABELS)]
        parts+=['\\textbf{'+title+'}\\par\\smallskip',tex_table(['Landscape','Random','Coverage','CoreSet','Hazard','BADGE','Adaptive'],rows)]
    (TEX/'ED_Table4.tex').write_text('\n\\medskip\n'.join(parts), encoding='utf-8', newline='\n')
    CURRENT='Main_numeric_macros';ASSETS.setdefault(CURRENT,set()).update(['data/v5/physical_rf_local_moment_arrival.csv','data/v5/waveform_phase_diagram_2d_rows.csv']);d=rd('foundational_waveform_natural_recipes.csv');g=d.groupby('recipe').mean(numeric_only=True)
    for r,tag in [(RECIPES[1],'CE'),(RECIPES[4],'SN')]:
        for col,label,scale,dp in [('early_err_w5','Early',100,3),('max_2step_jump','Jump',100,3),('calm_windows','Calm',1,1),('collapse_dur_10_90','Collapse',1,3)]:macros['vSixRecipe'+tag+label]=f'{g.loc[r,col]*scale:.{dp}f}'
    d=rd('stage2_rf_eulerian_forecast.csv');r=d[d.regime=='Subpopulation_Shear'].pivot(index='seed',columns='model',values='rmse');macros['vSixRFShearLFourLThreeP']=f"{stats.ttest_rel(r['L4_Canonical_OT_PHCM'],r['L3_LowerTail_Quantiles']).pvalue:.4f}"
    for model,tag in [('L2_Mean_Dynamics','LTwo'),('L3_LowerTail_Quantiles','LThree'),('L4_Canonical_OT_PHCM','LFour')]:macros['defRFShear'+tag+'RMSE']=f'{r[model].mean():.4f}'
    gain=rd('training_gain_decomposition.csv',True).set_index('regime');b=gain.loc['random_broad','terminal_gain'];t=gain.loc['cliff_aware','terminal_gain']
    for tag,v in [('BroadGain',100*b),('TargetGain',100*t),('TargetIncrement',100*(t-b)),('BroadShare',100*b/t)]:macros['vSixOriginal'+tag]=f'{v:.3f}'
    (OUTPUT/'generated_macros.tex').write_text('% Generated from named source CSVs by scripts/rebuild_figures.py\n'+'\n'.join('\\providecommand{\\'+k+'}{'+v+'}' for k,v in sorted(macros.items()))+'\n', encoding='utf-8', newline='\n')
    out_table(pd.DataFrame([{'macro':k,'value':v} for k,v in sorted(macros.items())]),'numeric_macros')

def manifests():
    source=json.loads((SD/'manifest_sources.json').read_text(encoding='utf-8'));maps=[]
    for file in sorted((OUTPUT/'data/v7').glob('*')):
        ASSETS.setdefault('V7_existing_result_analyses',set()).add(str(file.relative_to(OUTPUT)))
    ASSETS['V7_existing_result_analyses'].update(['data/v5/stage2_blind_holdout_confirmation.csv','data/v5/physical_rf_local_moment_arrival.csv'])
    for asset,paths in ASSETS.items():
        for p in sorted(paths):maps.append({'asset':asset,'source_path':p,'sha256':hashlib.sha256(((OUTPUT if p.startswith(('data/v7/','data/v13/monitor/')) else SD)/p).read_bytes()).hexdigest()})
    pd.DataFrame(maps).to_csv(OUTPUT/'manifest.csv',index=False, lineterminator='\n')
    content={'format_version':'1.2','source_archive_manifest':'manifest_sources.json','dataset_metadata':{'RF_selection':{'n_stations':16,'n_classes':4,'n_candidates_per_station_class':35,'n_candidates':2240,'n_test_per_station_class':30,'n_test':1920,'n_seed_cell_rows':100,'n_seeds':5,'n_factorial_cells_per_seed':20}},'asset_source_map':maps,'derived_tables':DERIVED,'inference_note':'A plotted seed is the replication unit stated in its caption. Repeated paths, schedules and factorial cells are not independent trained models. No new whole-manuscript BH family is claimed.'}
    (OUTPUT/'manifest.json').write_text(json.dumps(content,indent=2)+'\n', encoding='utf-8', newline='\n')
    print('Rebuilt 12 figures, 4 Extended Data tables, numeric macros, and source mappings.')

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT,
                        help='Generated figures, summaries and replay analyses.')
    args = parser.parse_args(argv)
    configure_output(args.output_dir)
    from derive_v13_geometry_arrival import build as build_geometry_arrival_audit
    build_geometry_arrival_audit(OUTPUT/'data/v13',SD)
    ASSETS.setdefault('V13_geometry_arrival_audit',set()).update([
        'data/v5/foundational_waveform_natural_recipes.csv','data/v5/physical_rf_local_moment_arrival.csv',
        'data/v13/review_inputs/review_pa.csv','data/v13/review_inputs/provenance.json'])
    from replay_frozen_gamma import build as replay_frozen_gamma
    from derive_v13_warning import derive as derive_warning
    derive_warning(OUTPUT/'data/v13/warning',SD)
    import sys
    sys.path.insert(0,str(ROOT))
    from experiments.v9._impl.compare_all_monitors import build as build_monitor_comparison
    build_monitor_comparison(SD,OUTPUT/'data/v13/monitor')
    replay_frozen_gamma(OUTPUT)
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, ed1, ed2, ed3, ed4, ed5, ed6):
        fn()
    edtables_and_macros()
    manifests()

if __name__ == '__main__':
    main()
