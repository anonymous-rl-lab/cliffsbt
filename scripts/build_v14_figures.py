#!/usr/bin/env python3
"""Geometry and update-value displays from declared complete numerical inputs.

The bounded-distance reference is analytic, not a trained-model experiment.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import build_v10_figures_and_tables as support

ROOT=Path(__file__).resolve().parents[1]
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']

def panel(ax, letter, title):
    ax.set_title(title,loc='left',fontsize=8.1,pad=9)
    ax.text(-.14,1.06,letter,transform=ax.transAxes,fontsize=11,weight='bold',va='bottom')

def table(df,out,name):
    df.to_csv(out/'tables'/f'{name}.csv',index=False,float_format='%.10g',lineterminator='\n')

def grouped(ax,d,key,order,cols,labels,ylabel,scale=1):
    x=np.arange(len(order)); w=.72/len(cols)
    for j,(col,label) in enumerate(zip(cols,labels)):
        z=[d.loc[d[key]==k,col].to_numpy()*scale for k in order]
        means=[np.mean(a) for a in z]; sds=[np.std(a,ddof=1) for a in z]
        xx=x+(j-(len(cols)-1)/2)*w
        ax.bar(xx,means,.88*w,color=COLORS[j],alpha=.86,label=label)
        ax.errorbar(xx,means,yerr=sds,fmt='none',color='#333333',capsize=2,elinewidth=.7)
    ax.set_xticks(x); ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)

def build_fig1(out, postprocess=None, panel_order=None):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,
        'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.5,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    f,a=plt.subplots(4 if postprocess is not None else 3,2,figsize=(7.2,9.05 if postprocess is not None else 7.25),layout='constrained')
    if panel_order is not None:
        # The drawing code addresses panels by their original slot.
        # Point each slot at its assigned position in the manuscript.
        if sorted(panel_order) != list(range(a.size)):
            raise ValueError("The panel order must use each subplot exactly once.")
        a = a.ravel()[panel_order].reshape(a.shape)
    f.set_constrained_layout_pads(w_pad=.06,h_pad=.07,hspace=.10,wspace=.06)
    ax=a[0,0]; t=np.linspace(0,2,401); rows=[]
    for mu,s,c,label in [(1.,.4,COLORS[0],'Reference'),(1.35,.4,COLORS[1],'Later centre'),(1.,.15,COLORS[2],'Narrower distances')]:
        risk=stats.beta.cdf(((t-mu)/s+1)/2,2,2)
        ax.plot(t,100*risk,color=c,lw=1.7,label=label)
        rows.extend(dict(time=tt,risk=rr,median_distance=mu,distance_half_width=s,speed=1.,role='analytic_reference_not_empirical') for tt,rr in zip(t,risk))
    ax.set(xlabel='Physical coordinate (common speed)',ylabel='Crossing risk (%)',xlim=(.35,1.85),ylim=(-2,102))
    ax.legend(loc='upper left'); panel(ax,'a','Arrival and sharpness: reference model')
    table(pd.DataFrame(rows),out,'Fig1_reference_transport')
    d=pd.read_csv(ROOT/'data/v5/foundational_vision_resnet18_cifar10_shell.csv'); ax=a[0,1]
    for j,(key,label) in enumerate(zip(sorted(d.recipe.unique()),['CE','Focal','LS','SN + LS'])):
        z=d[d.recipe==key]
        ax.scatter(z.cv_d0,100*z.max_2step_jump,s=14,color=COLORS[j],alpha=.45)
        ax.errorbar(z.cv_d0.mean(),100*z.max_2step_jump.mean(),xerr=z.cv_d0.std(ddof=1),yerr=100*z.max_2step_jump.std(ddof=1),fmt='o',color=COLORS[j],capsize=2,ms=4,label=label)
    ax.set(xlabel='Boundary-distance coefficient of variation',ylabel='Largest two-window rise (pp)')
    ax.legend(loc='upper right',fontsize=6.2); ax.grid(alpha=.15); panel(ax,'b','CIFAR-10: joint geometry and risk')
    table(d,out,'Fig1_visual_joint_seed_rows')
    d=pd.read_csv(ROOT/'data/v5/waveform_2x2_log_variance_decomposition.csv'); order=sorted(d.regime.unique()); names=['LN\nCE','LN\nLS','SN\nCE','SN\nLS']
    ax=a[1,0]
    grouped(ax,d,'regime',order,['var_log_m','var_log_jac','neg2_cov_log_m_jac','var_log_dB'],['Margin','Gradient','−2 covariance','Distance'],'Log-scale variance')
    ax.set_xticklabels(names); ax.legend(ncol=1,loc='upper right',fontsize=6); panel(ax,'c','RF: initial distance decomposition')
    ax=a[1,1]
    for j,key in enumerate(order):
        z=d[d.regime==key]
        ax.scatter(z.var_log_dB,100*z.max_2step_jump,s=13,alpha=.5,color=COLORS[j])
        ax.errorbar(z.var_log_dB.mean(),100*z.max_2step_jump.mean(),xerr=z.var_log_dB.std(ddof=1),yerr=100*z.max_2step_jump.std(ddof=1),fmt='s',ms=4,capsize=2,color=COLORS[j],label=names[j].replace('\n',' '))
    ax.set(xlabel='Variance of log boundary distance',ylabel='Largest two-window rise (pp)')
    ax.legend(loc='upper left',ncol=2,fontsize=6); ax.grid(alpha=.15); panel(ax,'d','RF: the imposed physical trajectory')
    table(d,out,'Fig1_factorial_joint_seed_rows')
    d=pd.read_csv(ROOT/'data/v5/foundational_waveform_natural_recipes.csv'); order=sorted(d.recipe.unique()); names=['Focal','CE','LS','SN+LS','SN+cos\n+LS']
    ax=a[2,0]
    grouped(ax,d,'recipe',order,['early_err_w5','max_2step_jump'],['Early error','Largest two-window rise'],'Early error (%) / rise (pp)',100)
    ax.set_xticklabels(names); ax.set_ylim(0,50); ax.legend(loc='upper left',fontsize=6.3); panel(ax,'e','RF recipes: early accuracy and sharpness')
    ax=a[2,1]
    grouped(ax,d,'recipe',order,['calm_windows','collapse_dur_10_90'],['Calm interval','10–90% rise duration'],'Evaluation windows')
    ax.set_xticklabels(names); ax.set_ylim(0,12); ax.legend(loc='upper left',fontsize=6.3); panel(ax,'f','RF recipes: timing and transition width')
    if postprocess is not None: postprocess(f,a)
    for ext in ['pdf','png']: f.savefig(out/'figures'/f'Fig1.{ext}',dpi=260 if ext=='png' else None,bbox_inches='tight')
    plt.close(f)

def update_value_panel(ax,d):
    ax.clear()
    for n0,x0 in [(300,0.),(500,1.7)]:
        z=d[d.n_total_initial==n0]; b=z[z.policy=='Global_Count_CellUnif'].iloc[0]
        ax.errorbar(x0,b.baseline_mean_pct,yerr=stats.t.ppf(.975,9)*b.baseline_sd_pct/np.sqrt(10),fmt='o',color='#555555',capsize=2.2,ms=4,label='Before query' if n0==300 else None)
        for policy,c,off,label in [('Global_Count_CellUnif',COLORS[1],-.035,'After: total-count'),('Local_Support_Oracle',COLORS[2],.035,'After: local support')]:
            r=z[z.policy==policy].iloc[0]; x=x0+.75+off
            ax.plot([x0,x],[b.baseline_mean_pct,r.after_mean_pct],color=c,lw=1.6)
            ax.errorbar(x,r.after_mean_pct,yerr=stats.t.ppf(.975,9)*r.after_sd_pct/np.sqrt(10),fmt='s',color=c,capsize=2.2,ms=4,label=label if n0==300 else None)
        ax.text(x0+.34,25.3,f'{n0} initial labels',ha='center',fontsize=6.8)
    ax.set_xticks([0,.75,1.7,2.45],['Before','+48 labels','Before','+48 labels'])
    ax.set(xlim=(-.3,2.8),ylim=(16.3,26.2),ylabel='HIS7 test error (%)'); ax.grid(axis='y',alpha=.16)
    ax.legend(loc='lower left',fontsize=5.8,bbox_to_anchor=(0,.015),framealpha=.95)
    support.panel_tag(ax,'b','HIS7: value of the next acquired batch')

def build_fig6(out):
    d=pd.read_csv(out/'data/v13/support/his7_two_empty_net_gain_summary.csv')
    def revise(fig,axes):
        update_value_panel(axes[0,1],d)
        path=out/'data/v14/his7_factorial/policy_summary.csv'
        if path.is_file():
            summary=pd.read_csv(path); ax=axes[2,1]
            if ax.images and ax.images[0].colorbar is not None: ax.images[0].colorbar.remove()
            ax.clear()
            for i,n0 in enumerate([300,500]):
                s=summary[summary.n_total_initial==n0].set_index('policy').loc[['G_U','L_U','G_A','L_A']]
                x=np.arange(4)+(i-.5)*.13
                ax.errorbar(x,s.after_mean_pct,yerr=np.vstack([s.after_mean_pct-s.after_ci95_low,s.after_ci95_high-s.after_mean_pct]),fmt='o-' if i==0 else 's--',color=COLORS[i],capsize=2,ms=3.5,label=f'{n0} initial labels',lw=1.1)
            ax.set_xticks(range(4),['Count /\nuniform','Local /\nuniform','Count /\nactual','Local /\nactual'],fontsize=5.5)
            ax.set_ylabel('HIS7 test error (%)',fontsize=7); ax.set_xlabel('Gate / occupancy prior',fontsize=6.3)
            ax.grid(axis='y',alpha=.15); ax.legend(loc='upper right',fontsize=5.9)
            support.panel_tag(ax,'f','HIS7: gate and occupancy effects')
            table(summary,out,'Fig6_his7_gate_occupancy_summary')
    support.build_fig6(out/'figures',out/'data/v11',postprocess=revise)
    table(d,out,'Fig6_his7_before_after_summary')

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',type=Path,required=True); a=p.parse_args(argv)
    out=a.output_dir.resolve()
    for d in ['figures','tables']: (out/d).mkdir(parents=True,exist_ok=True)
    build_fig1(out); build_fig6(out)
    sources={'Fig1':['data/v5/foundational_vision_resnet18_cifar10_shell.csv','data/v5/waveform_2x2_log_variance_decomposition.csv','data/v5/foundational_waveform_natural_recipes.csv'],
             'Fig6':['data/v13/support/his7_two_empty_net_gain_summary.csv','data/v14/his7_factorial/policy_summary.csv']}
    (out/'tables/v14_figure_provenance.json').write_text(json.dumps(sources,indent=2)+'\n')
    print('Built geometry and support-update publication figures.')

if __name__=='__main__': main()
