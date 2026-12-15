"""Additional controlled comparisons and complete cohort accounting."""
from pathlib import Path
import numpy as np
import pandas as pd

POLICIES=['Full','Binary_empty','Support_only','Fixed_mix','TypiClust_shared']
NAMES={'Full':'Full gate','Binary_empty':'Binary empty-cell','Support_only':'Support-only gate',
       'Fixed_mix':'Fixed mixture','TypiClust_shared':'TypiClust, shared representation'}

def add_v9_tables(sd, tabs, table, table_info, sources):
    sd,tabs=Path(sd),Path(tabs)
    monitor_dir=tabs.parents[2]/'data/v13/monitor'
    if not (monitor_dir/'monitor_scope_summary.csv').is_file():
        import sys
        sys.path.insert(0,str(sd))
        from experiments.v9._impl.compare_all_monitors import build as build_monitor_comparison
        build_monitor_comparison(sd,monitor_dir)
    def read(rel):
        version='v13' if rel.startswith('monitor/') else 'v9'
        sources.add((version,rel))
        return pd.read_csv(monitor_dir/Path(rel).name) if version=='v13' else pd.read_csv(sd/'data'/version/rel)
    def pval(p):
        if p<.001:
            e=int(np.floor(np.log10(p))) if p>0 else -16
            return '$'+f'{p/10**e:.2f}'+r'\times10^{'+str(e)+'}$' if p>0 else '$<10^{-16}$'
        return f'{p:.4f}'
    text=r'''
\subsection{Complete monitor comparisons and controlled acquisition tests}
The complete-coverage monitor comparison keeps all eight fixed methods evaluated on every held-out environment. Partial-coverage methods are compared with the frozen diagnostic only on their own observed subset. Deployment-label budgets are retained. Table~\ref{tab:monitor_complete} reports both scopes and representative within-environment contrasts.
'''
    key='monitor_complete'
    pieces=[]
    for file in ['monitor_complete_comparisons.tex','monitor_partial_comparisons.tex','monitor_mechanism_comparisons.tex']:
        pieces.append((monitor_dir/file).read_text(encoding='utf-8').replace('tab:s36','tab:'+key))
    (tabs/(key+'.tex')).write_text('\n'.join(pieces), encoding='utf-8', newline='\n')
    table_info.append((key,'Complete-coverage and matched-subset fixed-monitor comparisons.'))
    for file in ['monitor_all_seed_records.csv','monitor_scope_summary.csv','monitor_complete_family_contrasts.csv']:
        read('monitor/'+file)
    text+='\\input{sections/tables/'+key+'.tex}\n'
    text+=r'''
For acquisition, the component experiment compares five policies on matched instances. After inspecting this experiment, the support-only gate was frozen as the sole simplified candidate for a second, disjoint seed set. All conditions and all four contrasts against the selected primary policy are retained. The component set uses Full as its primary policy; the fresh-seed set uses Support-only. No parameter is retuned between the two sets. Each dataset and set defines a separate four-comparison BH family. Within a seed, all support conditions and budgets are averaged before inference. These sets resample training and selection within the same benchmarks; they do not add independent protein assays. The broader baseline panels in Tables~25--35 and this component study are separate matched experiments; each contrast uses policies evaluated within the same experiment.
'''
    rows=[]
    for task in ['rf','his7']:
        for stage,label in [('gate/results','Component'),('gate/confirmation','Fresh seeds')]:
            d=read(f'{stage}/{task}/policy_summary.csv').set_index('policy')
            for policy in POLICIES:
                r=d.loc[policy]
                rows.append([task.upper(),label,NAMES[policy],str(int(r.n_seeds)),
                             f'${r.mean_error_pct:.3f}\\pm {r.seed_sd_pct:.3f}$'])
    text+=table('gate_means',r'Matched acquisition means in both seed sets. Errors are percentages; uncertainty is the sample standard deviation of within-seed averages. RF has 20 support--budget conditions per seed and HIS7 has five rotated support conditions. TypiClust uses the same acquisition representation as the other policies.',
                ['Task','Seed set','Policy','Seeds',r'Test error (\%)'],rows,
                cols='p{12mm}p{23mm}p{67mm}rp{28mm}',size='footnotesize',long=True)
    rows=[]
    for task in ['rf','his7']:
        for stage,label in [('gate/results','Component'),('gate/confirmation','Fresh seeds')]:
            d=read(f'{stage}/{task}/paired_inference.csv')
            for _,r in d.iterrows():
                a,b=r.contrast.split(' vs ')
                comp=f'{NAMES[a]} vs {NAMES[b]}'
                rows.append([task.upper()+' / '+label,comp,
                    f'{r.improvement_pp:+.3f} [{r.ci95_low_pp:+.3f}, {r.ci95_high_pp:+.3f}]',
                    pval(r.nominal_p),pval(r.BH_q)])
    text+=table('gate_inference',r'Complete paired acquisition contrasts. Improvement is comparator error minus primary-policy error, in percentage points; a positive value favours the policy named first. Intervals are two-sided 95\% Student intervals over five RF or ten HIS7 seed differences. All four tests in each task--seed-set family enter BH adjustment.',
                ['Task / set','Contrast',r'Improvement [95\% interval]','Nominal $p$','BH $q$'],rows,
                cols='p{24mm}p{52mm}p{47mm}rr',size='footnotesize',long=True)
    cond=read('gate/summary/gate_condition_vs_fixed.csv')
    conditions={'Iso300_4of5_Void_Rotated':'4/5 empty','Iso300_3of5_Void_Rotated':'3/5 empty',
                'Iso300_1of5_Void_Rotated':'1/5 empty','Iso300_0Void_Skewed_Rotated':'No empty, skewed',
                'Iso300_0Void_Uniform':'No empty, uniform'}
    rows=[]
    for _,r in cond.iterrows():
        raw=r.to_dict()
        # Explicit schema is validated against the experiment's deterministic summary.
        condition=str(raw['condition'])
        rows.append([str(raw['dataset']),{'first_batch':'Component','new_seed_confirmation':'Fresh seeds','confirmation':'Fresh seeds'}[str(raw['stage'])],
            conditions.get(condition,condition),NAMES[raw['policy']],
            f"{raw['improvement_pp']:+.3f} [{raw['descriptive_ci95_low_pp']:+.3f}, {raw['descriptive_ci95_high_pp']:+.3f}]"])
    text+=table('gate_conditions',r'Complete support-stratified contrasts against the fixed mixture. Positive differences favour the named adaptive policy. RF budgets are averaged within each seed and support level; HIS7 uses its fixed 48-query budget. Intervals are descriptive paired 95\% Student intervals within the displayed condition, without a separate multiplicity claim. The two seed sets remain separate, including the HIS7 four-empty-segment reversal.',
                ['Task','Seed set','Support condition','Policy',r'Improvement [95\% interval]'],rows,
                cols='p{12mm}p{22mm}p{34mm}p{34mm}p{45mm}',size='footnotesize',long=True)
    text+=r'''
\subsection{Protein sample and screening denominators}
Table~\ref{tab:protein_counts} gives the exact retained and split counts for the four-protein representation experiment. The split-index files identify each sequence and each seed. Top-20\% denotes a fixed ranking budget; the probability-threshold selection at $\widehat p\ge0.8$ is a different endpoint and has its own per-model denominator in Source Data.
'''
    d=read('protein_counts/protein_sample_counts.csv')
    names={'avGFP':'avGFP','AAV2_Capsid':'AAV2','GB1_Domain':'GB1','cgreGFP':'cgreGFP'}
    rows=[]
    for _,r in d.iterrows():
        rows.append([names[r.benchmark]]+[f'{int(r[c]):,}' for c in ['n_raw','n_retained','n_train','n_validation','n_high']]+
                    [f'{100*r.functional_fraction_high:.2f}',f'{int(r.top20pct_budget):,}'])
    text+=table('protein_counts',r'Actual sequence counts after the specified filters and GB1 high-order cap. Training and validation use $k\le2$; higher-order evaluation uses retained $3\le k\le7$ variants. Counts are constant across the five split seeds, while the split identities and label counts are supplied separately. Higher-order functional percentage uses the measured binary assay label.',
                ['Protein','Raw','Retained','Train','Val.','Higher-order',r'Functional (\%)',r'Top-20\%'],rows,
                cols='lrrrrrrr',size='footnotesize')
    den=read('transfer/transfer_task_denominators.csv')
    meta=read('transfer/transfer_cohort_metadata.csv')
    assert len(meta)==575 and not meta.empty_selection_fallback.any()
    tasks=[('avGFP_Pure_NHalf_to_Pure_CHalf_Natural',r'avGFP N$\to$C, natural'),
           ('avGFP_Pure_NHalf_to_Pure_CHalf_PocketShear',r'avGFP N$\to$C, pocket'),
           ('FrozenReadout_avGFP_to_AAV2_All45',r'avGFP$\to$AAV2, current $k=4$--5'),
           ('FrozenReadout_avGFP_to_AAV2_Fixed_k4',r'avGFP$\to$AAV2, current $k=4$')]
    rows=[]
    for task,label in tasks:
        src=den[(den.task==task)&(den.role=='source')]
        dst=den[(den.task==task)&(den.role=='target')]
        assert src.n_cohorts.nunique()==dst.n_cohorts.nunique()==1
        rows.append([label,str(int(src.n_cohorts.iloc[0])),str(int(dst.n_cohorts.iloc[0])),
                     str(int(dst.minimum_selected_per_cohort.min())),str(int(dst.maximum_selected_per_cohort.max())),
                     str(int(dst.empty_selection_fallbacks.sum()))])
    text+=table('transfer_counts',r'Bounded-transfer cohort and selection counts. Source and target cohort counts are per model seed. Minimum and maximum predicted-functional counts range across target cohorts and all five model seeds; the fallback column counts empty selections. Across all constructions there are 115 distinct cohort definitions per seed, giving 575 cohort--seed records. Related tasks reuse cohorts and underlying measured variants; these records are not independent biological replicates. Source Data includes all 5,830 task/readout/cohort predictions.',
                ['Task','Source','Target','Min. selected','Max. selected','Fallbacks'],rows,
                cols='p{62mm}rrp{21mm}p{21mm}r',size='footnotesize')
    return text
