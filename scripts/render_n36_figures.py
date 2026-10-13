"""Python-only source-data-backed PNG/SVG scientific figures, no titles."""
from n36_common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG=ROOT/'report/figures/n36'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','axes.spines.right':False,
                     'axes.spines.top':False,'axes.linewidth':.8,'legend.frameon':False,'figure.dpi':120})
COLORS={'A0':'#484878','A1':'#7884B4','A2':'#B4C0E4','A3':'#E0F0F0','A4':'#E4CCD8','A5':'#F0C0CC','A11':'#A8A8A8'}
records=[]
def save(fig,name,source,claim):
    FIG.mkdir(parents=True,exist_ok=True);fig.tight_layout()
    fig.savefig(FIG/(name+'.png'),dpi=240,bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight')
    records.append({'figure':name,'source':source,'claim':claim,'family':'quantitative grid','backend':'Python matplotlib',
                    'unit_and_uncertainty':'See axes; repeated task/seed entries not independent domains; no confirmatory p values',
                    'png_sha256':sha(FIG/(name+'.png')),'svg_sha256':sha(FIG/(name+'.svg'))});plt.close(fig)

def heat(frame,name,value,source,claim,cmap='RdBu',zero=True,annotate=True,bounds=None):
    if frame.empty:return
    data=frame.to_numpy(float);height=max(3,.38*len(frame)+1.4);width=max(6,.9*len(frame.columns)+3)
    fig,ax=plt.subplots(figsize=(width,height));lim=max(float(np.nanmax(np.abs(data))),1e-8)
    image=ax.imshow(data,aspect='auto',cmap=cmap,vmin=bounds[0] if bounds else -lim if zero else None,vmax=bounds[1] if bounds else lim if zero else None)
    ax.set_xticks(range(len(frame.columns)),labels=frame.columns,rotation=45,ha='right');ax.set_yticks(range(len(frame.index)),labels=frame.index)
    if annotate:
        for i in range(len(frame)):
            for j in range(len(frame.columns)):
                if np.isfinite(data[i,j]):
                    label=f'{data[i,j]:.4f}' if lim<.1 else f'{data[i,j]:.1e}' if lim>10000 else f'{data[i,j]:.2f}'
                    ax.text(j,i,label,ha='center',va='center',fontsize=7,color='white' if abs(data[i,j])>lim*.65 else '#272727')
    fig.colorbar(image,ax=ax,pad=.02,label=value);save(fig,name,source,claim)

def run():
    records.clear();p0=pd.read_csv(OUT/'P0/DOMAIN_INPUT_CONTRACT.csv');num=pd.read_csv(OUT/'P0/P0_DELTA_NUMERICS.csv')
    p1=pd.read_csv(OUT/'P1/PROBE_PER_DOMAIN_TAU.csv');paired=pd.read_csv(OUT/'P1/P1_PAIRED_GAINS.csv')
    p2=pd.read_csv(OUT/'P2/ALL_CELL_TASK_METRICS.csv');p2=p2[p2.status.isin(['COMPLETE','REUSED'])]
    avail=p0.groupby('domain')[['visible_cycle_fraction','curve_available_fraction']].mean()
    heat(avail*100,'01_input_availability','Availability (%)','P0/DOMAIN_INPUT_CONTRACT.csv','Operational inputs are present; physical phase is unverified.',cmap='Blues',zero=False,bounds=(0,100))
    quant=num.pivot_table(index='domain',columns='channel',values='delta_exact_zero_fraction',aggfunc='mean')*100
    heat(quant,'02_delta_quantization','Exactly zero change (%)','P0/P0_DELTA_NUMERICS.csv','Float16 stored change may be zero; casting does not recover resolution.',cmap='Purples',zero=False)
    count=p0.groupby('domain').source_train_batteries.max()
    for estimator in ['Ridge','HistGradientBoosting']:
        df=paired[(paired.probe==estimator)&(paired.control=='Q0')]
        df=df.groupby(['domain','tau','candidate']).relative_mae_gain.mean().reset_index();df['comparison']=df.candidate+' vs Q0; '+df.tau.astype(str)
        pivot=df.pivot(index='domain',columns='comparison',values='relative_mae_gain')*100
        pivot.index=[f'{d} (source n<={int(count.get(d,0))})' for d in pivot.index]
        heat(pivot,'03_p1_'+estimator.lower(),'Relative MAE gain (%)','P1/P1_PAIRED_GAINS.csv',
             'Per-domain exploratory gains differ; all-task three-fold gate did not establish stable conditional signal.')
    comp=paired[(paired.probe=='HistGradientBoosting')&(paired.control.isin(['BEST_Q1_Q2','Q4','Q5','Q7']))].copy()
    comp=comp.groupby(['domain','control']).relative_mae_gain.mean().unstack('control')*100
    heat(comp,'04_probe_necessity_controls','Relative MAE gain (%)','P1/P1_PAIRED_GAINS.csv','True joint input must beat the best single view and correspondence/capacity controls; this is diagnostic, not confirmation.')
    support=p1[p1.status=='COMPLETE'].groupby(['domain','tau']).battery_count.max().unstack('tau')
    heat(support,'05_probe_label_support','Valid source-heldout batteries (max over tasks)','P1/PROBE_PER_DOMAIN_TAU.csv','Late-horizon label support is uneven and not additional independent environments.',cmap='Blues',zero=False)
    pivot=p2.pivot(index='inner_domain',columns='cell',values='inner_holdout_mape_percent')
    ns=p2.groupby('inner_domain').inner_battery_count.first()
    gain=pivot.rsub(pivot['A0'],axis=0)
    gain.index=[f'{d} (n={int(ns[d])})' for d in gain.index]
    heat(gain,'06_p2_vs_sadt','Paired MAPE gain (pp)','P2/ALL_CELL_TASK_METRICS.csv','Average gains can coexist with harmful domain-specific transfer; positive means candidate improves.')
    gainsoh=pivot.rsub(pivot['A1'],axis=0);gainsoh.index=[f'{d} (n={int(ns[d])})' for d in gainsoh.index]
    heat(gainsoh,'07_p2_vs_soh','Paired MAPE gain vs SOH-only (pp)','P2/ALL_CELL_TASK_METRICS.csv','Raw-derived variants must improve over common SOH, not merely over a weaker full-input run.')
    fig,ax=plt.subplots(figsize=(7,4));mean=p2.groupby('cell').inner_holdout_mape_percent.mean()
    ax.bar(mean.index,mean.values,color=[COLORS.get(c,'#D8D8D8') for c in mean.index],width=.65)
    for i,c in enumerate(mean.index):
        points=p2[p2.cell==c].inner_holdout_mape_percent.to_numpy();ax.scatter(np.full(len(points),i),points,color='#606060',s=18,alpha=.7)
    ax.set_ylabel('Inner-domain equal MAPE (%)');ax.set_xlabel('Registered cell (one seed, four tasks)')
    save(fig,'08_paired_path_capacity_comparison','P2/ALL_CELL_TASK_METRICS.csv','A4 is compared with wrong-delta and a genuine matched single path; points are domains, bars are equal-domain means.')
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for ax,task in zip(axes.flat,TASKS):
        for cell in sorted(p2.cell.unique()):
            fp=OUT/'P2'/cell/taskname(task)/'seed2024/training_history.csv'
            if fp.exists():
                df=pd.read_csv(fp);ax.plot(df.epoch,df.source_val_mape_percent,label=cell,color=COLORS.get(cell,'#888888'))
        ax.set_ylabel('Source-validation MAPE (%)');ax.set_xlabel('Epoch');ax.text(.98,.98,task['inner_holdout']+' excluded',ha='right',va='top',transform=ax.transAxes,fontsize=8)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,fontsize=8,loc='upper center',bbox_to_anchor=(.52,1.045))
    save(fig,'09_convergence_matched_budget','P2/*/*/seed2024/training_history.csv','Same optimizer/budget can converge differently; parameter matching does not remove optimization effects.')
    fig,ax=plt.subplots(figsize=(6,4));
    for c,g in p2.groupby('cell'):ax.scatter(g.source_val_mape_percent,g.inner_holdout_mape_percent,label=c,s=32,color=COLORS.get(c,'#999999'))
    lim=max(p2.inner_holdout_mape_percent.max(),p2.source_val_mape_percent.max())*1.05;ax.plot([0,lim],[0,lim],ls='--',lw=.8,c='#606060')
    ax.set_xlabel('Selected source-validation MAPE (%)');ax.set_ylabel('Inner-domain MAPE (%)');ax.legend(ncol=2,fontsize=8)
    save(fig,'10_validation_inner_gap','P2/ALL_CELL_TASK_METRICS.csv','Source validation and excluded inner-domain forecasting risks are not identical.')
    frozen=pd.read_csv(OUT/'P4/FROZEN_SOURCE_GROUPED_PROBES.csv');frozen=frozen[frozen.status=='COMPLETE']
    selected=frozen[(frozen.cell=='A4')&(frozen.representation.isin(['z_delta','z_context','fused','history_pooled']))]
    summary=selected.groupby(['representation','variant','domain']).mae_real_soh.mean().groupby(['representation','variant']).mean().unstack('variant')
    fig,ax=plt.subplots(figsize=(8,4));summary.plot.bar(ax=ax,color=['#E4CCD8','#B4C0E4','#A8A8A8'],width=.7)
    ax.set_ylabel('Source-domain equal mean MAE (real SOH)');ax.set_xlabel('SOH public + frozen representation');ax.tick_params(axis='x',rotation=15);ax.legend(fontsize=8)
    save(fig,'11_frozen_representation_controls','P4/FROZEN_SOURCE_GROUPED_PROBES.csv','Real selected, random and within-domain mispaired representations are distinct controls; encoders already saw probe domains.')
    latent=pd.read_csv(OUT/'P4/LATENT_COLLAPSE_AND_COVARIANCE.csv');lat=latent[latent.representation.isin(['z_delta','z_context','fused','history_pooled'])]
    heat(lat.groupby(['cell','representation']).effective_entropy_rank.mean().unstack(),'12_latent_effective_rank','Effective entropy rank','P4/LATENT_COLLAPSE_AND_COVARIANCE.csv','Representation rank diagnoses collapse but not physical mechanism.',cmap='Purples',zero=False)
    sense=pd.read_csv(OUT/'P4/CONDITIONAL_SENSITIVITY.csv');sense=sense[(sense.status=='COMPLETE')&(sense.cell=='A4')&(sense.split=='inner')]
    heat(sense.groupby(['domain','intervention']).mean_abs_forecast_change_real_soh.mean().unstack(),'13_conditional_input_sensitivity','Forecast change (real SOH)','P4/CONDITIONAL_SENSITIVITY.csv','Forecast changes when private curves change with SOH fixed; sensitivity is not evidence of causal usefulness.',cmap='Purples',zero=False)
    fig,ax=plt.subplots(figsize=(6,4));
    for task in TASKS:
        base=pd.read_csv(OUT/'P2/A0'/taskname(task)/'seed2024/metrics_by_battery.csv').set_index('battery_id')
        joint=pd.read_csv(OUT/'P2/A4'/taskname(task)/'seed2024/metrics_by_battery.csv').set_index('battery_id')
        join=base[['mape_percent']].join(joint[['mape_percent']],lsuffix='_A0',rsuffix='_A4');ax.scatter(join.mape_percent_A0,join.mape_percent_A4,s=12,label=task['inner_holdout'],alpha=.65)
    hi=ax.get_xlim()[1];ax.plot([0,hi],[0,hi],c='#606060',ls='--',lw=.8);ax.set_xlabel('SADT per-battery MAPE (%)');ax.set_ylabel('Joint per-battery MAPE (%)');ax.legend(fontsize=8)
    save(fig,'14_battery_failure_decomposition','P2/A0,A4/*/seed2024/metrics_by_battery.csv','Domain mean improvements can conceal individual battery degradation; no new holdout selection.')
    jwrite(FIG/'FIGURE_MANIFEST.json',{'backend':'Python','export':'editable SVG text plus PNG240dpi','figures':records,
                                      'no_figures_for_unrun_stages':True,'review_risks':['Repeated source tasks share domains','Frozen probes do not provide encoder-unseen-domain validation','Physical axes unverified']})
    return records
if __name__=='__main__':run()
