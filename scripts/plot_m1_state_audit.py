"""Python publication figures from completed, independently verified M1 data."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from verify_m1_delivery import ROOT,OUT,AUDIT,read,write,rows,audit
from describe_m1_evidence import csv_write
FIG=ROOT/'report/figures/m1_selective_state_audit'
COLORS=['#525B8D','#8FA4C8','#C7CBD7']; P1COL=['#4D608B','#B77E94']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'svg.fonttype':'none','pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.8,'legend.frameon':False})
def save(fig,name):
    for ext in ('svg','pdf','png'): fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def panel(ax,label): ax.text(-.13,1.04,label,transform=ax.transAxes,fontweight='bold',fontsize=9)

def main():
    proof=audit(False); FIG.mkdir(parents=True,exist_ok=True)
    folds=['HUST','ISU_ILCC','RWTH','MATR']; gates={s:read(OUT/f'{s}_GATE.json') for s in ('P0','P1')}
    write(FIG/'FIGURE_CONTRACT.json',{'backend':'Python/matplotlib','archetype':'quantitative grid; separate figures',
        'conclusion':'R2 beats MLP/conv but not the scan-reset control; descriptor gains fail the frozen P1 margin',
        'scope':'source-validation development evidence','configuration_count':4,'seeds':3,'unique_batteries':56,
        'fold_battery_appearances':191,'unit':'physical battery; configurations reuse batteries; seeds measure optimization stability',
        'center':'battery-first seed mean, then domain equal weight and fold equal weight',
        'variability':'individual configuration/seed paired gains, no confidence intervals or significance tests',
        'mechanism':'P1 is readout only, no state transition conditioning','exports':['SVG editable text','PDF','PNG300dpi'],
        'width_mm':183,'review_risks':['reused validation','function class differences','conditional horizon support','single-device serial timing']})
    source=[]; fig,axes=plt.subplots(1,2,figsize=(7.2,3.3),layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
    for i,c in enumerate(gates['P0']['comparisons']):
        y=[c['fold_gains_pp'][f] for f in folds]
        axes[0].plot(range(4),y,marker=('o','s','^')[i],label=c['baseline'],color=COLORS[i])
        for f,g in zip(folds,y): source.append(dict(panel='fold',comparison='R2_SPLIT vs '+c['baseline'],fold=f,seed='mean3',gain_pp=g))
        vals=[p['gain_pp'] for p in c['pairs']]; x=i+np.linspace(-.13,.13,len(vals))
        axes[1].scatter(x,vals,s=12,color=COLORS[i],alpha=.8)
        axes[1].plot([i-.20,i+.20],[c['mean_gain_pp']]*2,color='#242424',lw=1.6)
        for p in c['pairs']: source.append(dict(panel='pair',comparison='R2_SPLIT vs '+c['baseline'],fold=p['fold'],seed=p['seed'],gain_pp=p['gain_pp']))
    for ax in axes:
        ax.axhline(0,color='#676767',lw=.8); ax.axhline(.03,color='#888888',ls='--',lw=.7)
        ax.set_ylabel('Control minus R2 MAPE (pp)')
    axes[0].set(xticks=range(4),xticklabels=['HUST','ISU-ILCC','RWTH','MATR'],xlabel='Configuration; three-seed means')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.22),ncol=3,fontsize=6)
    axes[1].set(xticks=range(3),xticklabels=['Token MLP','Local conv','No SSM'],xlabel='12 paired gains; black line = mean')
    axes[1].set_title('0.03 pp margin shown; additional gates apply',fontsize=6.5,pad=14)
    panel(axes[0],'a'); panel(axes[1],'b'); save(fig,'p0_state_necessity'); csv_write(FIG/'p0_gain_source_data.csv',source)
    source=[]; fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),layout='constrained',gridspec_kw={'width_ratios':[1,1.35]})
    labels=['ADD full\nvs zero','FiLM full\nvs zero','FiLM full\nvs ADD full']
    for i,c in enumerate(gates['P1']['comparisons']):
        yy=[p['gain_pp'] for p in c['pairs']]; axes[0].scatter(i+np.linspace(-.13,.13,12),yy,s=12,color=COLORS[i])
        axes[0].plot([i-.2,i+.2],[c['mean_gain_pp']]*2,color='#242424',lw=1.6)
        for p in c['pairs']: source.append(dict(panel='contrast',variant=c['candidate']+' vs '+c['baseline'],condition=p['fold'],seed=p['seed'],value_pp=p['gain_pp']))
    axes[0].axhline(0,color='#676767',lw=.8); axes[0].axhline(.03,color='#888888',ls='--',lw=.7)
    axes[0].set(xticks=range(3),xticklabels=labels,ylabel='Baseline minus candidate MAPE (pp)',xlabel='12 pairs; black line = mean')
    diags=rows(OUT/'M1_FEATURE_PERTURBATION_SUMMARY.csv'); ps=['ZERO_ALL','REMOVE_RECENT','REMOVE_MEDIUM','REMOVE_CHANGE','DOMAIN_PERMUTE']
    for j,v in enumerate(('ADD_FULL','FILM_FULL')):
        yy=[float(next(r for r in diags if r['variant']==v and r['perturbation']==p)['mean_error_increase_pp']) for p in ps]
        axes[1].bar(np.arange(5)+(j-.5)*.32,yy,width=.32,color=P1COL[j],label=v)
        for p,y in zip(ps,yy): source.append(dict(panel='sensitivity',variant=v,condition=p,seed='mean3',value_pp=y))
    axes[1].set(xticks=range(5),xticklabels=['Zero all','Remove\n20-cycle','Remove\n50-cycle','Remove\nchange','Domain\nroll'],
        ylabel='Inference error increase (pp)',xlabel='Sensitivity only; no feature retraining')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,1.15),ncol=2,fontsize=6.5)
    panel(axes[0],'a'); panel(axes[1],'b'); save(fig,'p1_degradation_information'); csv_write(FIG/'p1_information_source_data.csv',source)
    rr=rows(OUT/'M1_RESOURCE_DECOMPOSITION.csv'); source=[]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
    variants=['R2_SPLIT','TOKEN_MLP','LOCAL_CONV','R2_NO_SSM']; labels=['R2 split','Token MLP','Local conv','No SSM']
    for i,v in enumerate(variants):
        rs=[r for r in rr if r['variant']==v]; latency=float(np.median([float(r['B32_median_ms']) for r in rs])); mem=max(float(r['peak_allocated_GiB']) for r in rs)
        axes[0].bar(i,latency,color=COLORS[min(i,2)]); axes[1].bar(i,mem,color=COLORS[min(i,2)])
        source.append(dict(variant=v,B32_median_ms_across_12_profiles=latency,training_max_allocated_GiB=mem,
            profiles=12,precision='FP32 inference; AMP FP16 training',warmup=5,technical_repeats=30))
    for ax in axes: ax.set(xticks=range(4),xticklabels=labels)
    axes[0].set(ylabel='B32 trajectory latency (ms), FP32',xlabel='Median of 12 serial profiles; K100')
    axes[1].set(ylabel='Peak allocated training VRAM (GiB)',xlabel='Maximum of 12 fits; includes first epoch')
    panel(axes[0],'a'); panel(axes[1],'b'); save(fig,'p0_time_memory'); csv_write(FIG/'resource_source_data.csv',source)
    source=[]; mm=rows(OUT/'M1_METRIC_SUPPLEMENT.csv'); horizons=['h50','h100','h200','h400','long']
    fig,ax=plt.subplots(figsize=(7.2,3.1),layout='constrained')
    for i,v in enumerate(variants):
        yy=[]
        for h in horizons:
            r=next(r for r in mm if r['variant']==v and r['metric']==h+'_mape_percent'); value=float(r['four_fold_battery_first_seed_mean']); yy.append(value)
            source.append(dict(variant=v,horizon=h,MAPE_percent=value,fold_battery_appearances=int(r['fold_battery_appearances'])))
        ax.plot(range(5),yy,marker=('o','s','^','D')[i],color=(COLORS+['#B77E94'])[i],label=labels[i])
    ax.set(xticks=range(5),xticklabels=['1-50','1-100','1-200','1-400','>400'],ylabel='Domain-macro MAPE (%)',
        xlabel='Future-cycle interval; >400 uses 122 appearances (others 191)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=4,fontsize=7)
    save(fig,'p0_horizon'); csv_write(FIG/'horizon_source_data.csv',source)
    write(FIG/'QA.json',{'status':'GENERATED_PENDING_VISUAL_REVIEW','verified_cells':proof['verified_formal_fits'],
        'outer_test_content':False,'source_data_exported':True,'significance_or_confidence_intervals':False,'gate_changes':False})
    print('4 figures exported as editable SVG, PDF, PNG300dpi')
if __name__=='__main__': main()
