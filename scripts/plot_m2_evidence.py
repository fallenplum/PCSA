"""Python-only M2 figures: paired transfer, unique batteries, risk and horizons."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from verify_m2_delivery import ROOT,OUT,audit,read,write,rows,mean,csv_write
FIG=ROOT/'report/figures/m2_trend_horizon_transfer'
COLORS={'B0':'#9298A6','B1':'#8FA4C8','B2':'#B77E94','B3':'#4D608B'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'svg.fonttype':'none','pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.8,'legend.frameon':False})
def save(fig,name):
    for ext in ('svg','pdf','png'): fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def label(ax,s): ax.text(-.13,1.04,s,transform=ax.transAxes,fontweight='bold',fontsize=9)
def main():
    proof=audit(False);FIG.mkdir(parents=True,exist_ok=True)
    stage='M21' if proof['new_formal_fits']==36 else 'M20';seed_count=3 if stage=='M21' else 1
    gate=read(OUT/f'{stage}_GATE.json');folds=['HUST','ISU_ILCC','RWTH','MATR'];summary=rows(OUT/f'{stage}_SUMMARY.csv')
    write(FIG/'FIGURE_CONTRACT.json',{'backend':'Python/matplotlib','archetype':'quantitative grid; three separate figures',
        'conclusion':f"Fixed trend-horizon transfer gate {gate['status']}; inspect paired gains and breadth of unique-battery benefit",
        'evidence_chain':{'transfer':'overall domain-macro error and paired fold/seed contrasts','batteries':'one vote per physical battery, breadth and tails',
            'risk_horizon':'source-domain regression and conditional future support'},'scope':'source-validation development',
        'new_fits':proof['new_formal_fits'],'unique_batteries':proof['unique_validation_batteries'],'fold_appearances_per_seed':sum(proof['fold_validation_counts'].values()),
        'seeds':seed_count,'n_definition':'unique physical batteries; four configurations reuse batteries; seeds are optimization repeats',
        'center':'equal source domains within fold, equal folds/seeds; battery plot averages appearances per unique battery',
        'spread':'individual paired gains, no confidence intervals','test':'none; frozen resource gates, no p-values',
        'width_mm':183,'editable_text':True,'exports':['SVG','PDF','PNG300dpi','source CSV'],
        'review_risks':['reused validation','generic inactive input weights','conditional horizon support','missing full generic arm','seed2024 selection']})
    source=[];fig,axes=plt.subplots(1,2,figsize=(7.2,3.3),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
    for j,v in enumerate(COLORS):
        yy=[mean(float(r['mape_percent']) for r in summary if r['variant']==v and r['fold']==f) for f in folds]
        axes[0].plot(range(4),yy,marker=('o','s','^','D')[j],color=COLORS[v],label=v)
        source.extend({'panel':'error','variant':v,'fold':f,'seed':'mean'+str(seed_count),'value':y,'unit':'MAPE %'} for f,y in zip(folds,yy))
    comparisons=gate['comparisons'];context=rows(OUT/f'{stage}_SSM_TREND_CONTEXT.csv')
    for i in range(3):
        pp=comparisons[i]['pairs'] if i<2 else [{'fold':r['fold'],'seed':r['seed'],'gain_pp':float(r['B3_vs_B2_gain_pp'])} for r in context]
        yy=[r['gain_pp'] for r in pp];color=COLORS['B2'] if i<2 else COLORS['B3']
        axes[1].scatter(i+np.linspace(-.12,.12,len(pp)),yy,s=16,color=color,marker=('o','s','D')[i])
        axes[1].plot([i-.2,i+.2],[mean(yy)]*2,color='#202020',lw=1.5)
        if i<2: axes[1].plot([i-.24,i+.24],[comparisons[i]['required_mean_gain_pp']]*2,color='#858585',lw=.8,ls='--')
        source.extend({'panel':'gain','variant':('B2 vs B1','B2 vs B0','B3 vs B2')[i],'fold':r['fold'],'seed':r['seed'],'value':r['gain_pp'],'unit':'pp'} for r in pp)
    axes[0].set(xticks=range(4),xticklabels=['HUST','ISU-ILCC','RWTH','MATR'],xlabel=f'Four configurations; {seed_count} seed mean',ylabel='Source-domain-macro MAPE (%)')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=4,fontsize=7)
    axes[1].axhline(0,color='#666666',lw=.7)
    axes[1].set(xticks=range(3),xticklabels=['B2 vs B1','B2 vs B0','B3 vs B2'],ylabel='Baseline minus candidate MAPE (pp)',xlabel='Points: fold/seed pairs; black line: mean')
    axes[1].set_title('Dashed: gain margins; B3 diagnostic only',fontsize=7,pad=14)
    label(axes[0],'a');label(axes[1],'b');save(fig,'01_transfer_and_paired_gains');csv_write(FIG/'01_source_data.csv',source)
    source=[];fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
    for j,c in enumerate(comparisons):
        bb=rows(OUT/f"{stage}_B2_vs_{c['baseline']}_UNIQUE_BATTERY_GAINS.csv");bb.sort(key=lambda r:float(r['gain_pp']))
        yy=[float(r['gain_pp']) for r in bb];xx=np.arange(1,len(bb)+1)
        axes[j].scatter(xx,yy,s=12,c=['#619082' if y>1e-9 else '#9B7A80' for y in yy])
        axes[j].axhline(0,color='#676767',lw=.8);axes[j].axhline(c['unique_battery']['median_gain_pp'],color='#888888',ls='--',lw=.7)
        axes[j].set(xlabel='Unique battery rank within comparison',ylabel='Baseline minus B2 MAPE (pp)',title=f"B2 vs {c['baseline']}: {c['unique_battery']['improved']}/{len(bb)} improved")
        axes[j].set_title(f"B2 vs {c['baseline']}: {c['unique_battery']['improved']}/{len(bb)} improved",pad=24)
        axes[j].text(.5,1.02,f"Median {c['unique_battery']['median_gain_pp']:+.4f} pp; fold/seed means per battery",transform=axes[j].transAxes,ha='center',fontsize=6.5)
        label(axes[j],('a','b')[j]);source.extend({'comparison':'B2 vs '+c['baseline'],'rank':int(x),**r} for x,r in zip(xx,bb))
    save(fig,'02_unique_battery_gain_distribution');csv_write(FIG/'02_source_data.csv',source)
    source=[];fig,axes=plt.subplots(1,2,figsize=(7.2,3.7),layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
    dd=rows(OUT/f'{stage}_SOURCE_DOMAIN_RISK.csv');domains=sorted({r['dataset'] for r in dd})
    for i,baseline in enumerate(('B1','B0')):
        gains=[]
        for d in domains:
            a={(r['fold'],r['seed']):float(r['mape_percent']) for r in dd if r['variant']=='B2' and r['dataset']==d}
            b={(r['fold'],r['seed']):float(r['mape_percent']) for r in dd if r['variant']==baseline and r['dataset']==d}
            assert a.keys()==b.keys();gain=mean(b[k]-a[k] for k in a);gains.append(gain)
            source.append({'panel':'domain_gain','comparison':'B2 vs '+baseline,'condition':d,'MAPE_or_gain':gain,'unit':'pp','support':len(a)})
        axes[0].bar(np.arange(len(domains))+(i-.5)*.35,gains,width=.35,color=COLORS[baseline],label='B2 vs '+baseline)
    axes[0].axhline(0,color='#666666',lw=.7);axes[0].set(xticks=range(len(domains)),xticklabels=domains,ylabel='Baseline minus B2 domain MAPE (pp)',xlabel='Source domain; averaged when present in validation')
    axes[0].tick_params(axis='x',labelrotation=50,labelsize=6.5);axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2,fontsize=7)
    hh=rows(OUT/f'{stage}_HORIZON_ERRORS.csv');hs=['h50','h100','h200','h400','long']
    for i,v in enumerate(COLORS):
        yy=[]
        for h in hs:
            rr=[r for r in hh if r['variant']==v and r['horizon']==h and r['mape_percent']!=''];value=mean(float(r['mape_percent']) for r in rr);yy.append(value)
            source.append({'panel':'horizon_error','comparison':v,'condition':h,'MAPE_or_gain':value,'unit':'MAPE %','support':sum(int(r['battery_support']) for r in rr)//seed_count})
        axes[1].plot(range(5),yy,marker=('o','s','^','D')[i],color=COLORS[v],label=v)
    support=[sum(int(r['battery_support']) for r in hh if r['variant']=='B0' and r['horizon']==h)//seed_count for h in hs]
    axes[1].set(xticks=range(5),xticklabels=['1-50','1-100','1-200','1-400','>400'],ylabel='Source-domain-macro MAPE (%)',xlabel='Future-cycle interval; cumulative until 400')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=4,fontsize=7)
    axes[1].text(.5,1.02,'Appearances per seed: '+', '.join(map(str,support)),transform=axes[1].transAxes,ha='center',fontsize=6.5)
    label(axes[0],'a');label(axes[1],'b');save(fig,'03_source_risk_and_horizon');csv_write(FIG/'03_source_data.csv',source)
    write(FIG/'QA.json',{'status':'GENERATED_PENDING_VISUAL_REVIEW','backend':'Python','source_data_exported':True,'outer_test_content':False,
        'no_significance_claims':True,'unique_battery_vote':True,'gate_changes':False})
    print('3 separate figures exported as editable SVG, PDF, PNG and source CSV')
if __name__=='__main__':main()
