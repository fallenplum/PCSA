"""Python-only mechanism figures from verified real tables, no fitted forecasting model."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];RES=ROOT/'results/n44_mechanism';FIG=ROOT/'report/n44_mechanism/figures'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    assert json.loads((RES/'DONE.json').read_text())['exact_replays']==16
    FIG.mkdir(parents=True,exist_ok=True)
    contract={'backend':'Python matplotlib','archetype':'quantitative comparisons',
        'conclusion':'Separate systematic Stanford errors, weak direct retrieval, and layer-dependent view geometry.',
        'evidence':['Existing source-validation vs internal risks and paired battery errors','Retraining vs fixed-state Memory intervention and source-only gradient cosines','Pre/post encoder CKA and fixed complete-decoder view permutations'],
        'statistics':'seed2024; four internal tasks; four gradient batches; three feature-permutation repeats are not training seeds',
        'exports':['PNG','editable SVG','TrueType PDF'],'dimensions_mm':[183,95],
        'integrity':'all tasks retained; no smoothed or synthetic data, no significance claims'}
    (FIG/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,
        'axes.titlesize':8,'axes.labelsize':7,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
    source=[];tasks=json.loads((ROOT/'configs/N44M_LOCK.json').read_text())['tasks'];domains=[t['inner_holdout'] for t in tasks]
    def add(fig,panel,task,condition,x,value):source.append(dict(figure=fig,panel=panel,task=task,condition=condition,x=float(x),value=float(value)))
    def save(fig,name):
        for ext in ('png','svg','pdf'):fig.savefig(FIG/(name+'.'+ext),dpi=240,facecolor='white')
        plt.close(fig)
    # 1. Internal error is not the ranking seen on known source-validation domains.
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,95/25.4),layout='constrained')
    rr=read(RES/'EXISTING_SOURCE_INNER_RISKS.csv');task='outer_RWTH__inner_Stanford_2';cells=['M0','M4','M6','M7','S0','S1']
    for offset,split,color,label in [(-.17,'source_val','#9fb4c7','Source validation (domain macro)'),(.17,'inner','#bd8170','Stanford internal')]:
        values=[np.mean([float(r['mape_percent']) for r in rr if r['task']==task and r['cell']==cell and r['split']==split]) for cell in cells]
        axes[0].bar(np.arange(len(cells))+offset,values,width=.30,color=color,label=label)
        for j,(cell,v) in enumerate(zip(cells,values)):add('Stanford','risk',task,cell+'_'+split,j,v)
    axes[0].set_xticks(range(len(cells)),cells);axes[0].set_ylabel('MAPE (%)');axes[0].set_title('a  Known-domain ranking does not transfer',loc='left')
    axes[0].legend(fontsize=6,loc='upper left')
    br=read(RES/'M0'/task/'INNER_INPUT_SHIFT_BY_BATTERY.csv');x=np.array([100*float(r['SOH10_to100_change_real']) for r in br]);y=np.array([float(r['M0_minus_S1_mape_pp']) for r in br])
    axes[1].scatter(x,y,s=11,color='#517aa2',alpha=.65,linewidths=0);axes[1].axhline(0,color='#555555',lw=.6)
    axes[1].set_xlabel('Observed SOH change, cycles 10–100 (pp)');axes[1].set_ylabel('M0 excess MAPE vs S1 (pp)');axes[1].set_title('b  Within-Stanford paired errors, n=101',loc='left')
    for r,a,b in zip(br,x,y):add('Stanford','paired_error',task,r['battery_id'],a,b)
    save(fig,'N44M_Stanford')
    # 2. Same-weight interventions must not be conflated with a retrained ablation.
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,95/25.4),layout='constrained')
    mm=read(RES/'MEMORY_COUNTERFACTUAL_SUMMARY.csv');gg=read(RES/'GRADIENT_ALL_GROUPS.csv')
    training=[];direct=[]
    for task in tasks:
        name=f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        baseline=float(next(r['mape_percent'] for r in mm if r['task']==name and r['cell']=='M0' and r['mode']=='factual'))
        old=json.loads((ROOT/'results/n44_bmf_core/diagnostic/M4'/name/'seed2024/manifest.json').read_text())
        training.append(old['summary_row']['inner_mape_percent']-baseline)
        direct.append(float(next(r['mean_delta_vs_factual_pp'] for r in mm if r['task']==name and r['cell']=='M0' and r['mode']=='off_same_weights')))
    for offset,values,color,label in [(-.16,training,'#b28caa','Retrain without MDPM'),(.16,direct,'#5c9e90','Disable retrieval, same weights')]:
        axes[0].bar(np.arange(4)+offset,values,width=.28,color=color,label=label)
        for j,v in enumerate(values):add('Memory','performance',domains[j],label,j,v)
    axes[0].axhline(0,color='#555555',lw=.6);axes[0].set_xticks(range(4),domains,rotation=20,ha='right');axes[0].set_ylabel('MAPE increase vs full M0 (pp)')
    axes[0].set_title('a  Training and retrieval have different effects',loc='left');axes[0].legend(fontsize=6,loc='upper left')
    for offset,group,key,color,label in [(-.20,'trajectory_teacher','recovery_alignment_cosine','#b66b58','Teacher: recovery vs alignment'),(0,'SOC_encoder','prediction_alignment_cosine','#517aa2','SOC: prediction vs alignment'),(.20,'temporal_RAW_encoder','prediction_alignment_cosine','#7d9c8a','Temporal: prediction vs alignment')]:
        for j,task in enumerate(tasks):
            name=f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}";values=[float(r[key]) for r in gg if r['cell']=='M0' and r['task']==name and r['group']==group]
            xx=j+offset+np.linspace(-.035,.035,len(values));axes[1].scatter(xx,values,s=11,color=color,label=label if j==0 else None)
            for a,b in zip(xx,values):add('Memory','source_gradient',domains[j],label,a,b)
    axes[1].axhline(0,color='#555555',lw=.6);axes[1].set_ylim(-1.08,1.05);axes[1].set_xticks(range(4),domains,rotation=20,ha='right')
    axes[1].set_ylabel('Gradient cosine, source-train probe');axes[1].set_title('b  Conflict depends on the parameter group',loc='left')
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=6)
    save(fig,'N44M_Memory')
    # 3. Representation geometry is not equivalent to predictive redundancy.
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,95/25.4),layout='constrained')
    for offset,rep,color,label in [(-.23,'pooled_pre','#a8b7cb','Pooled: SOC vs Temporal RAW'),(0,'pooled_post','#8ab4a7','Pooled: decoder inputs'),(.23,'flatten_post','#c4a0b6','Flattened: decoder inputs')]:
        values=[]
        for j,task in enumerate(tasks):
            name=f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}";rr=read(RES/'M0'/name/'VIEW_SIMILARITY.csv')
            value=float(next(r['debiased_cka'] for r in rr if r['split']=='inner' and r['scope']=='all' and r['representation']==rep and r['adjustment']=='none'));values.append(value);add('Views','CKA',domains[j],rep,j,value)
        axes[0].bar(np.arange(4)+offset,values,width=.20,color=color,label=label)
    axes[0].axhline(0,color='#555555',lw=.6);axes[0].set_xticks(range(4),domains,rotation=20,ha='right');axes[0].set_ylabel('Debiased linear CKA');axes[0].set_title('a  Similarity depends on the representation',loc='left')
    axes[0].legend(fontsize=6,loc='upper left',bbox_to_anchor=(0,1.02));axes[0].set_ylim(-.08,1.33)
    vv=read(RES/'VIEW_COUNTERFACTUAL_SUMMARY.csv')
    for offset,mode,color,label in [(-.27,'SOC_wrong','#8daac4','SOC'),(-.09,'temporal_RAW_wrong','#87afa3','Temporal RAW'),(.09,'both_independent_wrong','#b4a3be','Both, independent'),(.27,'both_same_wrong','#c79c8b','Both, same donor')]:
        values=[float(next(r['mean_delta_pp'] for r in vv if r['cell']=='M0' and r['inner_domain']==d and r['mode']==mode)) for d in domains]
        axes[1].bar(np.arange(4)+offset,values,width=.16,color=color,label=label)
        for j,v in enumerate(values):add('Views','permutation',domains[j],mode,j,v)
    axes[1].axhline(0,color='#555555',lw=.6);axes[1].set_xticks(range(4),domains,rotation=20,ha='right');axes[1].set_ylabel('MAPE increase vs factual M0 (pp)');axes[1].set_title('b  Within-domain correspondence interventions',loc='left')
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=6)
    save(fig,'N44M_Views')
    with (FIG/'source_data.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(source[0]));w.writeheader();w.writerows(source)
    print(json.dumps({'figures':3,'source_rows':len(source)}))

if __name__=='__main__':main()
