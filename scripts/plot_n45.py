"""Python figures with task/segment support and no synthetic or smoothed results."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];RES=ROOT/'results/n45';FIG=ROOT/'report/n45/figures'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    FIG.mkdir(parents=True,exist_ok=True);gate=json.loads((RES/'GATE_A_DECISION.json').read_text());assert gate['status']=='STOP'
    rr=read(RES/'GATE_A_COMPARISON.csv');ss=read(RES/'ALL_SUMMARY.csv');support=read(RES/'ALL_SUPPORT.csv')
    contract={'backend':'Python matplotlib','archetype':'quantitative grid','conclusion':'Primary retrieval improves three domains, but control specificity and source-derived support gates fail.',
        'figures':['Full-task paired gains and support threshold','Segment gains with surviving battery counts and retrieval coverage'],
        'statistics':'one training seed2024; fixed selected M4 states; no significance or training-replicate intervals',
        'integrity':'all four domains retained, no smoothing, no per-domain hyperparameter selection',
        'export':['PNG','editable SVG','PDF'],'dimensions_mm':[[183,100],[183,140]]}
    (FIG/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':6.5,
        'axes.titlesize':7.5,'axes.labelsize':6.5,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
    domains=[r['domain'] for r in rr];source=[]
    colors={'A2_true_mix':'#517fa5','A3_wrong_mix':'#b69cae','A4_mean_mix':'#b18a68','A5_pearson_mix':'#799c8a'}
    labels={'A2_true_mix':'A2 true values','A3_wrong_mix':'A3 wrong values','A4_mean_mix':'A4 source mean','A5_pearson_mix':'A5 Pearson'}
    def add(fig,task,cell,segment,metric,value,n=None,cov=None):source.append({'figure':fig,'task':task,'cell':cell,'segment':segment,'metric':metric,'value':float(value),'n':n,'support_coverage':cov})
    def save(fig,name):
        for ext in ('png','svg','pdf'):fig.savefig(FIG/(name+'.'+ext),dpi=300,facecolor='white')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,100/25.4),layout='constrained')
    for off,cell in zip([-.27,-.09,.09,.27],colors):
        values=[float(r['M4'])-float(r[cell]) for r in rr]
        axes[0].bar(np.arange(4)+off,values,width=.15,color=colors[cell],label=labels[cell])
        for r,v in zip(rr,values):add('gate',r['task'],cell,'full','gain_vs_M4_pp',v)
    axes[0].axhline(0,color='#555555',lw=.6);axes[0].set_xticks(range(4),domains,rotation=20,ha='right')
    axes[0].set_ylabel('MAPE gain vs M4 (pp; positive is better)');axes[0].set_title('a  Gain does not establish retrieval specificity',loc='left')
    for j,r in enumerate(rr):
        value=float(r['retrieval_coverage_battery_macro']);threshold=float(r['coverage_threshold'])
        axes[1].plot([j,j],[value,threshold],color='#bcbcbc',lw=1)
        axes[1].scatter(j,value,s=23,color='#517fa5',label='Internal target coverage' if j==0 else None)
        axes[1].scatter(j,threshold,s=27,marker='_',color='#b06d5b',label='Source-derived threshold' if j==0 else None)
        add('gate',r['task'],'A2_true_mix','full','coverage',value);add('gate',r['task'],'threshold','full','coverage',threshold)
    axes[1].set_xticks(range(4),domains,rotation=20,ha='right');axes[1].set_ylim(.35,1.05)
    axes[1].set_ylabel('Per-battery future-support fraction');axes[1].set_title('b  Three domains fail the support gate',loc='left')
    axes[1].legend(fontsize=5.8,loc='lower left')
    handles,ll=axes[0].get_legend_handles_labels();fig.legend(handles,ll,loc='outside lower center',ncol=4,fontsize=5.8)
    save(fig,'N45_Gate_A')
    fig,axes=plt.subplots(2,2,figsize=(183/25.4,140/25.4),layout='constrained')
    segments=['101_200','201_500','501_1000','1001_plus'];xnames=['101–200','201–500','501–1000','1001+']
    for panel,(r,ax) in enumerate(zip(rr,axes.ravel())):
        domain=r['domain'];task=r['task'];ticklabels=[]
        for seg,label in zip(segments,xnames):
            base=next(x for x in ss if x['task']==task and x['split']=='inner' and x['segment']==seg and x['cell']=='M4')
            su=[x for x in support if x['task']==task and x['split']=='inner' and x['segment']==seg and x['key']=='combined' and int(x['target_points'])>0]
            cov=float(np.mean([float(x['coverage']) for x in su])) if su else None
            ticklabels.append(label+'\nn='+str(base['batteries'])+(', cov='+str(round(cov*100))+'%' if cov is not None else ''))
            for off,cell in zip([-.22,0,.22],('A2_true_mix','A3_wrong_mix','A4_mean_mix')):
                cur=next(x for x in ss if x['task']==task and x['split']=='inner' and x['segment']==seg and x['cell']==cell)
                j=segments.index(seg)
                if not base['mape_percent']:
                    if cell=='A2_true_mix':ax.text(j,0,'NA',ha='center',va='bottom',fontsize=6)
                    continue
                value=float(base['mape_percent'])-float(cur['mape_percent'])
                ax.bar(j+off,value,width=.18,color=colors[cell],label=labels[cell] if seg==segments[0] else None)
                add('segments',task,cell,seg,'gain_vs_M4_pp',value,int(base['batteries']),cov)
        ax.axhline(0,color='#555555',lw=.6);ax.set_xticks(range(4),ticklabels,fontsize=5.5)
        ax.set_title(chr(97+panel)+'  '+domain,loc='left');ax.set_ylabel('MAPE gain vs M4 (pp)')
    handles,ll=axes[0,0].get_legend_handles_labels();fig.legend(handles,ll,loc='outside lower center',ncol=3,fontsize=6)
    save(fig,'N45_Segment_Gains')
    with (FIG/'source_data.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(source[0]));w.writeheader();w.writerows(source)
    print(json.dumps({'figures':2,'source_rows':len(source)}))

if __name__=='__main__':main()
