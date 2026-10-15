"""Python figures: all-domain effects and actual source-validation convergence."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/n44_bmf_core/figures';RESULTS=ROOT/'results/n44_bmf_core'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert json.loads((RESULTS/'DIAGNOSTIC_DONE.json').read_text())['status']=='COMPLETE'
    base=read(RESULTS/'DIAGNOSTIC_MATRIX.csv')+read(RESULTS/'NATIVE_ABS_MATRIX.csv')
    candidates=read(RESULTS/'CANDIDATE_MATRIX.csv') if (RESULTS/'CANDIDATE_MATRIX.csv').exists() else []
    rows=base+candidates;lookup={(r['task'],r['cell']):r for r in rows}
    tasks=list(dict.fromkeys(r['task'] for r in base));domains=[next(r['inner_domain'] for r in base if r['task']==t) for t in tasks]
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':7,'axes.titlesize':8,'axes.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
    contract={'backend':'Python matplotlib','conclusions':'Show actual native-model convergence and heterogeneous module effects; do not assume universal benefits.',
        'panel_a':'40-budget versus final source-validation-selected internal MAPE, every task',
        'panel_b':'all planned ablations; risk increase relative to full anchored M0 on every task',
        'panel_c':'predeclared statistics candidate against both native full parents and strong controls',
        'statistics':'seed2024 only unless explicitly extended; no error bars or significance; every development domain retained',
        'exports':['SVG editable','PDF TrueType','PNG'],'no_smoothing_or_fabrication':True}
    (OUT/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    # Figure1: actual model losses/selection, not reconstructed illustrative curves.
    fig,axes=plt.subplots(2,2,figsize=(183/25.4,128/25.4),layout='constrained')
    palette={'M0':'#517aa2','M7':'#8c969f','N0':'#5c9e90','S0':'#b28caa'};source=[]
    for ax,t,d,label in zip(axes.flat,tasks,domains,'abcd'):
        for cell,color in palette.items():
            path=ROOT/lookup[(t,cell)]['manifest'];history=read(path.parent/'training_history.csv')
            xx=np.array([int(x['epoch']) for x in history]);yy=np.array([float(x['source_val_mape_percent']) for x in history])
            ax.plot(xx,yy,lw=.8,color=color,label=cell)
            selected=int(lookup[(t,cell)]['best_epoch']);ax.scatter([selected],[yy[selected-1]],s=12,color=color,zorder=5)
            source.extend({'figure':'convergence','task':t,'cell':cell,'x':int(x),'value':float(y)} for x,y in zip(xx,yy))
        ax.axvline(40,color='#555555',ls='--',lw=.6);ax.set_title(d,loc='left');ax.set_xlabel('Epoch')
        ax.set_ylabel('Source-validation MAPE (%)');ax.text(-.16,1.08,label,transform=ax.transAxes,fontweight='bold',fontsize=10)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=7)
    for ext in ('svg','pdf','png'):fig.savefig(OUT/f'N44_BMF_convergence.{ext}',dpi=220,facecolor='white')
    plt.close(fig)
    # Figure2: loss of module is positive when removal harms, no favorable-domain filtering.
    cells=['M1','M2','M3','M4','M5','M6','M7'];values=np.array([[float(lookup[(t,cell)]['inner_mape_percent'])-float(lookup[(t,'M0')]['inner_mape_percent']) for t in tasks] for cell in cells])
    fig,ax=plt.subplots(figsize=(130/25.4,95/25.4),layout='constrained');v=max(.05,float(np.abs(values).max()))
    im=ax.imshow(values,cmap='RdBu_r',vmin=-v,vmax=v,aspect='auto')
    ax.set_xticks(range(4),domains,rotation=20,ha='right');ax.set_yticks(range(len(cells)),cells)
    for i,cell in enumerate(cells):
        for j,t in enumerate(tasks):
            ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',color='white' if abs(values[i,j])>.65*v else '#222222',fontsize=7)
            source.append({'figure':'ablation','task':t,'cell':cell,'x':j,'value':float(values[i,j])})
    cb=fig.colorbar(im,ax=ax,fraction=.05,pad=.03);cb.set_label('MAPE increase vs M0 (pp)')
    ax.set_title('Removal effects depend on the internal domain',loc='left',pad=10)
    for ext in ('svg','pdf','png'):fig.savefig(OUT/f'N44_BMF_ablation_effects.{ext}',dpi=240,facecolor='white')
    plt.close(fig)
    if len(candidates)==4:
        fig,axes=plt.subplots(1,2,figsize=(183/25.4,85/25.4),layout='constrained')
        for cell,marker,color in [('N0','o','#5c9e90'),('M0','s','#517aa2'),('S0','^','#b28caa'),('S1','D','#8c969f'),('C0','*','#b66b58')]:
            vals=[float(lookup[(t,cell)]['inner_mape_percent']) for t in tasks]
            axes[0].plot(range(4),vals,marker=marker,color=color,lw=.8,markersize=4,label=cell)
            source.extend({'figure':'candidate','task':t,'cell':cell,'x':j,'value':v} for j,(t,v) in enumerate(zip(tasks,vals)))
        axes[0].set_xticks(range(4),domains,rotation=20,ha='right');axes[0].set_ylabel('Internal MAPE (%)');axes[0].legend(ncol=3,fontsize=6.5)
        for cell,color in [('M0','#517aa2'),('N0','#5c9e90')]:
            vals=[float(lookup[(t,cell)]['inner_mape_percent'])-float(lookup[(t,'C0')]['inner_mape_percent']) for t in tasks]
            offset=-.08 if cell=='M0' else .08;axes[1].scatter(np.arange(4)+offset,vals,label=f'C0 vs {cell}',color=color,s=22)
        axes[1].axhline(0,color='#555555',lw=.6);axes[1].set_xticks(range(4),domains,rotation=20,ha='right')
        axes[1].set_ylabel('C0 improvement (pp)');axes[1].legend(fontsize=6.5)
        axes[0].set_title('Full models and strong controls',loc='left');axes[1].set_title('Direct parent comparisons',loc='left')
        for ext in ('svg','pdf','png'):fig.savefig(OUT/f'N44_BMF_candidate.{ext}',dpi=230,facecolor='white')
        plt.close(fig)
    with (OUT/'source_data.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(source[0]));writer.writeheader();writer.writerows(source)
    print(json.dumps({'figures':2+int(len(candidates)==4),'source_rows':len(source)}))

if __name__=='__main__':main()
