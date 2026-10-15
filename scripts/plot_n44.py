"""Python-only source-data figure: screening versus independent confirmation."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report/n44/figures'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    source=ROOT/'results/n44_c3_confirmation/MATRIX.csv'
    assert json.loads((source.parent/'DONE.json').read_text())['status']=='COMPLETE'
    rows=read(source);ix={(r['task'],r['cell'],int(r['seed'])):float(r['inner_holdout_mape_percent']) for r in rows}
    lock=json.loads((ROOT/'configs/N44_C3_CONFIRMATION_LOCK.json').read_text())
    tasks=lock['tasks']
    # Derive task names from checked matrix to avoid dependence on field aliases.
    names=[next(r['task'] for r in rows if int(r['task_index'])==i) for i in range(6)]
    OUT.mkdir(parents=True,exist_ok=True)
    contract={'backend':'Python matplotlib','archetype':'quantitative grid',
        'claim':'Show whether C3 paired improvements repeat across seeds and internal domains, with no favorable-domain selection.',
        'panel_a':'same four screening tasks; mean paired gain by seed and comparator',
        'panel_b':'all six tasks; per-domain C3 gain against equal-capacity additive C2 on unseen seeds',
        'units':'percentage points of real-SOH MAPE; positive is better for C3',
        'statistics':'no significance claims; no error bars; every unseen seed/domain point shown',
        'exports':['editable SVG','TrueType PDF','PNG preview'],'width_mm':183,'height_mm':105,
        'risks':['screening seed used for selection','few and dependent domains','CALCE small cohort'],
        'image_integrity':'direct plots of saved metrics; no smoothing, fabricated data, omitted domain, or image manipulation'}
    (OUT/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':7.5,'axes.titlesize':8,'axes.labelsize':7.5,'axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,105/25.4),gridspec_kw={'width_ratios':[1,1.3]})
    fig.subplots_adjust(left=.09,right=.98,top=.78,bottom=.22,wspace=.52)
    palette={2024:'#9099a7',42:'#4e79a7',3407:'#5b9d94'};markers={2024:'s',42:'o',3407:'^'}
    plotdata=[];controls=['C0','C1','C2','C4']
    for seed,offset in zip([2024,42,3407],[-.18,0,.18]):
        vals=[]
        for control in controls:
            value=np.mean([ix[(t,control,seed)]-ix[(t,'C3',seed)] for t in names[:4]])
            vals.append(value);plotdata.append({'panel':'a','seed':seed,'control':control,'task':'mean_first_four','gain_pp':float(value)})
        axes[0].plot(np.arange(4)+offset,vals,linestyle='none',marker=markers[seed],color=palette[seed],
                     markersize=5,label=f'{seed} (selection)' if seed==2024 else f'{seed} (new)')
    axes[0].set_xticks(range(4),['C0\nSADT','C1\nMLP','C2\nAdditive','C4\nZero-sum'])
    axes[0].set_ylabel('C3 MAPE gain (percentage points)')
    axes[0].set_title('Same four tasks, three seeds',loc='left',pad=10)
    axes[0].axhline(0,color='#555555',lw=.7,zorder=0)
    axes[0].legend(loc='lower left',bbox_to_anchor=(-.02,1.14),ncol=1,fontsize=6.7,handletextpad=.3,labelspacing=.3)
    for seed,offset in [(42,-.13),(3407,.13)]:
        vals=[ix[(t,'C2',seed)]-ix[(t,'C3',seed)] for t in names]
        axes[1].scatter(vals,np.arange(6)+offset,s=26,marker=markers[seed],color=palette[seed],label=str(seed))
        plotdata.extend({'panel':'b','seed':seed,'control':'C2','task':t,'gain_pp':v} for t,v in zip(names,vals))
    axes[1].set_yticks(range(6),[t['inner_holdout'].replace('_',' ') for t in tasks]);axes[1].invert_yaxis()
    axes[1].axvline(0,color='#555555',lw=.7,zorder=0)
    axes[1].set_xlabel('C3 gain over equal-capacity C2 (pp)')
    axes[1].set_title('Unseen seeds across all six tasks',loc='left',pad=10)
    axes[1].legend(loc='lower left',bbox_to_anchor=(0,1.14),ncol=2,fontsize=7)
    for label,ax in zip('ab',axes):ax.text(-.20,1.08,label,transform=ax.transAxes,fontsize=11,fontweight='bold')
    fig.text(.09,.055,'Positive values favor C3. Points show observed seed/task results; no independence or significance is implied.',fontsize=6.7)
    for ext in ('svg','pdf','png'):
        fig.savefig(OUT/f'n44_screening_confirmation.{ext}',dpi=230 if ext=='png' else 300,facecolor='white')
    plt.close(fig)
    with (OUT/'source_data.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(plotdata[0]));writer.writeheader();writer.writerows(plotdata)
    print(json.dumps({'figure':str(OUT/'n44_screening_confirmation.png'),'points':len(plotdata)}))

if __name__=='__main__':main()
