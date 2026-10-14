"""Python figure: common post100 risk, not different post-K score windows."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import json

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/n43/figures'


def main():
    assert json.loads((ROOT/'results/n43/DONE.json').read_text())['status']=='COMPLETE'
    with (ROOT/'results/n43/SIMPLE_RESULTS.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'svg.fonttype':'none','pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'legend.frameon':False})
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),sharey=True)
    cells=['P1','P3','P4','P7'];labels={'P1':'SOH history','P3':'Mean reference','P4':'Spectral OT reference','P7':'OT + observed conditions'}
    colors={'P1':'#555555','P3':'#cf9062','P4':'#418c9b','P7':'#9c84b0'};data=[]
    for ax,algo,title in zip(axes,['Ridge','MLP'],['a  Ridge','b  Small MLP']):
        seeds=[2024] if algo=='Ridge' else [42,2024,3407]
        for cell in cells:
            means=[];sd=[]
            for k in [10,25,50,100]:
                seedmeans=[np.mean([float(r['common_post100_mape_percent']) for r in rows
                    if r['algorithm']==algo and r['cell']==cell and int(r['K'])==k and int(r['seed'])==seed]) for seed in seeds]
                value=float(np.mean(seedmeans));error=float(np.std(seedmeans,ddof=1)) if len(seeds)>1 else 0.
                means.append(value);sd.append(error)
                data.append({'algorithm':algo,'cell':cell,'K':k,'post100_mape_percent':value,
                    'sd_seed_macro_pp':error,'internal_tasks':4,'seeds':len(seeds),'seed_macro_values':json.dumps(seedmeans)})
            ax.errorbar([10,25,50,100],means,yerr=sd if algo=='MLP' else None,color=colors[cell],
                marker='o',markersize=3.5,linewidth=1.2,capsize=2,label=labels[cell])
        ax.set(title=title,xlabel='Observed prefix K',xticks=[10,25,50,100]);ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Common cycle 101+ MAPE (%)')
    handles,ls=axes[0].get_legend_handles_labels();fig.legend(handles,ls,loc='upper center',ncol=2,bbox_to_anchor=(.5,1.02),fontsize=8)
    fig.subplots_adjust(top=.74,bottom=.18,wspace=.15)
    OUT.mkdir(parents=True,exist_ok=True)
    for extension in ['svg','png','pdf']:
        fig.savefig(OUT/f'N43_common_tail_risk.{extension}',dpi=400,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    with (OUT/'N43_figure_source.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    contract={'backend':'Python matplotlib','conclusion':'compare information increments at identical future scoring support',
        'archetype':'quantitative grid','dimensions_inches':[7.2,3.0],'editable_svg_text':True,
        'statistics':'four tasks equally weighted; MLP bars are sample SD of three seed macro means, not CI',
        'source':'results/n43/SIMPLE_RESULTS.csv','figures_selected_before_plot':['P1','P3','P4','P7'],
        'no_mock_data':True,'review_risks':['source-internal tasks overlap in training batteries','Ridge is deterministic, no seed error bars',
        'fixed-raw OT is not full DITING','negative outcomes retained']}
    (OUT/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'COMPLETE','exports':['svg','png','pdf'],'source_rows':len(data)}))


if __name__=='__main__':main()
