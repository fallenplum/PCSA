"""Rendering-only repair: avoid tight_layout on manually positioned colorbar."""
from n35_common import *
import gzip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(name):
    root=ROOT/'report/figures/n35'
    for suffix in ['png','svg']:plt.savefig(root/f'{name}.{suffix}',dpi=160,bbox_inches='tight')
    plt.close()

def run():
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif']})
    lock=json.loads(LOCKPATH.read_text());first=taskname(lock['tasks'][0]);selected=json.loads((OUT/'P1/gate_status.json').read_text())['selected'][0]
    with gzip.open(OUT/'P3_COMPLETION/SALIENCY_TRAIN_RANDOM_MISALIGNED.csv.gz','rt',encoding='utf-8') as f:
        rr=[r for r in csv.DictReader(f) if r['task']==first and r['cell']==selected]
    fig,axes=plt.subplots(2,3,figsize=(13,6),sharex=True,sharey=True)
    names=['Trained','Random weights','Patch misalignment']
    for i,split in enumerate(['train','inner']):
        for j,control in enumerate(['trained','random_same_shape','per_cycle_patch_misaligned']):
            r=[r for r in rr if r['split']==split and r['control']==control]
            grid=np.array([float(r['gradient_absolute']) for r in r]).reshape(100,15)
            im=axes[i,j].imshow(np.log10(grid+1e-12),aspect='auto',origin='lower',vmin=-10,vmax=-2,cmap='viridis')
            axes[i,j].set_title(f'{split}: {names[j]}',fontsize=11)
            if i==1:axes[i,j].set_xlabel('Normalized-coordinate patch')
            if j==0:axes[i,j].set_ylabel('History cycle index')
    fig.subplots_adjust(left=.065,right=.86,bottom=.10,top=.94,hspace=.28,wspace=.15)
    cax=fig.add_axes([.90,.13,.015,.78]);fig.colorbar(im,cax=cax,label='log10 absolute input gradient')
    save('trained_random_misaligned_saliency')
    fig,axes=plt.subplots(2,1,figsize=(13,5.8));fig.subplots_adjust(left=.02,right=.98,bottom=.04,top=.96,hspace=.20)
    for ax in axes:ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    def box(ax,x,y,w,text,color='#eef4fa'):
        ax.text(x,y,text,va='center',ha='left',fontsize=10,bbox={'boxstyle':'round,pad=.5','facecolor':color,'edgecolor':'#43688f'},transform=ax.transAxes)
    def arrow(ax,a,b):ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':'#43688f'})
    ax=axes[0];box(ax,.01,.6,.2,'H0: V/I/Q + coordinate\n100 cycles × 300 samples')
    box(ax,.28,.6,.2,'GlobalConv per cycle\n300 → 75 → 19 → 8\n+ SOH prefix features')
    box(ax,.59,.6,.2,'Unchanged Transformer ×4\n100 cycle tokens → masked mean')
    box(ax,.87,.6,.1,'Direct128\n+ SOH100')
    for a,b in [((.20,.6),(.27,.6)),((.48,.6),(.58,.6)),((.83,.6),(.86,.6))]:arrow(ax,a,b)
    ax.text(.01,.14,'Baseline: absolute normalized sampling coordinate; no measured SOC assumption.',fontsize=10,transform=ax.transAxes)
    ax=axes[1];box(ax,.01,.6,.2,'New encoder inputs\nV/I/Q history only')
    box(ax,.27,.65,.2,'Fixed coordinate patches\n15 patches × 20 samples\n100-cycle temporal mixer')
    box(ax,.59,.65,.2,'Local tokens + SOH prefix\n(or additive global + local)')
    box(ax,.87,.65,.1,'Same history\nand head')
    for a,b in [((.19,.6),(.26,.65)),((.49,.65),(.58,.65)),((.82,.65),(.86,.65))]:arrow(ax,a,b)
    ax.text(.01,.16,'Mixers: static / kernel1 / Conv5 / dilated TCN / temporal MLP / Attention.\nL5 uses local Attention only; F1 adds GlobalConv. Both keep the original Transformer and anchor.',fontsize=10,transform=ax.transAxes)
    save('encoder_dataflow')
    with (OUT/'P1/all_cell_task_seed_metrics.csv').open(encoding='utf-8-sig') as f:metrics=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,key,scale,label in zip(axes,['wall_time_seconds','active_params','peak_vram_bytes'],
            [1,1000,1024**2],['Fit wall time (s)','Active parameters (thousands)','Peak allocated VRAM (MiB)']):
        for baseline,color,name in [(False,'#4777a9','Other cells'),(True,'#bc6b39','SADT')]:
            rr=[r for r in metrics if (r['cell']=='B0_EXACT_SADT')==baseline]
            ax.scatter([float(r[key])/scale for r in rr],[float(r['inner_holdout_mape_percent']) for r in rr],
                s=18,color=color,label=name)
        ax.set_xlabel(label);ax.set_ylabel('Inner MAPE (%)');ax.locator_params(axis='x',nbins=4)
    axes[0].legend(fontsize=8);fig.tight_layout();save('resource_pareto')
    jwrite(OUT/'FIGURE_RENDER_REPAIR.json',{'scope':'rendering only; no experiment or statistic change',
        'script_sha256':sha(__file__),'repairs':['colorbar outside saliency axes','explicit H0 and local/dual encoder alternatives','resource axes in thousands/MiB to avoid overlapping ticks'],
        'native_drawio_cli':'UNAVAILABLE','png_svg_backend':'Matplotlib','font':'Times New Roman with DejaVu Serif fallback'})

if __name__=='__main__':run()
