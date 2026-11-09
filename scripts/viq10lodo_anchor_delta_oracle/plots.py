"""Private exploratory plots of every battery and both component oracles."""
from pathlib import Path
import hashlib
import html
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .main import PRIVATE, PUBLIC, REPORT, SEEDS, VARIANTS

COLORS = ('#344e78', '#c88442', '#498d87')
LABELS = ('Original', 'True anchor / fixed predicted change', 'Predicted anchor / true change')
WINDOWS = ('full','near','mid','far800','far1000','tail')
WINDOW_LABELS = ('All','101–200','201–500','501–800','501–1000','1001–5000')


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
        'axes.labelsize':9,'axes.titlesize':10,'figure.facecolor':'white'})


def plot_cell(pack, index, key, risk, target, ordinal):
    prediction=pack['prediction'][:,index];anchor=pack['anchor'][:,index]
    truth=pack['truth'][index];valid=pack['mask'][index];eligible=bool(pack['anchor_valid'][index])
    true_anchor=float(pack['true_anchor'][index]) if eligible else None
    offsets=np.arange(1,5001)-100
    fig,axes=plt.subplots(2,3,figsize=(14,8.2),constrained_layout=True)
    fig.suptitle(f"{key[0]}  |  cell {ordinal:03d}  |  {key[1]}",fontsize=12)
    ax=axes[0,0]
    ax.scatter(np.ones(len(anchor)),anchor,c=COLORS[0],s=22,alpha=.7)
    if eligible:
        ax.scatter([0],[true_anchor],marker='D',c='black',s=40)
    else:
        ax.text(.03,.92,'True anchor unavailable under original support',transform=ax.transAxes,fontsize=8)
    ax.set(xticks=[0,1],xticklabels=['Observed anchor','10 fitted seeds'],ylabel='Native SOH',title='Anchor values at provided record 100',xlim=(-.4,1.4))
    ax=axes[0,1]
    masked_truth=np.where(valid,truth,np.nan)
    ax.plot(offsets,masked_truth,c='black',lw=1.7,label='Observed future')
    for values in prediction:
        ax.plot(offsets,np.where(valid,values,np.nan),c=COLORS[0],alpha=.10,lw=.6)
    ax.plot(offsets,np.where(valid,prediction.mean(0),np.nan),c=COLORS[0],label='Original mean across fitted seeds')
    if eligible:
        shifted=prediction-anchor[:,None]+true_anchor
        change_oracle=truth[None]+anchor[:,None]-true_anchor
        ax.plot(offsets,np.where(valid,shifted.mean(0),np.nan),c=COLORS[1],ls='--',label='True-anchor component oracle')
        ax.plot(offsets,np.where(valid,change_oracle.mean(0),np.nan),c=COLORS[2],ls=':',label='True-change component oracle')
        ax.scatter([0],[true_anchor],c='black',s=20)
    ax.set(title='Offline trajectory comparison',xlabel='Offset from provided record 100',ylabel='Native SOH')
    ax.legend(fontsize=7,loc='upper right')
    ax=axes[0,2]
    if eligible:
        errors=anchor-true_anchor
        ax.axhline(0,c='black',lw=.7);ax.bar(np.arange(10),errors,color=COLORS[0])
        ax.set(xticks=np.arange(10),xticklabels=list(map(str,SEEDS)),ylabel='Predicted − observed anchor',title='Anchor error in every seed')
        ax.tick_params(axis='x',rotation=65,labelsize=7)
    else:
        ax.text(.05,.5,'Anchor-error accounting unavailable',transform=ax.transAxes);ax.set_axis_off()
    ax=axes[1,0]
    original_error=prediction-truth[None]
    ax.axhline(0,c='black',lw=.7)
    ax.plot(offsets,np.where(valid,original_error.mean(0),np.nan),c=COLORS[0],label='Trajectory error')
    if eligible:
        delta_error=(prediction-anchor[:,None])-(truth-true_anchor)[None]
        ax.plot(offsets,np.where(valid,delta_error.mean(0),np.nan),c=COLORS[1],label='Future-change error')
        ax.fill_between(offsets,np.where(valid,delta_error.min(0),np.nan),
                        np.where(valid,delta_error.max(0),np.nan),color=COLORS[1],alpha=.12,label='Fitted-seed range')
    ax.set(title='Signed error across the observed future',xlabel='Offset from provided record 100',ylabel='Native SOH error');ax.legend(fontsize=7)
    ax=axes[1,1]
    for j,variant in enumerate(VARIANTS):
        vals=[risk.get((variant,key[0],w,key[1]),{}).get('MAE',np.nan) for w in WINDOWS]
        if not eligible and j==0:
            vals=[risk.get(('original_all576',key[0],w,key[1]),{}).get('MAE',np.nan) for w in WINDOWS]
        ax.bar(np.arange(len(WINDOWS))+(j-1)*.24,vals,width=.23,color=COLORS[j],label=LABELS[j])
    ax.set(xticks=np.arange(len(WINDOWS)),xticklabels=WINDOW_LABELS,ylabel='Native MAE',title='Within-cell errors on identical support')
    ax.tick_params(axis='x',rotation=35,labelsize=7);ax.legend(fontsize=6.5)
    ax=axes[1,2]
    if eligible:
        e=original_error[:,valid];a=anchor-true_anchor;d=e-a[:,None]
        terms=[float(np.mean(a*a)),float(np.mean(2*a*d.mean(1))),float(np.mean(d*d)),float(np.mean(e*e))]
        ax.bar(np.arange(4),terms,color=[COLORS[0],'#b5787a',COLORS[1],'#777777'])
        ax.axhline(0,c='black',lw=.7)
        ax.set(xticks=np.arange(4),xticklabels=['Anchor²','Cross term','Change²','Total MSE'],ylabel='Native squared SOH',title='MSE accounting retains compensation')
        ax.tick_params(axis='x',rotation=20,labelsize=8)
    else:
        ax.text(.04,.5,'No component oracle for this cell',transform=ax.transAxes);ax.set_axis_off()
    fig.savefig(target,dpi=135)
    plt.close(fig)


def plot_domain(pack, fold, names, risk, target):
    eligible=pack['anchor_valid'];truth=pack['true_anchor'];anchors=pack['anchor'];mean=anchors.mean(0)
    errors=anchors[:,eligible]-truth[eligible][None]
    positions=np.arange(len(names));fig,axes=plt.subplots(2,3,figsize=(14,8.3),constrained_layout=True)
    fig.suptitle(f'{fold}  |  {len(names)} batteries  |  ten fitted seeds per battery',fontsize=13)
    ax=axes[0,0];x=truth[eligible];y=mean[eligible]
    ax.scatter(x,y,c=COLORS[0],s=18)
    ax.vlines(x,anchors[:,eligible].min(0),anchors[:,eligible].max(0),color=COLORS[0],alpha=.2,lw=.8)
    limits=[min(x.min(),y.min())-.01,max(x.max(),y.max())+.01];ax.plot(limits,limits,c='black',ls='--',lw=.8)
    ax.set(xlabel='Observed anchor',ylabel='Predicted anchor',title=f'Observed and predicted anchor (n={len(x)})')
    ax=axes[0,1];ax.axhline(0,c='black',lw=.7)
    ax.scatter(positions[eligible],errors.mean(0),c=COLORS[0],s=15)
    ax.vlines(positions[eligible],errors.min(0),errors.max(0),color=COLORS[0],alpha=.25,lw=.7)
    ax.set(xlabel='All batteries in fixed identifier-hash order',ylabel='Native anchor error',title='Per-battery anchor errors and fitted-seed ranges')
    ax=axes[0,2];anchor_error=[];change_error=[]
    for i,name in enumerate(names):
        if eligible[i]:
            anchor_error.append(float(np.mean(np.abs(anchors[:,i]-truth[i]))))
            change_error.append(risk[(VARIANTS[1],fold,'full',name)]['MAE'])
    ax.scatter(anchor_error,change_error,c=COLORS[1],s=17)
    ax.set(xlabel='Mean absolute anchor error',ylabel='Future-change MAE',title='Individual level and change errors')
    ax=axes[1,0];data=[];labels=[]
    for w,label in zip(WINDOWS,WINDOW_LABELS):
        vals=[risk[('original_all576',fold,w,name)]['MAE'] for name in names if ('original_all576',fold,w,name) in risk]
        if vals:data.append(vals);labels.append(label+f'\nn={len(vals)}')
    ax.boxplot(data,tick_labels=labels,showfliers=True,flierprops=dict(marker='.',markersize=3))
    ax.set(ylabel='Per-battery native MAE',title='Error distribution by prediction window');ax.tick_params(axis='x',rotation=30,labelsize=7)
    ax=axes[1,1];data=[]
    for variant in VARIANTS:data.append([risk[(variant,fold,'full',name)]['MAE'] for i,name in enumerate(names) if eligible[i]])
    box=ax.boxplot(data,tick_labels=['Original','True-anchor oracle','True-change oracle'],patch_artist=True,
                   flierprops=dict(marker='.',markersize=3))
    for patch,color in zip(box['boxes'],COLORS):patch.set_facecolor(color);patch.set_alpha(.35)
    ax.set(ylabel='Per-battery native MAE',title=f'Paired component oracles (n={int(eligible.sum())})');ax.tick_params(axis='x',rotation=20,labelsize=7)
    ax=axes[1,2];gains=[]
    for i,name in enumerate(names):
        if eligible[i]:gains.append(risk[(VARIANTS[0],fold,'full',name)]['MAE']-risk[(VARIANTS[1],fold,'full',name)]['MAE'])
    ax.bar(np.arange(len(gains)),gains,color=[COLORS[2] if x>0 else '#bd8082' for x in gains]);ax.axhline(0,c='black',lw=.7)
    ax.set(xlabel='Eligible cells in fixed identifier-hash order',ylabel='Original − true-anchor-oracle MAE',title='Both improvements and counterexamples retained')
    fig.savefig(target,dpi=150);plt.close(fig)


def main():
    style();started=time.time()
    private=PRIVATE/'figures';private.mkdir(parents=True,exist_ok=True)
    rows=json.loads((PRIVATE/'PER_BATTERY_MEAN10.json').read_text())
    risk={(r['variant'],r['fold'],r['window'],r['battery_id']):r for r in rows}
    gallery=[];index=[]
    for path in sorted((PRIVATE/'arrays').glob('*.npz')):
        with np.load(path,allow_pickle=False) as archive:pack={key:archive[key].copy() for key in archive.files}
        fold=path.stem;order=sorted(range(len(pack['ids'])),key=lambda i:hashlib.sha256(str(pack['ids'][i]).encode()).hexdigest())
        for key in ('ids','truth','mask','true_anchor','anchor_valid'):pack[key]=pack[key][order]
        for key in ('prediction','anchor'):pack[key]=pack[key][:,order]
        names=list(map(str,pack['ids']));directory=private/fold;directory.mkdir(exist_ok=True)
        plot_domain(pack,fold,names,risk,directory/'DOMAIN_OVERVIEW.png')
        links=[]
        for i,name in enumerate(names):
            token=hashlib.sha256(name.encode()).hexdigest()[:12];filename=f'cell_{i+1:03d}_{token}.png'
            plot_cell(pack,i,(fold,name),risk,directory/filename,i+1)
            index.append(dict(fold=fold,battery_id=name,ordinal=i+1,relative_figure=f'{fold}/{filename}',anchor_observed=bool(pack['anchor_valid'][i])))
            links.append(f'<li><a href="{filename}">{i+1:03d} {html.escape(name)}</a></li>')
        page=f'<meta charset="utf-8"><title>{fold} diagnostics</title><h1>{fold}</h1><p>All cells retained. Oracle comparisons use only original legal anchor support. Seed ranges are not confidence intervals.</p><img src="DOMAIN_OVERVIEW.png" style="max-width:100%"><ul>'+''.join(links)+'</ul>'
        (directory/'index.html').write_text(page,encoding='utf-8');gallery.append(f'<li><a href="{fold}/index.html">{fold} — {len(names)} batteries</a></li>')
        print('PRIVATE_DIAGNOSTIC_PLOTS_COMPLETE',fold,len(names),flush=True)
    (private/'index.html').write_text('<meta charset="utf-8"><title>逐电池Flow诊断</title><h1>逐电池anchor与未来变化量诊断</h1><p>这些图包含私有电池标签，仅供离线诊断。全部576块保留。没有合法真实anchor的12块不生成分量oracle。</p><ul>'+''.join(gallery)+'</ul>',encoding='utf-8')
    (PRIVATE/'PRIVATE_FIGURE_INDEX.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
    assert len(index)==576
    receipt=dict(status='ALL_PRIVATE_DIAGNOSTIC_FIGURES_RENDERED',battery_figures=len(index),domain_overviews=10,
                 public_individual_labels_or_images=False,backend='Python_matplotlib_Agg_EDA',seconds=time.time()-started)
    (PUBLIC/'DIAGNOSTIC_FIGURE_INVENTORY.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
