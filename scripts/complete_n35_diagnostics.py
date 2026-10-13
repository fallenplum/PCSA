"""Post-fit evidence completion only; no forecasting fits, gates or core edits.

Fixed P3 cells plus the sole P1 admitted candidate. Source-only Ridge probes;
inner labels are diagnostic targets only. Resampling intervals describe the
finite inner battery population, not independent new-domain uncertainty.
"""
from n35_common import *
from run_n35_batch import get_data
from run_n35_p3 import extract, labels
from run_n35_p0 import probe, scores, savefig
from torch.utils.data import DataLoader
import gzip, warnings
import matplotlib.pyplot as plt


def gzwrite(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def ci(y,p):
    rng=np.random.default_rng(3407);ix=rng.integers(0,len(y),(200,len(y)))
    yy=y[ix];pp=p[ix];den=((yy-yy.mean(1,keepdims=True))**2).sum(1)
    rr=np.full(len(ix),np.nan);good=den>1e-12
    rr[good]=1-((yy-pp)**2).sum(1)[good]/den[good]
    v=rr[np.isfinite(rr)]
    interval=np.percentile(v,[2.5,97.5]) if len(v) else [np.nan,np.nan]
    return {'r2_ci_low':float(interval[0]),'r2_ci_high':float(interval[1]),
            'mae_ci_low':float(np.percentile(np.abs(yy-pp).mean(1),2.5)),
            'mae_ci_high':float(np.percentile(np.abs(yy-pp).mean(1),97.5)),
            'bootstrap_scope':'200 fixed-seed within-inner battery resamples; exploratory'}


def run():
    torch.set_num_threads(4);device=torch.device('cuda');lock=json.loads(LOCKPATH.read_text())
    folder=OUT/'P3_COMPLETION';folder.mkdir(exist_ok=True);marker=folder/'COMPLETE.json'
    if marker.exists():
        m=json.loads(marker.read_text())
        assert m['script_sha256']==sha(__file__) and m['lock_sha256']==sha(LOCKPATH)
        assert all(sha(ROOT/p)==s for p,s in m['artifact_sha256'].items())
        print('P3 completion reused with exact hashes');return
    cells=list(dict.fromkeys(lock['p3_cells']+json.loads((OUT/'P1/gate_status.json').read_text())['selected']))
    contract={'cells':cells,'rule':'fixed P3 list union P1 gate-admitted candidates; no P2 score selection',
              'forecast_training':False,'forecast_reevaluation':False,'probe':'StandardScaler(source train)+Ridge(alpha=1)',
              'random_control':'same architecture, seed3407, genuinely untrained weights',
              'saliency_samples':'deterministic first source-train and first inner battery; no future inputs',
              'perturbation':{'cycle_index':49,'normalized_coordinate_patch':7,'size':20,'epsilon':.01},
              'late_registration':'reporting-only extension after gates; does not add admissible cells or change decisions'}
    jwrite(folder/'DIAGNOSTIC_CONTRACT.json',contract)
    prows=[];predrows=[];salrows=[];rfrows=[];response=[];checkpoint_checks=[]
    for task in lock['tasks']:
        sets,_,_,_=get_data(task);yt,yi=labels(sets['train']),labels(sets['inner'])
        for ds in sets.values():ds.include_donor=False
        for cell in cells:
            m=json.loads((OUT/'P1'/cell/taskname(task)/'seed2024/manifest.json').read_text());cp=ROOT/m['checkpoint_path']
            assert sha(cp)==m['checkpoint_sha256']
            trained,_,_=build(cell,2024,device);state=torch.load(cp,map_location='cpu',weights_only=False)
            assert thash(state['state_dict'])==m['selected_state_hash'];trained.load_state_dict(state['state_dict']);trained.eval()
            random_model,_,_=build(cell,3407,device);random_model.eval()
            checkpoint_checks.append({'task':taskname(task),'cell':cell,'checkpoint_path':m['checkpoint_path'],
                                      'checkpoint_sha256':sha(cp),'state_hash_pass':True})
            ft,ids,dt=extract(trained,sets['train'],device);fi,iids,di=extract(trained,sets['inner'],device)
            rt,_,_=extract(random_model,sets['train'],device);ri,_,_=extract(random_model,sets['inner'],device)
            for view in ft:
                for control in ['trained','random_same_shape','feature_permuted']:
                    xf,xt=(rt[view],ri[view]) if control=='random_same_shape' else (ft[view],fi[view])
                    if control=='feature_permuted':
                        ix=np.arange(len(xf));jx=np.arange(len(xt))
                        for d in sorted(set(dt)):
                            g=np.flatnonzero(dt==d);ix[g]=np.roll(g,1)
                        for d in sorted(set(di)):
                            g=np.flatnonzero(di==d);jx[g]=np.roll(g,1)
                        xf,xt=xf[ix],xt[jx]
                    for label,(y,ma) in yt.items():
                        z,mb=yi[label]
                        if ma.sum()<6 or mb.sum()<3:continue
                        p=probe(xf[ma],y[ma],xt[mb],'ridge')
                        common={'task':taskname(task),'cell':cell,'view':view,'control':control,'target':label}
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore');metrics=scores(z[mb],p)
                        prows.append({**common,**metrics,**ci(z[mb],p),'checkpoint_sha256':sha(cp)})
                        for bid,domain,truth,pred in zip(np.asarray(iids)[mb],di[mb],z[mb],p):
                            predrows.append({**common,'battery_id':bid,'dataset':domain,'target_value':float(truth),
                                             'predicted_value':float(pred),'absolute_error':float(abs(truth-pred))})
            for split in ['train','inner']:
                raw=next(iter(DataLoader(sets[split],batch_size=1)));b=bdev(raw,device)
                for control in ['trained','random_same_shape','per_cycle_patch_misaligned']:
                    model=random_model if control=='random_same_shape' else trained;x=b['curves'].clone()
                    if control=='per_cycle_patch_misaligned':
                        a=x[:,:,:3].reshape(1,100,3,15,20)
                        ix=b['patch_permutation'][:,:,None,:,None].expand_as(a)
                        x[:,:,:3]=a.gather(3,ix).reshape(1,100,3,300)
                    x=x.detach().requires_grad_(True)
                    q,_=model(x,b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell))
                    grad=torch.autograd.grad(q.square().mean(),x)[0]
                    sal=grad[:,:,:3].abs().reshape(1,100,3,15,20).mean((0,2,4)).cpu().numpy()
                    for k in range(100):
                        for patch in range(15):salrows.append({'task':taskname(task),'cell':cell,'split':split,
                            'battery_id':raw['battery_id'][0],'control':control,'cycle_index':k,'patch':patch,
                            'gradient_absolute':float(sal[k,patch])})
                    with torch.no_grad():
                        xp=x.detach().clone();xm=x.detach().clone()
                        xp[:,49,:3,140:160]+=.01;xm[:,49,:3,140:160]-=.01
                        qp,_=model(xp,b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell))
                        qm,_=model(xm,b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell))
                        rp=model.representations(xp,b['physical'],b['cycle_mask'],**kwargs(b,cell))['fused']
                        rm=model.representations(xm,b['physical'],b['cycle_mask'],**kwargs(b,cell))['fused']
                        v=((rp-rm)/.02).norm(dim=-1)[0].cpu().numpy()
                        response.append({'task':taskname(task),'cell':cell,'split':split,'control':control,
                            'mean_abs_query_derivative_real_soh':float(((qp-qm)/.02).abs().mean()*.2),
                            'fused_encoder_cycles_with_response_gt_1e_5':int((v>1e-5).sum()),
                            'scope':'input sensitivity only; no proof of electrochemical mechanism'})
                        rfrows.extend({'task':taskname(task),'cell':cell,'split':split,'control':control,
                            'cycle_index':k,'fused_token_derivative_l2':float(v[k])} for k in range(100))
            del trained,random_model;torch.cuda.empty_cache()
        print(json.dumps({'diagnostics_task_complete':taskname(task),'probe_rows':len(prows)}),flush=True)
    cwrite(folder/'FROZEN_PROBES_WITH_CI.csv',prows);gzwrite(folder/'PROBE_BY_BATTERY.csv.gz',predrows)
    gzwrite(folder/'SALIENCY_TRAIN_RANDOM_MISALIGNED.csv.gz',salrows)
    cwrite(folder/'FINITE_DIFFERENCE_CYCLE_RESPONSE.csv',rfrows);cwrite(folder/'PERTURBATION_SUMMARY.csv',response)
    jwrite(folder/'CHECKPOINT_VERIFICATION.json',checkpoint_checks)
    selected=json.loads((OUT/'P1/gate_status.json').read_text())['selected'][0]
    fig,axes=plt.subplots(2,3,figsize=(11,5),sharex=True,sharey=True)
    for i,split in enumerate(['train','inner']):
        for j,control in enumerate(['trained','random_same_shape','per_cycle_patch_misaligned']):
            rr=[r for r in salrows if r['task']==taskname(lock['tasks'][0]) and r['cell']==selected and r['split']==split and r['control']==control]
            grid=np.array([r['gradient_absolute'] for r in rr]).reshape(100,15)
            im=axes[i,j].imshow(np.log10(grid+1e-12),aspect='auto',origin='lower',vmin=-10,vmax=-2,cmap='viridis')
            axes[i,j].set_title(f'{split}: {control}',fontsize=9)
            if i==1:axes[i,j].set_xlabel('Normalized-coordinate patch')
            if j==0:axes[i,j].set_ylabel('History cycle index')
    fig.subplots_adjust(right=.88,hspace=.28,wspace=.15);cax=fig.add_axes([.9,.16,.017,.68]);fig.colorbar(im,cax=cax,label='log10 absolute gradient')
    savefig('trained_random_misaligned_saliency')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,view in zip(axes,['local_patch','fused']):
        for control in ['trained','random_same_shape','feature_permuted']:
            rs=[r for r in prows if r['cell']==selected and r['view']==view and r['control']==control and r['target']=='delta_tau200']
            x=np.arange(len(rs));y=np.array([r['mae'] for r in rs]);lo=np.array([r['mae_ci_low'] for r in rs]);hi=np.array([r['mae_ci_high'] for r in rs])
            ax.errorbar(x,y,yerr=[y-lo,hi-y],marker='o',capsize=2,label=control)
        ax.set_xticks(x,[r['task'].replace('outer_','').replace('__inner_',' → ') for r in rs],rotation=20,ha='right',fontsize=7)
        ax.set_ylabel(f'{view}: Ridge MAE in real SOH');ax.set_yscale('log')
    axes[-1].legend(fontsize=7);savefig('l5_frozen_probe_mae_ci')
    jwrite(marker,{'status':'COMPLETE','forecast_fits':0,'forecast_evaluations':0,'probe_rows':len(prows),
        'battery_probe_rows':len(predrows),'saliency_rows':len(salrows),'verified_checkpoints':len(checkpoint_checks),
        'lock_sha256':sha(LOCKPATH),'script_sha256':sha(__file__),'artifact_sha256':{
            str(p.relative_to(ROOT)):sha(p) for p in folder.iterdir() if p.is_file() and p!=marker},
        'physical_coordinate':'normalized sampling coordinate only; SOC unverified','decision_changed':False})

if __name__=='__main__':run()
