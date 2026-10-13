"""Fixed post-training diagnostics; labels never choose features or architecture."""
from n35_common import *
from run_n35_p0 import probe,scores,savefig,FIG
from run_n35_batch import get_data,evaluate,collect,compare
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

def extract(model,ds,device):
    features={};ids=[];domains=[]
    with torch.no_grad():
        for raw in DataLoader(ds,batch_size=32):
            b=bdev(raw,device);r=model.representations(b['curves'],b['physical'],b['cycle_mask'],**kwargs(b,model.cell))
            h=r['fused']+model.base.position
            for block in model.base.history_blocks:h,_,_=block(h,~b['cycle_mask'].bool())
            r['fused']=model.base.history_norm(h)
            for key,x in r.items():
                if x is None:continue
                if key=='local_patch':v=x.mean(1)
                else:
                    w=b['cycle_mask'][:,:,None].to(x.dtype);v=(x*w).sum(1)/w.sum(1).clamp_min(1)
                features.setdefault(key,[]).append(v.cpu().numpy())
            ids.extend(raw['battery_id']);domains.extend(raw['dataset'])
    return {k:np.concatenate(v) for k,v in features.items()},ids,np.asarray(domains)
def labels(ds):
    rows=ds.rows;target=torch.stack([r['target'] for r in rows]).numpy();mask=torch.stack([r['target_mask'] for r in rows]).numpy();anchor=np.array([float(r['anchor_soh']) for r in rows])
    out={}
    for tau in [50,100,200,400]:
        y=(target[:,100+tau]-anchor)*.2;out[f'delta_tau{tau}']=(y,mask[:,100+tau]);out[f'rate_tau{tau}']=(-y/tau,mask[:,100+tau])
    # Fixed source-only rank4 polynomial basis label. A fit to future labels
    # is an auxiliary supervision target, never an observable model feature.
    coeff=[];valid=[];t=np.arange(100,5000)/4999.;basis=np.stack([t**i for i in range(1,5)],1)
    for y,m,a in zip(target,mask,anchor):
        good=m[100:]
        if good.sum()<100:coeff.append(np.full(4,np.nan));valid.append(False)
        else:coeff.append(np.linalg.lstsq(basis[good],(y[100:][good]-a)*.2,rcond=None)[0]);valid.append(True)
    coeff=np.asarray(coeff)
    for i in range(4):out[f'future_rank4_coefficient{i}']=(coeff[:,i],np.asarray(valid))
    return out
def run(lock,device):
    marker=OUT/'P3/COMPLETE.json'
    if marker.exists():return
    prows=[];counter=[];response=[];missing=[];drifts=[]
    # Fixed in implementation/lock prior to fits; no selection by inner scores.
    cells=lock['p3_cells']
    for task in lock['tasks']:
        sets,_,_,_=get_data(task);yt,yi=labels(sets['train']),labels(sets['inner'])
        for ds in sets.values():ds.include_donor=False
        signal={}
        for split,ds in sets.items():
            arr=np.stack([r['curves'][:,:3].numpy() for r in ds.rows]);soh=np.stack([r['soh_prefix'].numpy() for r in ds.rows]);domains=np.asarray([r['dataset'] for r in ds.rows])
            for d in sorted(set(domains)):
                subset=arr[domains==d];means=subset.reshape(-1,100,3,15,20).mean(-1);delta=means[:,-10:].mean(1)-means[:,:5].mean(1)
                drifts.append({'task':taskname(task),'split':split,'dataset':d,'normalized_signal_mean':float(subset.mean()),'normalized_signal_std':float(subset.std()),'patch_delta_variance':float(delta.var()),'early_soh_slope_real':float(((soh[domains==d,49]-soh[domains==d,0])*.2/49).mean()),'battery_count':int((domains==d).sum()),'scope':'descriptive input drift, no selector fitting'})
            signal[split]=(arr.mean((0,1,3)),arr.std((0,1,3)));del arr
        drifts.append({'task':taskname(task),'split':'train_to_inner','dataset':task['inner_holdout'],'standardized_mean_drift_l2':float(np.linalg.norm((signal['inner'][0]-signal['train'][0])/np.maximum(signal['train'][1],1e-8)))})
        for cell in cells:
            runpath=OUT/'P1'/cell/taskname(task)/'seed2024';mp=runpath/'manifest.json'
            if not mp.exists() or json.loads(mp.read_text())['status']!='COMPLETE':missing.append({'task':taskname(task),'cell':cell,'status':'BLOCKED_NO_CHECKPOINT'});continue
            manifest=json.loads(mp.read_text());checkpoint=ROOT/manifest['checkpoint_path']
            if not checkpoint.exists() or sha(checkpoint)!=manifest['checkpoint_sha256']:missing.append({'task':taskname(task),'cell':cell,'status':'BLOCKED_CHECKPOINT_UNAVAILABLE'});continue
            model,_,_=build(cell,2024,device);state=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(state['state_dict']);model.eval()
            assert thash(state['state_dict'])==manifest['selected_state_hash']
            ft,ids,dt=extract(model,sets['train'],device);fi,iids,di=extract(model,sets['inner'],device)
            random_model,_,_=build(cell,3407,device);random_model.eval()
            rt,_,_=extract(random_model,sets['train'],device);ri,_,_=extract(random_model,sets['inner'],device)
            del random_model
            for view in ft:
                xf,xt=ft[view],fi[view]
                for control in ['trained','random_same_shape','feature_permuted']:
                    if control=='random_same_shape':
                        xx,zz=rt[view],ri[view]
                    elif control=='feature_permuted':
                        ix=np.arange(len(xf));jx=np.arange(len(xt))
                        for d in sorted(set(dt)):
                            group=np.flatnonzero(dt==d);ix[group]=np.roll(group,1)
                        for d in sorted(set(di)):
                            group=np.flatnonzero(di==d);jx[group]=np.roll(group,1)
                        xx,zz=xf[ix],xt[jx]
                    else:xx,zz=xf,xt
                    for label,(a,ma) in yt.items():
                        b,mb=yi[label]
                        if ma.sum()<6 or mb.sum()<3:continue
                        predicted=probe(xx[ma],a[ma],zz[mb],'ridge')
                        prows.append({'task':taskname(task),'cell':cell,'view':view,'control':control,'target':label,'scope':'source-train fitted linear probe; inner-domain assessed','checkpoint_sha256':manifest['checkpoint_sha256'],**scores(b[mb],predicted)})
            # Fixed-weight counterfactuals assessed ONLY on source validation.
            # These are OOD interventions, distinct from retrained controls.
            loader=DataLoader(sets['val'],batch_size=32)
            for modality in ['none','V','I','Q','SOH_history_keep_anchor','permute_V','permute_I','permute_Q','permute_SOH_history_keep_anchor']:
                rows=[]
                with torch.no_grad():
                    for raw in loader:
                        b=bdev(raw,device);x=b['curves'].clone();p=b['physical'].clone()
                        if modality in ['V','I','Q']:x[:,:,['V','I','Q'].index(modality)]=0
                        if modality=='SOH_history_keep_anchor':p[:,:,0]=0
                        if modality.startswith('permute_'):
                            ix=b['cycle_permutation']
                            if modality=='permute_SOH_history_keep_anchor':p[:,:,0]=p[:,:,0].gather(1,ix)
                            else:
                                c=['V','I','Q'].index(modality[8:]);x[:,:,c]=x[:,:,c].gather(1,ix[:,:,None].expand_as(x[:,:,c]))
                        q,_=model(x,p,b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell));full=n1a.interpolate_queries(q,model.query_positions,5000)
                        m=b['target_mask'].clone();m[:,:100]=False
                        rows.extend(n32.metric_rows_with_horizons(full.cpu().numpy(),b['target'].cpu().numpy(),m.cpu().numpy(),b['battery_id'],b['dataset']))
                counter.append({'task':taskname(task),'cell':cell,'zero_modality':modality,'scope':'source-validation fixed checkpoint OOD counterfactual; not retrained','mape_percent':n32.metric_summary(rows)['dataset_macro_mape_percent']})
            # Source-train-only saliency on a deterministic first battery.
            raw=next(iter(DataLoader(sets['train'],batch_size=1)));b=bdev(raw,device);x=b['curves'].clone().requires_grad_(True)
            q,_=model(x,b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell));loss=q.square().mean();grad=torch.autograd.grad(loss,x)[0]
            sal=grad[:,:,:3].abs().reshape(1,100,3,15,20).mean((0,2,4)).cpu().numpy()
            for k in range(100):
                for p in range(15):response.append({'task':taskname(task),'cell':cell,'cycle':k,'patch':p,'input_gradient_abs':float(sal[k,p]),'scope':'first source-train battery; descriptive saliency'})
            print(json.dumps({'P3_complete':cell,'task':taskname(task),'probe_rows':len(prows)}),flush=True)
            del model
            if device.type=='cuda':torch.cuda.empty_cache()
            cwrite(OUT/'P3/FROZEN_REPRESENTATION_PROBES.csv',prows);cwrite(OUT/'P3/FIXED_WEIGHT_INPUT_COUNTERFACTUALS.csv',counter);cwrite(OUT/'P3/PATCH_CYCLE_SALIENCY.csv',response)
    jwrite(OUT/'P3/CHECKPOINT_BLOCKS.json',missing);cwrite(OUT/'P3/DOMAIN_INPUT_DRIFT.csv',drifts)
    rows=collect('P1');complete=[r for r in rows if r['status']=='COMPLETE'];cells_order=lock['primary_cells']
    means=[np.mean([r['inner_holdout_mape_percent'] for r in complete if r['cell']==c]) if any(r['cell']==c for r in complete) else np.nan for c in cells_order]
    fig,ax=plt.subplots(figsize=(12,8));ax.barh(range(len(cells_order)),means);ax.set_yticks(range(len(cells_order)),[c[:36] for c in cells_order],fontsize=8);ax.set_xlabel('Four-task inner MAPE (%)');ax.invert_yaxis();savefig('p1_registered_matrix')
    fig,ax=plt.subplots(figsize=(12,6));matrix=[]
    for c in cells_order:
        matrix.append([next((b['inner_holdout_mape_percent']-r['inner_holdout_mape_percent'] for b in complete for r in complete if b['cell']=='B0_EXACT_SADT' and r['cell']==c and b['task']==r['task']==taskname(t)),np.nan) for t in lock['tasks']])
    im=ax.imshow(matrix,aspect='auto',cmap='coolwarm');ax.set_yticks(range(len(cells_order)),[c[:32] for c in cells_order],fontsize=7);ax.set_xticks(range(4),[taskname(t).replace('outer_','').replace('__inner_','→') for t in lock['tasks']],rotation=25,ha='right');fig.colorbar(im,ax=ax,label='Paired gain (pp)');savefig('p1_gain_heatmap')
    for name,cs in [('dual_necessity',['B0_EXACT_SADT','F0_GLOBAL_NULL_BRANCH','F1_DUAL_TCN_LATE','F3_GLOBAL_CAPACITY_MATCHED','F10_DUAL_LOCAL_NULL_CONTROL','F11_DUAL_SOH_ONLY']),('patch_identity',['L3_PATCH_DILATED_TCN','L7_TCN_BROKEN_PATCH_ALIGNMENT','L8_TCN_NO_PATCH_ID','L9_TCN_EARLY_PATCH_MEAN'])]:
        fig,ax=plt.subplots(figsize=(8,4));values=[np.mean([r['inner_holdout_mape_percent'] for r in complete if r['cell']==c]) for c in cs];ax.bar(range(len(cs)),values);ax.set_xticks(range(len(cs)),cs,rotation=25,ha='right',fontsize=8);ax.set_ylabel('Four-task MAPE (%)');savefig(name)
    fig,ax=plt.subplots(figsize=(7,4))
    for c in ['B0_EXACT_SADT','L3_PATCH_DILATED_TCN','F1_DUAL_TCN_LATE']:
        rr=[]
        for task in lock['tasks']:
            p=OUT/'P1'/c/taskname(task)/'seed2024/metric_by_horizon.csv'
            if p.exists():rr+=list(csv.DictReader(p.open(encoding='utf-8-sig')))
        ax.plot([50,100,200,400],[np.nanmean([float(r['mape_percent']) for r in rr if int(r['tau'])==t]) for t in [50,100,200,400]],marker='o',label=c)
    ax.set_xlabel('Future cycle gap');ax.set_ylabel('MAPE (%)');ax.legend(fontsize=8);savefig('horizon_comparison')
    fig,ax=plt.subplots(figsize=(8,4))
    for c in ['B0_EXACT_SADT','L3_PATCH_DILATED_TCN','F1_DUAL_TCN_LATE']:
        pp=[r for r in prows if r['cell']==c and r['view']=='fused' and r['control']=='trained'];ax.plot([50,100,200,400],[np.nanmean([r['r2'] for r in pp if r['target']==f'delta_tau{t}']) for t in [50,100,200,400]],marker='o',label=c)
    ax.set_xlabel('Future cycle gap');ax.set_ylabel('Frozen fused probe R²');ax.legend(fontsize=8);savefig('frozen_probe')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,k,label in zip(axes,['wall_time_seconds','active_params','peak_vram_bytes'],['Training time (s)','Active parameters','Peak VRAM (bytes)']):
        ax.scatter([r[k] for r in complete],[r['inner_holdout_mape_percent'] for r in complete],s=15);ax.set_xlabel(label);ax.set_ylabel('Inner MAPE (%)')
    savefig('resource_pareto')
    rf=json.loads((OUT/'P0/RECEPTIVE_FIELD_TEST.json').read_text());fig,ax=plt.subplots(figsize=(8,3))
    for i,r in enumerate(rf):ax.scatter(r['changed_cycles'],[i]*len(r['changed_cycles']),s=20,label=r['kind'])
    ax.set_yticks(range(len(rf)),[r['kind'] for r in rf]);ax.set_xlabel('Cycles affected by cycle-50 perturbation');savefig('synthetic_receptive_field')
    fig,ax=plt.subplots(figsize=(12,4));ax.axis('off')
    nodes=[(.01,.70,'V/I/Q + normalized coordinate\n[B,100,4,300]'),(.28,.70,'GlobalConv\n300 → 75 → 19 → 8'),(.28,.20,'Local patches: 15 × 20\nFixed patch across100 cycles\nTCN k5, dilation1/2/4'),(.60,.48,'Fusion → shared Transformer4\nMasked cycle mean'),(.83,.48,'Direct128 residual\n+ observed SOH100')]
    for x,y,t in nodes:ax.text(x,y,t,ha='left',va='center',fontsize=9,bbox={'boxstyle':'round,pad=.5','facecolor':'#eef4fa','edgecolor':'#43688f'},transform=ax.transAxes)
    for a,b in [((.21,.70),(.27,.70)),((.13,.62),(.27,.28)),((.49,.70),(.60,.52)),((.49,.23),(.60,.44)),((.80,.48),(.82,.48))]:ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':'#43688f'})
    ax.set_title('N35 encoder-only audit: identical history backbone, queries, anchor and decoder');savefig('encoder_dataflow')
    cwrite(OUT/'P3/INFORMATION_BOTTLENECK_2X2.csv',[{'input':'SOH-only' if c in ['B1_SOH_ONLY_SAME_BACKBONE','F11_DUAL_SOH_ONLY'] else 'SOH+VIQ','encoder':'SADT' if c.startswith('B') else 'dual','cell':c,'mape_percent':float(np.mean([r['inner_holdout_mape_percent'] for r in complete if r['cell']==c])),'scope':'descriptive; dual mechanism not assumed verified'} for c in ['B0_EXACT_SADT','B1_SOH_ONLY_SAME_BACKBONE','F1_DUAL_TCN_LATE','F11_DUAL_SOH_ONLY']])
    jwrite(OUT/'P3/INFORMATION_BOTTLENECK_2X2.json',{'status':'EXPLORATORY_UNLESS_P2_GATE_PASS','cells':{'SADT_full':'B0_EXACT_SADT','SADT_soh':'B1_SOH_ONLY_SAME_BACKBONE','dual_full':'F1_DUAL_TCN_LATE','dual_soh':'F11_DUAL_SOH_ONLY'},'physical_alignment':'UNTESTABLE_IN_CANONICAL'})
    jwrite(marker,{'status':'COMPLETE_WITH_EXPLICIT_BLOCKS' if missing else 'COMPLETE','checkpoint_blocks':len(missing),'probe_rows':len(prows),'outer_test_evaluated':False})
if __name__=='__main__':run(json.loads(LOCKPATH.read_text()),torch.device('cuda'))
