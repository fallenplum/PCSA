"""Frozen complete-decoder diagnostics; no new forecasting architecture or updates."""
from collections import defaultdict
import csv,json,hashlib
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import n44b_common as c

SEEDS=(4401,4402,4403)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def metric(pred,pack):
    return c.metrics_prior.metrics(pred,pack['target'],pack['target_mask'],pack['battery_id'],pack['dataset'])[0]

def forward_parts(model,curves,physical,mask,anchor):
    n=model.native;b=len(curves)
    soc=n.soc_patch_encoder(curves,mask)
    raw=n.intra_embed(n.intra_flatten(curves))
    for layer in n.intra_MLP:raw=layer(raw)
    soh=n.feature_embed(physical)
    result=decode(model,raw,soh,soc,mask,anchor)
    result.update(soc=soc,temporal_raw=raw,soh_embedding=soh)
    return result

def decode(model,raw,soh,soc,mask,anchor):
    n=model.native;b=len(raw)
    cond=n.aging_condition_embed(torch.zeros(b,1,n.d_llm,device=raw.device))
    source=torch.cat([raw+soh,soc],1);source=n.source_norm(source+n.pe(source))
    cross=n._get_cross_attention_mask(torch.cat([mask,torch.ones_like(soc[:,:,0])],-1),n.num_query)
    query=n.learnable_queries[None].expand(b,-1,-1)+n.aging_condition_query_linear(cond)
    h=n.decoder(query,source,condition_embed=cond,cross_mask=cross)
    query_memory=n._unit_norm_keep_dir(n.query_generator(h));slots=n._unit_norm_keep_dir(n.M_val)
    weights=n.compute_sparse_attention(query_memory,slots,k=n.top_k);retrieved=weights@slots
    direct=n.output_projection(h.reshape(b,-1));gate=n.gating_network(torch.cat([direct,retrieved],-1))
    prediction=n.output_extrapolation(direct if model.no_memory else direct+gate*retrieved).float()+anchor.float()[:,None]
    return dict(prediction=prediction,direct=direct,retrieved=retrieved,gate=gate,weights=weights,
        query_memory=query_memory,source_temporal=source[:,:100],source_soc=source[:,100:])

def collect(model,dataset,device):
    model.eval();store=defaultdict(list)
    with torch.no_grad():
        for i,raw in enumerate(c.DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)):
            b=c.bdev(raw,device);parts=forward_parts(model,b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            if i==0:
                original,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
                assert torch.max(torch.abs(original-parts['prediction']))<1e-6,'DIAGNOSTIC_FORWARD_CHANGED'
            for key,v in parts.items():store[key].append(v.detach().cpu().numpy())
            for key in ('target','target_mask','cycle_mask','anchor_soh','soh_prefix'):store[key].append(raw[key].numpy())
            for key in ('battery_id','dataset'):store[key].extend(raw[key])
    result={k:np.concatenate(v) if k not in ('battery_id','dataset') else np.asarray(v,str) for k,v in store.items()}
    result['target_mask'][:,:100]=False
    return result

def donor_indices(domains,seed):
    donor=np.arange(len(domains));rng=np.random.default_rng(seed)
    for domain in sorted(set(domains)):
        indices=np.flatnonzero(domains==domain)
        if len(indices)>1:
            shuffled=rng.permutation(indices);donor[shuffled]=np.roll(shuffled,1)
    return donor

def evaluate_memory(model,packs,run,device):
    mean_memory=packs['train']['retrieved'].mean(0);rows=[];usage=[];batteries=[]
    n=model.native;slots=n._unit_norm_keep_dir(n.M_val).detach().cpu().numpy()
    for split,pack in packs.items():
        w=pack['weights'];gate=pack['gate'];r=pack['retrieved'];d=pack['direct']
        indices=np.argsort(w,axis=1)[:,-2:][:,::-1];entropy=-(w*np.log(np.maximum(w,1e-12))).sum(1)
        for domain in sorted(set(pack['dataset'])):
            ix=np.flatnonzero(pack['dataset']==domain);mass=w[ix].mean(0);counts=np.bincount(indices[ix,0],minlength=64)
            usage.append({'split':split,'domain':domain,'battery_count':len(ix),'memory_forecast_active':not model.no_memory,
                'mean_query_top2_entropy':float(entropy[ix].mean()),'mean_top1_weight':float(w[ix].max(1).mean()),
                'slot_mass_entropy':float(-(mass*np.log(np.maximum(mass,1e-12))).sum()),
                'top1_unique_slots':int(np.count_nonzero(counts)),'slot_mass':json.dumps(mass.tolist()),
                'top1_counts':json.dumps(counts.tolist()),'gate_mean':float(gate[ix].mean()),
                'gate_between_battery_std':float(gate[ix].mean(1).std()),
                'correction_over_direct_norm':float(np.mean(np.linalg.norm(gate[ix]*r[ix],axis=1)/np.maximum(np.linalg.norm(d[ix],axis=1),1e-9)))})
        for i,bid in enumerate(pack['battery_id']):
            batteries.append({'split':split,'battery_id':bid,'dataset':pack['dataset'][i],
                'memory_active':not model.no_memory,'top1':int(indices[i,0]),'top2':int(indices[i,1]),
                'top1_weight':float(w[i].max()),'entropy':float(entropy[i]),'gate_mean':float(gate[i].mean())})
        if split=='train':continue
        modes=[('factual',0,None)]
        if not model.no_memory:
            modes.extend([('off_same_weights',0,np.zeros_like(r)),('source_mean',0,np.broadcast_to(mean_memory,r.shape)),
                ('uniform_top2',0,slots[indices].mean(1))])
            for seed in SEEDS:modes.append(('within_domain_wrong_retrieval',seed,r[donor_indices(pack['dataset'],seed)]))
        for mode,seed,alternative in modes:
            if mode=='factual':pred=pack['prediction']
            else:
                pred=[]
                with torch.no_grad():
                    for start in range(0,len(r),32):
                        sl=slice(start,start+32);direct=torch.from_numpy(d[sl]).to(device);retrieved=torch.from_numpy(np.array(alternative[sl],copy=True)).to(device)
                        gates=n.gating_network(torch.cat([direct,retrieved],-1))
                        out=n.output_extrapolation(direct+gates*retrieved).float()+torch.from_numpy(pack['anchor_soh'][sl]).to(device)[:,None]
                        pred.append(out.cpu().numpy())
                pred=np.concatenate(pred)
            for item in metric(pred,pack):rows.append(dict(split=split,intervention=mode,permutation_seed=seed,**item))
    c.cwrite(run/'MEMORY_USAGE.csv',usage);c.cwrite(run/'MEMORY_BY_BATTERY.csv',batteries);c.cwrite(run/'MEMORY_INTERVENTIONS.csv',rows)

def pooled(pack,key):
    x=pack[key].astype(np.float64)
    if x.shape[1]==100:
        mask=pack['cycle_mask'].astype(float)[...,None];mean=(x*mask).sum(1)/mask.sum(1).clip(1)
        var=(((x-mean[:,None])**2)*mask).sum(1)/mask.sum(1).clip(1)
        return np.c_[mean,np.sqrt(var)]
    return np.c_[x.mean(1),x.std(1)]

def gram(x):
    x=np.asarray(x,np.float64);x=x.reshape(len(x),-1);x=x-x.mean(0);return x@x.T

def centered(k):return k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()

def ucenter(k):
    k=k.copy();np.fill_diagonal(k,0);n=len(k)
    k=k-k.sum(0)[None,:]/(n-2)-k.sum(1)[:,None]/(n-2)+k.sum()/((n-1)*(n-2));np.fill_diagonal(k,0)
    return k

def cka(x,y):
    if len(x)<4:return dict(cka=float('nan'),debiased_cka=float('nan'),n=len(x))
    k,l=gram(x),gram(y);kc,lc=centered(k),centered(l);ku,lu=ucenter(k),ucenter(l)
    norm=np.sqrt((kc*kc).sum()*(lc*lc).sum());unorm=np.sqrt((ku*ku).sum()*(lu*lu).sum())
    return dict(cka=float((kc*lc).sum()/norm) if norm>1e-15 else float('nan'),
        debiased_cka=float((ku*lu).sum()/unorm) if unorm>1e-15 else float('nan'),n=len(x))

def analyze_views(model,packs,run,device):
    similarities=[];probes=[];interventions=[]
    source=packs['train'];source_domains=sorted(set(source['dataset']))
    def controls(pack,domain):
        s=pack['soh_prefix'].astype(np.float64)
        if domain:s=np.c_[s,np.stack([pack['dataset']==d for d in source_domains],1)]
        return s
    for representation in ('pooled_pre','pooled_post','flatten_post'):
        views={}
        for split,pack in packs.items():
            views[split]=(pooled(pack,'soc'),pooled(pack,'temporal_raw')) if representation=='pooled_pre' else (
                (pooled(pack,'source_soc'),pooled(pack,'source_temporal')) if representation=='pooled_post' else
                (pack['source_soc'].reshape(len(pack['soc']),-1),pack['source_temporal'].reshape(len(pack['soc']),-1)))
        for split,pack in packs.items():
            sx,tx=views[split];similarities.append(dict(split=split,scope='all',representation=representation,adjustment='none',**cka(sx,tx)))
            for domain in sorted(set(pack['dataset'])):
                ix=pack['dataset']==domain
                similarities.append(dict(split=split,scope=domain,representation=representation,adjustment='none',**cka(sx[ix],tx[ix])))
        if representation=='flatten_post':continue
        for use_domain in (False,True):
            cx=controls(source,use_domain);models=[make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(cx,v) for v in views['train']]
            for split in ('val','inner'):
                sx,tx=views[split];cx=controls(packs[split],use_domain)
                similarities.append(dict(split=split,scope='all',representation=representation,
                    adjustment='source_fit_SOH_domain' if use_domain else 'source_fit_SOH',
                    **cka(sx-models[0].predict(cx),tx-models[1].predict(cx))))
    # Source-trained cross-view probes: no future target labels are passed to Ridge.
    for target,other in [('soc','temporal_raw'),('temporal_raw','soc')]:
        sy=pooled(source,target);ym=sy.mean(0);ys=sy.std(0);keep=ys>1e-6;ys=ys[keep]
        y=(sy[:,keep]-ym[keep])/ys
        for capacity in ('SOH_only','SOH_plus_other_view'):
            def inputs(pack):return pack['soh_prefix'] if capacity=='SOH_only' else np.c_[pack['soh_prefix'],pooled(pack,other)]
            probe=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(inputs(source),y)
            for split in ('val','inner'):
                yt=(pooled(packs[split],target)[:,keep]-ym[keep])/ys;yp=probe.predict(inputs(packs[split]))
                probes.append(dict(split=split,predicted_view=target,inputs=capacity,target_dimensions=int(keep.sum()),
                    standardized_mse=float(np.mean((yp-yt)**2)),r2=float(r2_score(yt,yp,multioutput='variance_weighted'))))
    # Preserve all 130 tokens and the entire complete decoder. Only battery correspondence changes.
    for split in ('val','inner'):
        pack=packs[split];n=len(pack['soc'])
        for seed in SEEDS:
            ds=donor_indices(pack['dataset'],seed);dt=donor_indices(pack['dataset'],seed+100)
            for mode in ('SOC_wrong','temporal_RAW_wrong','both_independent_wrong','both_same_wrong'):
                si=ds if mode in ('SOC_wrong','both_independent_wrong','both_same_wrong') else np.arange(n)
                ti=(ds if mode=='both_same_wrong' else dt) if mode in ('temporal_RAW_wrong','both_independent_wrong','both_same_wrong') else np.arange(n)
                preds=[]
                with torch.no_grad():
                    for start in range(0,n,32):
                        sl=slice(start,start+32)
                        tensor=lambda a:torch.from_numpy(np.array(a,copy=True)).to(device)
                        out=decode(model,tensor(pack['temporal_raw'][ti[sl]]),tensor(pack['soh_embedding'][sl]),
                            tensor(pack['soc'][si[sl]]),tensor(pack['cycle_mask'][sl]),tensor(pack['anchor_soh'][sl]))
                        preds.append(out['prediction'].cpu().numpy())
                for item in metric(np.concatenate(preds),pack):interventions.append(dict(split=split,intervention=mode,permutation_seed=seed,
                    moved_SOC_fraction=float(np.mean(si!=np.arange(n))),moved_temporal_fraction=float(np.mean(ti!=np.arange(n))),**item))
    c.cwrite(run/'VIEW_SIMILARITY.csv',similarities);c.cwrite(run/'CROSS_VIEW_PROBES.csv',probes);c.cwrite(run/'VIEW_INTERVENTIONS.csv',interventions)

def parameter_group(name):
    name=name.removeprefix('native.');first=name.split('.')[0]
    if first=='soc_patch_encoder':return 'SOC_encoder'
    if first in ('intra_embed','intra_MLP'):return 'temporal_RAW_encoder'
    if first=='feature_embed':return 'SOH_embedding'
    if first in ('trajectory_encoder','trajectory_decoder','life_predictor'):return 'trajectory_teacher'
    if first in ('M_val','query_generator','gating_network'):return 'memory_query_gate'
    if first in ('output_projection','output_extrapolation'):return 'forecast_projection_head'
    return 'decoder_conditions_source_norm'

def gradient_probe(model,dataset,run,device):
    generator=torch.Generator().manual_seed(4410)
    loader=c.DataLoader(dataset,batch_size=32,shuffle=True,num_workers=0,generator=generator)
    names,params=zip(*model.named_parameters());groups={g:[i for i,n in enumerate(names) if parameter_group(n)==g] for g in set(map(parameter_group,names))};groups['ALL']=list(range(len(names)))
    output=[];batches=[];factors=(1.,100.,10.)
    for batch,raw in enumerate(loader):
        if batch>=4:break
        model.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.Dropout):layer.eval()
        model.zero_grad(set_to_none=True);b=c.bdev(raw,device);mask=b['target_mask'].clone();mask[:,:100]=0
        pred,aux=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],target=b['target'],target_mask=mask)
        losses=[((pred-b['target']).square()*mask.float()).sum()/mask.sum().clamp_min(1),aux['recovery'],aux['alignment']]
        grads=[torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True) if loss.requires_grad else (None,)*len(params) for loss in losses]
        def dot(a,b,ix):
            values=[(grads[a][i].float()*grads[b][i].float()).sum() for i in ix if grads[a][i] is not None and grads[b][i] is not None]
            return float(torch.stack(values).sum()) if values else 0.
        domain_counts={d:raw['dataset'].count(d) for d in sorted(set(raw['dataset']))}
        for group,ix in sorted(groups.items()):
            dots=np.array([[dot(a,b,ix) for b in range(3)] for a in range(3)])
            norm=np.sqrt(np.maximum(np.diag(dots),0));weighted=norm*np.asarray(factors);total=float(np.sqrt(max(0,np.asarray(factors)@dots@np.asarray(factors))))
            item={'batch':batch,'group':group,'prediction_grad_norm':float(norm[0]),'recovery_grad_norm':float(norm[1]),'alignment_grad_norm':float(norm[2]),
                'weighted_prediction_norm':float(weighted[0]),'weighted_recovery_norm':float(weighted[1]),'weighted_alignment_norm':float(weighted[2]),
                'combined_norm':total,'clip1_scale_if_this_group_only':min(1.,1./max(total,1e-12))}
            for a,b,label in [(0,1,'prediction_recovery'),(0,2,'prediction_alignment'),(1,2,'recovery_alignment')]:
                item[label+'_cosine']=float(dots[a,b]/(norm[a]*norm[b])) if norm[a]*norm[b]>1e-20 else float('nan')
                item[label+'_shared_parameter_numel']=sum(params[i].numel() for i in ix if grads[a][i] is not None and grads[b][i] is not None)
            output.append(item)
        batches.append({'batch':batch,'source_indices':json.dumps(raw['source_index'].tolist()),'domains':json.dumps(domain_counts),
            'prediction_loss':float(losses[0].detach()),'recovery_loss':float(losses[1].detach()),'alignment_loss':float(losses[2].detach()),
            'scope':'FP32 source-train selected-state probe; dropout off, no optimizer step'})
        del pred,aux,losses,grads;model.zero_grad(set_to_none=True)
    model.eval();c.cwrite(run/'GRADIENT_GROUPS.csv',output);c.cwrite(run/'GRADIENT_BATCHES.csv',batches)

def analyze(model,sets,stats,task,cell,run,device):
    packs={split:collect(model,ds,device) for split,ds in sets.items()}
    for split,pack in packs.items():
        rows=metric(pack['prediction'],pack);c.cwrite(run/f'{split.upper()}_FACTUAL_METRICS.csv',rows)
        if split in ('val','inner'):
            origin=c.ROOT/'results/n44_bmf_core/diagnostic'/cell/c.taskname(task)/'seed2024'
            prior=read(origin/('metrics_by_battery.csv' if split=='inner' else 'source_validation_metrics_by_battery.csv'))
            ref={r['battery_id']:float(r['mape_percent']) for r in prior}
            assert max(abs(float(r['mape_percent'])-ref[r['battery_id']]) for r in rows)<1e-8
    evaluate_memory(model,packs,run,device)
    analyze_views(model,packs,run,device)
    gradient_probe(model,sets['train'],run,device)
    if cell=='M0':
        from n44m_shift import input_shift
        input_shift(sets,stats,task,run)
    c.jwrite(run/'ANALYSIS_SCOPE.json',{'decoder_changed':False,'future_labels_in_input':False,
        'future_teacher_input_on':'source-train gradient probe only','weights_saved':False,
        'permutation_repeats_not_training_seeds':list(SEEDS),'CKA_not_mutual_information':True,
        'arrays_storage':'RAM only; compact metric tables retained'})
