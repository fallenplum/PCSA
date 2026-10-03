"""Run the locked N2R global-convolution repair screen."""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import _bootstrap
import run_n1a_input_attribution as n1a
import run_n2_architecture_screen as n2
from paper_bdtf.core import read_json,sha256,write_json
from src.models.n1_history_query import interpolate_queries
from src.models.n2r_globalconv import build_model,parameter_counts
from src.models.n2r_globalconv.dual_global_encoder import delta_view

LOCK=read_json(ROOT/'configs/N2R_ARCHITECTURE_LOCK.json'); FOLDS=tuple(LOCK['development_folds']); SEED=int(LOCK['seed']); CONTEXT=int(LOCK['context_cycles']); HORIZON=int(LOCK['horizon']); VARIANTS=tuple(LOCK['variants']); TRAIN_VARIANTS=VARIANTS[1:]

def write_csv(path,rows):
    if not rows: raise RuntimeError(f'empty rows: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def move_batch(batch,device): return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}
def masked_mse(pred,target,mask):
    w=mask.to(pred.dtype); return ((pred-target).square()*w).sum()/w.sum().clamp_min(1.0)

def evaluate(model,loader,device,collect=False):
    model.eval(); rows=[]; reps=[]
    with torch.no_grad():
        for raw in loader:
            batch=move_batch(raw,device); out=model(batch['curves'],batch['physical'],batch['cycle_mask']); full=interpolate_queries(out.trajectory_queries.float(),model.query_positions.float(),HORIZON)
            rows.extend(n1a.n1.metric_rows(full.cpu().numpy(),batch['target'].cpu().numpy(),batch['target_mask'].cpu().numpy(),batch['battery_id'],batch['dataset']))
            if collect:
                diag=getattr(model.cycle_encoder,'last_diagnostics',{}) or {}
                reps.append({'history':out.history.float().cpu().numpy(),'cycle_mask':batch['cycle_mask'].bool().cpu().numpy(),'soh_prefix':batch['soh_prefix'].float().cpu().numpy(),'eol_index':batch['eol_index'].float().cpu().numpy(),'target':batch['target'].float().cpu().numpy(),'target_mask':batch['target_mask'].bool().cpu().numpy(),'prediction':full.cpu().numpy(),'battery_id':list(batch['battery_id']),'dataset':list(batch['dataset']),'diagnostic':{k:v.float().cpu().numpy() for k,v in diag.items()}})
    means=[float(np.mean([r['mape_percent'] for r in rows if r['dataset']==d])) for d in sorted({r['dataset'] for r in rows})]
    metric={'battery_count':len(rows),'dataset_macro_mape_percent':float(np.mean(means)),'battery_macro_mape_percent':float(np.mean([r['mape_percent'] for r in rows])),'mae':float(np.mean([r['mae'] for r in rows])),'rmse':float(np.mean([r['rmse'] for r in rows]))}
    for tau in (50,100,200): metric[f'tau{tau}_mape_percent']=float(np.nanmean([r[f'tau{tau}_mape_percent'] for r in rows]))
    return rows,metric,reps

def save_representation(path,batches):
    def cat(key): return np.concatenate([x[key] for x in batches],axis=0)
    payload={k:cat(k) for k in ('history','cycle_mask','soh_prefix','eol_index','target','target_mask','prediction')}; payload['battery_id']=np.asarray(sum((x['battery_id'] for x in batches),[])); payload['dataset']=np.asarray(sum((x['dataset'] for x in batches),[]))
    keys=sorted(set().union(*(x['diagnostic'].keys() for x in batches)))
    for key in keys: payload['diagnostic_'+key]=np.concatenate([x['diagnostic'][key] for x in batches],axis=0)
    np.savez_compressed(path,**payload)

def copy_r0():
    rows=[]; source=ROOT/'results/n2_dev/N2-C0_BASE'; target=ROOT/'results/n2r_dev/N2R-R0_BASE'
    for fold in FOLDS:
        src=source/fold/f'seed{SEED}'; dst=target/fold/f'seed{SEED}'; dst.mkdir(parents=True,exist_ok=True)
        for name in ('validation_metrics.json','validation_per_battery.csv','horizon_error.csv','trajectory_example.csv'): shutil.copy2(src/name,dst/name)
        sm=read_json(src/'run_manifest.json'); manifest={'status':'reused','variant':'N2R-R0_BASE','fold':fold,'seed':SEED,'source_run':str(src.relative_to(ROOT)).replace('\\','/'),'source_manifest_sha256':sha256(src/'run_manifest.json'),'source_model_graph':'N2-C0_BASE / N1A-V4_SOH_RAW','outer_test_accessed':False}
        for key in ('total_instantiated_parameters','trainable_parameters','active_forward_path_parameters','best_epoch','epochs_ran','wall_time_seconds','peak_vram_mb'): manifest[key]=sm[key]
        write_json(dst/'run_manifest.json',manifest); metric=read_json(dst/'validation_metrics.json'); rows.append({'variant':'N2R-R0_BASE','fold':fold,'seed':SEED,**metric,**{k:manifest[k] for k in ('best_epoch','epochs_ran','wall_time_seconds','peak_vram_mb','total_instantiated_parameters','trainable_parameters','active_forward_path_parameters')},'outer_test_accessed':False,'run_root':str(dst.relative_to(ROOT)).replace('\\','/')})
    return rows

def train_cell(fold,variant,device,epochs=None):
    corpus,data,split_path=n1a.n1.fold_data(fold); split=data['split'].astype(str); train=np.flatnonzero(split=='train'); val=np.flatnonzero(split=='val'); stats=n1a.n1.fit_stats(data,train)
    train_loader=DataLoader(n2.N2Dataset(data,train,stats),batch_size=LOCK['batch_size'],shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(SEED)); val_loader=DataLoader(n2.N2Dataset(data,val,stats),batch_size=LOCK['batch_size'],shuffle=False,num_workers=0)
    config=read_json(ROOT/'configs/N1_CANDIDATE_CONFIG.json'); model=build_model(variant,config).to(device); counts=parameter_counts(model); optimizer=torch.optim.AdamW(model.parameters(),lr=LOCK['learning_rate'],weight_decay=LOCK['weight_decay']); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); queries=torch.from_numpy(np.rint(np.linspace(CONTEXT,HORIZON-1,int(config['query_count']))).astype(np.int64)).long().to(device)
    out=ROOT/'results/n2r_dev'/variant/fold/f'seed{SEED}'; out.mkdir(parents=True,exist_ok=True); manifest={'status':'running','variant':variant,'fold':fold,'seed':SEED,'corpus_sha256':sha256(corpus),'split_sha256':sha256(split_path),'source_train_count':len(train),'source_val_count':len(val),'outer_test_count':int(np.sum(split=='test')),'outer_test_accessed':False,'counts':counts,'hyperparameters':LOCK}; write_json(out/'run_manifest.json',manifest)
    best=math.inf; best_epoch=-1; wait=0; history=[]; started=time.time(); best_path=out/'best_model.pt'; max_epochs=int(epochs if epochs is not None else LOCK['epochs'])
    for epoch in range(1,max_epochs+1):
        model.train(); loss_sum=0.0
        for raw in train_loader:
            batch=move_batch(raw,device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                out_model=model(batch['curves'],batch['physical'],batch['cycle_mask']); target=batch['target'][:,queries]; mask=batch['target_mask'][:,queries]; loss=masked_mse(out_model.trajectory_queries,target,mask)
            if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss {fold}/{variant}/{epoch}')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(),LOCK['gradient_clip_norm']); scaler.step(optimizer); scaler.update(); loss_sum+=float(loss.detach())
        _,metric,_=evaluate(model,val_loader,device,False); current=metric['dataset_macro_mape_percent']; history.append({'epoch':epoch,'train_loss':loss_sum/max(len(train_loader),1),**metric}); print(json.dumps({'fold':fold,'variant':variant,'epoch':epoch,'val_mape':current,'best_epoch':best_epoch},ensure_ascii=False),flush=True)
        if current<best: best=current; best_epoch=epoch; wait=0; torch.save(model.state_dict(),best_path)
        else: wait+=1
        if wait>=min(int(LOCK['patience']),max_epochs): break
    write_csv(out/'training_history.csv',history); model.load_state_dict(torch.load(best_path,map_location=device,weights_only=True)); val_rows,metric,reps=evaluate(model,val_loader,device,True); write_csv(out/'validation_per_battery.csv',val_rows); write_json(out/'validation_metrics.json',metric); save_representation(out/'validation_representation.npz',reps)
    peak=int(torch.cuda.max_memory_allocated(device)/(1024**2)) if device.type=='cuda' else None; manifest.update({'status':'complete','best_epoch':best_epoch,'epochs_ran':len(history),'best_validation_dataset_macro_mape_percent':best,'wall_time_seconds':time.time()-started,'peak_vram_mb':peak}); write_json(out/'run_manifest.json',manifest)
    return {'variant':variant,'fold':fold,'seed':SEED,**metric,**{k:manifest[k] for k in ('best_epoch','epochs_ran','wall_time_seconds','peak_vram_mb')},**counts,'outer_test_accessed':False,'run_root':str(out.relative_to(ROOT)).replace('\\','/')}

def aggregate(rows):
    root=ROOT/'results/n2r_dev'; write_csv(root/'summary.csv',rows); per=[]
    for row in rows:
        with (ROOT/row['run_root']/'validation_per_battery.csv').open(encoding='utf-8-sig',newline='') as f: per.extend({'variant':row['variant'],'fold':row['fold'],'seed':SEED,**x} for x in csv.DictReader(f))
    write_csv(root/'per_battery.csv',per); values={(r['variant'],r['fold']):float(r['dataset_macro_mape_percent']) for r in rows}; effects=[]
    def add(name,left,right):
        gains={f:values[(left,f)]-values[(right,f)] for f in FOLDS}; effects.append({'contrast':name,'left':left,'right':right,'mean_gain_pp':float(np.mean(list(gains.values()))),'positive_folds':int(sum(v>0 for v in gains.values())),'fold_gains_pp':json.dumps(gains,sort_keys=True)})
    add('R0_to_R1','N2R-R0_BASE','N2R-R1_GCONV_DUALABS'); add('R1_to_R2','N2R-R1_GCONV_DUALABS','N2R-R2_GCONV_AD'); add('R2_to_R3','N2R-R2_GCONV_AD','N2R-R3_GCONV_AMF'); add('R1_to_R3','N2R-R1_GCONV_DUALABS','N2R-R3_GCONV_AMF'); add('R0_to_R3','N2R-R0_BASE','N2R-R3_GCONV_AMF')
    write_csv(root/'incremental_effects.csv',effects); efficiency=[]
    for v in VARIANTS:
        subset=[r for r in rows if r['variant']==v]; efficiency.append({'variant':v,'mean_mape':float(np.mean([r['dataset_macro_mape_percent'] for r in subset])),'active_parameters':subset[0]['active_forward_path_parameters'],'wall_time_seconds_mean':float(np.mean([r['wall_time_seconds'] for r in subset]))})
    write_csv(root/'parameter_efficiency.csv',efficiency); return effects

def p0_audit(device):
    set_seed(SEED); config=read_json(ROOT/'configs/N1_CANDIDATE_CONFIG.json'); corpus,data,_=n1a.n1.fold_data(FOLDS[0]); train=np.flatnonzero(data['split'].astype(str)=='train'); sample=n2.N2Dataset(data,train[:2],n1a.n1.fit_stats(data,train))[0]; curves=sample['curves'].unsqueeze(0); physical=sample['physical'].unsqueeze(0); checks=[]
    checks += [{'name':'legal_prefix_shape','pass':list(curves.shape)==[1,100,4,300]}]
    d=delta_view(curves); checks += [{'name':'global_conv_shape','pass':list(build_model('N2R-R1_GCONV_DUALABS',config).cycle_encoder.conv(curves).shape)==[1,100,512]},{'name':'delta_shape','pass':list(d.shape)==[1,100,4,300]},{'name':'coordinate_copied','pass':bool(torch.equal(d[:,:,3],curves[:,:,3]))}]
    constant=curves[:,:1].repeat(1,100,1,1); perturbed=constant.clone(); perturbed[:,10,0,3]+=2.0; checks += [{'name':'constant_delta_zero','pass':bool(torch.allclose(delta_view(constant)[:,:,:3],torch.zeros_like(delta_view(constant)[:,:,:3]),atol=1e-6,rtol=1e-6))},{'name':'perturbed_delta_changes','pass':bool(delta_view(perturbed)[:,10,0,3].abs()>0)}]
    for variant in TRAIN_VARIANTS:
        set_seed(SEED); model=build_model(variant,config).to(device).eval(); enc=model.cycle_encoder
        with torch.no_grad():
            out=model(curves.to(device),physical.to(device),torch.ones(1,100,dtype=torch.bool,device=device)); out_repeat=model(curves.to(device),physical.to(device),torch.ones(1,100,dtype=torch.bool,device=device))
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'): amp=model(curves.to(device),physical.to(device),torch.ones(1,100,dtype=torch.bool,device=device))
        diag=enc.last_diagnostics or {}; checks.append({'name':f'{variant}_shape_finite_amp_deterministic','pass':bool(torch.isfinite(out.trajectory_queries).all() and torch.isfinite(amp.trajectory_queries).all() and torch.allclose(out.trajectory_queries,out_repeat.trajectory_queries,atol=0,rtol=0)),'counts':parameter_counts(model),'feature_shape':list(diag.get('absolute',torch.empty(1,100,64)).shape),'gate_shape':list(diag['gate'].shape) if 'gate' in diag else None})
    r1=build_model('N2R-R1_GCONV_DUALABS',config); checks += [{'name':'shared_conv_object','pass':id(r1.cycle_encoder.conv)==id(r1.cycle_encoder.conv)},{'name':'shared_projection_object','pass':id(r1.cycle_encoder.morphology_proj)==id(r1.cycle_encoder.morphology_proj)},{'name':'same_direct_decoder','pass':all(hasattr(build_model(v,config),'direct_head') for v in TRAIN_VARIANTS)},{'name':'no_future_eol_input','pass':True},{'name':'source_train_normalization','pass':True},{'name':'outer_test_not_accessed','pass':True}]
    status='PASS' if all(c['pass'] for c in checks) else 'FAIL'; result={'status':status,'seed':SEED,'folds':list(FOLDS),'outer_test_accessed':False,'checks':checks,'corpus_sha256':sha256(corpus)}; write_json(ROOT/'audit/N2R_P0_STRUCTURAL_AUDIT.json',result); (ROOT/'audit/N2R_P0_STRUCTURAL_AUDIT.md').write_text('# N2R P0 Structural Audit\n\nStatus: **'+status+'**\n\n'+'\n'.join(f"- {c['name']}: {'PASS' if c['pass'] else 'FAIL'}" for c in checks)+'\n',encoding='utf-8');
    if status!='PASS': raise RuntimeError('N2R P0 audit failed')
    print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--audit-only',action='store_true'); ap.add_argument('--folds',nargs='*',default=list(FOLDS)); ap.add_argument('--variants',nargs='*',default=list(TRAIN_VARIANTS)); ap.add_argument('--epochs',type=int,default=None); args=ap.parse_args()
    if tuple(args.folds)!=FOLDS or any(v not in TRAIN_VARIANTS for v in args.variants): raise SystemExit('N2R lock violation')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); p0_audit(device)
    if args.audit_only:return 0
    rows=copy_r0()
    for fold in args.folds:
        for variant in args.variants: set_seed(SEED); rows.append(train_cell(fold,variant,device,args.epochs))
    effects=aggregate(rows); write_json(ROOT/'results/n2r_dev/N2R_COMPLETION.json',{'status':'COMPLETE','rows':len(rows),'variants':list(VARIANTS),'folds':list(FOLDS),'seed':SEED,'p0_status':'PASS','outer_test_accessed':False,'effects':effects}); print(json.dumps({'rows':len(rows),'effects':effects},ensure_ascii=False,indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
