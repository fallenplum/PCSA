"""Exactly 18 new residual fits, reusing the frozen ET and OOF predictions."""
from datetime import datetime,timezone
import copy
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import time
import traceback
import numpy as np
import torch
from torch import nn
from frozen_wave_core import normalize_wave,folds
from mechanism_core import ROOT,PREVIOUS,ARMS,read,save,sha,net,metric,ids_hash,permutation,assemble_oof,residual_target

def main():
    if (ROOT/'RUN_STARTED.json').exists():raise RuntimeError('One-shot round already started; no automatic repeat')
    cfg=read(ROOT/'protocol.json');lock=read(ROOT/'EXECUTION_LOCK.json')
    amendment=read(ROOT/'IMPLEMENTATION_AMENDMENT.json') if (ROOT/'IMPLEMENTATION_AMENDMENT.json').exists() else {'hashes':{}}
    for name,h in lock['hashes'].items():assert sha(ROOT/name)==amendment['hashes'].get(name,h),name
    assert read(ROOT/'TESTS_DONE.json')['status']=='PASS'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
        kernel.SetPriorityClass.restype=wintypes.BOOL
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x4000):raise ctypes.WinError(ctypes.get_last_error())
    start=time.monotonic();started=datetime.now(timezone.utc).isoformat()
    save('RUN_STARTED.json',{'pid':os.getpid(),'started_utc':started,'protocol_sha256':sha(ROOT/'protocol.json'),'one_shot':True,'CPU_threads':1,'priority':'BELOW_NORMAL','GPU':False})
    private=ROOT/'local_private';private.mkdir(exist_ok=True);(ROOT/'units').mkdir(exist_ok=True)
    manifest=read(ROOT/'REUSED_INPUTS_MANIFEST.json')
    for f in manifest:
        p=PREVIOUS/f['previous_relative_path'];assert sha(p)==f['sha256'] and p.stat().st_size==f['bytes'],str(p)
    data={};audits=[]
    for source in ('HUST','MATR'):
        with np.load(PREVIOUS/f'local_private/physical_{source}_K100.npz',allow_pickle=False) as z:
            W=z['W'];S=z['S'];y=z['y'];cells=list(z['cells'])
        lookup={n:i for i,n in enumerate(cells)}
        indices={r:np.array([lookup[n] for n in sorted(names)]) for r,names in cfg['roles'][source].items()}
        fit=indices['fit'];train_cells=[cells[i] for i in fit]
        with np.load(PREVIOUS/f'local_private/normalizers_{source}.npz',allow_pickle=False) as z:
            Wz=normalize_wave(W,z['wave_mean'],z['wave_std']);Sz=((S-z['stats_mean'])/z['stats_std']).astype(np.float32)
        donor,pa=permutation(cells,cfg['roles'][source],source,cfg['permutation']['master_seed'])
        assert pa==[r for r in read(ROOT/'PERMUTATION_AUDIT.json') if r['source']==source]
        fd=read(PREVIOUS/f'OOF_FOLDS_{source}.json');assert len(fd)==3
        targets={};bases={};oofs={}
        for seed in cfg['seeds']:
            pp=[]
            for j,held in enumerate(folds(train_cells)):
                assert fd[j]['fold']==j and fd[j]['held_cells']==[train_cells[i] for i in held]
                meta=read(PREVIOUS/f'units/OOF_{source}_{seed}_{j}.json')
                held_names=fd[j]['held_cells'];other=[n for n in train_cells if n not in set(held_names)]
                assert meta['held_cells_sha256']==ids_hash(held_names) and meta['train_cells_sha256']==ids_hash(other)
                assert meta['no_cell_overlap'] and not meta['other_roles_in_fold_training']
                with np.load(PREVIOUS/f'local_private/OOF_{source}_{seed}_{j}.npz',allow_pickle=False) as z:pp.append(z['log_prediction'])
            oof=assemble_oof(train_cells,fd,pp);oofs[seed]=oof
            target,mu,std=residual_target(np.log(y[fit]),oof);targets[seed]=(torch.tensor(target,dtype=torch.float32),mu,std)
            with np.load(PREVIOUS/f'local_private/ExtraTrees_{source}_{seed}.npz',allow_pickle=False) as z:bases[seed]=z['log_prediction']
            audits.append({'source':source,'seed':seed,'fit_n':len(fit),'fit_cells_sha256':ids_hash(train_cells),
                           'OOF_prediction_sha256':hashlib.sha256(oof.astype('<f8').tobytes()).hexdigest(),
                           'raw_residual_target_sha256':hashlib.sha256((np.log(y[fit])-oof).astype('<f8').tobytes()).hexdigest(),
                           'target_uses_full_fit_ET':False,'all_folds_FIT_only':True,'all_previous_hashes_verified':True})
        data[source]={'wt':torch.from_numpy(Wz),'st':torch.from_numpy(Sz),'y':y,'cells':cells,'indices':indices,'donor':donor,'targets':targets,'bases':bases,'oofs':oofs}
        del W,S,Wz,Sz
    save('REUSE_AND_TARGET_AUDIT.json',audits)
    units=[];failures=[]
    def progress(obj):
        (ROOT/'CURRENT_UNIT.json').write_text(json.dumps(obj),encoding='utf-8');print(json.dumps(obj),flush=True)
    def run_unit(source,arm,seed):
        if time.monotonic()-start>870:raise TimeoutError('900s total budget, 30s analysis reserve')
        d=data[source];fit=d['indices']['fit'];select=d['indices']['select'];target,mu,std=d['targets'][seed]
        t=time.monotonic();history=[];best=None;best_score=float('inf');best_epoch=None;checks=0;updates=0;orderhash=hashlib.sha256()
        torch.manual_seed(seed);rng=np.random.default_rng(seed);model=net(arm)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['optimization']['lr'],weight_decay=cfg['optimization']['weight_decay'])
        def predict_residual(ids):
            model.eval();parts=[]
            with torch.no_grad():
                for batch in np.array_split(ids,max(1,(len(ids)+7)//8)):
                    wi=d['donor'][batch] if arm==ARMS[2] else batch
                    parts.append(model(d['wt'][wi],d['st'][batch],torch.ones(len(batch),100,dtype=torch.bool)).numpy())
            return np.concatenate(parts)*std+mu
        for epoch in range(1,121):
            if time.monotonic()-start>870 or time.monotonic()-t>cfg['runtime']['per_neural_fit_seconds']:break
            model.train();order=rng.permutation(len(fit));orderhash.update(order.astype('<i8').tobytes());total=0.
            for local in np.array_split(order,max(1,(len(order)+7)//8)):
                batch=fit[local];wi=d['donor'][batch] if arm==ARMS[2] else batch
                opt.zero_grad();p=model(d['wt'][wi],d['st'][batch],torch.ones(len(batch),100,dtype=torch.bool));loss=((p-target[local])**2).mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();updates+=1;total+=float(loss.detach())*len(batch)
            entry={'epoch':epoch,'train_loss':total/len(fit)}
            if epoch in cfg['optimization']['selection_epochs']:
                score=metric(d['y'][select],d['bases'][seed][select]+predict_residual(select))['mape_percent'];entry['selection_mape']=score;checks+=1
                if score<best_score:best_score=score;best=copy.deepcopy(model.state_dict());best_epoch=epoch
            history.append(entry)
            if epoch%20==0:progress({'source':source,'arm':arm,'seed':seed,'epoch':epoch,'completed_units':len(units),'unit_seconds':time.monotonic()-t,'pid':os.getpid()})
        if best is None:raise TimeoutError('No selection checkpoint before budget')
        model.load_state_dict(best);residual=predict_residual(np.arange(len(d['cells'])))
        prediction=residual+d['bases'][seed]
        if not np.isfinite(prediction).all():raise RuntimeError('Nonfinite prediction')
        with (private/f'prediction_{source}_{arm}_{seed}.npz').open('xb') as f:np.savez_compressed(f,log_prediction=prediction,residual_prediction=residual,cells=np.array(d['cells']))
        torch.save(best,private/f'weights_{source}_{arm}_{seed}.pt')
        save(f'local_private/history_{source}_{arm}_{seed}.json',history)
        last=float(np.mean([r['train_loss'] for r in history[-20:]]));before=float(np.mean([r['train_loss'] for r in history[-40:-20]])) if len(history)>=40 else None
        change=abs(last-before)/max(before,1e-6) if before is not None else None
        row={'source':source,'arm':arm,'seed':seed,'status':'COMPLETE' if len(history)==120 else 'INCONCLUSIVE_BUDGET',
             'epochs':len(history),'selection_checks':checks,'selected_epoch':best_epoch,'best_selection_mape':best_score,
             'updates':updates,'parameters':sum(p.numel() for p in model.parameters()),'train_order_sha256':orderhash.hexdigest(),
             'actual_seconds':time.monotonic()-t,'approx_MACs_per_cell':cfg['estimated_MACs_per_cell'][arm],
             'train_loss_last20':last,'train_loss_previous20':before,'relative_train_loss_change':change,
             'stability_flag_diagnostic_only':bool(change is not None and change<=.1),
             'residual_target':'FIT-cell OOF; unchanged from previous round','full_fit_ET_used_for_target':False,
             'calibration_or_development_used_for_selection':False,'weights':'local_private only'}
        save(f'units/{source}_{arm}_{seed}.json',row);units.append(row);print(json.dumps({'UNIT_COMPLETE':row}),flush=True)
    def attempt(source,arm,seed):
        try:run_unit(source,arm,seed)
        except Exception:failures.append({'source':source,'arm':arm,'seed':seed,'error':traceback.format_exc()});print(json.dumps(failures[-1]),flush=True)
    # A first, then lock strongest non-wave baseline without any dev/calibration score.
    for source in ('HUST','MATR'):
        for seed in cfg['seeds']:attempt(source,ARMS[0],seed)
    if len(units)==6 and all(r['status']=='COMPLETE' for r in units):
        old=read(ROOT/'EXISTING_BASELINE_SELECTION.json');chosen={};rankings={}
        for source in ('HUST','MATR'):
            candidates={}
            for name in ('Ridge','ExtraTrees','stats_mlp'):
                candidates['previous_stats_mlp' if name=='stats_mlp' else name]=float(np.mean([float(r['mape_percent']) for r in old if r['source']==source and r['model']==name]))
            candidates[ARMS[0]]=float(np.mean([r['best_selection_mape'] for r in units if r['source']==source]))
            ranked=sorted(candidates.items(),key=lambda x:(x[1],x[0]));chosen[source]=ranked[0][0];rankings[source]=[{'model':n,'mean_selection_MAPE':v} for n,v in ranked]
        save('BASELINE_SELECTION_LOCK.json',{'locked_utc':datetime.now(timezone.utc).isoformat(),'A_units_complete':6,'B_C_fits_started':0,'dev_or_calibration_metrics_used':False,'selected':chosen,'rankings':rankings,'rule':cfg['baseline_selection']})
        for source in ('HUST','MATR'):
            for seed in cfg['seeds']:
                for arm in ARMS[1:]:attempt(source,arm,seed)
    else:failures.append({'error':'A incomplete: no baseline selection lock and no B/C fits'})
    unchanged=[]
    for f in manifest:
        p=PREVIOUS/f['previous_relative_path'];ok=sha(p)==f['sha256'] and p.stat().st_size==f['bytes'];unchanged.append({'previous_relative_path':f['previous_relative_path'],'unchanged':ok})
    save('REUSED_INPUTS_UNCHANGED.json',unchanged);save('NEURAL_UNITS.json',units);save('FAILURES.json',failures)
    report={'status':'COMPLETE' if len(units)==18 and not failures and all(u['status']=='COMPLETE' for u in units) and all(r['unchanged'] for r in unchanged) else 'INCONCLUSIVE_FAILURE_OR_BUDGET',
            'units':len(units),'complete_units':sum(u['status']=='COMPLETE' for u in units),'new_neural_fits':len(units),
            'new_ET_or_Ridge_fits':0,'new_raw_cache_extractions':0,'reused_full_ET':6,'reused_OOF_ET':18,
            'elapsed_seconds':time.monotonic()-start,'started_utc':started,'ended_utc':datetime.now(timezone.utc).isoformat(),
            'device':'CPU','threads':1,'priority':'BELOW_NORMAL','GPU_used':False,'official_test_read_or_scores':0,
            'failures':len(failures),'reused_inputs_all_unchanged':all(r['unchanged'] for r in unchanged)}
    save('RUN_DONE.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
