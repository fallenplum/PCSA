"""26 frozen feature fits plus24 neural fits. Resumable completed units; no test data."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
from torch import nn
from wave_core import ROOT,ARMS,SmallModel,folds,fit_wave_scaler,normalize_wave,sha,read,save


def ids_hash(names):return hashlib.sha256(json.dumps(sorted(names)).encode()).hexdigest()
def metric(y,logp):
    p=np.exp(np.clip(logp,-10,20));e=np.abs(p-y)
    return {'mape_percent':float(100*np.mean(e/y)),'mae_cycles':float(e.mean()),
            'rmse_cycles':float(np.sqrt(np.mean((p-y)**2))),'risk20':float(np.mean(e/y>.2))}


def cache_save(path,**arrays):
    with Path(path).open('xb') as stream:np.savez_compressed(stream,**arrays)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume-known-stopped',action='store_true');args=ap.parse_args()
    if (ROOT/'RUN_DONE.json').exists():print('REUSE_COMPLETED_SCREEN');return
    if (ROOT/'RUN_LOCK.json').exists() and not args.resume_known_stopped:
        raise RuntimeError('Existing run lock: inspect PID/checkpoint; never duplicate an active run')
    cfg=read(ROOT/'protocol.json');lock=read(ROOT/'EXECUTION_LOCK.json')
    assert sha(ROOT/'protocol.json')==lock['protocol_sha256'] and sha(ROOT/'wave_core.py')==lock['core_sha256']
    implementation=read(ROOT/'IMPLEMENTATION_LOCK.json')
    assert sha(ROOT/'run_screen.py')==implementation['runner_sha256']
    assert read(ROOT/'TESTS_DONE.json')['status']=='PASS'
    data_done=read(ROOT/'DATA_DONE.json');assert data_done['status']=='COMPLETE'
    save('RUN_LOCK.json',{'pid':os.getpid(),'status':'running','protocol_sha256':lock['protocol_sha256']})
    torch.set_num_threads(2);start=time.monotonic();stage=Path(cfg['stage1_root']);sys.path.insert(0,str(stage))
    assert sha(stage/'baselines.py')==implementation['frozen_baselines_sha256']
    spec=importlib.util.spec_from_file_location('frozen_wave_baselines',stage/'baselines.py')
    baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
    private=ROOT/'local_private';private.mkdir(exist_ok=True);(ROOT/'units').mkdir(exist_ok=True)
    baseline_units=[];oof_audit=[];neural_units=[];failures=[];normalizers=[];neural_start=None
    new_feature_fits=0;new_neural_fits=0
    def allowed():return time.monotonic()-start+data_done['elapsed_seconds']<cfg['budgets_seconds']['total']
    for cache in data_done['caches']:
        source=cache['source'];path=ROOT/cache['cache'];assert sha(path)==cache['sha256']
        with np.load(path,allow_pickle=False) as z:
            assert str(z['protocol_sha256'])==lock['protocol_sha256']
            W=z['W'];F=z['F'];S=z['S'];y=z['y'];cells=list(z['cells'])
        lookup={name:i for i,name in enumerate(cells)}
        indices={role:np.array([lookup[n] for n in sorted(names)]) for role,names in cfg['roles'][source].items()}
        train=indices['fit'];select=indices['select'];train_cells=[cells[i] for i in train]
        assert len(train)==len(set(train)) and not set(train)&set(np.concatenate([v for k,v in indices.items() if k!='fit']))
        mean_w,std_w=fit_wave_scaler(W[train]);Wz=normalize_wave(W,mean_w,std_w)
        mean_s=S[train].mean(0);std_s=np.maximum(S[train].std(0),1e-6);Sz=(S-mean_s)/std_s
        normal_path=private/f'normalizers_{source}.npz'
        if not normal_path.exists():cache_save(normal_path,wave_mean=mean_w,wave_std=std_w,stats_mean=mean_s,stats_std=std_s)
        normalizers.append({'source':source,'fit_n':len(train),'fit_cells_sha256':ids_hash(train_cells),
                            'normalizer_sha256':sha(normal_path),'calibration_or_development_used':False})
        wt=torch.tensor(Wz);st=torch.tensor(Sz,dtype=torch.float32);logy=np.log(y)
        # Ridge is deterministic; no repeated equivalent seeds.
        ridge_path=private/f'Ridge_{source}.npz'
        if not ridge_path.exists():
            t=time.monotonic();scaler,model,warn=baseline.fit_model('Ridge',F[train],y[train],42)
            logp=np.log(baseline.predict(scaler,model,F));cache_save(ridge_path,log_prediction=logp)
            row={'source':source,'model':'Ridge','seed':42,'kind':'full_fit','n_train':len(train),
                 'seconds':time.monotonic()-t,'warnings':warn,'selection':metric(y[select],logp[select])}
            save(f'units/Ridge_{source}.json',row);new_feature_fits+=1
        baseline_units.append(read(ROOT/f'units/Ridge_{source}.json'))
        public_folds=[{'fold':j,'held_cells':[train_cells[i] for i in held]} for j,held in enumerate(folds(train_cells))]
        save('OOF_FOLDS_'+source+'.json',public_folds)
        for seed in cfg['seeds']:
            base_path=private/f'ExtraTrees_{source}_{seed}.npz'
            unit_name=f'units/ExtraTrees_{source}_{seed}.json'
            if not base_path.exists():
                t=time.monotonic();scaler,model,warn=baseline.fit_model('ExtraTrees',F[train],y[train],seed)
                base=np.log(baseline.predict(scaler,model,F));cache_save(base_path,log_prediction=base)
                save(unit_name,{'source':source,'model':'ExtraTrees','seed':seed,'kind':'full_fit',
                     'n_train':len(train),'seconds':time.monotonic()-t,'warnings':warn,
                     'selection':metric(y[select],base[select])});new_feature_fits+=1
            base=np.load(base_path)['log_prediction'];baseline_units.append(read(ROOT/unit_name))
            oof=np.empty(len(train))
            for j,held in enumerate(folds(train_cells)):
                subset=np.setdiff1d(np.arange(len(train)),held)
                assert not set(subset)&set(held)
                fold_path=private/f'OOF_{source}_{seed}_{j}.npz';meta_name=f'units/OOF_{source}_{seed}_{j}.json'
                if not fold_path.exists():
                    if not allowed():raise TimeoutError('Total frozen compute cap')
                    t=time.monotonic();scaler,model,warn=baseline.fit_model('ExtraTrees',F[train[subset]],y[train[subset]],seed)
                    prediction=np.log(baseline.predict(scaler,model,F[train[held]]));cache_save(fold_path,log_prediction=prediction)
                    save(meta_name,{'source':source,'seed':seed,'fold':j,'n_train':len(subset),'n_held':len(held),
                         'train_cells_sha256':ids_hash([train_cells[i] for i in subset]),
                         'held_cells_sha256':ids_hash([train_cells[i] for i in held]),
                         'no_cell_overlap':True,'other_roles_in_fold_training':False,'seconds':time.monotonic()-t})
                    new_feature_fits+=1
                oof[held]=np.load(fold_path)['log_prediction'];oof_audit.append(read(ROOT/meta_name))
            residual=logy[train]-oof
            assert np.isfinite(oof).all() and len(residual)==len(train)
            if neural_start is None:neural_start=time.monotonic()
            for arm in ARMS:
                unit_name=f'units/{source}_{arm}_{seed}.json';pred_path=private/f'prediction_{source}_{arm}_{seed}.npz'
                if (ROOT/unit_name).exists():neural_units.append(read(ROOT/unit_name));continue
                if not allowed() or time.monotonic()-neural_start>cfg['budgets_seconds']['neural_total']:
                    failures.append({'source':source,'arm':arm,'seed':seed,'error':'phase budget before unit'});continue
                t=time.monotonic();hist=[];best=None;best_score=float('inf');best_epoch=None;checks=0;order_hash=hashlib.sha256()
                try:
                    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=SmallModel(arm)
                    opt=torch.optim.AdamW(model.parameters(),lr=cfg['optimization']['lr'],weight_decay=cfg['optimization']['weight_decay'])
                    target_raw=residual if arm=='et_wave_residual' else logy[train]
                    mu=float(target_raw.mean());std=max(float(target_raw.std()),1e-6)
                    target=torch.tensor((target_raw-mu)/std,dtype=torch.float32)
                    def predict(global_ids):
                        model.eval();parts=[]
                        with torch.no_grad():
                            for batch in np.array_split(global_ids,max(1,(len(global_ids)+7)//8)):
                                mask=torch.ones(len(batch),100,dtype=torch.bool)
                                parts.append(model(wt[batch],st[batch],mask).numpy())
                        pred=np.concatenate(parts)*std+mu
                        return pred+base[global_ids] if arm=='et_wave_residual' else pred
                    for epoch in range(1,cfg['optimization']['epochs']+1):
                        if not allowed() or time.monotonic()-t>cfg['budgets_seconds']['per_neural_fit']:
                            break
                        model.train();order=rng.permutation(len(train));order_hash.update(order.astype('<i8').tobytes());total=0.
                        for local_ids in np.array_split(order,max(1,(len(order)+7)//8)):
                            batch=train[local_ids];mask=torch.ones(len(batch),100,dtype=torch.bool)
                            opt.zero_grad();p=model(wt[batch],st[batch],mask);loss=((p-target[local_ids])**2).mean()
                            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(loss.detach())*len(batch)
                        loss_value=total/len(train);entry={'epoch':epoch,'train_loss':loss_value}
                        if epoch in cfg['optimization']['selection_epochs']:
                            score=metric(y[select],predict(select))['mape_percent'];entry['selection_mape']=score;checks+=1
                            if score<best_score:best_score=score;best=copy.deepcopy(model.state_dict());best_epoch=epoch
                        hist.append(entry)
                        if epoch%10==0:
                            progress={'source':source,'arm':arm,'seed':seed,'epoch':epoch,'best_selection_mape':best_score if best else None,
                                      'unit_seconds':time.monotonic()-t,'finished_neural_units':len(neural_units),'pid':os.getpid()}
                            save('CURRENT_UNIT.json',progress);print(json.dumps(progress),flush=True)
                    if best is None:best=copy.deepcopy(model.state_dict())
                    model.load_state_dict(best);prediction=predict(np.arange(len(cells)))
                    if not np.isfinite(prediction).all():raise RuntimeError('Nonfinite final predictions')
                    cache_save(pred_path,log_prediction=prediction,cells=np.array(cells))
                    torch.save(best,private/f'weights_{source}_{arm}_{seed}.pt')
                    last=float(np.mean([x['train_loss'] for x in hist[-20:]]))
                    before=float(np.mean([x['train_loss'] for x in hist[-40:-20]])) if len(hist)>=40 else None
                    change=abs(last-before)/max(before,1e-6) if before is not None else None
                    complete=len(hist)==cfg['optimization']['epochs']
                    row={'source':source,'arm':arm,'seed':seed,'status':'COMPLETE' if complete else 'INCONCLUSIVE_BUDGET',
                         'epochs':len(hist),'selection_checks':checks,'selected_epoch':best_epoch,'best_selection_mape':best_score if checks else None,
                         'parameters':sum(p.numel() for p in model.parameters()),'stats_dim':242,'K':100,
                         'approx_MACs_per_cell':8800 if arm=='stats_mlp' else 3536000,
                         'actual_seconds':time.monotonic()-t,'train_order_sha256':order_hash.hexdigest(),
                         'train_loss_last20':last,'train_loss_previous20':before,'relative_train_loss_change':change,
                         'stability_flag':bool(change is not None and change<=.10),
                         'normalization_fit_cells_sha256':ids_hash(train_cells),'calibration_used_for_selection':False,
                         'target':'OOF log residual' if arm=='et_wave_residual' else 'log total life',
                         'residual_uses_in_sample_ET_prediction':False}
                    save(unit_name,row);save(f'local_private/history_{source}_{arm}_{seed}.json',hist)
                    neural_units.append(row);new_neural_fits+=1
                    print(json.dumps({'UNIT_COMPLETE':row}),flush=True)
                    del model,opt
                except Exception:
                    failure={'source':source,'arm':arm,'seed':seed,'error':traceback.format_exc(),'epochs_completed':len(hist)}
                    failures.append(failure);save('FAILURES.json',failures);print(json.dumps(failure),flush=True)
        del wt,st,W,F,S
    save('BASELINE_UNITS.json',baseline_units);save('OOF_AUDIT.json',oof_audit);save('NORMALIZATION_AUDIT.json',normalizers)
    save('NEURAL_UNITS.json',neural_units);save('FAILURES.json',failures)
    report={'status':'COMPLETE' if len(neural_units)==24 and not failures else 'COMPLETE_WITH_FAILURES',
            'baseline_full_units':len(baseline_units),'OOF_fits':len(oof_audit),'neural_units':len(neural_units),
            'new_feature_fits_this_invocation':new_feature_fits,'new_neural_fits_this_invocation':new_neural_fits,
            'complete_neural_units':sum(r['status']=='COMPLETE' for r in neural_units),
            'elapsed_seconds':time.monotonic()-start,'data_seconds':data_done['elapsed_seconds'],
            'total_data_and_training_seconds':time.monotonic()-start+data_done['elapsed_seconds'],
            'official_test_read_or_scores':0,'device':'CPU','threads':2,'failures':len(failures)}
    save('RUN_DONE.json',report);save('RUN_LOCK.json',{'pid':os.getpid(),'status':'completed','result':'RUN_DONE.json'})
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
