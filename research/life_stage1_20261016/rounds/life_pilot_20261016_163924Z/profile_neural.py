"""Four bounded K100 neural units with identical curve information; CPU only."""
import json
import pickle
import sys
import time
import traceback
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from pilot_common import ROOT,load_frozen,load_module,metrics,read_json,save_json,sha


def main():
    if (ROOT/'NEURAL_DONE.json').exists():print('REUSE_COMPLETED_NEURAL_PHASE');return
    config,cohort,stage=load_frozen();feature_done=read_json(ROOT/'FEATURES_DONE.json')
    assert feature_done['status']=='COMPLETE'
    input_lock=read_json(ROOT/'NEURAL_INPUT_LOCK.json');assert input_lock['frozen_before_any_neural_fit']
    torch.set_num_threads(2);start=time.monotonic();sys.path.insert(0,str(stage))
    old=load_module('frozen_stage1_neural',stage/'neural_smoke.py')
    adapter=old.curve_adapter()
    base_path=stage/'local_private/frozen_n1_history_model.py'
    assert sha(base_path)==config['H0_frozen_source_sha256']
    base_type=load_module('pilot_frozen_h0_base',base_path).N1HistoryQueryModel
    sys.path.insert(0,str(stage/'local_private/code_snapshot'))
    cp=__import__('models.CPTransformer',fromlist=['Model']).Model
    labels={(x['source'],x['cell']):x['y'] for x in read_json(stage/'local_private/development_features.json')}
    manifest={x['path']:x for x in read_json(stage/'artifacts/cell_manifest.json')}
    results=[];failures=[];data_cost=[];checks=[];raw_reads=0
    def remaining():
        return min(config['limits_seconds']['neural_phase']-(time.monotonic()-start),
                   config['limits_seconds']['total_compute']-feature_done['elapsed_seconds']-(time.monotonic()-start))
    for source,groups in cohort['profile_cohort'].items():
        prep_start=time.monotonic();cache=ROOT/f'local_private/curves_{source}_K100.npz'
        try:
            pack={}
            if cache.exists():
                with np.load(cache,allow_pickle=False) as saved:
                    assert str(saved['cohort_sha'])==sha(ROOT/'cohort_manifest.json')
                    for part,names in groups.items():
                        assert list(saved[part+'_names'])==names
                        pack[part]=torch.tensor(saved[part])
                reused=True
            else:
                reused=False
                for part,names in groups.items():
                    xs=[]
                    for i,name in enumerate(names):
                        if remaining()<=0 or time.monotonic()-prep_start>config['limits_seconds']['per_source_curve_preparation']:
                            raise TimeoutError('Frozen curve-preparation/phase wall cap reached')
                        path=old.DATA/source/name;before=path.stat();m=manifest[source+'/'+name]
                        assert (before.st_size,before.st_mtime_ns)==(m['size'],m['mtime_ns'])
                        with path.open('rb') as f:raw=pickle.load(f)
                        x,_=old.curves(raw,name,100,adapter)
                        if not checks:
                            changed=dict(raw);changed['cycle_data']=raw['cycle_data'][:100]+[None]*10
                            altered,_=old.curves(changed,name,100,adapter)
                            assert np.array_equal(x,altered)
                            checks.append({'check':'K100_curve_future_invariance','passed':True})
                        assert (path.stat().st_size,path.stat().st_mtime_ns)==(before.st_size,before.st_mtime_ns)
                        xs.append(x);raw_reads+=1;del raw
                        if (i+1)%8==0:print(json.dumps({'source':source,'part':part,'curves_done':i+1,'elapsed_s':round(time.monotonic()-start,2)}),flush=True)
                    pack[part]=torch.tensor(np.stack(xs))
                cache.parent.mkdir(exist_ok=True)
                np.savez_compressed(cache,**{p:pack[p].numpy() for p in groups},
                    **{p+'_names':np.array(names) for p,names in groups.items()},cohort_sha=sha(ROOT/'cohort_manifest.json'))
            data_cost.append({'source':source,'seconds':time.monotonic()-prep_start,'cache_reused':reused})
            xt=pack['fit'];xv=pack['select']
            yt=np.array([labels[source,n] for n in groups['fit']]);yv=np.array([labels[source,n] for n in groups['select']])
            mu=float(np.log(yt).mean());std=max(float(np.log(yt).std()),1e-3)
            target=torch.tensor((np.log(yt)-mu)/std,dtype=torch.float32)
        except Exception:
            failures.append({'source':source,'phase':'curves','error':traceback.format_exc()});continue
        for name in config['neural']['models']:
            unit_path=ROOT/f'neural_unit_{source}_{name}.json'
            if unit_path.exists():results.append(read_json(unit_path));continue
            t=time.monotonic();epoch_times=[];losses=[]
            try:
                if remaining()<=0:raise TimeoutError('Frozen neural phase cap reached')
                torch.manual_seed(42);rng=np.random.default_rng(42)
                model=old.H0Life(base_type) if name.startswith('H0') else cp(SimpleNamespace(
                    d_ff=256,d_model=128,charge_discharge_length=300,early_cycle_threshold=100,
                    dropout=0.,e_layers=12,d_layers=0,factor=3,n_heads=4,activation='gelu',output_num=1))
                optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
                def forward(x):
                    mask=torch.ones(x.shape[:2],dtype=torch.bool)
                    physical=x[:,:,2,150:].amax(dim=-1,keepdim=True)
                    return model(x,physical,mask) if name.startswith('H0') else model(x,mask.float()).squeeze(-1)
                for epoch in range(config['neural']['epochs_max']):
                    if remaining()<=0 or time.monotonic()-t>config['limits_seconds']['per_neural_model']:
                        break
                    et=time.monotonic();model.train();total=0.
                    for ids in np.array_split(rng.permutation(len(xt)),3):
                        optimizer.zero_grad();p=forward(xt[ids]);loss=((p-target[ids])**2).mean()
                        if not torch.isfinite(loss):raise RuntimeError('Nonfinite neural loss')
                        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                        total+=float(loss.detach())*len(ids)
                    losses.append(total/len(xt));epoch_times.append(time.monotonic()-et)
                if not losses:raise TimeoutError('No epoch completed within cap')
                model.eval();parts=[]
                with torch.no_grad():
                    for batch in torch.split(xv,8):parts.append(forward(batch).numpy())
                prediction=np.exp(np.clip(np.concatenate(parts)*std+mu,-10,20))
                row={'source':source,'model':name,'budget':100,'seed':42,'n_fit':len(yt),'n_select':len(yv),
                     'epochs_completed':len(losses),'train_losses':losses,'epoch_seconds':epoch_times,
                     'epoch1_train_seconds':epoch_times[0],'fit_and_eval_seconds':time.monotonic()-t,
                     'parameters':sum(p.numel() for p in model.parameters()),'input_view':'shared official VIQ curves',
                     **metrics(yv,prediction),'scope':'development cost/runnability, not converged model ranking'}
                save_json(unit_path.name,row);results.append(row)
                save_json(f'local_private/neural_predictions_{source}_{name}.json',{
                    'cells':groups['select'],'y':yv.tolist(),'prediction':prediction.tolist()})
                print(json.dumps(row),flush=True)
                del model,optimizer
            except Exception:
                failures.append({'source':source,'model':name,'phase':'fit','error':traceback.format_exc()})
        del pack,xt,xv
    report={'status':'COMPLETE' if len(results)==4 and not failures else 'COMPLETE_WITH_FAILURES',
            'round_id':config['round_id'],'results':results,'failures':failures,'checks':checks,
            'data_preparation':data_cost,'raw_train_pkls_read':raw_reads,'official_test_pkls_read':0,
            'elapsed_seconds':time.monotonic()-start,'device':'CPU','threads':2,
            'neural_input_lock_sha256':sha(ROOT/'NEURAL_INPUT_LOCK.json'),
            'feature_plus_neural_compute_seconds':feature_done['elapsed_seconds']+time.monotonic()-start,
            'official_test_model_evaluations':0,'weights_saved':False}
    save_json('NEURAL_DONE.json',report);print(json.dumps({'status':report['status'],'neural_fits':len(results),'failures':len(failures),'elapsed_seconds':report['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
