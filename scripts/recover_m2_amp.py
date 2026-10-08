"""Audited operational loss-scale backoff; frozen scientific runner unchanged.

Diagnose training gradients only, never select a scale from validation MAPE.
Replay the failed epoch from the saved boundary. Retain the pre-backoff file.
Apply only the scaler's configured backoff_factor and reset growth tracker.
"""
import argparse,copy,hashlib
from pathlib import Path
import run_m2_trend_horizon as runner
from m2_common import *
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.models.m2_trend_horizon import M2Model
from src.models.m0_anchored_mamba2 import masked_future_mse,query_indices
RUN=cell_path('B2','MATR',2024);CHECKPOINT=RUN/'resume.pt';AUDIT=ROOT/'audit/M2_AMP_NUMERICAL_RECOVERY.json'

def equal(a,b):
    if torch.is_tensor(a): return torch.equal(a,b)
    if isinstance(a,np.ndarray): return np.array_equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def probe(saved,data,train,stats,scale):
    saved=copy.deepcopy(saved)  # AdamW CPU step counters must not alias the input.
    config=read_json(LOCK);set_seed(2024);model=M2Model('B2',2024).cuda().train()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=config['lr'],weight_decay=config['weight_decay'])
    scaler=torch.amp.GradScaler('cuda');model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
    s=copy.deepcopy(saved['scaler']);s['scale']=scale
    if scale!=saved['scaler']['scale']: s['_growth_tracker']=0
    scaler.load_state_dict(s);generator=torch.Generator();generator.set_state(saved['generator'])
    torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);np.random.set_state(saved['numpy_rng']);model.correction_rng=saved['correction_rng']
    loader=DataLoader(SourceDataset(data,train,stats),batch_size=32,shuffle=True,num_workers=0,generator=generator)
    query=torch.tensor(query_indices(),device='cuda');records=[]
    for batch,raw in enumerate(loader,1):
        b=batch_device(raw,'cuda');opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            out=model(b['curves'],b['physical'],b['cycle_mask'],b['soh_prefix'])
            loss=masked_future_mse(out.trajectory_queries,b['target'][:,query],b['target_mask'][:,query])
        assert torch.isfinite(loss),'nonfinite forward is not a scaler-only recovery'
        scaler.scale(loss).backward();scaler.unscale_(opt)
        nonfinite=[n for n,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'])
        records.append({'batch':batch,'loss':float(loss.detach().cpu()),'scale':scaler.get_scale(),
            'norm_finite':bool(torch.isfinite(norm)),'nonfinite_gradient_parameters':nonfinite,
            'batch_source_index_sha256':hashlib.sha256(b['source_index'].cpu().numpy().astype(np.int64).tobytes()).hexdigest()})
        if not torch.isfinite(norm): return {'scale':scale,'all_batches_finite':False,'records':records,'failed_batch':batch}
        scaler.step(opt);scaler.update()
    return {'scale':scale,'all_batches_finite':True,'records':records,'failed_batch':None}

def diagnose_and_backoff():
    assert not (RUN/'COMPLETE.json').exists()
    before=sha(CHECKPOINT);saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    assert saved['epoch']==9 and all(torch.isfinite(v).all() for v in saved['model'].values())
    data,train,val,stats,lineage=load_fold('MATR');assert lineage==read_json(RUN/'run_manifest.json')['lineage']
    old=saved['scaler']['scale'];new=old*saved['scaler']['backoff_factor']
    original_probe=probe(saved,data,train,stats,old);backoff_probes=[]
    assert not original_probe['all_batches_finite']
    for steps in range(1,9):
        new=old*saved['scaler']['backoff_factor']**steps
        reduced_probe=probe(saved,data,train,stats,new);backoff_probes.append(reduced_probe)
        if reduced_probe['all_batches_finite']: break
    assert reduced_probe['all_batches_finite'],'configured backoff did not fix gradients; checkpoint unchanged'
    assert any(r['nonfinite_gradient_parameters'] for r in original_probe['records'])
    # All identical leading minibatches, not chosen using validation outcomes.
    n=len(original_probe['records'])
    assert [r['batch_source_index_sha256'] for r in original_probe['records']]==[r['batch_source_index_sha256'] for r in reduced_probe['records'][:n]]
    backup=RUN/'resume_before_scale_backoff.pt';assert not backup.exists();CHECKPOINT.rename(backup)
    changed=copy.deepcopy(saved);changed['scaler']['scale']=new;changed['scaler']['_growth_tracker']=0
    for key in saved:
        if key!='scaler': assert equal(saved[key],changed[key]),key
    torch.save(changed,CHECKPOINT);after=sha(CHECKPOINT)
    write_json(AUDIT,{'status':'BACKOFF_APPLIED_PENDING_FORMAL_COMPLETION','run':RUN.relative_to(ROOT).as_posix(),
        'failure':'NONFINITE_GRADIENT epoch=10 repeated three times','last_completed_epoch':9,'scale_before':old,'scale_after':new,
        'configured_backoff_factor':saved['scaler']['backoff_factor'],'growth_tracker_reset':True,
        'backoff_steps':steps,
        'checkpoint_before_sha256':before,'checkpoint_after_backoff_sha256':after,'checkpoint_backup':backup.relative_to(ROOT).as_posix(),
        'all_other_checkpoint_fields_exactly_preserved':True,'validation_metrics_used_to_choose_scale':False,
        'network_loss_optimizer_trend_windows_budgets_gates_changed':False,'scientific_source_sha256':code_hashes(),'lock_sha256':sha(LOCK),
        'recovery_script_sha256':sha(Path(__file__)),'original_probe':original_probe,'reduced_probe':reduced_probe,'backoff_probes':backoff_probes,
        'reference':'https://docs.pytorch.org/docs/2.8/amp.html',
        'limitation':'operational recovery added after numeric failure; not original predeclared retry rule. Entire incomplete epoch rolled back to checkpoint; failed updates discarded. No B0/B1 or completed M2 fit retrained.'})
    print('TRAIN_ONLY_OVERFLOW_PROOF_AND_BACKOFF_PASS',old,new,flush=True)

def finalize():
    event=read_json(AUDIT);m,metrics=verify(RUN)
    assert m['status']=='COMPLETE' and m['epochs_ran']>=10
    assert sha(ROOT/event['checkpoint_backup'])==event['checkpoint_before_sha256']
    event.update(status='RECOVERED_FORMAL_COMPLETE',completed_marker_sha256=sha(RUN/'COMPLETE.json'),
        final_resume_sha256=sha(CHECKPOINT),selected_checkpoint_sha256=sha(RUN/'selected_model.pt'),
        formal_epochs_completed=m['epochs_ran'],extra_diagnostic_epoch_probes_discarded=1+len(event['backoff_probes']))
    write_json(AUDIT,event);print('AMP_RECOVERY_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--finalize',action='store_true');args=p.parse_args();torch.set_num_threads(4)
    if args.finalize: finalize()
    else: diagnose_and_backoff()
