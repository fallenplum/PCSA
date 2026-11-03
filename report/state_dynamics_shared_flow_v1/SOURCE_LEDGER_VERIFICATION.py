"""Independent read-only update/support/selection/checkpoint audit."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c
torch.set_num_threads(2)
cache={}

def arrays(fold):
    if fold not in cache:
        p=ROOT.parent/'_signal_only_4lodo_epo_worktree/.cache/signal_only_4lodo_epo_v1/features'/fold/'train.npz'
        assert c.sha(p)==c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold+'/train']['sha256']
        with np.load(p,allow_pickle=False) as z:
            query=z['loss_mask'][:,c.QUERY-1];anchor=z['anchor_capacity_state']==1;dense=z['loss_mask']
        with np.load(c.PRIVATE/'data'/fold/'aux_support.npz',allow_pickle=False) as z:cap=z['capacity_state']
        cache[fold]=(query,anchor,dense,cap)
    return cache[fold]

def audit(name):
    r=c.read(c.PUBLIC/'fits'/(name+'.json'));root=c.PRIVATE/'fits'/name;u=r['unit']
    assert r['status']=='COMPLETE'
    for filename,key in [('selected.pt','selected_checkpoint_sha256'),('last.pt','resume_checkpoint_sha256'),
        ('history.json','history_sha256'),('source_validation.npz','validation_archive_sha256')]:
        assert c.sha(root/filename)==r[key],filename
    q,a,dense,cap=arrays(u['fold']);epoch,cursor,update,samples,skips,attempt=1,0,0,0,0,0
    order=None;order_epoch=None;checks=0
    for p in sorted((root/'steps').glob('*.json')):
        x=c.read(p);attempt+=1
        if order_epoch!=epoch:
            order=np.random.default_rng(np.random.SeedSequence([int(u['seed']),epoch,20261030])).permutation(len(q));order_epoch=epoch
        ix=order[cursor:cursor+32]
        assert x['attempt']==attempt and x['epoch']==epoch
        # Linux NumPy uses int64 index storage; Windows NumPy defaults to int32.
        # The permutation values agree, but their serialized byte widths differ.
        assert x['samples']==len(ix) and x['batch_indices_sha256']==hashlib.sha256(ix.astype(np.int64).tobytes()).hexdigest()
        assert x['query_denominator']==int(q[ix].sum()) and x['anchor_denominator']==int(a[ix].sum())
        assert abs(x['losses']['public']-x['losses']['future_query']-x['losses']['anchor'])<1e-5*max(1,abs(x['losses']['public']))
        if u['arm'].startswith('T-MULTI'):
            k=[40,60,80][update%3];assert x['auxiliary_cutoff']==k
            assert x['auxiliary_anchor_denominator']==int((cap[ix,k-1]==1).sum())
        else:assert x['auxiliary_cutoff'] is None and x['auxiliary_anchor_denominator']==0
        if u['arm']=='BatteryMFormer-VIQ-FAIR':
            assert x['recovery_denominator']==int(dense[ix].sum()) and x['alignment_denominator']==int(dense[ix].any(-1).sum())
        else:assert x['recovery_denominator']==0 and x['alignment_denominator']==0
        finite=x['gradient_finite'];update+=int(finite);skips+=int(not finite);samples+=len(ix)
        cursor+=len(ix)
        if cursor==len(q):epoch+=1;cursor=0
        assert x['update']==update and x['next_epoch']==epoch and x['next_cursor']==cursor
        assert len(x['gradient_intent_sha256'])==64
        checks+=14
    assert update==r['successful_updates'] and attempt==r['attempts'] and skips==r['amp_skips'] and samples==r['sample_presentations']
    best=float('inf');best_update=None;stale=0
    for h in c.read(root/'history.json'):
        assert h['update']%100==0
        score=h['source_validation']['full']['point_MAPE'];improve=score<best-1e-12
        if improve:best=score;best_update=h['update']
        stale=0 if h['update']<=1500 or improve else stale+1
        assert h['selected']==improve and h['stale']==stale
        checks+=4
    assert best_update==r['selected_update'] and (update==4000 or stale>=10)
    for filename,expected in [('selected.pt',best_update),('last.pt',update)]:
        state=torch.load(root/filename,map_location='cpu',weights_only=False)
        assert state['unit']==u and state['state']['update']==expected
        assert state['lock_sha256']==r['lock_sha256']
        steps=[float(v['step']) for v in state['optimizer']['state'].values() if 'step' in v]
        assert steps and max(steps)==expected and all(0<=v<=expected for v in steps)
        assert all(bool(torch.isfinite(v).all()) for v in state['model'].values())
        del state;checks+=5
    return dict(status='PASS',unit=name,checks=checks,successful_updates=update,attempts=attempt,
        AMP_skips=skips,sample_presentations=samples,selected_update=best_update,
        validation_snapshots=r['validation_count'],model_forwards=0,optimizer_calls=0,target_arrays_read=0)

def main():
    checked={}
    output=c.PUBLIC/'SOURCE_LEDGER_INDEPENDENT_AUDIT.json'
    if output.exists():checked=c.read(output).get('units',{})
    while True:
        for marker in sorted((c.PRIVATE/'bridge_receipts').glob('fits_*.json')):
            name=c.read(marker)['unit']
            if name in checked:continue
            checked[name]=audit(name)
            c.write(output,dict(status='PASS_UNITS_CHECKED;REMAINDER_PENDING',units=checked,
                checks=sum(v['checks'] for v in checked.values()),new_model_forwards=0,new_optimizer_calls=0,
                target_arrays_read=0,verifier_sha256=c.sha(Path(__file__))))
            print('AUDIT_PASS',name,len(checked),flush=True)
        if (c.PUBLIC/'COMPLETE.json').exists() and (c.PRIVATE/'LOCAL_BRIDGE_COMPLETE.json').exists():
            complete=c.read(c.PUBLIC/'COMPLETE.json')
            assert len(checked)==complete['new_training_completed']
            value=c.read(output);value['status']='PASS_ALL_NEW_SOURCE_UNITS';c.write(output,value)
            print('ALL_SOURCE_LEDGER_AUDITS_PASS',len(checked),flush=True);return
        time.sleep(15)

if __name__=='__main__':main()
