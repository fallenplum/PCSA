import time,json,torch
from . import common as c
from .model import create_native_initializer,initialized_model
def main():
    from scripts.viq10lodo import bmf_ic2ml
    bmf_ic2ml.bootstrap_official_sources()
    receipts={}
    for u in c.units():
        receipts[u['name']]=create_native_initializer(u)
        print('INITIALIZED',u['name'],flush=True)
    c.write(c.PUBLIC/'NATIVE_INITIALIZER_AUTHENTICATION.json',dict(count=40,entries=receipts,optimizer_updates=0,target_labels_read=False))
    tests=[]
    from . import io
    from .train_native import source_arrays,source_supervision,batch_denominators,native_batch_objective
    import numpy as np
    for arm in c.ARMS:
        u=next(u for u in c.units() if u['arm']==arm)
        pack=c.load_data(u['fold'],'train',include_capacity_state=True,include_aux_life=arm=='IC2ML-VIQ')
        m,meta=initialized_model(u);m=m.cuda();m.train()
        idx=np.arange(2);arrays=source_arrays(pack,arm)
        with torch.autocast('cuda',dtype=torch.float16,enabled=c.configurations()[arm]['precision'].upper()!='FP32'):
            out=m(**io.inputs(pack,idx,'cuda'))
            loss,_,_=native_batch_objective(m,out,source_supervision(arrays,idx,'cuda'),batch_denominators(arrays,idx))
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)>0 for p in m.parameters())
        tests.append(dict(arm=arm,parameters=meta['parameters'],finite_loss=float(loss.detach()),nonzero_gradient=True,optimizer_updates=0,source_train_cells=2))
        del m,pack,out,loss;torch.cuda.empty_cache()
    c.write(c.PUBLIC/'ENGINEERING_ACCEPTANCE.json',dict(status='PASS',checks=tests,target_labels_read=False,optimizer_updates=0))
    code={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/viq10lodo_top3_native').glob('*.py')}
    for rel in ('scripts/viq10lodo/bmf_ic2ml.py','scripts/viq10lodo/cp_transformer.py','scripts/viq10lodo/common.py','scripts/viq10lodo/data.py','scripts/signal_only_4lodo_epo/metrics.py'):
        code[rel]=c.sha(c.ROOT/rel)
    artifacts={c.SPEC.relative_to(c.ROOT).as_posix():c.sha(c.SPEC)}
    for rel in ('.cache/viq_only_10lodo_v1/data/DATA_MANIFEST.json','results/viq_only_10lodo_top3_native_v1/ENGINEERING_ACCEPTANCE.json','results/viq_only_10lodo_top3_native_v1/NATIVE_INITIALIZER_AUTHENTICATION.json'):
        artifacts[rel]=c.sha(c.ROOT/rel)
    for u in c.units():
        p=c.PRIVATE/'initializations/native'/(u['name']+'.pt');artifacts[p.relative_to(c.ROOT).as_posix()]=c.sha(p)
    lock=dict(status='IMMUTABLE_SOURCE_TRAIN_LOCK',new_fits=40,reuse_units=20,units=c.units(),code_sha256=code,artifact_sha256=artifacts,posthoc_target_selected_seeds=True,target_labels_used_for_fit_or_checkpoint_selection=False,unix=time.time())
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    assert not path.exists(),'LOCK_ALREADY_EXISTS_DO_NOT_OVERWRITE'
    c.write(path,lock);c.verify_lock()
    print('ACCEPTANCE_PASS_AND_FROZEN',c.sha(path),flush=True)
if __name__=='__main__':main()
