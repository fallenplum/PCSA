"""Finite synthetic acceptance, with no real-data fit or optimizer update."""
import gc
import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from . import common as c
from .train import configuration,initialized_model,microbatch_objective


def loader_acceptance():
    digest='1'*64;opened=[]
    keys=('raw','point_mask','ids','domains','query_records','scaler_sha256',
          'target_encoded','loss_mask','score_mask','legacy_score_mask',
          'anchor_label_encoded','anchor_capacity_state','original_target_mask')
    values={key:np.zeros((1,),dtype=np.float32) for key in keys}
    values.update(query_records=c.QUERY.copy(),scaler_sha256=np.array(digest))
    auth=dict(legacy_data_authentication_sha256=digest,
              archives={'HUST/train':dict(sha256=digest)},
              folds={'HUST':dict(scaler_sha256=digest,aux_support_sha256=digest)})
    class SyntheticArchive:
        def __init__(self,name):self.name=name
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def __getitem__(self,key):
            return np.ones((1,100),dtype=np.int8) if key=='capacity_state' else values[key]
    def read(path):
        return {'HUST/train':'synthetic/train.npz'} if Path(path).name=='DATA_BINDINGS.json' else auth
    def load(path,**kwargs):
        opened.append(Path(path).name);return SyntheticArchive(Path(path).name)
    with patch.object(c,'read',read),patch.object(c,'sha',lambda p:digest),\
         patch.object(c,'legacy_root',lambda:Path('synthetic')),patch.object(c.np,'load',load):
        pack=c.load_data('HUST','train',include_aux_anchors=False)
        assert opened==['train.npz'] and 'capacity_state' not in pack
        opened.clear();pack=c.load_data('HUST','train',include_aux_anchors=True)
        assert opened==['train.npz','aux_support.npz'] and 'capacity_state' in pack
    assert not (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
    with patch.object(c.np,'load',side_effect=AssertionError('PRESEAL_ARRAY_READ')):
        try:c.load_data('HUST','test',include_aux_anchors=False)
        except RuntimeError as error:assert 'SOURCE_SELECTIONS_SEALED' in str(error)
        else:raise AssertionError('THIS_ROUND_TARGET_NOT_GUARDED')
    return dict(status='PASS',synthetic_loader_cases=2,target_access_guard_cases=1,
                real_arrays_decoded=0)


def main():
    torch.set_num_threads(2)
    output=c.PRIVATE/'preflight/pytest.txt';output.parent.mkdir(parents=True,exist_ok=True)
    process=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_multiprefix_loss_attribution.py'],
        cwd=c.ROOT,capture_output=True,text=True)
    output.write_text(process.stdout+'\n'+process.stderr,encoding='utf-8',newline='\n')
    assert process.returncode==0,process.stdout+process.stderr
    initial=c.read(c.REPORT/'INITIALIZATION_AUTHENTICATION.json')['initializations']
    hashes={}
    for seed in (3407,2024):
        for arm in ('O-AUX-FUTURE','O-AUX-ANCHOR','O-REPEAT100'):
            model,meta=initialized_model(dict(arm=arm,seed=seed))
            assert meta['initial_state_sha256']==initial[str(seed)]['initial_state_sha256']
            hashes[arm+'/'+str(seed)]=meta['initial_state_sha256'];del model
    loader=loader_acceptance();profiles=[]
    for arm in ('O-AUX-FUTURE','O-AUX-ANCHOR','O-REPEAT100'):
        model,meta=initialized_model(dict(arm=arm,seed=3407));model=model.cuda().train()
        torch.cuda.reset_peak_memory_stats()
        raw=torch.randn(8,100,2,150,3,device='cuda')
        mask=torch.rand(8,100,2,150,device='cuda')>.1
        targets=torch.randn(8,128,device='cuda');valid=torch.ones_like(targets,dtype=torch.bool)
        anchor=torch.randn(8,device='cuda');anchor_mask=torch.ones(8,device='cuda',dtype=torch.bool)
        auxcut=100 if arm=='O-REPEAT100' else 40
        kwargs={} if arm!='O-AUX-ANCHOR' else dict(auxiliary_anchor_targets=anchor,
            auxiliary_anchor_mask=anchor_mask,auxiliary_anchor_denominator=8)
        calls=[]
        def hook(module,args,kw):calls.append(kw.get('cutoff',100))
        handle=model.register_forward_pre_hook(hook,with_kwargs=True)
        loss,parts=microbatch_objective(model,arm,dict(raw=raw,point_mask=mask),
            targets,valid,anchor,anchor_mask,1024,8,auxcut,**kwargs)
        assert torch.isfinite(loss);loss.backward();torch.cuda.synchronize();handle.remove()
        assert calls==[100,auxcut]
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
        profiles.append(dict(arm=arm,parameters=meta['parameters'],forward_calls=2,
            backward_calls=1,optimizer_updates=0,cutoff_sequence=calls,
            peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        del model,loss,parts,raw,mask,targets,valid,anchor,anchor_mask
        gc.collect();torch.cuda.empty_cache()
    result=dict(status='PASS',environment=dict(python=platform.python_version(),torch=torch.__version__,
        gpu=torch.cuda.get_device_name()),pytest_summary=process.stdout.strip(),
        pytest_output_sha256=c.sha(output),same_seed_initializations=hashes,
        loader_acceptance=loader,synthetic_GPU_profiles=profiles,
        training_configurations={a:configuration(a) for a in ('O-AUX-FUTURE','O-AUX-ANCHOR','O-REPEAT100')},
        real_data_debug_updates=0,synthetic_optimizer_updates=0,new_target_arrays_read=0)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',result)
    print('LOSS_ATTRIBUTION_P0_PASS 21_TESTS ZERO_OPTIMIZER_UPDATES',flush=True)


if __name__=='__main__':main()
