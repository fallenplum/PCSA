"""Source-only, full-validation FP16 cross-environment replay qualification.

Tolerance is fixed before this full replay: four FP16 eps at scale max(1,|y|).
It qualifies only already selected, SHA-authenticated CP/BMF seed42 weights.
It does not relax same-environment restoration or any scoring equality check.
"""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow.model import build
from scripts.mamba_flow_fair_confirmation import train as fair


def main():
    assert not (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists(),'REGISTER_BEFORE_NEW_TARGET_READS'
    spec=dict(status='REGISTERED_BEFORE_FULL_SOURCE_REPLAY',
        tolerance_encoded='4*float16_eps*maximum(1,abs(historical_source_query))',
        float16_eps=float(np.finfo(np.float16).eps),
        scope='SHA_authenticated_reused_CP_BMF_seed42_only',
        old_weights_or_predictions_changed=False,new_optimizer_updates=0,new_target_arrays_read=0,
        script_sha256=c.sha(Path(__file__)))
    c.write(c.PUBLIC/'FP16_REPLAY_TOLERANCE_REGISTRATION.json',spec)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    auth=c.read(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json');rows=[];started=time.perf_counter()
    for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
        for fold in c.FOLDS:
            name=fold+'_'+arm+'_seed42';root=c.PRIVATE/'reused_baselines'/name
            assert c.sha(root/'selected.pt')==auth[name]['selected_checkpoint_sha256']
            net,meta=build(arm,42);ck=torch.load(root/'selected.pt',map_location='cpu',weights_only=False)
            net.load_state_dict(ck['model']);net.cuda().eval();del ck
            pack=c.load_data(fold,'val');out=fair.predict(net,pack,'cuda')
            with np.load(root/'source_validation.npz',allow_pickle=False) as z:old=z['queries']
            q=out['queries'];diff=np.abs(q-old);bound=4*np.finfo(np.float16).eps*np.maximum(1,np.abs(old))
            row=dict(arm=arm,fold=fold,source_samples=len(q),checkpoint_SHA_verified=True,
                maximum_encoded_difference=float(diff.max()),maximum_native_difference=float(.2*diff.max()),
                maximum_fraction_of_registered_tolerance=float((diff/bound).max()),
                mean_absolute_native_difference=float(.2*diff.mean()),passed=bool(np.all(diff<=bound)))
            rows.append(row);print('FP16_SOURCE_REPLAY',row,flush=True)
            del net,pack,out;torch.cuda.empty_cache()
    c.write(c.PUBLIC/'FP16_SOURCE_REPLAY_COMPATIBILITY.json',dict(status='PASS' if all(x['passed'] for x in rows) else 'FAIL',
        rows=rows,new_optimizer_updates=0,new_model_selections=0,new_target_arrays_read=0,
        seconds=time.perf_counter()-started,script_sha256=c.sha(Path(__file__))))
    assert all(x['passed'] for x in rows),'REGISTERED_FP16_SOURCE_TOLERANCE_FAILED'


if __name__=='__main__':main()
