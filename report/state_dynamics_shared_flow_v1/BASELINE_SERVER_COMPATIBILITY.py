"""Source-only, zero-update dependency and hardware replay for P3 baselines."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow.model import build
from scripts.mamba_flow_fair_confirmation import train as fair


def run():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=[];auth=c.read(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json');started=time.perf_counter()
    for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
        for fold in c.FOLDS:
            name=fold+'_'+arm+'_seed42';root=c.PRIVATE/'reused_baselines'/name
            assert c.sha(root/'selected.pt')==auth[name]['selected_checkpoint_sha256']
            net,meta=build(arm,42)
            ck=torch.load(root/'selected.pt',map_location='cpu',weights_only=False)
            net.load_state_dict(ck['model']);net.cuda().eval();del ck
            pack=c.load_data(fold,'val')
            with torch.no_grad(),fair._autocast(net,'cuda'):
                out=net(**fair.inputs(pack,slice(0,2),'cuda'))
            q=out['queries'].float().cpu().numpy()
            with np.load(root/'source_validation.npz',allow_pickle=False) as z:old=z['queries'][:2]
            diff=float(np.max(np.abs(q-old)))
            assert q.shape==(2,128) and np.isfinite(q).all()
            rows.append(dict(arm=arm,fold=fold,samples=2,registered_parameters=meta['parameters'],
                maximum_encoded_difference=diff,maximum_native_difference=.2*diff,
                within_original_2e5_absolute_tolerance=diff<=2e-5,
                checkpoint_SHA_verified=True,prediction_precision='FP16_autocast'))
            del net,pack,out;torch.cuda.empty_cache()
    c.write(c.PUBLIC/'BASELINE_SERVER_COMPATIBILITY.json',dict(status='SOURCE_ONLY_REPLAY_COMPLETED',
        rows=rows,new_optimizer_updates=0,new_model_selections=0,new_target_arrays_read=0,
        forward_calls=len(rows),seconds=time.perf_counter()-started,script_sha256=c.sha(Path(__file__))))
    print('BASELINE_SERVER_REPLAY',rows,flush=True)


if __name__=='__main__':run()
