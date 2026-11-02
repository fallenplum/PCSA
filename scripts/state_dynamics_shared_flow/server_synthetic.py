"""Server acceptance using generated tensors only; no data-cache access."""
import os
import platform
import subprocess
import sys
import time
import numpy as np
import torch
from . import common as c
from .model import build


def run():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_state_dynamics_shared_flow.py','--tb=short'],
        cwd=c.ROOT,capture_output=True,text=True)
    out=c.PRIVATE/'preflight';out.mkdir(parents=True,exist_ok=True)
    (out/'server_synthetic_pytest.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,p.stdout+p.stderr
    rows=[]
    x=torch.randn(8,100,2,150,3,device='cuda');mask=torch.rand(8,100,2,150,device='cuda')>.1
    for arm in ['C0','C-MS','C-AS']:
        net,meta=build(arm,42);net.cuda().train()
        opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
        torch.cuda.reset_peak_memory_stats();tic=time.perf_counter()
        for _ in range(2):
            opt.zero_grad(set_to_none=True);r=net(x,mask)
            loss=r['queries'].square().mean()+r['anchor'].square().mean()
            loss.backward();opt.step()
        torch.cuda.synchronize()
        rows.append(dict(arm=arm,parameters=meta['parameters'],seconds=time.perf_counter()-tic,
            synthetic_optimizer_updates=2,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del net,opt;torch.cuda.empty_cache()
    files=list((c.ROOT/'scripts/state_dynamics_shared_flow').glob('*.py'))+[c.ROOT/'tests/test_state_dynamics_shared_flow.py']
    value=dict(status='PASS_SYNTHETIC_ONLY_NOT_FORMAL_P0_FREEZE',pytest_summary=p.stdout.splitlines()[-1],
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),GPU_profile=rows,
        real_data_arrays_read=0,private_weights_loaded=0,formal_training_updates=0,
        synthetic_GPU_optimizer_updates=6,synthetic_CPU_recovery_optimizer_calls=6,
        code_sha256={x.relative_to(c.ROOT).as_posix():c.sha(x) for x in files},
        full_input_reuse_and_execution_lock='PENDING_AUTHORIZED_DATA_STAGING')
    c.write(c.PUBLIC/'SERVER_SYNTHETIC_ACCEPTANCE.json',value)
    print('SERVER_SYNTHETIC_PASS',p.stdout.splitlines()[-1],flush=True)
    for r in rows:print('PROFILE',r,flush=True)


if __name__=='__main__':run()
