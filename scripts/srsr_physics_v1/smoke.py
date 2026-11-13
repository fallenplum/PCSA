"""Finite eight-update, discarded-weight source-only engineering acceptance."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from . import data
from .model import build
from .model_acceptance import run_acceptance
from .runtime import initialize_environment, initializer, tensor_pack, inputs, loss, gradient_report


def run(binding, spec):
    initialize_environment()
    device="cuda"
    synthetic=run_acceptance(initializer(binding,2024),2024,device)
    context=spec["source_inner_contexts"][0]
    pack=data.load(binding,context["name"],context["outer"],"train")
    ix=np.arange(8)
    small={key:(value if key=="query_records" else value[ix]) for key,value in pack.items()}
    tensors=tensor_pack(small,device)
    qidx=torch.as_tensor(data.QUERY-1,device=device)
    target=tensors["target_encoded"][:,qidx]
    valid=tensors["loss_mask"][:,qidx]
    anchor_valid=tensors["anchor_capacity_state"]==1
    rows=[]
    for arm in ("R2","F2","F3","F4"):
        model,meta=build(arm,2024,initializer(binding,2024))
        model=model.cuda().train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
        began=time.perf_counter()
        objective_values=[]
        for update in range(2):
            optimizer.zero_grad(set_to_none=True)
            out=model(**inputs(tensors,slice(None)))
            objective=loss(out,target,valid,tensors["anchor_label_encoded"],anchor_valid,
                int(valid.sum()),int(anchor_valid.sum()))
            cutoff=(40,60)[update]
            aux=model(**inputs(tensors,slice(None)),cutoff=cutoff)
            aux_valid=tensors["capacity_state"][:,cutoff-1]==1
            objective=objective+.25*loss(aux,target,valid,tensors["target_encoded"][:,cutoff-1],aux_valid,
                int(valid.sum()),int(aux_valid.sum()))
            assert bool(torch.isfinite(objective))
            objective.backward()
            gradients=gradient_report(model)
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            assert np.isfinite(norm)
            optimizer.step()
            objective_values.append(float(objective.detach()))
        torch.cuda.synchronize()
        rows.append(dict(arm=arm,successful_debug_updates=2,losses=objective_values,
                         wall_seconds=time.perf_counter()-began,gradients=gradients,parameters=meta["parameters"]))
        del model,optimizer
        torch.cuda.empty_cache()
    result=dict(status="PASS",synthetic=synthetic,source_train_smoke=rows,
        optimizer_debug_updates=8,formal_updates=0,debug_weights_discarded=True,
        target_label_reads=0,source_cells=8,
        max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name())
    data.write(Path(binding["public_root"])/"ENGINEERING_ACCEPTANCE.json",result)
    print(json.dumps(dict(status="PASS",debug_updates=8,gpu=torch.cuda.get_device_name())),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--binding",required=True)
    parser.add_argument("--spec",required=True)
    args=parser.parse_args()
    run(data.read(args.binding),data.read(args.spec))
