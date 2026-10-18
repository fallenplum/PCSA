"""Measured synthetic-shape cost; never a source-cohort or performance result."""
from __future__ import annotations
import argparse
import gc
import statistics
import time
import torch
from hcld_common import REPORT, VARIANTS, seed, write_json, parameter_groups,source_hashes
from hcld_factory import create_model, initialization_identity
from run_hcld import effective_update


def synthetic(n,device):
    S=torch.linspace(1.,.9,100,device=device)[None].repeat(n,1)
    raw=torch.randn(n,100,2,3,150,device=device)
    valid=torch.rand_like(raw)>.1
    raw[~valid]=float('nan')
    y=torch.linspace(.9,.4,128,device=device)[None].repeat(n,1)
    return dict(S=S,z100=S[:,-1],RAW=raw,observed=valid,target=y,mask=torch.ones_like(y,dtype=torch.bool))


def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


def profile(variant,device,repeats=3,microbatch=8):
    seed(2024);model=create_model(variant,2024).to(device)
    result=dict(variant=variant,initialization=initialization_identity(model),
                total_parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                inference={},effective_batch_training=None)
    # PyTorch does not count every fused attention/nonlinear operation. Report
    # the supported-op count as a lower bound, never as an exact total MAC.
    probe=synthetic(1,device);model.eval()
    with torch.inference_mode(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as counter:
        _=model(probe['S'],probe['z100'],probe['RAW'],probe['observed']);sync(device)
    flops=sum(event.flops for event in counter.key_averages())
    result['operation_count']=dict(batch=1,supported_op_flops=flops,supported_multiply_add_equivalents=flops/2,
        scope='PYTORCH_SUPPORTED_OPS_LOWER_BOUND_NOT_EXACT_TOTAL_MAC',exact_total_MAC_measured=False)
    probe=None
    for n in (1,32):
        try:
            batch=synthetic(n,device);model.eval()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                _=model(batch['S'],batch['z100'],batch['RAW'],batch['observed']);sync(device)
                durations=[]
                for _ in range(repeats):
                    sync(device);start=time.perf_counter()
                    out=model(batch['S'],batch['z100'],batch['RAW'],batch['observed'])
                    sync(device);durations.append(time.perf_counter()-start)
                if out.shape!=(n,128) or not torch.isfinite(out).all():raise ValueError('Invalid inference output')
            median=statistics.median(durations)
            result['inference'][str(n)]=dict(status='PASS',real_batch=n,repeats=repeats,
                median_seconds=median,batteries_per_second=n/median,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None)
        except torch.cuda.OutOfMemoryError as error:
            result['inference'][str(n)]=dict(status='OOM',real_batch=n,error=str(error))
        finally:
            batch=None;out=None;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
    # This is one synthetic optimizer update, never a formal/debug source fit.
    try:
        model=create_model(variant,2024).to(device);batch=synthetic(32,device)
        native=getattr(model,'recommended_optimizer',{})
        opt=torch.optim.AdamW(parameter_groups(model,native.get('weight_decay',1e-4)),lr=native.get('lr',3e-4))
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        sync(device);start=time.perf_counter()
        training=effective_update(model,opt,batch,variant,31,microbatch=microbatch)
        sync(device)
        training.update(status='PASS',real_effective_batch=32,microbatch=microbatch,
            measured_seconds=time.perf_counter()-start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None)
        result['effective_batch_training']=training
    except torch.cuda.OutOfMemoryError as error:
        result['effective_batch_training']=dict(status='OOM',real_effective_batch=32,microbatch=microbatch,error=str(error))
    finally:
        batch=None;model=None;opt=None;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS));parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--microbatch',type=int,choices=(8,32),default=8)
    parser.add_argument('--output',default='SYNTHETIC_PROFILE.json')
    args=parser.parse_args();device=torch.device('cuda:0' if args.device=='cuda' else 'cpu')
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA_UNAVAILABLE')
    seed(2024)
    receipt=dict(status='RUNNING',evidence_scope='SYNTHETIC_ENGINEERING_ONLY_NOT_C_DATA_NOT_P0_SOURCE_LEARNABILITY',
        device=str(device),torch=torch.__version__,precision='FP32_TF32_OFF',
        name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
        formal_fits=0,source_debug_fits=0,synthetic_optimizer_updates=0,models=[])
    receipt['source_sha256']=source_hashes()
    path=REPORT/args.output
    if device.type=='cuda':
        free,total=torch.cuda.mem_get_info(device);receipt.update(free_bytes_before=free,total_bytes=total)
        if free<2*1024**3:raise RuntimeError('LESS_THAN_2GIB_FREE_NO_OTHER_PROCESS_WILL_BE_STOPPED')
    write_json(path,receipt)
    for variant in args.variants:
        result=profile(variant,device,args.repeats,args.microbatch);receipt['models'].append(result)
        receipt['synthetic_optimizer_updates']+=int(result['effective_batch_training'].get('optimizer_steps',0))
        write_json(path,receipt);print(variant,result['inference']['1']['status'],result['inference']['32']['status'],
                                    result['effective_batch_training']['status'],flush=True)
    receipt['status']='COMPLETE_WITH_OOM' if any(any(s['status']=='OOM' for s in r['inference'].values()) or r['effective_batch_training']['status']=='OOM' for r in receipt['models']) else 'PASS_SYNTHETIC_ONLY'
    receipt['debug_states_discarded']=True;write_json(path,receipt)


if __name__=='__main__':main()
