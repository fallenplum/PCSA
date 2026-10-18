"""HCLD effective-batch updates and fail-closed execution readiness.

Formal P1 orchestration must only be connected after the supplied C data contract
exists and passes. This file never silently substitutes the legacy corpus.
"""
from __future__ import annotations
import argparse
import math
import time
import torch
from hcld_common import *


def branches(model,batch):
    return model.forward_branches(batch['S'],batch['z100'],batch.get('RAW'),batch.get('observed'))


def effective_update(model,optimizer,batch,variant,epoch,microbatch=8,clip=1.):
    """Exactly one optimizer step per effective batch with global query count.

    Warm-up retains optimizer history in both branches. Fusion is not frozen or
    detached: its output simply does not enter the first30 epochs' objective.
    """
    target,valid=query_labels(batch['target'],batch['mask'])
    count=int(valid.sum())
    if not count:
        optimizer.zero_grad(set_to_none=True)
        return dict(optimizer_steps=0,skipped_no_query_labels=True,valid_queries=0)
    if not torch.isfinite(target[valid]).all():raise ValueError('Valid target is not finite')
    model.train();optimizer.zero_grad(set_to_none=True)
    warm=variant=='H_FULL' and epoch<=30
    totals={'joint_sse':0.,'soh_sse':0.,'raw_sse':0.,'native_aux_loss':0.}
    n=len(target);before={name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    started=time.perf_counter();diagnostics=[]
    for start in range(0,n,microbatch):
        end=min(start+microbatch,n)
        small={k:v[start:end] if torch.is_tensor(v) else v for k,v in batch.items()}
        output=branches(model,small);yy=target[start:end];vv=valid[start:end]
        def component(name):
            value=output.get(name)
            return masked_sse(value,yy,vv) if value is not None else None
        joint=component('joint');soh=component('soh');raw=component('raw')
        if variant=='B_S':loss=joint/count
        elif variant=='B_R':loss=joint/count
        elif variant=='B_BMF':
            loss=joint/count
            terms=model.auxiliary_loss_terms(output,yy,vv)
            # Both denominators span the whole effective batch; a microbatch
            # mean would silently overweight batteries with fewer observations.
            cells=int(valid.any(-1).sum())
            aux=(terms['recovery_weight']*terms['recovery_sum']/count
                 +terms['alignment_weight']*terms['alignment_sum']/max(1,cells))
            if not torch.isfinite(aux):raise ValueError('Nonfinite native BMF auxiliary objective')
            loss=loss+aux;totals['native_aux_loss']+=float(aux.detach())
        else:
            if soh is None or raw is None:raise ValueError('Joint model missing branch supervision')
            loss=(soh+raw)/count if warm else (joint+.1*soh+.1*raw)/count
        if not torch.isfinite(loss):raise ValueError('Nonfinite supervised objective')
        loss.backward()
        for key,item in [('joint_sse',joint),('soh_sse',soh),('raw_sse',raw)]:
            if item is not None:totals[key]+=float(item.detach())
        diagnostics.append((end-start,output.get('diagnostics',{})))
    group_norms={};received=[]
    for name,p in model.named_parameters():
        if p.grad is None:continue
        if not torch.isfinite(p.grad).all():raise ValueError('Nonfinite gradient '+name)
        received.append(name);group=name.split('.')[0]
        values=group_norms.setdefault(group,{'squared':0.,'elements':0})
        values['squared']+=float(p.grad.detach().double().square().sum());values['elements']+=p.numel()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip)
    if not torch.isfinite(norm):raise ValueError('Nonfinite clipped gradient norm')
    optimizer.step()
    updates={}
    for name,p in model.named_parameters():
        if name not in before:continue
        group=name.split('.')[0];item=updates.setdefault(group,{'change_sq':0.,'previous_sq':0.})
        item['change_sq']+=float((p.detach()-before[name]).double().square().sum())
        item['previous_sq']+=float(before[name].double().square().sum())
    group_report={k:dict(gradient_norm=math.sqrt(v['squared']),gradient_rms=math.sqrt(v['squared']/max(1,v['elements'])),
                         relative_update_norm=math.sqrt(updates[k]['change_sq'])/max(math.sqrt(updates[k]['previous_sq']),1e-30)) for k,v in group_norms.items()}
    diagnostic_summary={}
    for weight,item in diagnostics:
        for key,value in item.items():
            if torch.is_tensor(value) and value.numel()==1:
                if not torch.isfinite(value):raise ValueError('Nonfinite diagnostic '+key)
                diagnostic_summary.setdefault(key,[]).append((weight,float(value)))
    # A battery-weighted mean of microbatch diagnostics, not a pooled-token
    # statistic. Raw per-token arrays are intentionally not public artifacts.
    diagnostic_summary={k:sum(w*x for w,x in v)/sum(w for w,x in v) for k,v in diagnostic_summary.items()}
    return dict(optimizer_steps=1,skipped_no_query_labels=False,valid_queries=count,effective_batteries=n,
                microbatches=math.ceil(n/microbatch),warmup=warm,loss_joint=totals['joint_sse']/count,
                loss_soh=totals['soh_sse']/count,loss_raw=totals['raw_sse']/count,
                native_aux_loss=totals['native_aux_loss'],preclip_gradient_norm=float(norm),
                gradient_groups=group_report,received_gradient_names=received,diagnostics=diagnostic_summary,
                seconds=time.perf_counter()-started)


def status():
    selected=list(RESULTS.glob('P1/**/SELECTED.json'));complete=list(RESULTS.glob('P1/**/DONE.json'))
    return dict(expected_P1_units=56,source_selected=len(selected),inner_complete=len(complete),
                data_contract_present=(REPORT/'DATA_CONTRACT.json').exists(),execution_lock_present=(ROOT/'configs/HCLD_EXECUTION_LOCK.json').exists(),
                package_status=read_json(REPORT/'PACKAGE_RECEIPT.json')['status'] if (REPORT/'PACKAGE_RECEIPT.json').exists() else 'NO_RECEIPT')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('status','check-readiness'))
    args=parser.parse_args()
    if args.action=='status':print(status())
    else:require_execution_ready();print({'readiness':'PASS'})
