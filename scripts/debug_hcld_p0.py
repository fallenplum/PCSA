"""Fixed source-only eight-cell learning check; states are discarded afterwards."""
from __future__ import annotations
import argparse
import gc
import time
import numpy as np
import torch
from hcld_common import ROOT,REPORT,VARIANTS,STATE,seed,write_json,read_json,sha,parameter_groups,query_labels,masked_sse
from hcld_factory import create_model
from run_hcld import effective_update


def no_dropout(model):
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.
        if isinstance(module,torch.nn.MultiheadAttention):module.dropout=0.
    return model


def batch8(path,device):
    with np.load(path,allow_pickle=False) as data:
        identifiers=[str(x) for x in data['ids']];domains=[str(x) for x in data['domains']]
        # Fixed two per domain before looking at any target values. First four
        # lexicographic domains supply eight cells; same indices for all models.
        chosen=[]
        for domain in sorted(set(domains)):
            choices=sorted((i for i,d in enumerate(domains) if d==domain),key=lambda i:identifiers[i])
            chosen.extend(choices[:2])
            if len(chosen)>=8:break
        chosen=chosen[:8]
        if len(chosen)!=8:raise RuntimeError('P0 requires eight fixed source cells')
        private=dict(ids=[identifiers[i] for i in chosen],domains=[domains[i] for i in chosen],indices=chosen)
        tensors={k:torch.from_numpy(data[k][chosen].copy()).to(device) for k in ('S','z100','RAW','observed','target','mask')}
    return tensors,private


@torch.no_grad()
def losses(model,batch):
    model.eval();out=model.forward_branches(batch['S'],batch['z100'],batch['RAW'],batch['observed'])
    target,mask=query_labels(batch['target'],batch['mask']);den=int(mask.sum())
    if not den:raise RuntimeError('Fixed source debug batch has no observed query labels')
    return {k:float(masked_sse(out[k],target,mask)/den) for k in ('joint','soh','raw') if out.get(k) is not None}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=str,default='dataset/hcld_causal_v1/outer_HUST__inner_ISU_ILCC/train.npz')
    parser.add_argument('--updates',type=int,default=300);parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if not 1<=args.updates<=300:raise ValueError('P0 budget capped at300 updates')
    seed(2024);path=ROOT/args.cache;device=torch.device(args.device);batch,private=batch8(path,device)
    private['cache_sha256']=sha(path);write_json(STATE/'P0_FIXED_SOURCE_CELLS.json',private)
    receipt=dict(status='RUNNING',scope='SOURCE_ONLY_DEBUG_NOT_A_PERFORMANCE_OR_SELECTION_RESULT',
        task='outer_HUST__inner_ISU_ILCC',cells=8,selection='lexicographic domains then first two lexicographic source-train IDs; first8',
        dropout=0.,maximum_updates=args.updates,stop_rule='after at least80 updates, stop when joint queryMSE <=half initial at three consecutive ten-update measurements; else cap300',
        purpose='finite supervised objective and meaningful learning with both branches; no zero-error requirement',
        debug_epoch_argument=31,debug_H_FULL_joint_objective_from_start=True,
        formal_fits=0,inner_evaluations=0,outer_evaluations=0,models=[])
    write_json(REPORT/'P0_SOURCE_LEARNING.json',receipt)
    for variant in VARIANTS:
        seed(2024);model=no_dropout(create_model(variant,2024,dropout=0.)).to(device)
        native=getattr(model,'recommended_optimizer',{})
        opt=torch.optim.AdamW(parameter_groups(model,native.get('weight_decay',1e-4)),lr=native.get('lr',3e-4))
        initial=losses(model,batch);history=[];consecutive=0;started=time.perf_counter()
        for update in range(1,args.updates+1):
            report=effective_update(model,opt,batch,variant,31,microbatch=8)
            if report['optimizer_steps']!=1:raise RuntimeError('Unexpected skipped debug update')
            if update==1 or update%10==0 or update==args.updates:
                current=losses(model,batch)
                history.append(dict(update=update,query_mse=current,gradient_groups=report['gradient_groups'],
                    diagnostics=report['diagnostics'],seconds=time.perf_counter()-started))
                consecutive=consecutive+1 if current['joint']<=.5*initial['joint'] else 0
                if update>=80 and consecutive>=3:break
        final=losses(model,batch);passed=final['joint']<initial['joint'] and np.isfinite(final['joint'])
        row=dict(variant=variant,status='PASS_SOURCE_LEARNABILITY' if passed else 'NEEDS_ENGINEERING_DIAGNOSIS',
            optimizer_updates=update,initial_query_mse=initial,final_query_mse=final,
            joint_reduction_factor=final['joint']/max(initial['joint'],1e-30),seconds=time.perf_counter()-started,
            history=history,states_discarded=True)
        receipt['models'].append(row);write_json(REPORT/'P0_SOURCE_LEARNING.json',receipt)
        print(variant,row['status'],update,row['joint_reduction_factor'],flush=True)
        del model,opt;gc.collect();torch.cuda.empty_cache() if device.type=='cuda' else None
    receipt['debug_fits']=len(receipt['models']);receipt['optimizer_updates']=sum(x['optimizer_updates'] for x in receipt['models'])
    receipt['status']='PASS_SOURCE_LEARNABILITY_ONLY' if all(x['status']=='PASS_SOURCE_LEARNABILITY' for x in receipt['models']) else 'ENGINEERING_BLOCKED'
    receipt['all_states_discarded']=True;write_json(REPORT/'P0_SOURCE_LEARNING.json',receipt)


if __name__=='__main__':main()
