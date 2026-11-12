"""Finite Flow equivalence, prefix isolation and source checkpoint replay."""
import argparse,hashlib
import numpy as np
import torch
from . import common as c
from .model import initialized_model
from .train_flow import microbatch_objective
from .io import inputs,predict
from .evaluate import math_flags,load_selected,check_cohort
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.common_flow_state_encoder_factorial import model as original
from scripts.self_reference_selection.model import SelfReferenceFlow

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');a=p.parse_args();device=a.device
    math_flags();torch.set_num_threads(2);records=[]
    for arm in c.FLOW_ARMS:
        unit=next(u for u in c.units() if u['arm']==arm and u['fold']=='HUST' and u['seed']==3407)
        model,meta=initialized_model(unit);model=model.to(device)
        pack=c.load_data('HUST','train',include_reference=arm=='SR-111',include_capacity_state=True)
        ix=np.arange(2);inp=inputs(pack,ix,device)
        if arm=='SR-111':inp['reference']=torch.as_tensor(pack['reference'][ix],device=device)
        before=parameter_hash(model);model.eval()
        with torch.no_grad():
            output=model(**inp)
            for cutoff in (40,60,80,100):
                base=model(**inp,cutoff=cutoff)
                modified={k:v.clone() for k,v in inp.items()};modified['raw'][:,cutoff:]=torch.nan
                if 'reference' in modified:modified['reference'][:,cutoff:]=torch.nan
                changed=model(**modified,cutoff=cutoff)
                for key in ('queries','anchor'):torch.testing.assert_close(base[key],changed[key],atol=0,rtol=0)
            corrupt={k:v.clone() for k,v in inp.items()};corrupt['raw'][~inp['point_mask']]=torch.nan
            if 'reference' in corrupt:corrupt['reference'][~inp['point_mask']]=torch.nan
            changed=model(**corrupt)
            for key in ('queries','anchor'):torch.testing.assert_close(output[key],changed[key],atol=0,rtol=0)
        q=c.QUERY-1;mask=pack['loss_mask'][ix][:,q];am=pack['anchor_capacity_state'][ix]==1;auxmask=pack['capacity_state'][ix,39]==1
        tensor=lambda x:torch.as_tensor(x,device=device)
        model.train();torch.manual_seed(8877)
        loss,parts=microbatch_objective(model,arm,inp,tensor(np.where(mask,pack['target_encoded'][ix][:,q],0)),tensor(mask),tensor(np.where(am,pack['anchor_label_encoded'][ix],0)),tensor(am),int(mask.sum()),int(am.sum()),40,tensor(np.where(auxmask,pack['target_encoded'][ix,39],0)),tensor(auxmask),int(auxmask.sum()))
        loss.backward();assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert all(p.grad is not None for p in model.parameters())
        assert before==parameter_hash(model)
        row=dict(arm=arm,parameters=meta['parameters'],initial_state_sha256=before,masked_nan_and_prefix_isolation=True,all_parameters_have_gradient_path=True,optimizer_updates=0,gradient_objective=float(loss.detach()))
        if arm=='Vanilla-Mamba2-Flow':
            # Independent old PM16 class against the new compatibility wrapper.
            control,_=original.build('PM16',3407,require_canonical=False);saved=torch.load(c.initializer(3407)[0],map_location='cpu',weights_only=True);control.load_state_dict(saved['model']);control._forward_pre_hooks.clear();control._forward_pre_hooks_with_kwargs.clear();control=control.to(device)
            control.train();model.zero_grad(set_to_none=True);control.zero_grad(set_to_none=True)
            torch.manual_seed(7788);left=model(**inp);ll=left['queries'].square().mean()+left['anchor'].square().mean();ll.backward()
            torch.manual_seed(7788);right=control(**inp);rr=right['queries'].square().mean()+right['anchor'].square().mean();rr.backward()
            torch.testing.assert_close(left['queries'],right['queries'],atol=0,rtol=0)
            for (n,p),(m,r) in zip(model.named_parameters(),control.named_parameters()):
                assert n==m;torch.testing.assert_close(p.grad,r.grad,atol=0,rtol=0)
            row['original_PM16_forward_and_gradient_exact']=True
        records.append(row);del model
        torch.cuda.empty_cache() if device.startswith('cuda') else None
    # Replay each reused source selected model, without touching old target bytes.
    replays=[]
    for unit in c.units():
        if unit['action']!='reuse':continue
        model,fit,meta,binding=load_selected(unit,device=device)
        pack=c.load_data(unit['fold'],'val',include_reference=unit['arm']=='SR-111')
        output=predict(model,pack,device,8)
        with np.load(binding['source_archive'],allow_pickle=False) as archive:
            check_cohort(archive,pack)
            diff={}
            for field in ('queries','learned_anchor','prediction'):
                np.testing.assert_allclose(output[field],archive[field],atol=2e-6,rtol=1e-5);diff[field+'_maximum_encoded_difference']=float(np.max(np.abs(output[field]-archive[field])))
        replays.append(dict(name=unit['name'],maximum_encoded_differences=diff,selected_checkpoint_sha256=c.sha(binding['selected_path'])))
        print('SOURCE_REPLAY_PASS',unit['name'],flush=True);del model;torch.cuda.empty_cache() if device.startswith('cuda') else None
    receipt=dict(status='PASS',passed=True,flow_checks=records,reused_source_replays=replays,optimizer_updates=0,target_arrays_read=False)
    c.write(c.PUBLIC/'FLOW_FINITE_ACCEPTANCE.json',receipt)
if __name__=='__main__':main()
