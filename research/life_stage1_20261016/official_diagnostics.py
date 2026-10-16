"""Dynamic probes of frozen local models; direct API versus official collation."""
import ast
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import traceback
import torch
from audit import dump

HERE=Path(__file__).resolve().parent

def config(maximum=8):
    return SimpleNamespace(task_name='classification',early_cycle_threshold=maximum,
        seq_len=1,charge_discharge_length=16,d_model=16,d_ff=32,e_layers=1,d_layers=1,
        n_heads=2,dropout=0.,factor=3,activation='gelu',enc_in=3,output_num=1,
        patch_len=16,stride=8,pred_len=1)

def collator(code):
    t=ast.parse((code/'data_provider/data_loader.py').read_text(encoding='utf-8'))
    f=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='my_collate_fn_baseline')
    env={'torch':torch}; exec(compile(ast.Module(body=[f],type_ignores=[]),'<frozen_official_collate>','exec'),env)
    return env[f.name]

def collate_input(fn,x,mask):
    samples=[dict(cycle_curve_data=a.clone(),curve_attn_mask=m.clone(),life_class=0.,
        labels=1000.,scaled_life_class=0.,weight=1.,seen_unseen_id=1.) for a,m in zip(x,mask)]
    return fn(samples)[:2]

def run():
    start=time.perf_counter(); torch.set_num_threads(2); torch.manual_seed(42)
    code=HERE/'local_private/code_snapshot'
    sys.path.insert(0,str(code))
    result={'scope':'random CPU weights and small shapes; tests API boundaries, not learned accuracy',
        'model_config':vars(config()),'results':[]}
    fn=collator(code)
    for name in ['CPTransformer','PatchTST']:
        try:
            module=importlib.import_module('models.'+name)
            m=module.Model(config()).eval()
            x=torch.randn(2,8,3,16); mask=torch.zeros(2,8); mask[:,:4]=1
            future=x.clone(); future[:,4:]=torch.randn_like(future[:,4:])*100
            with torch.no_grad():
                p=m(x.clone(),mask.clone()); pf=m(future.clone(),mask.clone())
                xc,mc=collate_input(fn,x,mask); xf,mf=collate_input(fn,future,mask)
                pc=m(xc,mc); pfc=m(xf,mf)
            row={'model':name,'direct_future_max_abs_delta':float((p-pf).abs().max()),
                'official_collated_future_max_abs_delta':float((pc-pfc).abs().max()),
                'official_collate_invariance_pass':bool(torch.allclose(pc,pfc,rtol=0,atol=0)),
                'direct_invariance_pass':bool(torch.allclose(p,pf,rtol=0,atol=1e-6)),
                'parameters':sum(p.numel() for p in m.parameters())}
            # A trained-state-preserving wrapper must zero hidden input before this API.
            # Fixed flatten head rejects variable padded lengths; cannot claim padding invariance.
            try:
                with torch.no_grad():m(torch.cat([xc,torch.zeros(2,4,3,16)],dim=1),torch.cat([mc,torch.zeros(2,4)],dim=1))
                row['longer_padding']='accepted'
            except Exception as ex:row['longer_padding']=type(ex).__name__+': '+str(ex)
            # Verify actual optimization is runnable on two synthetic CPU batches.
            m.train(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
            losses=[]
            for _ in range(2):
                opt.zero_grad(); z=m(xc.clone(),mc.clone()); loss=((z-.5)**2).mean()
                loss.backward(); opt.step(); losses.append(float(loss.detach()))
            row['synthetic_optimizer_losses']=losses
            result['results'].append(row)
        except Exception:
            result['results'].append({'model':name,'error':traceback.format_exc()})
    # Same observed points, but two zero padding lengths change unmasked PatchTST normalization.
    z=torch.arange(12,dtype=torch.float32).reshape(1,4,3)
    visible=[]
    for length in [8,12]:
        padded=torch.cat([z,torch.zeros(1,length-4,3)],dim=1)
        centered=padded-padded.mean(1,keepdim=True)
        normalized=centered/torch.sqrt(centered.var(1,keepdim=True,unbiased=False)+1e-5)
        visible.append(normalized[:,:4])
    result['patchtst_padding_normalization_visible_max_delta']=float((visible[0]-visible[1]).abs().max())
    result['elapsed_seconds']=time.perf_counter()-start
    dump(HERE/'artifacts/official_model_diagnostics.json',result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':run()
