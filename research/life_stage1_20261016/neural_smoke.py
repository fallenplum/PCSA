"""Real-data cost smoke, not published-score reproduction. One K, tiny fixed cohorts."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
from types import SimpleNamespace
import traceback
import numpy as np
import pandas as pd
import torch
from torch import nn
from audit import dump, sha
from baselines import metrics

HERE=Path(__file__).resolve().parent
HISTORY_ROOT=Path('D:/develop/patchtst/battery_ai/_n45_retrieval_memory_worktree')
DATA=Path('D:/develop/patchtst/BatteryLife/dataset')
K=20

def curve_adapter():
    path=HERE/'local_private/code_snapshot/data_provider/data_loader.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Dataset_original')
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ['get_charge_discharge_curves','resample_charge_discharge_curves']]
    mini=ast.ClassDef(name='FrozenCurves',bases=[],keywords=[],body=methods,decorator_list=[])
    env={'np':np,'pd':pd}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[mini],type_ignores=[])),'<frozen_official_curve_methods>','exec'),env)
    obj=env['FrozenCurves'](); obj.charge_discharge_len=300; obj.ZN_coin_charge_first_file_names=[]
    return obj

def curves(raw,name,budget,adapter):
    nominal=float(raw['nominal_capacity_in_Ah'])
    prefix=raw['cycle_data'][:budget]
    if len(prefix)!=budget:raise ValueError('Unavailable absolute budget')
    dfs=[]
    for idx,c in enumerate(prefix):
        df=pd.DataFrame({key:c[key] for key in ['current_in_A','voltage_in_V','charge_capacity_in_Ah','discharge_capacity_in_Ah','time_in_s']})
        df['cycle_number']=idx+1
        df.loc[df['charge_capacity_in_Ah']<0]=np.nan
        df.loc[df['discharge_capacity_in_Ah']<0]=np.nan
        dfs.append(df.bfill())
    out=adapter.get_charge_discharge_curves(name,pd.concat(dfs),budget,nominal)
    physical=np.array([[np.nanmax(c['discharge_capacity_in_Ah'])/nominal] for c in prefix],dtype=np.float32)
    out=np.asarray(out,dtype=np.float32)
    if not np.isfinite(out).all() or not np.isfinite(physical).all():raise ValueError('Nonfinite real curves')
    return out,physical

def load_h0():
    rel='src/models/n1_history_query/model.py'
    path=HISTORY_ROOT/rel
    blob=subprocess.run(['git','-C',str(HISTORY_ROOT),'show','c0c03a1f9ee4951080e4b5cceb727f361e783256:'+rel],capture_output=True,check=True).stdout
    if blob.replace(b'\r\n',b'\n')!=path.read_bytes().replace(b'\r\n',b'\n'):
        raise RuntimeError('History implementation differs from verified c0c03a1 commit')
    dest=HERE/'local_private/frozen_n1_history_model.py';dest.write_bytes(blob)
    spec=importlib.util.spec_from_file_location('frozen_n1_history_model',dest)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod.N1HistoryQueryModel,hashlib.sha256(blob).hexdigest()

class H0Life(nn.Module):
    """Reuse verified H0 encoder/backbone; new total-life head, no SOH-to-life anchor."""
    def __init__(self,base_type):
        super().__init__()
        self.base=base_type('N1-C0_DIRECT',in_channels=3,physical_dim=1,d_model=128,
            history_layers=4,n_heads=8,hidden_dim=256,dropout=.1,query_count=1,context_cycles=100)
        # Remove forecast-only unused modules, retaining the pretrained architecture path.
        for key in ['direct_head','absolute_head','semantic_heads','time_embedding','query_attention','query_norm']:
            delattr(self.base,key)
        self.head=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,1))
    def forward(self,x,physical,mask):
        # Canonicalize after K before encoding, preserving visible amplitude.
        x=torch.where(mask[:,:,None,None],x,0)
        physical=torch.where(mask[:,:,None],physical,0)
        h=self.base.cycle_encoder(x,physical)+self.base.position[:,:x.shape[1]]
        for block in self.base.history_blocks:h,_,_=block(h,~mask)
        h=self.base.history_norm(h)
        w=mask[:,:,None].to(h.dtype)
        return self.head((h*w).sum(1)/w.sum(1).clamp_min(1)).squeeze(-1)

def main():
    torch.set_num_threads(2);start=time.perf_counter();adapter=curve_adapter()
    base_type,source_sha=load_h0()
    code=HERE/'local_private/code_snapshot';sys.path.insert(0,str(code))
    cp=__import__('models.CPTransformer',fromlist=['Model']).Model
    split=json.loads((HERE/'artifacts/development_split.json').read_text())
    features=json.loads((HERE/'local_private/development_features.json').read_text())
    labels={d['cell']:d['y'] for d in features}
    results=[];failures=[];checks=[];selection={}
    for source,groups in split['roles'].items():
        cohort={part:sorted(names)[:(24 if part=='train' else 8)] for part,names in groups.items()}
        selection[source]=cohort;pack={}
        for part,names in cohort.items():
            xs=[];ps=[];ys=[]
            for name in names:
                try:
                    raw=pickle.loads((DATA/source/name).read_bytes())
                    x,p=curves(raw,name,K,adapter)
                    if not checks:
                        changed=copy.deepcopy(raw)
                        changed['cycle_data'][K:]=[None]*50
                        xf,pf=curves(changed,name,K,adapter)
                        assert np.array_equal(x,xf) and np.array_equal(p,pf)
                        checks.append({'check':'real_official_curve_extractor_future_invariance','passed':True,'source':source})
                    xs.append(x);ps.append(p);ys.append(labels[name])
                except Exception as ex:failures.append({'source':source,'cell':name,'phase':'curves','error':traceback.format_exc()})
            pack[part]=(torch.tensor(np.stack(xs)),torch.tensor(np.stack(ps)),np.array(ys))
        xt,pt,yt=pack['train'];xv,pv,yv=pack['val'];mu=float(np.log(yt).mean());std=max(float(np.log(yt).std()),1e-3)
        target=torch.tensor((np.log(yt)-mu)/std,dtype=torch.float32)
        for name in ['H0_encoder_total_life_adapter','Official_CPTransformer_small_cohort']:
            t=time.perf_counter();torch.manual_seed(42);rng=np.random.default_rng(42)
            model=H0Life(base_type) if name.startswith('H0') else cp(SimpleNamespace(d_ff=256,d_model=128,
                charge_discharge_length=300,early_cycle_threshold=K,dropout=0.,e_layers=12,d_layers=0,
                factor=3,n_heads=4,activation='gelu',output_num=1))
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);losses=[]
            def forward(x,p):
                mask=torch.ones(x.shape[:2],dtype=torch.bool)
                return model(x,p,mask) if name.startswith('H0') else model(x,mask.float()).squeeze(-1)
            try:
                if name.startswith('H0'):
                    model.eval()
                    with torch.no_grad():
                        ma=torch.ones(2,K,dtype=torch.bool)
                        a=model(xt[:2],pt[:2],ma)
                        xx=torch.cat([xt[:2],torch.full((2,10,3,300),float('nan'))],1)
                        pp=torch.cat([pt[:2],torch.full((2,10,1),float('nan'))],1)
                        mb=torch.cat([ma,torch.zeros(2,10,dtype=torch.bool)],1)
                        b=model(xx,pp,mb)
                        delta=float((a-b).abs().max()); assert delta<1e-5
                        checks.append({'check':'H0_life_adapter_padding_invariance','source':source,'max_delta':delta,'passed':True})
                for epoch in range(5):
                    model.train();total=0.
                    for ids in np.array_split(rng.permutation(len(xt)),max(1,(len(xt)+7)//8)):
                        opt.zero_grad();pred=forward(xt[ids],pt[ids]);loss=((pred-target[ids])**2).mean()
                        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(loss.detach())*len(ids)
                    losses.append(total/len(xt))
                model.eval()
                with torch.no_grad(): pred=np.exp(np.clip(forward(xv,pv).numpy()*std+mu,-10,20))
                row={'source':source,'model':name,'budget':K,'seed':42,'epochs':5,'n_train':len(yt),'n_val':len(yv),
                    'parameters':sum(p.numel() for p in model.parameters()),'seconds':time.perf_counter()-t,'train_losses':losses,**metrics(yv,pred)}
                results.append(row);print(json.dumps(row),flush=True)
            except Exception:failures.append({'source':source,'model':name,'phase':'fit','error':traceback.format_exc()})
    dump(HERE/'artifacts/neural_smoke.json',{'status':'COMPLETE' if not failures else 'COMPLETE_WITH_FAILURES',
        'scope':'Cost/runnability only. Fixed 24 train/8 source-val cells per source, K20, seed42, 5 epochs. No model selection.',
        'history_source_commit':'c0c03a1f9ee4951080e4b5cceb727f361e783256','history_source_sha256':source_sha,
        'H0_changes':'raw channels 4->3, physical features 3->1 capacity/nominal, forecast head -> scalar standardized log-total-life; no forecast pretrained weights or SOH additive anchor',
        'official_CP_changes':'K20 instead of100; 5 instead of100 epochs; AdamW3e-4 instead of official5e-5; other backbone dims d128/e12/d0 from local shell; not official published reproduction',
        'selection':selection,'results':results,'checks':checks,'failures':failures,
        'elapsed_seconds':time.perf_counter()-start,'gpu_used':False,'official_test_evaluations':0})

if __name__=='__main__':main()
