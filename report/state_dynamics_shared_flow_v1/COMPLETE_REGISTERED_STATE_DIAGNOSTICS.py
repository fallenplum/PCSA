"""Complete the registered lambda/kappa distributions and window state changes.

Inference only, after all source choices are sealed. This supplements the
existing action means; it changes no model, loss, checkpoint or stage gate.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow.model import build,flow
from scripts.state_dynamics_shared_flow.evaluate import selected_paths
from scripts.mamba_flow_fair_confirmation import train as fair

QUANTILES=[0.,.05,.25,.5,.75,.95,1.]
WINDOWS={'near':(101,200),'mid':(201,500),'far1000':(501,1000),'tail':(1001,5000)}


def dist(values):
    x=np.asarray(values).reshape(-1)
    if not len(x):return dict(elements=0,mean=None,quantiles=None)
    assert np.isfinite(x).all()
    return dict(elements=len(x),mean=float(x.mean()),
        quantiles={str(q):float(v) for q,v in zip(QUANTILES,np.quantile(x,QUANTILES))})


def run(shard=0,shards=1):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    seal=c.read(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status']=='ALL_AUTHORIZED_SOURCE_SELECTIONS_SEALED'
    units=[u for u in seal['all_units'] if u['arm']!='C0' and not u['arm'].endswith('-FAIR')]
    allrows=[];forward_calls=0
    for number,u in enumerate(units):
        if number%shards!=shard:continue
        root,receipt,reused=selected_paths(u)
        assert not reused and c.sha(root/'selected.pt')==receipt['selected_checkpoint_sha256']
        net,_=build(u['arm'],u['seed'],u.get('backbone'))
        ck=torch.load(root/'selected.pt',map_location='cpu',weights_only=False)
        net.load_state_dict(ck['model']);net.cuda().eval();del ck
        for role in ['val','test']:
            pack=c.load_data(u['fold'],role)
            collect={k:[] for k in ['lambda_h','lambda_f','mu_h','mu_f','kappa','gate','state','valid']}
            window_values={w:[] for w in WINDOWS}
            with torch.no_grad():
                for start in range(0,len(pack['raw']),8):
                    ix=slice(start,start+8)
                    z=net(**fair.inputs(pack,ix,'cuda'),return_context=True)['context'];forward_calls+=1
                    for key,v in [('lambda_h',z['theta_h'][0]),('mu_h',z['theta_h'][1]),
                        ('lambda_f',z['theta_f'][0]),('mu_f',z['theta_f'][1]),
                        ('kappa',z['kappa']),('gate',z['gate']),('state',z['state']),('valid',z['valid'])]:
                        collect[key].append(v.cpu().numpy())
                    for w,(lo,hi) in WINDOWS.items():
                        q=torch.arange(lo,hi+1,device='cuda',dtype=z['state'].dtype)
                        f=flow(z['state'][:,None],(q[None,:,None]-100)/1000.,
                            (z['theta_f'][0][:,None],z['theta_f'][1][:,None]))
                        change=(f-z['state'][:,None]).norm(dim=-1).cpu().numpy()
                        support=pack['score_mask'][ix,lo-1:hi]
                        count=support.sum(-1)
                        means=np.divide((change*support).sum(-1),count,
                            out=np.full(len(count),np.nan),where=count>0)
                        window_values[w].extend(means.tolist())
            collect={k:np.concatenate(v) for k,v in collect.items()}
            for domain in sorted(set(pack['domains'].astype(str))):
                use=pack['domains'].astype(str)==domain;v=collect['valid'][use]
                rows={k:dist(collect[k][use]) for k in ['lambda_h','lambda_f','mu_h','mu_f']}
                rows['kappa_observed_records']=dist(collect['kappa'][use][v])
                rows['gate_observed_records']=dist(collect['gate'][use][v])
                rows['gate_missing_records']=dist(collect['gate'][use][~v])
                windows={}
                for w,values in window_values.items():
                    x=np.asarray(values)[use];x=x[np.isfinite(x)]
                    windows[w]=dict(supported_cells=len(x),mean_state_L2_change=float(x.mean()) if len(x) else None,
                        mean_per_coordinate_RMS_change=float(x.mean()/np.sqrt(net.r)) if len(x) else None)
                allrows.append(dict(unit=u['name'],role=role,domain=str(domain),cells=int(use.sum()),r=net.r,
                    distributions=rows,state_change_windows=windows,
                    elements_and_tokens_are_not_independent_samples=True))
            c.save_npz(c.PRIVATE/'state_diagnostic_completion'/u['name']/(role+'.npz'),
                **collect,ids=pack['ids'],domains=pack['domains'],
                **{w:np.asarray(v) for w,v in window_values.items()})
            del pack,collect
        del net;torch.cuda.empty_cache()
    value=dict(status='PASS',shard=shard,shards=shards,rows=allrows,
        forward_calls=forward_calls,new_optimizer_updates=0,new_model_selections=0,
        source_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        script_sha256=c.sha(Path(__file__)),quantiles=QUANTILES,
        window_masks_used_only_after_forward_for_reporting=True)
    c.write(c.PUBLIC/'state_diagnostic_completion'/('shard_'+str(shard)+'.json'),value)
    print('REGISTERED_STATE_DIAGNOSTICS_COMPLETE',shard,len(allrows),flush=True)


if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 0,int(sys.argv[2]) if len(sys.argv)>2 else 1)
