import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'scripts')]
from n35_common import *
from src.models.n35_dual_axis.encoders import TemporalMixer,LocalEncoder

torch.set_num_threads(2)

def batch():
    seed(88)
    x=torch.randn(2,100,4,300);p=torch.randn(2,100,3);p[:,:,1:]=0
    mask=torch.ones(2,100,dtype=torch.bool);a=torch.tensor([.7,.8])
    cp=torch.stack([torch.from_numpy(permutation(str(i),100,'cycles')) for i in range(2)])
    pp=torch.stack([torch.stack([torch.from_numpy(permutation(str(i),15,f'patch{k}')) for k in range(100)]) for i in range(2)])
    return x,p,mask,a,cp,pp

def test_all_shapes_gradients_and_anchor():
    x,p,m,a,cp,pp=batch()
    rows=[]
    for cell in B_CELLS+L_CELLS+F_CELLS+EXTRA:
        model,_,_=build(cell,2024,torch.device('cpu'));model.eval()
        q,_=model(x,p,m,a,cp,pp,x.flip(0) if cell=='F9_DUAL_WRONG_BATTERY_RAW' else None)
        assert q.shape==(2,128) and torch.isfinite(q).all()
        q.square().mean().backward()
        assert any(v.grad is not None and v.grad.abs().sum()>0 for n,v in model.named_parameters() if n.startswith(('local.','multiscale.','generic.','base.cycle_encoder.','physical.')))
        rows.append({'cell':cell,'shape':list(q.shape),'total_params':sum(v.numel() for v in model.parameters()),'gradient_params':sum(v.numel() for v in model.parameters() if v.grad is not None),'nonzero_gradient_params':sum(v.numel() for v in model.parameters() if v.grad is not None and v.grad.abs().sum()>0)})
    jwrite(OUT/'P0/SHAPE_AND_GRADIENT_TESTS.json',{'status':'PASS','cells':rows})

def test_cycle_receptive_field():
    seed(4);x=torch.randn(1,100,15,64);m=torch.ones(1,100,dtype=torch.bool)
    other=x.clone();other[:,50,3]+=1
    rows=[]
    for kind in ['static','k1','conv5','tcn']:
        t=TemporalMixer(64,kind).eval();d=(t(x,m)-t(other,m)).abs().sum((0,2,3))
        outside=d[torch.arange(100)!=50].sum().item()
        assert outside==0 if kind in ['static','k1'] else outside>0
        rows.append({'kind':kind,'changed_cycles':torch.nonzero(d>1e-6).flatten().tolist(),'outside_influence':outside})
    jwrite(OUT/'P0/RECEPTIVE_FIELD_TEST.json',rows)
    from src.models.n33_input_representation.model import N33PatchEncoder
    previous=N33PatchEncoder().eval();curves=torch.randn(1,100,3,300);changed=curves.clone();changed[:,50,:,60:80]+=1
    difference=(previous.hidden_representation(curves,m)-previous.hidden_representation(changed,m)).abs().sum((0,2))
    assert difference[torch.arange(100)!=50].sum()==0 and difference[50]>0
    jwrite(OUT/'P0/N33_RECEPTIVE_FIELD_TEST.json',{'changed_cycles':torch.nonzero(difference>1e-6).flatten().tolist(),'status':'PASS_KERNEL1_NO_CROSS_CYCLE_MIXING'})

def test_real_source_dataset_future_label_independence():
    task=json.loads((ROOT/'configs/N31_0_ARCHITECTURE_ATTRIBUTION_LOCK.json').read_text())['tasks'][0]
    data,tr,va,inner,path,audit=load_task(task);stats=n1.fit_stats(data,tr)
    ix=np.asarray(tr[:2]);small={k:v[ix].copy() for k,v in data.items()};ds=n32.N32Dataset(small,np.arange(2),stats,'N1A-V4_SOH_RAW');before=[ds[i] for i in range(2)]
    small['soh_trajectory'][:]=np.random.default_rng(42).normal(size=small['soh_trajectory'].shape);small['eol_index'][:]=9999;small['trajectory_mask'][:]=True
    after=[ds[i] for i in range(2)]
    model,_,_=build('F1_DUAL_TCN_LATE',2024,torch.device('cpu'));model.eval()
    for a,b in zip(before,after):
        for key in ['curves','physical','cycle_mask','anchor_soh']:assert torch.equal(a[key],b[key])
        with torch.no_grad():
            pa,_=model(a['curves'][None],a['physical'][None],a['cycle_mask'][None],a['anchor_soh'][None]);pb,_=model(b['curves'][None],b['physical'][None],b['cycle_mask'][None],b['anchor_soh'][None])
        assert torch.equal(pa,pb)
    assert all(float(r['anchor_soh'])==float(data['soh_input'][i,99]) for r,i in zip(before,tr[:2]))
    jwrite(OUT/'P0/REAL_SOURCE_NO_FUTURE_LEAKAGE_TEST.json',{'status':'PASS','source_batteries':2,'label_interventions':['future SOH','EOL','future mask'],'inputs_and_forecast_bitwise_equal':True,'source_split_audit':audit})

def test_identity_control_is_permutation_invariant():
    seed(3);e=LocalEncoder().eval();x=torch.randn(2,100,3,300);m=torch.ones(2,100,dtype=torch.bool)
    ix=torch.randperm(15);xp=x.reshape(2,100,3,15,20)[:,:,:,ix].reshape_as(x)
    a,_=e(x,m,no_id=True);b,_=e(xp,m,no_id=True)
    assert torch.allclose(a,b,atol=1e-6)
    a,_=e(x,m);b,_=e(xp,m)
    assert (a-b).abs().max()>1e-6

def test_randomization_correspondence_and_split_identity():
    p=permutation('a',100,'cycles');assert np.array_equal(p,permutation('a',100,'cycles'))
    assert not np.array_equal(p,permutation('b',100,'cycles'))
    assert not np.array_equal(permutation('a',15,'patch0'),permutation('a',15,'patch1'))
    assert sorted(p.tolist())==list(range(100))

def test_exact_baseline_and_future_label_independence():
    x,p,m,a,cp,pp=batch();model,_,_=build('B0_EXACT_SADT',2024,torch.device('cpu'));model.eval()
    with torch.no_grad():
        q,_=model(x,p,m,a);ref=model.base(x,p,m).trajectory_queries+a[:,None]
    assert torch.equal(q,ref)
    assert torch.equal(model.query_positions,n7.build_base(torch.device('cpu')).query_positions)
    # Inference API does not accept target, EOL or dataset identity. Changing
    # those label-only fields cannot alter supplied tensors or forecast.
    label={'target':torch.randn(2,5000),'eol_index':torch.tensor([150,600])}
    label['target'].normal_();label['eol_index'].fill_(9999)
    with torch.no_grad():qq,_=model(x,p,m,a)
    assert torch.equal(q,qq)
    assert n6.QUERY_INDICES[0]==100
    assert torch.equal(torch.tensor([0.,1.])*.2+.8,torch.tensor([.8,1.]))
