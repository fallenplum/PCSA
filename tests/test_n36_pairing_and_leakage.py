from test_n36_contract import inputs
from n36_common import TASKS,prior,n1,Dataset,build,torch,np,reference_change

def test_real_data_future_eol_invariance_and_split_identity():
    torch.set_num_threads(4)
    data,tr,va,inner,path,audit=prior.load_task(TASKS[0]);stats=n1.fit_stats(data,tr)
    assert not (set(data['file_name'][tr])&set(data['file_name'][va]))
    assert not (set(data['file_name'][inner])&set(data['file_name'][np.r_[tr,va]]))
    assert not np.any(data['canonical_dataset_id']==TASKS[0]['outer_fold'])
    original=Dataset(data,tr[:2],stats)
    changed=dict(data);changed['soh_trajectory']=np.full_like(data['soh_trajectory'],123)
    changed['eol_index']=np.full_like(data['eol_index'],4999)
    other=Dataset(changed,tr[:2],stats)
    model,_,_=build('A4',2024,torch.device('cpu'));model.eval()
    with torch.no_grad():
        for a,b in zip(original.rows,other.rows):
            for key in ['curves','physical','cycle_mask','reference','delta','anchor_soh']:
                assert torch.equal(a[key],b[key])
            args=lambda r:(r['curves'][None],r['physical'][None],r['cycle_mask'][None],r['anchor_soh'][None])
            assert torch.equal(model(*args(a))[0],model(*args(b))[0])

def test_outer_labels_cannot_change_pruned_source_inputs():
    # Real NPZ archive label perturbation, same pruning expression as N14.
    from n36_common import ROOT
    with np.load(ROOT/'cache/fold_corpora/HUST.npz') as pack:
        split=pack['split'].astype(str);keep=np.flatnonzero(np.isin(split,['train','val']))
        target=pack['soh_trajectory'];copy=target.copy();copy[split=='test']=987
        assert torch.equal(torch.from_numpy(target[keep]),torch.from_numpy(copy[keep]))
        assert not np.any(pack['canonical_dataset_id'][keep]=='HUST')
        curves=pack['cycle_curve_data'];assert np.isfinite(curves[keep]).all()

def test_true_n35_baseline_forward_and_all_active_shapes():
    from src.models.n35_dual_axis.model import N35Model
    from n36_common import kwargs
    torch.set_num_threads(4);x,m=inputs();p=torch.zeros(2,100,3);a=torch.ones(2)
    model,_,_=build('A0',2024,torch.device('cpu'));old=N35Model('B0_EXACT_SADT',model.base)
    model.eval();old.eval()
    with torch.no_grad():assert torch.equal(model(x,p,m,a)[0],old(x,p,m,a)[0])
    refs,d=reference_change(x,m)
    for c in ['A1','A2','A3','A4','A5','A6','A7','A8','A9','A10','A11','A12','A13','A14','A15']:
        model,_,_=build(c,2024,torch.device('cpu'));model.eval()
        b={'curves':x,'donor_delta':d.flip(0),'donor_context':refs.flip(0),
           'donor_reference':refs.flip(0),'cycle_permutation':torch.arange(100)[None].expand(2,-1)}
        y,reps=model(x,p,m,a,**kwargs(b,c,refs.mean(0,keepdim=True)))
        assert y.shape==(2,128) and torch.isfinite(y).all()
        y.square().mean().backward()
        assert all(v.grad is not None for k,v in model.named_parameters() if k.startswith(('delta_encoder','context_encoder','fusion','single','stats_mlp','soh_projection')))
