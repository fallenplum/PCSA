"""Minimal synthetic checks for metadata-only sampling and matched Ridge fit."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits
from scripts.source_transfer_failure_v1 import ridge as r

@pytest.fixture(autouse=True)
def single_thread():
    previous=torch.get_num_threads();torch.set_num_threads(1)
    with threadpool_limits(limits=1):yield
    torch.set_num_threads(previous)

def paths(tmp_path,monkeypatch):
    private=tmp_path/'private';public=tmp_path/'public';report=tmp_path/'report'
    for p in (private,public,report):p.mkdir()
    monkeypatch.setattr(r.c,'PRIVATE',private);monkeypatch.setattr(r.c,'PUBLIC',public)
    monkeypatch.setattr(r.c,'REPORT',report);monkeypatch.setattr(r.c,'LOCK',report/'LOCK.json')
    return private,public

def identities(n=60,per_group=2):
    return {'ids':np.asarray(['synthetic-'+str(i) for i in range(n)]),
        'split_groups':np.asarray(['group-'+str(i//per_group) for i in range(n)])}

def synthetic_pack(n,offset=0,missing_bin=True):
    pack=identities(n,2);native=[]
    pack['sources']=np.repeat('ISU_ILCC',n)
    for i in range(n):
        phase=np.arange(2,dtype=np.float32)[None,:,None,None]
        channel=np.arange(3,dtype=np.float32)[None,None,:,None]
        cycle=np.arange(100,dtype=np.float32)[:,None,None,None]
        coordinate=np.arange(150,dtype=np.float32)[None,None,None,:]
        raw=(1.+.01*(i+offset)+phase*.5+channel*.2+cycle*.001+coordinate*.0001).astype(np.float32)
        point=np.ones((100,2,150),bool)
        if missing_bin:point[:,1,:10]=False
        raw=np.where(point[:,:,None,:],raw,0.).astype(np.float32)
        soh=(1.+.002*(i+offset)-.0002*np.arange(100)).astype(np.float32);sm=np.ones(100,bool)
        if i%3==0:sm[17]=False;soh[17]=0
        anchor=np.asarray((soh[-1]-np.float32(.8))/np.float32(.2),np.float32)
        native.append({'arrays':{'RAW':raw,'point_mask':point,'soh_real':soh,'soh_mask':sm,'anchor_encoded':anchor}})
    pack['anchor']=np.asarray([x['arrays']['anchor_encoded'] for x in native],np.float32)
    pack['point_mask']=np.stack([x['arrays']['point_mask'] for x in native]);pack['soh_mask']=np.stack([x['arrays']['soh_mask'] for x in native])
    pack['target_encoded']=pack['anchor'][:,None]+np.arange(5000,dtype=np.float32)[None,:]*-.0001
    pack['target_mask']=np.zeros((n,5000),bool);pack['target_mask'][:,100:800]=True;pack['target_mask'][-1,800:1600]=True
    return pack,native

def test_metadata_only_subsets_are_complete_groups_deterministic_and_near39():
    p=identities();p['target_encoded']=object();p['RAW']=object();p['validation_error']=object()
    plan,candidates=r.choose_subset(p,'G1',19);again,second=r.choose_subset(p,'G1',19)
    assert plan==again and candidates==second and len(candidates)==2048
    assert plan['train_cells'] in (38,40) and plan['preferred_range_reached']
    assert all(np.isin(np.flatnonzero(p['split_groups']==g),plan['selected_indices']).all() for g in plan['selected_groups'])
    best=min(candidates,key=lambda x:(not x['preferred_range'],x['absolute_distance_to_39'],x['candidate_index']))
    assert plan['selected_candidate_index']==best['candidate_index']
    p['target_encoded']=np.full((60,5000),1e9);p['RAW']='changed holdout information'
    assert r.choose_subset(p,'G1',19)[0]==plan

def test_no_feasible_near39_does_not_split_or_duplicate_groups():
    p=identities(52,52);plan,pool=r.choose_subset(p,'G2',41)
    assert plan['train_cells']==52 and plan['train_groups']==1 and not plan['preferred_range_reached']
    assert plan['selected_indices']==list(range(52)) and len(pool)==2048

def test_plan_registers_exactly16_units_and_keeps_true_identities_private(tmp_path,monkeypatch):
    private,public=paths(tmp_path,monkeypatch)
    monkeypatch.setattr(r.original,'fit_shared_scaler',lambda *a:pytest.fail('subset generation cannot fit a scaler'))
    plan=r.prepare_subsets({'G1':identities(),'G2':identities(64)})
    assert len(plan['subsets'])==8 and len(plan['units'])==16
    published=r.c.read(public/'P1_SUBSET_PLAN.json');r.c.public_guard(published)
    assert all('selected_ids' not in x and 'selected_groups' not in x and 'selected_indices' not in x for x in published['subsets'])
    for p in plan['subsets']:
        assert len(r.c.read(r.c.authenticated(private,p['candidate_pool_artifact']))['candidates'])==2048

def test_both_scalers_fit_selected_train_only_and_guard_does_not_change_masks(tmp_path,monkeypatch):
    paths(tmp_path,monkeypatch);train,native_train=synthetic_pack(10);val,native_val=synthetic_pack(4,offset=30,missing_bin=False)
    plan=r.prepare_subsets({'G1':train,'G2':train});lock={'p1_plan_sha256':r.c.sha(r._plan_path())};r.c.write(r.c.LOCK,lock)
    original_mask=train['point_mask'].copy();original_val_mask=val['point_mask'].copy()
    first,features,sub=r.prepare_context('G1',19,lock,train,val,native_train,native_val)
    changed=deepcopy(native_val)
    for x in changed:x['arrays']['RAW']+=np.float32(1e5)
    second,other,_=r.prepare_context('G1',41,lock,train,val,native_train,changed)
    assert first['train_cells']==second['train_cells']==10 # fallback: synthetic whole train below target
    assert first['prefix_scaler_fit_cell_count']==first['feature_scaler_fit_cell_count']==10
    p1=r.c.PRIVATE/'P1_contexts/G1__seed19';p2=r.c.PRIVATE/'P1_contexts/G1__seed41'
    assert r.c.read(p1/'prefix_scaler.json')==r.c.read(p2/'prefix_scaler.json')
    assert r.c.read(p1/'feature_scaler.json')==r.c.read(p2/'feature_scaler.json')
    np.testing.assert_array_equal(features['X_train'],other['X_train'])
    assert not np.array_equal(features['X_val'],other['X_val'])
    np.testing.assert_array_equal(train['point_mask'],original_mask);np.testing.assert_array_equal(val['point_mask'],original_val_mask)
    ix=first['guard']['j0_indices'];assert len(ix)>0
    assert np.all(features['X_train'][:,ix]==0) and np.all(features['X_val'][:,ix]==0)
    assert features['X_train'].shape==(10,880) and features['X_val'].shape==(4,880)

def test_alpha_tie_and_entire_trajectory_selection_are_original_rules():
    rows=[{'alpha':a,'validation':{'full':{'mae':.1+5e-14},'101_200':{'mae':1000-i}}} for i,a in enumerate(r.ALPHAS)]
    assert r.choose_alpha(rows)==8
    rows[2]['validation']['full']['mae']=.01
    assert r.choose_alpha(rows)==2

def test_s_raw_pair_share_context_and_resume_validation_without_another_fit(tmp_path,monkeypatch):
    private,_=paths(tmp_path,monkeypatch);train,native_train=synthetic_pack(10);val,native_val=synthetic_pack(4,offset=20,missing_bin=False)
    plan=r.prepare_subsets({'G1':train,'G2':train});lock={'p1_plan_sha256':r.c.sha(r._plan_path())};r.c.write(r.c.LOCK,lock)
    units=[u for u in plan['units'] if u['split']=='G1' and u['subset_seed']==19]
    actual=r.solver.fit_grid;calls=[]
    def fit(*args,**kwargs):calls.append(args[0].shape);return actual(*args,**kwargs)
    monkeypatch.setattr(r.solver,'fit_grid',fit)
    scorer=r.score_windows
    monkeypatch.setattr(r,'score_windows',lambda *a:(_ for _ in ()).throw(RuntimeError('synthetic validation interruption')))
    with pytest.raises(RuntimeError,match='synthetic validation interruption'):
        r.fit_unit(units[0],lock,train,val,native_train,native_val)
    assert len(calls)==1 and (private/'P1_ridge'/units[0]['unit_id']/'fit_cache.json').exists()
    monkeypatch.setattr(r,'score_windows',scorer)
    a=r.fit_unit(units[0],lock,train,val,native_train,native_val)
    b=r.fit_unit(units[1],lock,train,val,native_train,native_val)
    assert calls==[(10,520),(10,880)] and a['scaler_context_sha256']==b['scaler_context_sha256']
    assert a['source_query_support']==b['source_query_support'] and a['new_Ridge_grids']==b['new_Ridge_grids']==1
    assert a['source_zero_queries']>0 and a['source_singleton_queries']>0
    for receipt in (a,b):
        z=r.c.load_npz(private/'P1_ridge'/receipt['unit_id']/'coefficients.npz');support=z['source_support']
        assert not z['coefficients'][:,support==0].any() and not z['intercepts'][:,support==0].any()
        assert not z['coefficients'][:,support==1].any()
        assert receipt['physical_optimizer_updates']==receipt['new_neural_training']==0
    assert r.fit_unit(units[0],lock)==a and len(calls)==2

def test_group_pairs_use_canonical_group_risks_instead_of_cell_mean():
    pack,_=synthetic_pack(4);pack['target_encoded'][:]=0;pack['anchor'][:]=0
    pack['split_groups']=np.asarray(['singleton_error','triplicate_zero','triplicate_zero','triplicate_zero'])
    baseline=r.score_windows(np.zeros((4,128)),pack)
    q=np.zeros((4,128));q[0,:]=2.
    candidate=r.score_windows(q,pack)
    assert abs(candidate['full']['mae']-.2)<1e-12 # native error .4 in one of two equal-weight groups
    assert abs(candidate['full']['cell_macro_mae']-.1)<1e-12
    assert len(candidate['full']['group_risks'])==2
    receipts=[{'split':'G1','subset_seed':19,'family':family,'status':'COMPLETE',
        'validation':candidate if family=='RAW' else baseline} for family in ('S','RAW')]
    full=[{'split':'G1','family':family,'status':'COMPLETE','validation':baseline} for family in ('S','RAW')]
    groups,summaries=r.paired_validation_groups(receipts,full)
    main=next(x for x in summaries if x['split']=='G1' and x['subset_seed']==19 and x['window']=='full' and x['comparison']=='RAW_minus_S')
    assert abs(main['candidate_minus_baseline_mae']-.2)<1e-12 and abs(main['gain_mae']+.2)<1e-12
    assert main['supported_groups']==2 and main['improved_groups']==0 and main['worsened_groups']==1 and main['tied_groups']==1
    pair=[x for x in groups if x['window']=='full' and x['comparison']=='RAW_minus_S']
    assert len(pair)==2 and sum(x['points'] for x in pair)==int(pack['target_mask'].sum())
    r.c.public_guard(groups)

def test_uncertain_fit_is_not_repeated_and_terminal_failure_is_persistent(tmp_path,monkeypatch):
    private,_=paths(tmp_path,monkeypatch);train,native_train=synthetic_pack(10);val,native_val=synthetic_pack(4,offset=10)
    plan=r.prepare_subsets({'G1':train,'G2':train});lock={'p1_plan_sha256':r.c.sha(r._plan_path())};r.c.write(r.c.LOCK,lock)
    unit=plan['units'][0];calls=[]
    def failed(*a,**kw):calls.append(1);raise RuntimeError('synthetic solve interrupted before cache')
    monkeypatch.setattr(r.solver,'fit_grid',failed)
    with pytest.raises(RuntimeError,match='synthetic solve interrupted'):
        r.fit_unit(unit,lock,train,val,native_train,native_val)
    with pytest.raises(RuntimeError,match='UNCERTAIN_PRIOR_P1_FIT'):
        r.fit_unit(unit,lock,train,val,native_train,native_val)
    assert len(calls)==1 and (private/'P1_ridge'/unit['unit_id']/'fit_started.json').exists()
    terminal=r._terminal_failure(unit,RuntimeError('synthetic terminal failure'))
    assert terminal['failure_is_terminal'] and terminal['uncertain_fit_without_complete_cache']
    assert not terminal['fit_cost_known'] and terminal['Ridge_grid_fit_attempts']==1
    assert r.fit_unit(unit,lock)==terminal and len(calls)==1

def test_resume_does_not_shorten_previously_known_public_ledger(tmp_path,monkeypatch):
    _,public=paths(tmp_path,monkeypatch);train,_=synthetic_pack(10);val,_=synthetic_pack(4,offset=10)
    plan=r.prepare_subsets({'G1':train,'G2':train});lock={'p1_plan_sha256':r.c.sha(r._plan_path())};r.c.write(r.c.LOCK,lock)
    validation=r.score_windows(np.zeros((4,128)),val)
    known=[{**u,'status':'COMPLETE','validation':validation,'new_Ridge_grids':0} for u in plan['units']]
    r.c.write(public/'P1_FIT_RECEIPTS.json',known)
    monkeypatch.setattr(r.c,'load_role',lambda split,role:train if role=='train' else val)
    monkeypatch.setattr(r.c,'load_native',lambda bid:{})
    monkeypatch.setattr(r,'replay_full_baselines',lambda split,*a:[{'split':split,'family':f,'status':'COMPLETE','validation':validation} for f in ('S','RAW')])
    monkeypatch.setattr(r,'fit_unit',lambda unit,*a,**kw:next(x for x in known if x['unit_id']==unit['unit_id']))
    sizes=[];result=r.run_all(lock,on_unit=lambda receipt:sizes.append(len(r.c.read(public/'P1_FIT_RECEIPTS.json'))))
    assert sizes==[16]*16 and len(result['units'])==16
    assert len(result['paired_summary'])==2*4*3*7 and result['paired_groups']

def test_selected_archive_is_idempotent_and_uses_canonical_queries(tmp_path):
    pack,_=synthetic_pack(4);q=np.zeros((4,128),np.float64);path=tmp_path/'selected.npz'
    first=r._selected_archive(path,q,pack);before=path.read_bytes()
    second=r._selected_archive(path,q+1e-13,pack)
    assert path.read_bytes()==before
    np.testing.assert_array_equal(first,q);np.testing.assert_array_equal(second,q)
    with pytest.raises(RuntimeError,match='REPLAY_TOLERANCE_EXCEEDED'):
        r._selected_archive(path,q+1e-8,pack)
    changed=deepcopy(pack);changed['anchor'][0]+=np.float32(.001)
    with pytest.raises(RuntimeError,match='VALUES_CHANGED_anchor'):r._selected_archive(path,q,changed)
    assert path.read_bytes()==before
