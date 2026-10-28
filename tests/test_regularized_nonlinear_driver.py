"""Synthetic integration checks: registered candidates, reuse and test barrier."""
from copy import deepcopy
import numpy as np
import pytest
from scripts.regularized_nonlinear_matr import driver as d,kernel

def candidate(eta,alpha,full,near=0.,far=0.):
    return {'eta':eta,'alpha':alpha,'validation':{'full':{'mae':full},'near':{'mae':near},'far':{'mae':far}}}

def test_selectors_choose_one_whole_trajectory_pair_and_the_fixed_tie():
    rows=[candidate(0.,1.,.02),candidate(0.,100.,.02+5e-13),
        candidate(.1,.1,.019,near=100.,far=100.),candidate(1.,10000.,.019)]
    assert d.best(rows,linear=True)==rows[1]
    assert d.best(rows)==rows[2] # full alone selects; auxiliary windows cannot route
    rows.append(candidate(0.,10000.,.019+2e-13))
    assert d.best(rows)==rows[-1] # smaller eta before larger alpha

def private_paths(tmp_path,monkeypatch):
    public=tmp_path/'public';private=tmp_path/'private';report=tmp_path/'report'
    for p in (public,private,report):p.mkdir()
    monkeypatch.setattr(d.c,'PUBLIC',public);monkeypatch.setattr(d.c,'PRIVATE',private)
    monkeypatch.setattr(d.c,'REPORT',report);monkeypatch.setattr(d.c,'LOCK',report/'RESEARCH_LOCK.json')
    monkeypatch.setattr(d.c,'item',lambda path,root=None:{'path':path.relative_to(private).as_posix(),'sha256':d.c.sha(path)})
    d.c.write(d.c.LOCK,{'synthetic':True})
    return public,private

def toy_pack(n):
    return {'features':np.arange(n*3,dtype=np.float64).reshape(n,3),'anchor':np.zeros(n,np.float64),
        'target_encoded':np.zeros((n,5000),np.float64),'target_mask':np.tile(np.arange(5000)>=100,(n,1)),
        'ids':np.asarray(['synthetic_'+str(i) for i in range(n)]),'sources':np.repeat('ISU_ILCC',n),
        'split_groups':np.repeat('synthetic_group',n)}

def test_isu_fits_only_registered_nonlinear_candidates_and_reuses_linear(tmp_path,monkeypatch):
    public,private=private_paths(tmp_path,monkeypatch);train,val=toy_pack(5),toy_pack(3)
    unit={'unit_id':'ISU_ILCC__G1__FULL','source':'ISU_ILCC','split':'G1','information':'FULL'}
    geometry=kernel.fit_geometry(train['features']);d.c.write(public/'KERNEL_GEOMETRY.json',{unit['unit_id']:geometry})
    roles=[];old_calls=[];fit_calls=[]
    def load(source,split,role):
        roles.append(role);assert role in ('train','val');return train if role=='train' else val
    monkeypatch.setattr(d.data,'load_pack',load);monkeypatch.setattr(d.data,'guard_for',lambda *a:{})
    monkeypatch.setattr(d.data,'matrix',lambda pack,information,artifact:pack['features'])
    oldpath=private/'old_coefficients.npz';oldpath.write_bytes(b'synthetic authenticated old coefficients')
    saved={'alpha_grid':np.asarray(d.c.ALPHAS),'selected_index':np.asarray(8)}
    monkeypatch.setattr(d.data,'old_ridge',lambda *a:(saved,{},oldpath))
    def oldqueries(split,information,pack,index,artifact):
        old_calls.append(index);return np.zeros((len(pack['ids']),128),np.float64)
    monkeypatch.setattr(d.data,'old_queries',oldqueries)
    actual_fit=d.kernel.fit_grid
    def fit(*args,**kwargs):
        fit_calls.append(kwargs['etas']);return actual_fit(*args,**kwargs)
    monkeypatch.setattr(d.kernel,'fit_grid',fit)
    receipt=d.fit_unit(unit,{})
    assert fit_calls==[(.1,1.)] and old_calls==list(range(9))
    assert receipt['evaluated_candidates']==27 and receipt['reused_linear_candidates']==9
    assert receipt['new_kernel_candidates']==18 and receipt['costs']['candidate_combinations']==18
    assert receipt['L']['eta']==receipt['K']['eta']==0. and receipt['L']['alpha']==receipt['K']['alpha']==10000.
    assert set(roles)=={'train','val'} and receipt['source_selection_only']
    before=deepcopy(receipt);train['unused_holdout_labels']=np.arange(1000.)
    assert d.fit_unit(unit,{})==before and len(fit_calls)==1 # cached identity, no deterministic refit

def test_isu_degenerate_geometry_uses_only_saved_linear_candidates(tmp_path,monkeypatch):
    public,private=private_paths(tmp_path,monkeypatch);train,val=toy_pack(5),toy_pack(3)
    train['features'][:]=1.;val['features'][:]=1.
    unit={'unit_id':'ISU_ILCC__G1__SM','source':'ISU_ILCC','split':'G1','information':'SM'}
    geometry=kernel.fit_geometry(train['features']);d.c.write(public/'KERNEL_GEOMETRY.json',{unit['unit_id']:geometry})
    monkeypatch.setattr(d.data,'load_pack',lambda source,split,role:train if role=='train' else val)
    monkeypatch.setattr(d.data,'guard_for',lambda *a:{});monkeypatch.setattr(d.data,'matrix',lambda pack,*a:pack['features'])
    path=private/'old.npz';path.write_bytes(b'old')
    monkeypatch.setattr(d.data,'old_ridge',lambda *a:({'alpha_grid':np.asarray(d.c.ALPHAS),'selected_index':np.asarray(8)},{},path))
    monkeypatch.setattr(d.data,'old_queries',lambda split,info,pack,*a:np.zeros((len(pack['ids']),128)))
    monkeypatch.setattr(d.kernel,'fit_grid',lambda *a,**kw:pytest.fail('Degenerate ISU must not refit linear or invent a kernel'))
    receipt=d.fit_unit(unit,{})
    assert receipt['evaluated_candidates']==9 and receipt['new_kernel_candidates']==0
    assert receipt['model_sha256'] is None and receipt['costs']['actual_eigh_factorizations']==0
    assert receipt['K']['eta']==0. and receipt['K']['alpha']==10000.

def test_changed_selected_receipt_fails_before_any_test_target_decode(tmp_path,monkeypatch):
    public,_=private_paths(tmp_path,monkeypatch)
    receipt={'source':'ISU_ILCC','split':'G1','information':'FULL','unit_id':'unit','status':'FAILED'}
    d.c.write(public/'SELECTION_COMPLETE.json',{'status':'COMPLETE','lock_sha256':d.c.sha(d.c.LOCK),'grid_units':[receipt]})
    monkeypatch.setattr(d.data,'load_pack',lambda *a:pytest.fail('Cannot decode test before exact selection identity'))
    changed={**receipt,'status':'COMPLETE'}
    with pytest.raises(RuntimeError,match='SEALED_FIT_RECEIPTS_CHANGED'):d.finish({},[changed])

def test_failed_grid_retains_both_selector_identities_without_reading_test(tmp_path,monkeypatch):
    public,private=private_paths(tmp_path,monkeypatch)
    receipt={'source':'ISU_ILCC','split':'G1','information':'FULL','unit_id':'unit','status':'FAILED','error_type':'SyntheticFailure'}
    d.c.write(public/'SELECTION_COMPLETE.json',{'status':'COMPLETE','lock_sha256':d.c.sha(d.c.LOCK),'grid_units':[receipt]})
    d.c.write(public/'MATR_SCOPE.json',{'status':'INFEASIBLE','feasible_splits':[]})
    d.c.write(public/'RESEARCH_DECISION.json',{'research_exit':'EXECUTION_LIMITED'})
    d.c.write(public/'LINEAR_EQUIVALENCE.json',{'status':'PASS','synthetic':True})
    monkeypatch.setattr(d.data,'load_pack',lambda *a:pytest.fail('Failed grids have no test prediction'))
    captured=[]
    def readout(specs,**kwargs):
        captured.extend(specs);d.c.write(public/'READOUT_COMPLETE.json',{'status':'COMPLETE','readout_status':'PARTIAL'});return {'readout_status':'PARTIAL'}
    monkeypatch.setattr(d.readout,'run_readout',readout);monkeypatch.setattr(d,'publish',lambda *a:None)
    from scripts.regularized_nonlinear_matr import report
    monkeypatch.setattr(report,'generate',lambda *a,**kw:None)
    lock={'units':[{'unit_id':'unit'}],'source_splits':{'ISU_ILCC':['G1']},'prelock_numerical_acceptance_only':{'eigh_factorizations':0}}
    d.finish(lock,[receipt])
    assert len(captured)==2 and {x['model'] for x in captured}=={'L-FULL','K-FULL'}
    assert all(x['status']=='READOUT_FAILED' and x['failure_reason']=='SyntheticFailure' for x in captured)
    assert all(x['selected_eta'] is None and x['selected_alpha'] is None for x in captured)
    assert d.c.read(private/'TEST_ARCHIVE_MANIFEST.json')==captured
