"""Synthetic/read-barrier checks for the registered no-fit audit helper."""
import pytest
import torch
from scripts.mamba_query_observability import engineering as e
from src.models.mamba_query_observability import model as qsr
from tests.test_mamba_qsr_model import synthetic,activate


@pytest.fixture(autouse=True)
def policy():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def test_CFIX_audit_compares_same_weight_outputs_and_every_parameter_gradient():
    net,_=qsr.build('QSR_BYPASS_B',42);net.eval();activate(net);inputs=synthetic()
    net(*inputs).mean().backward()
    before={k:v.clone() for k,v in net.state_dict().items()}
    result=e._CFIX_pair(net,inputs)
    assert result['pass'] and result['backward_calls']==2
    assert result['bitwise_output_equal'] and result['bitwise_all_parameter_gradients_equal']
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in before.items())


@pytest.mark.parametrize('mode',['FULL','PROJECTED','BYPASS'])
def test_FP64_future_rebuild_does_not_relabel_FP32_projection_roundoff_as_math_failure(mode):
    net,_=qsr.build('QSR_'+mode+'_A',42);net.eval()
    with torch.no_grad():
        _,ctx=net(*synthetic(),return_context=True);dc=e._FP64_math_context(ctx,mode)
        tau=torch.tensor([0.,.001,.2,1.,4.9],dtype=torch.float64)
        state=qsr.v2.evolve_state(dc['S_init'],dc,tau)
        explicit=(state*qsr.query_C(dc,tau)[:,:,:,None,:]).sum(-1)-(dc['S_init']*dc['C100'][:,None,None]).sum(-1)[:,None]
        compact=qsr.query_state_increment(dc,tau)
    torch.testing.assert_close(explicit,compact,atol=2e-12,rtol=2e-12)


def test_failed_numeric_comparison_preserves_values_privately_and_redacts_public_values():
    result=e._compare(torch.tensor([[0.]]),torch.tensor([[1.]]),2e-7,2e-6)
    assert not result['pass'] and result['max_normalized_tolerance_error']>1
    assert result['_private_worst_case']['candidate']==0.
    assert result['_private_worst_case']['reference']==1.
    public=e._public(result)
    assert '_private_worst_case' not in public and public['max_abs_error']==1.


def test_unsealed_phase_cannot_reach_prefix_or_checkpoint_load(tmp_path,monkeypatch):
    c=e.c
    monkeypatch.setattr(c,'LOCK',tmp_path/'MAIN.json');monkeypatch.setattr(c,'REPORT',tmp_path/'report')
    monkeypatch.setattr(c,'PUBLIC',tmp_path/'public');monkeypatch.setattr(c,'PRIVATE',tmp_path/'private')
    c.write(c.LOCK,{})
    c.write(c.REPORT/'SELECTED_STATE_AUDIT_PROTOCOL.json',{'status':'FROZEN_BEFORE_ANY_NEW_QSR_FIT'})
    def forbidden(*args,**kwargs):raise AssertionError('must not read data/weights before seal')
    monkeypatch.setattr(e.data,'load_prefix',forbidden);monkeypatch.setattr(torch,'load',forbidden)
    with pytest.raises(FileNotFoundError):e.run_selected_audit({},[],[],'P1')


def test_Cnorm_loader_rejects_any_target_bearing_pack(monkeypatch):
    net,_=qsr.build('QSR_FULL_A',42)
    monkeypatch.setattr(e.data,'load_prefix',lambda *args,**kwargs:{'target_encoded':torch.zeros(1)})
    with pytest.raises(RuntimeError,match='NO_TARGET_FIELDS'):e._Cnorm_population(net,'G1','train')


def test_complete_private_audit_recreates_missing_public_view_without_model_calls(tmp_path,monkeypatch):
    c=e.c
    for name,relative in [('LOCK','MAIN.json'),('REPORT','report'),('PUBLIC','public'),('PRIVATE','private')]:
        monkeypatch.setattr(c,name,tmp_path/relative)
    lock={};c.write(c.LOCK,lock)
    protocol=c.REPORT/'SELECTED_STATE_AUDIT_PROTOCOL.json'
    c.write(protocol,{'status':'FROZEN_BEFORE_ANY_NEW_QSR_FIT'})
    units=[{'unit_id':str(i)} for i in range(12)]
    receipts=[{'unit_id':str(i),'status':'FAILED'} for i in range(12)]
    ledger=c.PRIVATE/'P1_TRAINING_RECEIPTS.json';c.write(ledger,receipts)
    seal=c.PUBLIC/'P1_SELECTION_COMPLETE.json'
    c.write(seal,{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),'training_receipts_sha256':c.sha(ledger)})
    identity={'phase':'P1','execution_lock_sha256':c.sha(c.LOCK),'protocol_sha256':c.sha(protocol),
        'source_selection_sha256':c.sha(seal),'engineering_source_sha256':c.sha(e.__file__)}
    cached={**identity,'status':'FAIL_OR_INCOMPLETE','critical_semantic_failure':True,
        'units':[{'status':'FAIL','_private_error':'private detail retained'}]}
    private=c.PRIVATE/'P1_SELECTED_ENGINEERING_AUDIT.json';c.write(private,cached);before=private.read_bytes()
    def forbidden(*args,**kwargs):raise AssertionError('cache recovery must not touch a model or prefix')
    monkeypatch.setattr(e.data,'load_prefix',forbidden);monkeypatch.setattr(torch,'load',forbidden)
    monkeypatch.setattr(qsr,'build',forbidden);monkeypatch.setattr(e.train,'configure_numerics',forbidden)
    result=e.run_selected_audit(lock,units,receipts,'P1')
    public=c.PUBLIC/'P1_SELECTED_ENGINEERING_AUDIT.json'
    assert result==cached and private.read_bytes()==before
    assert c.read(public)==e._public(cached) and c.read(public)['critical_semantic_failure']
    assert '_private_error' not in c.read(public)['units'][0]
    assert e.run_selected_audit(lock,units,receipts,'P1')==cached
    changed=c.read(public);changed['critical_semantic_failure']=False;c.write(public,changed)
    with pytest.raises(RuntimeError,match='PUBLIC_ENGINEERING_RESULT_CHANGED'):
        e.run_selected_audit(lock,units,receipts,'P1')
