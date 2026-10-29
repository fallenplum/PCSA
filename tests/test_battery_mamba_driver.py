import copy
import numpy as np
import pytest
from scripts.battery_mamba_prefix_future import common as c,driver

@pytest.mark.parametrize('entry',('prepare','run_all'))
def test_numerical_backend_is_configured_before_execution_state_access(entry,monkeypatch):
    class Configured(Exception):pass
    def configure():raise Configured('configured first')
    monkeypatch.setattr(driver.train,'configure_numerics',configure,raising=False)
    with pytest.raises(Configured,match='configured first'):getattr(driver,entry)()
    assert driver.TRAINING['numerical_backend_policy']=={
        'cuda_matmul_allow_tf32':False,'cudnn_allow_tf32':False,'float32_matmul_precision':'highest'}

@pytest.fixture
def local(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PRIVATE',tmp_path/'private');monkeypatch.setattr(c,'PUBLIC',tmp_path/'public')
    monkeypatch.setattr(c,'LOCK',tmp_path/'lock.json');monkeypatch.setattr(driver,'publish',lambda *a,**k:None)
    lock={'device':'cpu','units':[],'p3_unit_templates':[]};c.write(c.LOCK,lock)
    return lock

def roster():
    units=[];receipts=[]
    for split in ('G1','G2'):
        for seed in c.SEEDS:
            u={'unit_id':split+'__synthetic__'+str(seed),'split':split,'model':'HierMamba_Direct_A',
                'arm':'HierMamba_Direct_A','source':'ISU_ILCC','budget':'A','seed':seed,'stage':'P1','metadata_dim':2}
            units.append(u)
            receipts.append({**u,'status':'COMPLETE','selected_checkpoint_sha256':'a'*64,
                'selected_state_sha256':'b'*64,'best_step':25})
    return units,receipts

def test_unit_initialization_fields_match_direct_flow_and_budget():
    a=driver._unit('G1','HierMamba_Direct_A',42,2,'P1')
    b=driver._unit('G1','HierMamba_Flow_A',42,2,'P2')
    meta=driver._unit('G2','HierMamba_Direct_B',42,2,'P2')
    for key in ('initial_state_sha256','encoder_initial_sha256','head_initial_sha256','registered_parameters'):
        assert a[key]==b[key]==meta[key]
    assert a['budget']=='A' and meta['budget']=='B' and a['metadata_dim']==2 and a['source']=='ISU_ILCC'

def test_public_receipt_removes_private_group_rows():
    raw={'status':'COMPLETE','validation':{'full':{'mae':.03,'by_group':{'secret_cell':{'ids':['private']}},'groups':2}},
        'source_validation':{'near':{'mae':.01,'by_source':{'ISU_ILCC':{'battery_id':'private'}}}},
        'model_spec':{'architecture':'synthetic'}}
    out=driver.public_receipt(raw)
    assert out['validation']['full']=={'mae':.03,'groups':2}
    assert 'private' not in str(out) and 'secret_cell' not in str(out)

def test_incomplete_phase_cannot_be_sealed(local):
    u,r=roster()
    with pytest.raises(RuntimeError,match='ALL_REGISTERED_PHASE_UNITS'):
        driver.seal_phase(local,r[:-1],'ISU',('HierMamba_Direct_A',),())
    assert not (c.PUBLIC/'ISU_SELECTION_COMPLETE.json').exists()

def test_resume_seal_checkpoint_drift_fails_before_test_array_read(local,monkeypatch):
    units,receipts=roster();local['units']=units;c.write(c.LOCK,local)
    p=driver.seal_phase(local,receipts,'ISU',('HierMamba_Direct_A',),());digest=c.sha(p)
    driver.seal_phase(local,receipts,'ISU',('HierMamba_Direct_A',),());assert c.sha(p)==digest
    changed=copy.deepcopy(receipts);changed[0]['selected_checkpoint_sha256']='c'*64
    monkeypatch.setattr(driver.data,'load_pack',lambda *a,**k:pytest.fail('selection drift must be rejected before test inputs/targets'))
    with pytest.raises(RuntimeError,match='SEALED_PHASE_CHECKPOINT'):
        driver.test_specs(local,units,changed,'ISU',())
    assert c.sha(p)==digest

def test_inference_failures_keep_all_registered_neural_placeholders(local,monkeypatch):
    units,receipts=roster();local['units']=units;c.write(c.LOCK,local)
    driver.seal_phase(local,receipts,'ISU',('HierMamba_Direct_A',),())
    monkeypatch.setattr(driver.data,'load_pack',lambda *a,**k:{'synthetic':True})
    def missing(*a,**k):raise FileNotFoundError('synthetic missing checkpoint')
    monkeypatch.setattr(driver.train,'load_selected',missing)
    specs=driver.test_specs(local,units,receipts,'ISU',())
    assert len(specs)==4 and all(s['status']=='READOUT_FAILED' and s['failure_reason']=='FileNotFoundError' for s in specs)
    assert {(s['split'],s['model'],s['seed']) for s in specs}=={(u['split'],u['model'],u['seed']) for u in units}

def test_missing_baseline_selection_keeps_placeholders_without_test_decode(local,monkeypatch):
    driver.seal_phase(local,[],'ISU',(),('Ridge_RAW_A',))
    monkeypatch.setattr(driver.baselines,'baseline_test_spec',lambda *a,**k:pytest.fail('failed source baseline must not be decoded'))
    specs=driver.test_specs(local,[],[],'ISU',('Ridge_RAW_A',))
    assert len(specs)==2 and all(s['status']=='READOUT_FAILED' for s in specs)

def p3_case(local):
    units=[]
    for split in ('MG1','MG2'):
        for head in ('Direct','Flow'):
            for seed in c.SEEDS:
                units.append({'unit_id':split+'__'+head+'__'+str(seed),'budget':'A','seed':seed,
                    'split':split,'arm':'HierMamba_'+head+'_A','metadata_dim':3})
    local['p3_unit_templates']=units;c.write(c.LOCK,local)
    decision={'p3_gate':{'status':'APPROVED','budget':'A'}};c.write(c.PUBLIC/'RESEARCH_DECISION.json',decision)
    gate={'status':'APPROVED','budget':'A','lock_sha256':c.sha(c.LOCK),
        'ISU_decision_sha256':c.sha(c.PUBLIC/'RESEARCH_DECISION.json'),'selected_units':copy.deepcopy(units),
        'selected_units_sha256':c.canonical_sha(units)}
    return decision,gate

def test_p3_gate_requires_exact_approved_eight_templates_and_preserves_file(local):
    decision,gate=p3_case(local);p=c.PUBLIC/'P3_GATE.json';c.write(p,gate);digest=c.sha(p)
    assert driver._validate_p3_gate(local,gate,decision)==gate
    assert c.sha(p)==digest
    tampered=copy.deepcopy(gate);tampered['selected_units'][0]['seed']=7
    tampered['selected_units_sha256']=c.canonical_sha(tampered['selected_units'])
    with pytest.raises(RuntimeError,match='TEMPLATE_SELECTION'):driver._validate_p3_gate(local,tampered,decision)
    short=copy.deepcopy(gate);short['selected_units']=short['selected_units'][:-1];short['selected_units_sha256']=c.canonical_sha(short['selected_units'])
    with pytest.raises(RuntimeError,match='TEMPLATE_SELECTION'):driver._validate_p3_gate(local,short,decision)
    assert c.sha(p)==digest

def test_p3_decision_change_is_rejected_before_preparation(local,monkeypatch):
    decision,gate=p3_case(local);c.write(c.PUBLIC/'P3_GATE.json',gate)
    c.write(c.PUBLIC/'RESEARCH_DECISION.json',{'p3_gate':{'status':'NOT_APPROVED','budget':None}})
    monkeypatch.setattr(driver.data,'prepare_matr',lambda:pytest.fail('changed source decision must not prepare/train external data'))
    with pytest.raises(RuntimeError,match='SOURCE_DECISION_CHANGED'):driver.conditional_p3(local,decision)

def test_p3_not_approved_never_starts_preparation(local,monkeypatch):
    decision={'p3_gate':{'status':'NOT_APPROVED','budget':None}};c.write(c.PUBLIC/'RESEARCH_DECISION.json',decision)
    monkeypatch.setattr(driver.data,'prepare_matr',lambda:pytest.fail('NO-GO must not prepare external data'))
    out=driver.conditional_p3(local,decision);p=c.PUBLIC/'P3_GATE.json';digest=c.sha(p)
    assert out['status']=='NOT_STARTED_GATE_NOT_MET' and out['new_neural_units']==0
    driver.conditional_p3(local,decision);assert c.sha(p)==digest

def test_existing_matr_baseline_registration_never_overwritten(local):
    p=driver._p3_baseline_registration('A');digest=c.sha(p)
    assert len(c.read(p)['units'])==4
    driver._p3_baseline_registration('A');assert c.sha(p)==digest
    changed=c.read(p);changed['alpha_grid']=[.5];c.write(p,changed);changed_sha=c.sha(p)
    with pytest.raises(RuntimeError,match='REGISTRATION_CHANGED'):driver._p3_baseline_registration('A')
    assert c.sha(p)==changed_sha
