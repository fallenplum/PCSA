"""Fixed 16 new / 16 reused units and authenticated inherited data."""
from pathlib import Path
import numpy as np
from scripts.common_flow_state_encoder_factorial import common as base
ROOT=Path(__file__).resolve().parents[2];STAGE='mode_query_gradient_routing_v1'
PRIVATE=ROOT/'.cache'/STAGE;PUBLIC=ROOT/'results'/STAGE;REPORT=ROOT/'report'/STAGE;CONFIG=ROOT/'configs'/STAGE
SPEC=CONFIG/'SPEC.json';TASK=CONFIG/'TASK_SPEC.md'
OLD_PUBLIC=ROOT/'results/common_flow_linux_confirmation_v1'
INITIAL_PRIVATE=ROOT/'.cache/common_flow_state_encoder_factorial_v1'
INITIAL_REPORT=ROOT/'report/common_flow_state_encoder_factorial_v1'
CLOSURE_REPORT=ROOT/'report/backbone_flow_factorial_closure_v1'
FOLDS=('HUST','RWTH','ISU_ILCC','MATR');NEW_ARMS=('MQ-SG',)
ARMS=('PM16','PA16-QUERY','MQ-STATIC','MQ-FLOW','MQ-SG')
QUERY=np.linspace(101,5000,128).round().astype(np.int64)
read,write,sha=base.read,base.write,base.sha
atomic_replace,save_npz,process_lock=base.atomic_replace,base.save_npz,base.process_lock
def units():
    result=[]
    for fold in FOLDS:
        for seed in (3407,2024):result.append(dict(name=f'{fold}_MQ_SG_seed{seed}',arm='MQ-SG',fold=fold,seed=seed,action='new_train',legacy_arm=None))
    for arm in ('PM16','MQ-STATIC','MQ-FLOW','PA16-QUERY'):
        tag=arm.replace('-','_')
        for fold in FOLDS:
            for seed in (3407,2024):result.append(dict(name=f'{fold}_{tag}_seed{seed}',arm=arm,fold=fold,seed=seed,action='reuse',legacy_arm=None))
    assert len(result)==40 and len({u['name'] for u in result})==40
    return result
def binding_root(key):return Path(read(PRIVATE/'BINDING.json')[key])
def anchor_root():return binding_root('anchor_root')
def loss_root():return binding_root('loss_root')
def previous_root():return binding_root('previous_root')
def legacy_root():return binding_root('legacy_root')
def statistics():return read(SPEC)['statistics']
def verify_lock():
    lock=read(REPORT/'EXPERIMENT_LOCK.json')
    assert (lock['new_fits'],lock['reused_units'],lock['logical_units'],lock['max_new_successful_updates'])==(8,32,40,32000)
    assert lock['units']==units() and lock['statistics']==statistics()
    repairs={}
    repair_path=REPORT/'POSTTRAIN_ANALYSIS_REPAIR_LOCK.json'
    if repair_path.exists():
        repair=read(repair_path)
        assert repair['status'] in ('FROZEN_BEFORE_NEW_TARGET_EVALUATION','FROZEN_SCHEMA_COMPATIBILITY_REVISION_2')
        assert repair['experiment_lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
        assert set(repair['code'])=={'scripts/mode_query_gradient_routing/common.py','scripts/mode_query_gradient_routing/evaluate.py'}
        assert repair['new_optimizer_updates']==0
        if repair['status']=='FROZEN_BEFORE_NEW_TARGET_EVALUATION':assert repair['new_target_model_evaluations_before_repair']==0
        else:
            assert repair['new_target_model_evaluations_before_first_repair']==0
            assert 0<=repair['completed_evaluation_units_before_revision_2']<=40
            assert repair['target_scores_consulted_for_revision_2'] is False
        for rel,row in repair['code'].items():
            assert row['original_sha256']==lock['code_sha256'][rel]
            repairs[rel]=row['repaired_sha256']
    for rel,digest in lock['code_sha256'].items():assert sha(ROOT/rel)==repairs.get(rel,digest),rel
    for key,path in [('specification_sha256',SPEC),('task_sha256',TASK),('input_authentication_sha256',PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),('reuse_authentication_sha256',PUBLIC/'REUSE_AUTHENTICATION.json'),('initialization_comparison_sha256',PUBLIC/'INITIALIZER_AUTHENTICATION.json')]:assert lock[key]==sha(path),key
    assert sha(PUBLIC/'P0_ACCEPTANCE.json')==lock['P0_sha256'] and read(PUBLIC/'P0_ACCEPTANCE.json')['status']=='PASS'
    return lock
def verify_source_seal():
    v=read(PUBLIC/'SOURCE_SELECTIONS_SEALED.json');names={u['name'] for u in units() if u['action']=='new_train'}
    assert v['status']=='ALL_8_NEW_SOURCE_SELECTIONS_SEALED' and set(v['new_fit_receipt_sha256'])==names
    assert v['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    for name,h in v['new_fit_receipt_sha256'].items():assert sha(PUBLIC/'fits'/(name+'.json'))==h
    return v
def data_path(fold,role):
    assert fold in FOLDS and role in ('train','val','test')
    if role=='test':verify_source_seal()
    path=Path(read(PRIVATE/'DATA_BINDINGS.json')[fold+'/'+role])
    assert sha(path)==read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold+'/'+role]['sha256']
    return path
def load_data(fold,role,include_aux_anchors=True):
    fields=('raw','point_mask','ids','domains','query_records','scaler_sha256','target_encoded','loss_mask','score_mask','legacy_score_mask','anchor_label_encoded','anchor_capacity_state','original_target_mask')
    with np.load(data_path(fold,role),allow_pickle=False) as z:pack={key:z[key].copy() for key in fields}
    assert np.array_equal(pack['query_records'],QUERY)
    assert str(pack['scaler_sha256'])==read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['folds'][fold]['scaler_sha256']
    if role=='train' and include_aux_anchors:
        p=legacy_root()/'.cache/state_dynamics_shared_flow_v1/data'/fold/'aux_support.npz'
        assert sha(p)==read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['folds'][fold]['aux_support_sha256']
        with np.load(p,allow_pickle=False) as z:pack['capacity_state']=z['capacity_state'].copy()
    return pack

