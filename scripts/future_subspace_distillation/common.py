"""Frozen FSD identities; teacher access and student input access are separate."""
from pathlib import Path
import numpy as np
from scripts.common_flow_state_encoder_factorial import common as base

ROOT=Path(__file__).resolve().parents[2]
STAGE='future_subspace_distillation_v1'
PRIVATE=ROOT/'.cache'/STAGE
PUBLIC=ROOT/'results'/STAGE
REPORT=ROOT/'report'/STAGE
CONFIG=ROOT/'configs'/STAGE
SPEC=CONFIG/'SPEC.json'
TASK=CONFIG/'TASK_SPEC.md'
OLD_PRIVATE=ROOT/'.cache/common_flow_linux_confirmation_v1'
OLD_PUBLIC=ROOT/'results/common_flow_linux_confirmation_v1'
OLD_REPORT=ROOT/'report/common_flow_linux_confirmation_v1'
INITIAL_REPORT=ROOT/'report/common_flow_state_encoder_factorial_v1'
INITIAL_PRIVATE=ROOT/'.cache/common_flow_state_encoder_factorial_v1'
CLOSURE_PRIVATE=ROOT/'.cache/backbone_flow_factorial_closure_v1'
CLOSURE_PUBLIC=ROOT/'results/backbone_flow_factorial_closure_v1'
CLOSURE_REPORT=ROOT/'report/backbone_flow_factorial_closure_v1'
FOLDS=('HUST','RWTH','ISU_ILCC','MATR')
NEW_ARMS=('FSD-CAP','FSD-ISO','FSD-SUB')
ARMS=('PM16','PA16-QUERY')+NEW_ARMS
MATRIX_LABEL={a:a for a in ARMS}
QUERY=np.linspace(101,5000,128,dtype=np.float64).round().astype(np.int64)
read,write,sha=base.read,base.write,base.sha
atomic_replace,save_npz,process_lock=base.atomic_replace,base.save_npz,base.process_lock

def units():
    result=[dict(name=r['name'],arm=r['arm'],fold=r['fold'],seed=r['seed'],action='new_train',legacy_arm=None)
        for r in read(SPEC)['new_student_units']]
    result += [dict(name=n,arm=a['old_unit']['arm'],fold=a['old_unit']['fold'],seed=a['old_unit']['seed'],action='reuse',legacy_arm=None)
        for n,a in sorted(read(PUBLIC/'REUSE_AUTHENTICATION.json').items())]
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
    assert (lock['new_fits'],lock['reused_units'],lock['logical_units'],lock['max_new_successful_updates'])==(24,16,40,96000)
    assert lock['units']==units() and lock['statistics']==statistics()
    for relative,digest in lock['code_sha256'].items():assert sha(ROOT/relative)==digest,relative
    for key,path in [('specification_sha256',SPEC),('task_sha256',TASK),
        ('input_authentication_sha256',PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        ('reuse_authentication_sha256',PUBLIC/'REUSE_AUTHENTICATION.json'),
        ('initialization_comparison_sha256',PUBLIC/'INITIALIZATION_COMPARISON.json'),
        ('teacher_fit_manifest_sha256',PUBLIC/'TEACHER_FIT_MANIFEST.json'),
        ('teacher_fit_lock_sha256',REPORT/'TEACHER_FIT_LOCK.json')]:assert lock[key]==sha(path),key
    assert lock['original_model_lock_sha256']==sha(INITIAL_REPORT/'EXPERIMENT_LOCK.json')
    assert read(ROOT/lock['P0_path'])['status']=='PASS' and sha(ROOT/lock['P0_path'])==lock['P0_sha256']
    for seed in (3407,2024):
        states=[lock['initializations'][a+'/'+str(seed)]['initial_state_sha256'] for a in NEW_ARMS]
        assert len(set(states))==1
    return lock

def verify_source_seal():
    path=PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not path.exists():raise RuntimeError('TARGET_BEFORE_ALL_FSD_SOURCE_SELECTIONS_SEALED')
    value=read(path)
    expected={u['name'] for u in units() if u['action']=='new_train'}
    assert value['status']=='ALL_24_NEW_SOURCE_SELECTIONS_SEALED' and set(value['new_fit_receipt_sha256'])==expected
    assert value['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    for name,digest in value['new_fit_receipt_sha256'].items():assert sha(PUBLIC/'fits'/(name+'.json'))==digest
    return value

def data_path(fold,role):
    assert fold in FOLDS and role in ('train','val','test')
    if role=='test':verify_source_seal()
    path=Path(read(PRIVATE/'DATA_BINDINGS.json')[fold+'/'+role])
    assert sha(path)==read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold+'/'+role]['sha256']
    return path

def load_teacher_labels(fold,role='train'):
    assert role in ('train','val'),'NO_TARGET_TEACHER_CODES'
    if role=='val':verify_source_seal()
    with np.load(data_path(fold,role),allow_pickle=False) as z:
        ids=z['ids'].copy();domains=z['domains'].copy()
        assert not np.any(domains==fold),'TEACHER_OUTER_DOMAIN_LEAK'
        assert np.array_equal(z['query_records'],QUERY)
        y=z['target_encoded'][:,QUERY-1].astype(np.float64)
        mask=z['loss_mask'][:,QUERY-1].astype(bool)
    assert np.isfinite(y[mask]).all(),'NONFINITE_LEGAL_TEACHER_LABEL'
    return ids,domains,np.where(mask,y,0.),mask

def load_data(fold,role,include_aux_anchors=True):
    fields=('raw','point_mask','ids','domains','query_records','scaler_sha256','target_encoded',
        'loss_mask','score_mask','legacy_score_mask','anchor_label_encoded','anchor_capacity_state','original_target_mask')
    with np.load(data_path(fold,role),allow_pickle=False) as z:pack={name:z[name].copy() for name in fields}
    assert np.array_equal(pack['query_records'],QUERY)
    assert str(pack['scaler_sha256'])==read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['folds'][fold]['scaler_sha256']
    if role=='train' and include_aux_anchors:
        p=legacy_root()/'.cache/state_dynamics_shared_flow_v1/data'/fold/'aux_support.npz'
        assert sha(p)==read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['folds'][fold]['aux_support_sha256']
        with np.load(p,allow_pickle=False) as z:pack['capacity_state']=z['capacity_state'].copy()
    return pack
