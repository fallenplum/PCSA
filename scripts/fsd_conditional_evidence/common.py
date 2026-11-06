"""Eight matched evidence fits; all historical identities and data are frozen."""
from pathlib import Path
import numpy as np
from scripts.common_flow_state_encoder_factorial import common as base
ROOT=Path(__file__).resolve().parents[2];STAGE='fsd_conditional_evidence_v1'
PRIVATE=ROOT/'.cache'/STAGE;PUBLIC=ROOT/'results'/STAGE;REPORT=ROOT/'report'/STAGE;CONFIG=ROOT/'configs'/STAGE
SPEC=CONFIG/'SPEC.json';TASK=CONFIG/'TASK_SPEC.md'
OLD_PUBLIC=ROOT/'results/common_flow_linux_confirmation_v1'
INITIAL_PRIVATE=ROOT/'.cache/common_flow_state_encoder_factorial_v1'
INITIAL_REPORT=ROOT/'report/common_flow_state_encoder_factorial_v1'
CLOSURE_REPORT=ROOT/'report/backbone_flow_factorial_closure_v1'
FSD_REPORT=ROOT/'report/future_subspace_distillation_v1'
FSD_PUBLIC=ROOT/'results/future_subspace_distillation_v1'
FOLDS=('HUST','RWTH','ISU_ILCC','MATR');NEW_ARMS=('FSD-EVID',)
ARMS=('PM16','PA16-QUERY','FSD-CAP','FSD-ISO','FSD-SUB','FSD-EVID')
QUERY=np.linspace(101,5000,128).round().astype(np.int64)
read,write,sha=base.read,base.write,base.sha
atomic_replace,save_npz,process_lock=base.atomic_replace,base.save_npz,base.process_lock
def units():
    result=[dict(name=r['name'],arm=r['arm'],fold=r['fold'],seed=r['seed'],action='new_train',legacy_arm=None) for r in read(SPEC)['new_student_units']]
    result += [dict(name=n,arm=a['old_unit']['arm'],fold=a['old_unit']['fold'],seed=a['old_unit']['seed'],action='reuse',legacy_arm=None) for n,a in sorted(read(PUBLIC/'REUSE_AUTHENTICATION.json').items())]
    assert len(result)==48 and len({u['name'] for u in result})==48
    return result
def binding_root(key):return Path(read(PRIVATE/'BINDING.json')[key])
def anchor_root():return binding_root('anchor_root')
def loss_root():return binding_root('loss_root')
def previous_root():return binding_root('previous_root')
def legacy_root():return binding_root('legacy_root')
def fsd_root():return binding_root('fsd_root')
def fsd_private():return fsd_root()/'.cache/future_subspace_distillation_v1'
def statistics():return read(SPEC)['statistics']
def verify_lock():
    lock=read(REPORT/'EXPERIMENT_LOCK.json')
    assert (lock['new_fits'],lock['reused_units'],lock['logical_units'],lock['max_new_successful_updates'])==(8,40,48,32000)
    assert lock['units']==units() and lock['statistics']==statistics()
    for rel,digest in lock['code_sha256'].items():assert sha(ROOT/rel)==digest,rel
    for key,path in [('specification_sha256',SPEC),('task_sha256',TASK),('input_authentication_sha256',PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        ('reuse_authentication_sha256',PUBLIC/'REUSE_AUTHENTICATION.json'),('teacher_evidence_manifest_sha256',PUBLIC/'TEACHER_EVIDENCE_MANIFEST.json'),
        ('initialization_comparison_sha256',PUBLIC/'INITIALIZATION_COMPARISON.json')]:assert lock[key]==sha(path),key
    assert sha(ROOT/lock['P0_path'])==lock['P0_sha256'] and read(ROOT/lock['P0_path'])['status']=='PASS'
    assert lock['new_teacher_fits']==lock['new_EM_iterations']==0
    return lock
def verify_source_seal():
    path=PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not path.exists():raise RuntimeError('TARGET_BEFORE_ALL_8_EVIDENCE_SOURCE_SELECTIONS')
    v=read(path);names={u['name'] for u in units() if u['action']=='new_train'}
    assert v['status']=='ALL_8_NEW_SOURCE_SELECTIONS_SEALED' and set(v['new_fit_receipt_sha256'])==names
    assert v['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    for name,digest in v['new_fit_receipt_sha256'].items():assert sha(PUBLIC/'fits'/(name+'.json'))==digest
    return v
def data_path(fold,role):
    assert fold in FOLDS and role in ('train','val','test')
    if role=='test':verify_source_seal()
    path=Path(read(PRIVATE/'DATA_BINDINGS.json')[fold+'/'+role])
    assert sha(path)==read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold+'/'+role]['sha256']
    return path
def load_labels(fold,role='train'):
    assert role in ('train','val'),'TARGET_TEACHER_FORBIDDEN'
    if role=='val':verify_source_seal()
    with np.load(data_path(fold,role),allow_pickle=False) as z:
        ids=z['ids'].copy();domains=z['domains'].copy();y=z['target_encoded'][:,QUERY-1].astype(np.float64);mask=z['loss_mask'][:,QUERY-1].astype(bool)
    assert not np.any(domains==fold) and np.isfinite(y[mask]).all()
    return ids,domains,np.where(mask,y,0.),mask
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
