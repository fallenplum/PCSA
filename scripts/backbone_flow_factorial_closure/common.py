"""Frozen identities and source-only data access for the decoder comparison."""
from pathlib import Path
import numpy as np
from scripts.common_flow_state_encoder_factorial import common as base

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'backbone_flow_factorial_closure_v1'
PRIVATE = ROOT/'.cache'/STAGE
PUBLIC = ROOT/'results'/STAGE
REPORT = ROOT/'report'/STAGE
CONFIG = ROOT/'configs'/STAGE
SPEC = CONFIG/'SPEC.json'
TASK = CONFIG/'TASK_SPEC.md'
OLD_PRIVATE = ROOT/'.cache/common_flow_linux_confirmation_v1'
OLD_PUBLIC = ROOT/'results/common_flow_linux_confirmation_v1'
OLD_REPORT = ROOT/'report/common_flow_linux_confirmation_v1'
INITIAL_REPORT = ROOT/'report/common_flow_state_encoder_factorial_v1'
INITIAL_PRIVATE = ROOT/'.cache/common_flow_state_encoder_factorial_v1'
FOLDS = ('HUST','RWTH','ISU_ILCC','MATR')
QUERY = np.linspace(101,5000,128,dtype=np.float64).round().astype(np.int64)
ARMS = ('PM16','PM16-QUERY','PA16','PA16-QUERY')
MATRIX_LABEL = dict(zip(ARMS,('M-F','M-Q','A-F','A-Q')))
HISTORY_PUBLIC = ROOT/'results/pm16_flow_vs_query_v1'
HISTORY_REPORT = ROOT/'report/pm16_flow_vs_query_v1'
HISTORY_PRIVATE = ROOT/'.cache/pm16_flow_vs_query_v1'
read, write, sha = base.read, base.write, base.sha
atomic_replace, save_npz, process_lock = base.atomic_replace, base.save_npz, base.process_lock


def units():
    specification=read(SPEC)
    result=[dict(name=row['name'],arm=row['arm'],fold=row['fold'],seed=row['seed'],action='new_train',legacy_arm=None) for row in specification['new_training_units']]
    result += [dict(name=row['name'],arm=row['repository_arm'],fold=row['fold'],seed=row['seed'],action='reuse',legacy_arm=None) for row in specification['reused_units']]
    assert len(result)==32 and len({u['name'] for u in result})==32
    assert sum(u['action']=='new_train' for u in result)==8
    assert {(u['arm'],u['fold'],u['seed']) for u in result}=={(a,f,s) for a in ARMS for f in FOLDS for s in (3407,2024)}
    return result


def binding_root(key):
    return Path(read(PRIVATE/'BINDING.json')[key])


def anchor_root(): return binding_root('anchor_root')
def loss_root(): return binding_root('loss_root')
def previous_root(): return binding_root('previous_root')
def legacy_root(): return binding_root('legacy_root')


def verify_lock():
    lock = read(REPORT/'EXPERIMENT_LOCK.json')
    assert (lock['new_fits'],lock['reused_units'],lock['logical_units'],lock['max_new_successful_updates'])==(8,24,32,32000)
    assert lock['units']==units()
    assert lock['statistics']==statistics()
    for relative,digest in lock['code_sha256'].items():
        assert sha(ROOT/relative)==digest,relative
    for field,path in [('specification_sha256',SPEC),('task_sha256',TASK),
        ('input_authentication_sha256',PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        ('reuse_authentication_sha256',PUBLIC/'REUSE_AUTHENTICATION.json')]:
        assert lock[field]==sha(path),field
    assert lock['original_model_lock_sha256']==sha(INITIAL_REPORT/'EXPERIMENT_LOCK.json')
    old=read(INITIAL_REPORT/'EXPERIMENT_LOCK.json')
    for seed in (3407,2024):
        for arm in ('PM16','PA16'):
            assert lock['initializations'][arm+'/'+str(seed)]['initial_state_sha256']==old['initializations'][arm+'/'+str(seed)]['initial_state_sha256']
        assert lock['initializations']['PM16-QUERY/'+str(seed)]['initial_state_sha256']==read(HISTORY_PUBLIC/'INITIALIZATION_COMPARISON.json')['query_initializations'][str(seed)]['initial_state_sha256']
        assert lock['initializations']['PA16-QUERY/'+str(seed)]['initial_state_sha256']==read(PUBLIC/'INITIALIZATION_COMPARISON.json')['query_initializations'][str(seed)]['initial_state_sha256']
    assert lock['query_initializer_authentication_sha256']==sha(PUBLIC/'QUERY_INITIALIZER_AUTHENTICATION.json')
    assert sha(ROOT/lock['P0_path'])==lock['P0_sha256'] and read(ROOT/lock['P0_path'])['status']=='PASS'
    return lock


def statistics():
    return read(SPEC)['statistics']


def verify_source_seal():
    path = PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not path.exists():
        raise RuntimeError('NEW_TARGET_BEFORE_ALL_EIGHT_SOURCE_SELECTIONS_SEALED')
    value = read(path)
    expected = {u['name'] for u in units() if u['action']=='new_train'}
    assert value['status']=='ALL_8_NEW_SOURCE_SELECTIONS_SEALED'
    assert set(value['new_fit_receipt_sha256'])==expected and len(expected)==8
    assert value['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    for name,digest in value['new_fit_receipt_sha256'].items():
        assert sha(PUBLIC/'fits'/(name+'.json'))==digest
    return value


def load_data(fold,role,include_aux_anchors=True):
    assert fold in FOLDS and role in ('train','val','test')
    if role=='test': verify_source_seal()
    auth = read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
    path = Path(read(PRIVATE/'DATA_BINDINGS.json')[fold+'/'+role])
    assert sha(path)==auth['archives'][fold+'/'+role]['sha256']
    fields = ('raw','point_mask','ids','domains','query_records','scaler_sha256',
        'target_encoded','loss_mask','score_mask','legacy_score_mask','anchor_label_encoded',
        'anchor_capacity_state','original_target_mask')
    with np.load(path,allow_pickle=False) as archive:
        pack = {name:archive[name].copy() for name in fields}
    assert np.array_equal(pack['query_records'],QUERY)
    assert str(pack['scaler_sha256'])==auth['folds'][fold]['scaler_sha256']
    if role=='train' and include_aux_anchors:
        auxiliary=legacy_root()/'.cache/state_dynamics_shared_flow_v1/data'/fold/'aux_support.npz'
        assert sha(auxiliary)==auth['folds'][fold]['aux_support_sha256']
        with np.load(auxiliary,allow_pickle=False) as archive:
            pack['capacity_state']=archive['capacity_state'].copy()
    return pack
