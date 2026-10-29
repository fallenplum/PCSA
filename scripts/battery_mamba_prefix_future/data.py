"""Exact split-local observed prefixes, with phase-specific future-label barriers.

ISU prefix/scaler work is reused byte-for-byte from the frozen condition study.
The only materialized ISU copy is a prefix-only test transport without targets.
MATR preparation is lazy and reuses its frozen MG scalers/splits without fitting.
"""
from __future__ import annotations
import numpy as np
from . import common as c

PREFIX_KEYS=('RAW','S','soh_mask','point_mask','metadata','anchor','ids','sources','split_groups')
TARGET_KEYS=('target_encoded','target_mask')
ISU_SPLITS=('G1','G2')
MATR_SPLITS=('MG1','MG2')

def _phase(split):
    c.require(split in ISU_SPLITS+MATR_SPLITS,'UNREGISTERED_FROZEN_SPLIT')
    return 'ISU' if split in ISU_SPLITS else 'MATR'

def selection_seal(split):
    path=c.PUBLIC/(_phase(split)+'_SELECTION_COMPLETE.json')
    seal=c.read(path)
    c.require(c.LOCK.exists() and seal.get('status')=='COMPLETE'
        and seal.get('lock_sha256')==c.sha(c.LOCK),'PHASE_SELECTION_MUST_BE_SEALED_BEFORE_TEST_TARGETS')
    return path,seal

def _validate(pack,*,targets=False,metadata_dim=2):
    n=len(pack['ids'])
    c.require(n>0 and pack['RAW'].shape==(n,100,2,3,150) and pack['RAW'].dtype==np.float32,'ORIGINAL_RAW_B100_2_3_150_FLOAT32_REQUIRED')
    c.require(pack['S'].shape==(n,100) and pack['soh_mask'].shape==(n,100)
        and pack['point_mask'].shape==(n,100,2,150),'PREFIX_MASK_GEOMETRY_CHANGED')
    c.require(pack['soh_mask'].dtype==np.bool_ and pack['point_mask'].dtype==np.bool_
        and bool(pack['soh_mask'][:,99].all()),'VALID_OBSERVED_SOH100_REQUIRED')
    c.require(pack['metadata'].shape==(n,metadata_dim) and pack['anchor'].shape==(n,), 'SOURCE_METADATA_OR_OWN_ANCHOR_SHAPE_CHANGED')
    for k in ('RAW','S','metadata','anchor'):c.require(bool(np.isfinite(pack[k]).all()),'NONFINITE_FROZEN_PREFIX_'+k)
    observed=np.broadcast_to(pack['point_mask'][:,:,:,None,:],pack['RAW'].shape)
    c.require(not pack['RAW'][~observed].any(),'MISSING_RAW_NOT_ZERO_AFTER_ORIGINAL_PREPROCESSING')
    c.require(not pack['S'][~pack['soh_mask']].any(),'MISSING_SOH_NOT_ZERO_AFTER_ORIGINAL_PREPROCESSING')
    c.require(len(set(map(str,pack['ids'])))==n and all(len(pack[k])==n for k in ('sources','split_groups')),'CELL_ID_OR_GROUP_TRANSPORT_CHANGED')
    if targets:
        c.require(pack['target_encoded'].shape==pack['target_mask'].shape==(n,5000)
            and pack['target_mask'].dtype==np.bool_,'FROZEN_V1_1_TARGET_GEOMETRY_CHANGED')
        c.require(bool(np.isfinite(pack['target_encoded'][pack['target_mask']]).all()),'NONFINITE_SUPPORTED_TARGET')
    return pack

def _cond_manifest(split):
    c.require(split in ISU_SPLITS,'ONLY_FROZEN_ISU_G1_G2')
    index=c.read(c.COND_PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.COND_PRIVATE,index['splits'][split]))

def _raw_manifest(split):
    index=c.read(c.OLD_PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.OLD_PRIVATE,index['splits'][split]))

def _raw_role_path(split,role):
    c.require(split in ISU_SPLITS and role in ('train','val','test'),'UNREGISTERED_ISU_FEATURE_ROLE')
    manifest=_raw_manifest(split)
    if role!='test':return c.authenticated(c.OLD_PRIVATE,manifest['roles'][role])
    condition=_cond_manifest(split)
    idx=c.read(c.COND_PRIVATE/'DATA_MANIFEST.json')
    c.require(idx['splits'][split]['sha256']==manifest['old_manifest_sha256'],'CONDITION_TO_RAW_MANIFEST_LINK_CHANGED')
    path=c.OLD_PRIVATE/'features'/split/'test.npz';side=c.read(path.with_suffix('.identity.json'))
    expected={'lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),
        'selection_sha256':c.sha(c.OLD_PUBLIC/'SELECTION_COMPLETE.json'),
        'old_role_sha256':condition['roles']['test']['sha256']}
    c.require(side['identity']==expected and side['sha256']==c.sha(path),'FROZEN_RAW_TEST_IDENTITY_CHANGED')
    return path

def validate_lineage():
    lock=c.read(c.COND_REPORT/'EXECUTION_LOCK.json');done=c.read(c.COND_PUBLIC/'COMPLETE.json')
    c.require(done['status']=='COMPLETE' and done['lock_sha256']==c.sha(c.COND_REPORT/'EXECUTION_LOCK.json'),'FROZEN_CONDITION_STUDY_CHANGED')
    c.require(done['selection_sha256']==c.sha(c.COND_PUBLIC/'SELECTION_COMPLETE.json'),'FROZEN_CONDITION_SELECTION_CHANGED')
    c.require(c.sha(c.COND_PRIVATE/'DATA_MANIFEST.json')==lock['data_manifest_sha256'],'FROZEN_CONDITION_MANIFEST_CHANGED')
    repair=c.read(c.REPAIR_PUBLIC/'COMPLETE.json')
    c.require(repair['status']=='COMPLETE' and repair['lock_sha256']==c.sha(c.REPAIR_REPORT/'EXECUTION_LOCK.json'),'FROZEN_REPAIR_STUDY_CHANGED')
    repairlock=c.read(c.REPAIR_REPORT/'EXECUTION_LOCK.json');rawlock=c.read(c.OLD_REPORT/'EXECUTION_LOCK.json')
    c.require(repairlock['old_lock_sha256']==c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json')
        and rawlock['data_manifest_sha256']==c.sha(c.OLD_PRIVATE/'DATA_MANIFEST.json'),'REPAIR_TO_RAW_FEATURE_LINEAGE_CHANGED')
    return {'condition_lock_sha256':c.sha(c.COND_REPORT/'EXECUTION_LOCK.json'),
        'condition_data_manifest_sha256':c.sha(c.COND_PRIVATE/'DATA_MANIFEST.json'),
        'condition_splits_sha256':c.sha(c.COND_PRIVATE/'SPLITS.json'),
        'repair_lock_sha256':c.sha(c.REPAIR_REPORT/'EXECUTION_LOCK.json'),
        'raw_signal_lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json')}

def prepare_isu():
    path=c.PRIVATE/'DATA_MANIFEST.json'
    if path.exists():
        index=c.read(path);c.require(index['lineage']==validate_lineage(),'PREFIX_PARENT_LINEAGE_CHANGED')
        for split,entry in index['splits'].items():
            for role,item in entry['roles'].items():
                c.authenticated(c.PRIVATE if role=='test_prefix' else c.COND_PRIVATE,item)
        return index
    c.require(not c.LOCK.exists(),'NEW_ISU_PREPARATION_AFTER_RESEARCH_LOCK_FORBIDDEN')
    index={'source':'ISU_ILCC','lineage':validate_lineage(),'splits':{},'scalers_refitted':False,
        'prefix_features_reextracted':False,'target_support':'V1.1','M_dim':2,
        'test_role_numeric_targets_decoded':False}
    for split in ISU_SPLITS:
        old=_cond_manifest(split);entry={'roles':{},'prefix_scaler':old['prefix_scaler'],
            'metadata_scaler':old['metadata_scaler'],'source_manifest_sha256':c.sha(c.COND_PRIVATE/c.read(c.COND_PRIVATE/'DATA_MANIFEST.json')['splits'][split]['path'])}
        for key in ('prefix_scaler','metadata_scaler'):c.authenticated(c.COND_PRIVATE,old[key])
        for role in ('train','val'):
            p=c.authenticated(c.COND_PRIVATE,old['roles'][role])
            pack=c.load_npz(p,(*PREFIX_KEYS,*TARGET_KEYS));_validate(pack,targets=True)
            entry['roles'][role]=old['roles'][role]
        p=c.authenticated(c.COND_PRIVATE,old['roles']['test'])
        # Explicit whitelist: no future encoded values or future validity mask.
        pack=c.load_npz(p,PREFIX_KEYS);_validate(pack)
        tp=c.PRIVATE/'prefixes'/split/'test_prefix.npz';c.save_npz(tp,**pack)
        entry['roles']['test_prefix']=c.item(tp,c.PRIVATE)
        entry['old_test_prefix_sha256']=old['roles']['test']['sha256']
        # Byte-hash authentication does not decode the numerical test targets.
        entry['old_raw_test_sha256']=c.sha(_raw_role_path(split,'test'))
        index['splits'][split]=entry
    c.write(path,index);return index

def load_pack(split,role):
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    phase=_phase(split)
    if phase=='MATR':return _load_matr(split,role)
    if role=='test':selection_seal(split)
    index=c.read(c.PRIVATE/'DATA_MANIFEST.json');entry=index['splits'][split]
    if role!='test':
        path=c.authenticated(c.COND_PRIVATE,entry['roles'][role]);pack=c.load_npz(path,(*PREFIX_KEYS,*TARGET_KEYS))
    else:
        path=c.authenticated(c.PRIVATE,entry['roles']['test_prefix']);pack=c.load_npz(path,PREFIX_KEYS)
        target=c.load_npz(_raw_role_path(split,'test'),(*TARGET_KEYS,'ids','sources','split_groups','anchor'))
        for k in ('ids','sources','split_groups','anchor'):c.require(np.array_equal(pack[k],target[k]),'FROZEN_TEST_PREFIX_TARGET_IDENTITY_CHANGED_'+k)
        pack.update({k:target[k] for k in TARGET_KEYS})
    pack['query_cycles']=c.query_cycles();pack['query_indices']=c.query_indices()
    return _validate(pack,targets=True)

def load_features(split,role):
    """Full fixed Ridge coordinates; no future features and no scaler refitting."""
    phase=_phase(split)
    if role=='test':selection_seal(split)
    if phase=='ISU':
        z=c.load_npz(_raw_role_path(split,role),('features','ids','sources','split_groups','anchor'))
        c.require(z['features'].dtype==np.float64 and z['features'].shape[1]==882,'FIXED_ISU_S520_F360_M2_REQUIRED')
    else:
        original=_matr_manifest(split)
        item=original['roles']['test' if role=='test' else role]
        z=c.load_npz(c.authenticated(c.KERNEL_PRIVATE,item),('features','ids','sources','split_groups','anchor'))
        c.require(z['features'].dtype==np.float64 and z['features'].shape[1]==883,'FIXED_MATR_S520_F360_M3_REQUIRED')
    c.require(bool(np.isfinite(z['features']).all()),'NONFINITE_FROZEN_RIDGE_FEATURES')
    return z

def _matr_manifest(split):
    c.require(split in MATR_SPLITS,'ONLY_FROZEN_MATR_MG1_MG2')
    _matr_lineage()
    index=c.read(c.KERNEL_PRIVATE/'matr/DATA_MANIFEST.json')
    return c.read(c.authenticated(c.KERNEL_PRIVATE,index['splits'][split]))

def _matr_lineage():
    lock=c.read(c.KERNEL_REPORT/'RESEARCH_LOCK.json');index_path=c.KERNEL_PRIVATE/'DATA_MANIFEST.json'
    c.require(c.sha(index_path)==lock['data_manifest_sha256'],'PRIOR_KERNEL_DATA_MANIFEST_CHANGED')
    index=c.read(index_path);scope=c.read(c.KERNEL_PUBLIC/'MATR_SCOPE.json')
    c.require(index['MATR_scope']==scope,'PRIOR_KERNEL_MATR_SCOPE_CHANGED')
    c.require(c.sha(c.KERNEL_PRIVATE/'matr/DATA_MANIFEST.json')==scope['data_manifest_sha256']
        and c.sha(c.KERNEL_PRIVATE/'matr/SPLITS.json')==scope['split_identity_sha256'],'PRIOR_MATR_DATA_OR_SPLIT_CHANGED')
    p0=c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json'
    c.require(c.sha(p0)==scope['source_lineage']['prefix_manifest_sha256'],'MATR_CANONICAL_PREFIX_INDEX_CHANGED')
    return scope

def prepare_matr():
    """Rebuild observed raw transport using existing MG scalers, never refitting."""
    from scripts.causal_delta_bridge.prefix import apply_source_scaler
    path=c.PRIVATE/'MATR_DATA_MANIFEST.json'
    if path.exists():
        out=c.read(path)
        _matr_lineage()
        c.require(out['old_data_manifest_sha256']==c.sha(c.KERNEL_PRIVATE/'matr/DATA_MANIFEST.json')
            and out['prefix_manifest_sha256']==c.sha(c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json'),'PREPARED_MATR_LINEAGE_CHANGED')
        for entry in out['splits'].values():
            for item in entry['roles'].values():c.authenticated(c.PRIVATE,item)
        return out
    c.require(c.LOCK.exists(),'MATR_LAZY_PREPARATION_REQUIRES_FROZEN_RESEARCH_LOCK')
    scope=_matr_lineage()
    c.require(scope['status']=='TWO_SPLIT_INTERNAL_PROTOCOL_HOLDOUT' and scope['feasible_splits']==list(MATR_SPLITS),'FROZEN_MATR_SCOPE_CHANGED')
    p0=c.read(c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json')
    out={'source':'MATR','M_dim':3,'dimension':883,'scalers_refitted':False,'splits':{},
        'old_split_sha256':c.sha(c.KERNEL_PRIVATE/'matr/SPLITS.json'),
        'old_data_manifest_sha256':c.sha(c.KERNEL_PRIVATE/'matr/DATA_MANIFEST.json'),
        'prefix_manifest_sha256':c.sha(c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json'),
        'scope_sha256':c.sha(c.KERNEL_PUBLIC/'MATR_SCOPE.json'),'new_split_or_eligibility_audit':False}
    for split in MATR_SPLITS:
        prior=_matr_manifest(split)
        scaler=c.read(c.authenticated(c.KERNEL_PRIVATE,prior['prefix_scaler']))
        for k in ('feature_scaler','metadata_scaler'):c.authenticated(c.KERNEL_PRIVATE,prior[k])
        entry={'roles':{},'old_prefix_scaler':prior['prefix_scaler'],'old_feature_scaler':prior['feature_scaler'],
            'old_metadata_scaler':prior['metadata_scaler']}
        for role in ('train','val','test'):
            # Old test-prefix file has no numerical future labels.
            fields=('features','anchor','ids','sources','split_groups')+TARGET_KEYS if role!='test' else ('features','anchor','ids','sources','split_groups')
            old=c.load_npz(c.authenticated(c.KERNEL_PRIVATE,prior['roles'][role]),fields)
            pp=[]
            for bid in old['ids']:
                native=c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,p0['cells'][str(bid)]['prefix']))
                pp.append(apply_source_scaler(native,scaler))
            pack={k:np.stack([p[k] for p in pp]) for k in ('RAW','S','soh_mask','point_mask')}
            own=np.asarray([p['anchor_encoded'] for p in pp])
            c.require(np.array_equal(own,old['anchor']),'MATR_RECONSTRUCTED_OWN_ANCHOR_CHANGED')
            pack.update({k:old[k] for k in ('anchor','ids','sources','split_groups')})
            pack['metadata']=old['features'][:,880:].copy()
            if role!='test':pack.update({k:old[k] for k in TARGET_KEYS})
            _validate(pack,targets=role!='test',metadata_dim=3)
            fp=c.PRIVATE/'prefixes'/split/('test_prefix.npz' if role=='test' else role+'.npz')
            c.save_npz(fp,**pack);entry['roles'][role]=c.item(fp,c.PRIVATE)
        out['splits'][split]=entry
    c.write(path,out);return out

def _load_matr(split,role):
    if role=='test':selection_seal(split)
    index=c.read(c.PRIVATE/'MATR_DATA_MANIFEST.json')
    c.require(index['prefix_manifest_sha256']==c.sha(c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json'),'PREPARED_MATR_PREFIX_INDEX_CHANGED')
    pack=c.load_npz(c.authenticated(c.PRIVATE,index['splits'][split]['roles'][role]))
    if role=='test':
        p0=c.read(c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json');targets=[]
        for bid in pack['ids']:
            targets.append(c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,p0['cells'][str(bid)]['target']),('target_encoded',)))
        # Frozen V1.1 mask comes from the original MG prefix pack; no re-audit.
        prior=_matr_manifest(split)
        masks=c.load_npz(c.authenticated(c.KERNEL_PRIVATE,prior['roles']['test']),('target_mask','ids'))
        c.require(np.array_equal(masks['ids'],pack['ids']),'MATR_TEST_LABEL_ORDER_CHANGED')
        pack.update(target_encoded=np.stack([t['target_encoded'] for t in targets]),target_mask=masks['target_mask'])
    pack['query_cycles']=c.query_cycles();pack['query_indices']=c.query_indices()
    return _validate(pack,targets=True,metadata_dim=3)
