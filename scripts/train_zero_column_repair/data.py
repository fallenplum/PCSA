"""Authenticate and reuse the exact frozen extracted matrices; never re-extract."""
from __future__ import annotations
import numpy as np
from . import common as c
from . import guard

def validate_old():
    lock=c.read(c.OLD_REPORT/'EXECUTION_LOCK.json')
    done=c.read(c.OLD_PUBLIC/'COMPLETE.json')
    c.require(done['status']=='COMPLETE' and done['lock_sha256']==c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),'OLD_LOCK_CHANGED')
    c.require(done['selection_sha256']==c.sha(c.OLD_PUBLIC/'SELECTION_COMPLETE.json') and done['readout_sha256']==c.sha(c.OLD_PUBLIC/'READOUT_COMPLETE.json'),'OLD_SEALS_CHANGED')
    for rel,h in lock['code_sha256'].items():
        c.require(c.sha(c.ROOT/rel)==h and c.sha(c.OLD_ROOT/rel)==h,'OLD_CODE_CHANGED_'+rel)
    c.require(c.sha(c.OLD_PRIVATE/'DATA_MANIFEST.json')==lock['data_manifest_sha256'],'OLD_DATA_INDEX_CHANGED')
    c.require(c.sha(c.COND_PRIVATE/'SPLITS.json')==lock['old_split_sha256'],'FROZEN_SPLIT_CHANGED')
    return lock

def old_manifest(split):
    c.require(split in c.SPLITS,'NEW_SPLIT_FORBIDDEN')
    index=c.read(c.OLD_PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.OLD_PRIVATE,index['splits'][split]))

def guard_artifact(split):
    c.require(split in c.SPLITS,'NEW_SPLIT_FORBIDDEN')
    artifact=c.read(c.PRIVATE/'guards'/(split+'.json'))
    c.require(artifact['split']==split,'CROSS_G_GUARD_FORBIDDEN')
    guard.indices(artifact)
    return artifact

def old_test_specs():
    specs=c.read(c.OLD_PRIVATE/'TEST_ARCHIVE_MANIFEST.json')
    chosen=[s for s in specs if s['model'] in ('Summary-MLP-NM','Summary-MLP-AM','Ridge-S+M','Ridge-A+M')]
    c.require(len(chosen)==12,'OLD_8_MLP_4_RIDGE_ARCHIVES_REQUIRED')
    for s in chosen:c.require(c.sha(s['path'])==s['sha256'],'OLD_TEST_PREDICTION_CHANGED')
    return chosen

def _test_path(split):
    c.require(split in c.SPLITS,'NEW_SPLIT_FORBIDDEN')
    path=c.OLD_PRIVATE/'features'/split/'test.npz'
    side=c.read(path.with_suffix('.identity.json'))
    cond_index=c.read(c.COND_PRIVATE/'DATA_MANIFEST.json')
    cond_manifest_path=c.authenticated(c.COND_PRIVATE,cond_index['splits'][split])
    c.require(c.sha(cond_manifest_path)==old_manifest(split)['old_manifest_sha256'],
              'CONDITION_MANIFEST_DIFFERS_FROM_FROZEN_RAW_FEATURE_LINEAGE')
    cond_manifest=c.read(cond_manifest_path)
    expected={'lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),
        'selection_sha256':c.sha(c.OLD_PUBLIC/'SELECTION_COMPLETE.json'),
        'old_role_sha256':cond_manifest['roles']['test']['sha256']}
    c.require(side['identity']==expected and side['sha256']==c.sha(path),'OLD_TEST_FEATURE_IDENTITY_CHANGED')
    return path

def load_pack(split,role,*,without_guard=False):
    c.require(split in c.SPLITS,'NEW_SPLIT_FORBIDDEN')
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    if role=='test':
        c.require((c.PUBLIC/'SELECTION_COMPLETE.json').exists(),'TEST_TARGETS_REQUIRE_ALL_SELECTIONS_SEALED')
        seal=c.read(c.PUBLIC/'SELECTION_COMPLETE.json')
        c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.LOCK),'TEST_TARGETS_REQUIRE_ALL_SELECTIONS_SEALED')
        path=_test_path(split)
    else:path=c.authenticated(c.OLD_PRIVATE,old_manifest(split)['roles'][role])
    pack=c.load_npz(path)
    c.require(pack['features'].dtype==np.float64 and pack['features'].shape[1]==882 and bool(np.isfinite(pack['features']).all()),'FINITE_ORIGINAL_FULL_FP64_REQUIRED')
    if not without_guard:pack['guard_zero_columns']=guard.indices(guard_artifact(split))
    return pack

def load_test_input(split):
    # This entrypoint intentionally decodes no numeric future target or mask.
    c.require(split in c.SPLITS,'NEW_SPLIT_FORBIDDEN')
    c.require(c.LOCK.exists() and (c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json').exists(),'TEST_FORWARD_REQUIRES_FROZEN_REUSE_PLAN')
    lock=c.read(c.LOCK)
    c.require(c.sha(c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json')==lock['input_equivalence_sha256'],'REUSE_PLAN_CHANGED')
    equivalence=c.read(c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json')
    c.require(equivalence['status']=='FROZEN_BEFORE_INTERVENTION_AND_TRAINING' and
              equivalence['future_test_inputs_or_outcomes_used'] is False,'REUSE_PLAN_NOT_PRETEST_FROZEN')
    fields=('features','anchor','ids','sources','split_groups')
    pack=c.load_npz(_test_path(split),fields)
    c.require(set(pack)==set(fields),'TEST_FORWARD_PREFIX_FIELDS_ONLY')
    features=pack['features']
    c.require(features.dtype==np.float64 and features.ndim==2 and features.shape[1]==882 and
              len(features)>0 and bool(np.isfinite(features).all()),'FINITE_ORIGINAL_FULL_FP64_REQUIRED')
    c.require(pack['anchor'].shape==(len(features),) and bool(np.isfinite(pack['anchor']).all()),'FINITE_OWN_PREFIX_ANCHOR_REQUIRED')
    c.require(all(pack[k].shape==(len(features),) for k in ('ids','sources','split_groups')),'TEST_PREFIX_IDENTITY_LENGTH_CHANGED')
    pack['guard_zero_columns']=guard.indices(guard_artifact(split))
    return pack

def prepare():
    c.require(not c.LOCK.exists(),'DATA_PREPARATION_AFTER_FREEZE_FORBIDDEN')
    validate_old()
    index={'target_support':'V1.1','old_lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),
        'old_data_index_sha256':c.sha(c.OLD_PRIVATE/'DATA_MANIFEST.json'),
        'split_sha256':c.sha(c.COND_PRIVATE/'SPLITS.json'),'splits':{},
        'features_refitted_or_reextracted':False,'labels_or_masks_changed':False}
    rows=[];summary={}
    for split in c.SPLITS:
        manifest=old_manifest(split)
        for item in manifest['roles'].values():c.authenticated(c.OLD_PRIVATE,item)
        c.authenticated(c.OLD_PRIVATE,manifest['mean_scaler'])
        a,b=load_pack(split,'train',without_guard=True),load_pack(split,'val',without_guard=True)
        art=guard.fit_guard(a['features'],split)
        c.write(c.PRIVATE/'guards'/(split+'.json'),art)
        c.write(c.PUBLIC/'guards'/(split+'.json'),art)
        rows.extend(guard.input_equivalence(split,a,b,art))
        index['splits'][split]={'old_feature_manifest_sha256':c.sha(c.OLD_PRIVATE/c.read(c.OLD_PRIVATE/'DATA_MANIFEST.json')['splits'][split]['path']),
            'train_npz_sha256':manifest['roles']['train']['sha256'],'val_npz_sha256':manifest['roles']['val']['sha256'],
            'guard':c.item(c.PRIVATE/'guards'/(split+'.json'))}
        summary[split]={k:art[k] for k in ('j0_count','j0_by_component','j0_sha256','train_shape','train_full_features_sha256')}
    c.write(c.PRIVATE/'DATA_MANIFEST.json',index)
    equivalence={'status':'FROZEN_BEFORE_INTERVENTION_AND_TRAINING','units':rows,
        'new_training_units':sum(r['action']=='REBUILD' for r in rows),
        'reused_trajectories':sum(r['action']=='REUSE' for r in rows),
        'future_test_inputs_or_outcomes_used':False,'guard_summary':summary}
    c.write(c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json',equivalence)
    return equivalence
