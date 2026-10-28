"""Frozen ISU arrays and a dimension-explicit train-only guard for both sources."""
from __future__ import annotations
import numpy as np
from . import common as c

def validate_isu():
    oldlock=c.read(c.REPAIR_REPORT/'EXECUTION_LOCK.json')
    done=c.read(c.REPAIR_PUBLIC/'COMPLETE.json')
    c.require(done['status']=='COMPLETE' and done['lock_sha256']==c.sha(c.REPAIR_REPORT/'EXECUTION_LOCK.json'),'REPAIR_LINEAGE_CHANGED')
    c.require(done['selection_sha256']==c.sha(c.REPAIR_PUBLIC/'SELECTION_COMPLETE.json') and done['readout_sha256']==c.sha(c.REPAIR_PUBLIC/'READOUT_COMPLETE.json'),'REPAIR_SELECTION_CHANGED')
    for rel,h in oldlock['code_sha256'].items():
        c.require(c.sha(c.ROOT/rel)==h and c.sha(c.REPAIR_ROOT/rel)==h,'FROZEN_DEPENDENCY_CHANGED_'+rel)
    rawlock=c.read(c.OLD_REPORT/'EXECUTION_LOCK.json')
    c.require(c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json')==oldlock['old_lock_sha256'],'RAW_LOCK_CHANGED')
    c.require(c.sha(c.OLD_PRIVATE/'DATA_MANIFEST.json')==rawlock['data_manifest_sha256'],'RAW_FEATURE_INDEX_CHANGED')
    c.require(c.sha(c.COND_PRIVATE/'SPLITS.json')==rawlock['old_split_sha256'],'ISU_G1_G2_CHANGED')
    return oldlock

def _manifest(split):
    c.require(split in ('G1','G2'),'ISU_SPLIT_CHANGED')
    index=c.read(c.OLD_PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.OLD_PRIVATE,index['splits'][split]))

def _test_path(split):
    oldmanifest=_manifest(split)
    idx=c.read(c.COND_PRIVATE/'DATA_MANIFEST.json')
    condition_path=c.authenticated(c.COND_PRIVATE,idx['splits'][split])
    c.require(c.sha(condition_path)==oldmanifest['old_manifest_sha256'],'ISU_PARENT_SPLIT_MANIFEST_CHANGED')
    condition=c.read(condition_path)
    path=c.OLD_PRIVATE/'features'/split/'test.npz';identity=c.read(path.with_suffix('.identity.json'))
    c.require(identity['identity']=={'lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),
        'selection_sha256':c.sha(c.OLD_PUBLIC/'SELECTION_COMPLETE.json'),
        'old_role_sha256':condition['roles']['test']['sha256']} and identity['sha256']==c.sha(path),'ISU_TEST_CACHE_CHANGED')
    return path

def _test_barrier():
    seal=c.read(c.PUBLIC/'SELECTION_COMPLETE.json')
    c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.LOCK),'ALL_SOURCE_SELECTIONS_MUST_BE_SEALED')

def load_pack(source,split,role):
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    if source=='MATR':
        from . import matr
        return matr.load_pack(split,role)
    c.require(source=='ISU_ILCC','UNKNOWN_SOURCE')
    if role=='test':_test_barrier();path=_test_path(split)
    else:path=c.authenticated(c.OLD_PRIVATE,_manifest(split)['roles'][role])
    p=c.load_npz(path)
    c.require(p['features'].dtype==np.float64 and p['features'].shape[1]==882 and bool(np.isfinite(p['features']).all()),'ORIGINAL_FINITE_FP64_ISU_FEATURES_REQUIRED')
    return p

def fit_guard(features,source,split):
    a=np.asarray(features)
    c.require(a.ndim==2 and len(a)>0 and a.dtype==np.float64 and a.shape[1]>=881 and bool(np.isfinite(a).all()),'FINITE_FULL_TRAIN_REQUIRED')
    ix=np.flatnonzero(np.all(a==0,axis=0)).astype(np.int64)
    return {'source':source,'split':split,'schema':'DYNAMIC_FULL_TRAIN_ZERO_GUARD_V1',
        'dimension':a.shape[1],'metadata_dimension':a.shape[1]-880,'j0_indices':ix.tolist(),
        'j0_count':len(ix),'j0_by_component':{'S':int((ix<520).sum()),'F':int(((ix>=520)&(ix<880)).sum()),'M':int((ix>=880).sum())},
        'j0_sha256':c.array_sha({'array':ix}),'train_full_sha256':c.array_sha({'array':a}),'fit_role':'current_split_FULL_FP64_train_only',
        'future_labels_or_holdouts_used':False,'operation':'copy then assignment; same column order and dimension'}

def apply_guard(features,artifact):
    a=np.asarray(features)
    c.require(a.ndim==2 and a.dtype==np.float64 and a.shape[1]==artifact['dimension'] and bool(np.isfinite(a).all()),'GUARD_INPUT_SCHEMA_OR_FINITE_CHECK_FAILED')
    ix=np.asarray(artifact['j0_indices'],dtype=np.int64)
    c.require(np.array_equal(ix,np.unique(ix)) and bool(((ix>=0)&(ix<a.shape[1])).all()) and c.array_sha({'array':ix})==artifact['j0_sha256'],'GUARD_COLUMNS_CHANGED')
    out=a.copy();out[:,ix]=0.
    return out

def matrix(pack,information,artifact):
    full=apply_guard(pack['features'],artifact)
    c.require(information in ('SM','FULL'),'UNREGISTERED_INFORMATION_BUDGET')
    return full if information=='FULL' else np.concatenate((full[:,:520],full[:,880:]),axis=1)

def prepare_isu():
    validate_isu();manifest={'source':'ISU_ILCC','splits':{},'same_labels_scalers_and_splits':True}
    for split in ('G1','G2'):
        a=load_pack('ISU_ILCC',split,'train');b=load_pack('ISU_ILCC',split,'val')
        art=fit_guard(a['features'],'ISU_ILCC',split)
        previous=c.read(c.REPAIR_PRIVATE/'guards'/(split+'.json'))
        c.require(art['j0_indices']==previous['j0_indices'],'REPAIRED_ISU_GUARD_CHANGED')
        c.require(np.array_equal(apply_guard(a['features'],art),a['features']),'GUARD_CHANGED_TRAIN')
        c.write(c.PRIVATE/'guards'/('ISU_ILCC_'+split+'.json'),art)
        c.write(c.PUBLIC/'guards'/('ISU_ILCC_'+split+'.json'),art)
        m=_manifest(split)
        manifest['splits'][split]={'guard':c.item(c.PRIVATE/'guards'/('ISU_ILCC_'+split+'.json')),
            'train_sha256':m['roles']['train']['sha256'],'val_sha256':m['roles']['val']['sha256'],
            'train_cells':len(a['ids']),'val_cells':len(b['ids']),
            'old_guard_sha256':c.sha(c.REPAIR_PRIVATE/'guards'/(split+'.json'))}
    c.write(c.PRIVATE/'ISU_DATA_MANIFEST.json',manifest);return manifest

def guard_for(source,split):
    return c.read(c.PRIVATE/'guards'/(source+'_'+split+'.json'))

def old_ridge(split,information):
    from scripts.train_zero_column_repair.ridge import load_existing
    return load_existing(split,'A+M' if information=='FULL' else 'S+M')

def old_queries(split,information,pack,alpha_index,artifact):
    saved,_,_=old_ridge(split,information)
    X=matrix(pack,information,artifact)
    return X@saved['coefficients'][alpha_index].T+saved['intercepts'][alpha_index][None,:]+pack['anchor'].astype(np.float64)[:,None]
