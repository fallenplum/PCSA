"""Strict train-FULL zero-column guard; no mask, label or sample filtering.

The deployed preprocessing artifact is parameter-free. J0 is fitted once from
finite FP64 FULL inputs, then applied before FP32 conversion and the unchanged
NM RAW-slot intervention. Neither validation nor test participates in fitting.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np

DIMENSION=882
S_DIM=520
F_STOP=880
ARMS=("Summary-MLP-NM","Summary-MLP-AM")
SCHEMA="PCSA_TRAIN_FULL_STRICT_ZERO_COLUMN_GUARD_V1"

def require(ok,why):
    if not ok:raise ValueError(why)

def array_hash(value):
    a=np.ascontiguousarray(value)
    header=json.dumps({'shape':list(a.shape),'dtype':a.dtype.str},sort_keys=True).encode()
    return hashlib.sha256(header+b'\0'+a.tobytes()).hexdigest()

def _features(value,*,fit=False):
    a=np.asarray(value)
    require(a.ndim==2 and a.shape[1]==DIMENSION and len(a)>0,'FINITE_NONEMPTY_B_882_FEATURES_REQUIRED')
    require(a.dtype==np.float64 if fit else a.dtype in (np.dtype('float32'),np.dtype('float64')),
            'FULL_FP64_TRAIN_REQUIRED' if fit else 'FP32_OR_FP64_FEATURES_REQUIRED')
    # Reject before the assignment: NaN/Inf cannot be hidden by the guard.
    require(bool(np.isfinite(a).all()),'NONFINITE_ORIGINAL_INPUT_CANNOT_BE_GUARDED')
    return a

def indices(artifact_or_indices):
    if isinstance(artifact_or_indices,dict):
        require(artifact_or_indices.get('schema')==SCHEMA,'REGISTERED_TRAIN_ZERO_GUARD_REQUIRED')
        value=artifact_or_indices.get('j0_indices')
    else:value=artifact_or_indices
    ix=np.asarray(value)
    require(ix.ndim==1 and (len(ix)==0 or np.issubdtype(ix.dtype,np.integer)),'J0_INTEGER_VECTOR_REQUIRED')
    ix=ix.astype(np.int64,copy=False)
    require(bool(((ix>=0)&(ix<DIMENSION)).all()) and np.array_equal(ix,np.unique(ix)),'J0_SORTED_UNIQUE_882_COLUMNS_REQUIRED')
    if isinstance(artifact_or_indices,dict):
        require(artifact_or_indices['j0_sha256']==array_hash(ix),'J0_HASH_CHANGED')
        require(artifact_or_indices['j0_count']==len(ix),'J0_COUNT_CHANGED')
    return ix

def fit_guard(full_train_features,split):
    """Fit J0 only from the current split's original FULL FP64 training X."""
    require(split in ('G1','G2'),'FROZEN_G1_G2_ONLY')
    a=_features(full_train_features,fit=True)
    ix=np.flatnonzero(np.all(a==0,axis=0)).astype(np.int64)
    result={'schema':SCHEMA,'split':split,'dimension':DIMENSION,'fit_role':'current_G_FULL_train_only',
        'definition':'j is in J0 iff all original FP64 FULL train values equal zero; signed zeros count as zero',
        'j0_indices':ix.tolist(),'j0_count':int(len(ix)),'j0_sha256':array_hash(ix),
        'train_shape':list(a.shape),'train_full_features_sha256':array_hash(a),
        'j0_by_component':{'S':int((ix<S_DIM).sum()),'F':int(((ix>=S_DIM)&(ix<F_STOP)).sum()),'M':int((ix>=F_STOP).sum())},
        'operation':'finite check, copy, assignment X[:,J0]=0; retain other columns, shape and order',
        'uses_validation_or_test_values_or_labels':False,'new_scaler_or_variance_threshold':False,
        'anchor_filtered':False,'raw_observation_masks_modified':False}
    guarded=apply_guard(a,result)
    require(np.array_equal(a,guarded),'TRAIN_ZERO_GUARD_MUST_PRESERVE_TRAIN_VALUES')
    return result

def apply_guard(features,artifact_or_indices):
    a=_features(features)
    ix=indices(artifact_or_indices)
    result=a.copy()
    result[:,ix]=0
    return result

def model_input(features,arm,artifact_or_indices=None):
    """Exactly the existing neural transport: optional guard, FP32, NM zero-F."""
    require(arm in ARMS,'REGISTERED_SUMMARY_MLP_ARM_REQUIRED')
    a=_features(features)
    if artifact_or_indices is not None:a=apply_guard(a,artifact_or_indices)
    result=np.ascontiguousarray(a,dtype=np.float32).copy()
    require(bool(np.isfinite(result).all()),'FP32_TRANSPORT_NONFINITE')
    if arm=='Summary-MLP-NM':result[:,S_DIM:F_STOP]=0
    return result

def affected_rows(full_features,artifact_or_indices):
    """Prespecified primary population from old FULL FP64 inputs, for all arms."""
    a=_features(full_features,fit=True)
    return np.any(a[:,indices(artifact_or_indices)]!=0,axis=1)

def actual_model_changed_rows(features,arm,artifact_or_indices):
    old=model_input(features,arm)
    new=model_input(features,arm,artifact_or_indices)
    return np.any(old!=new,axis=1)

def input_equivalence(split,train_pack,val_pack,artifact,seeds=(42,3407)):
    """Freeze REUSE/REBUILD using only train/val actual FP32 neural inputs."""
    require(artifact['split']==split,'CROSS_G_GUARD_REUSE_FORBIDDEN')
    train=_features(train_pack['features'],fit=True)
    val=_features(val_pack['features'],fit=True)
    require(array_hash(train)==artifact['train_full_features_sha256'],'GUARD_NOT_FITTED_TO_THIS_FULL_TRAIN')
    rows=[]
    for arm in ARMS:
        before_train=model_input(train,arm);after_train=model_input(train,arm,artifact)
        before_val=model_input(val,arm);after_val=model_input(val,arm,artifact)
        same_train=bool(np.array_equal(before_train,after_train))
        same_val=bool(np.array_equal(before_val,after_val))
        require(same_train,'TRAIN_INPUT_CHANGED_DESPITE_STRICT_J0')
        changed=actual_model_changed_rows(val,arm,artifact)
        for seed in seeds:
            require(seed in (42,3407),'EXTRA_SEED_FORBIDDEN')
            rows.append({'split':split,'arm':arm,'model':arm,'seed':seed,
                'old_unit_id':split+'__'+arm+'__seed'+str(seed),
                'train_fp32_equal':same_train,'val_fp32_equal':same_val,
                'action':'REUSE' if same_train and same_val else 'REBUILD',
                'reason':'train_and_validation_actual_inputs_identical' if same_val else 'guard_changes_validation_actual_inputs',
                'train_cells':len(train),'val_cells':len(val),'changed_actual_val_cells':int(changed.sum()),
                'FULL_val_affected_cells':int(affected_rows(val,artifact).sum()),
                'old_train_fp32_sha256':array_hash(before_train),'guard_train_fp32_sha256':array_hash(after_train),
                'old_val_fp32_sha256':array_hash(before_val),'guard_val_fp32_sha256':array_hash(after_val),
                'guard_j0_sha256':artifact['j0_sha256'],'guard_fit_uses_labels':False,
                'test_inputs_or_outcomes_used_for_reuse_decision':False})
    return rows

# Explicit aliases keep transport code short while retaining one implementation.
fit=fit_guard
apply=apply_guard
