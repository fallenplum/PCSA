"""Reuse nine-alpha Ridge coefficients; guard replay and source-val reselection only.

No fitting function, decomposition, alpha search expansion, or feature extraction
is called here. Both families use the same FULL-train J0 with explicit mappings.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from . import common as c,guard
from scripts.condition_generalization import metrics
from scripts.causal_delta_bridge.ridge import ALPHA_GRID

ALPHAS=tuple(ALPHA_GRID)
FAMILIES=('S+M','A+M')
QUERY_TOLERANCE=1e-10
RISK_TOLERANCE=1e-12

def family_name(family):
    name=family.removeprefix('Ridge-')
    c.require(name in FAMILIES,'ONLY_EXISTING_S_M_AND_A_M_RIDGE_CONTROLS')
    return name

def family_columns(family):
    name=family_name(family)
    return np.arange(882,dtype=np.int64) if name=='A+M' else np.r_[np.arange(520),880,881].astype(np.int64)

def mapped_guard_columns(family,artifact):
    return np.flatnonzero(np.isin(family_columns(family),guard.indices(artifact))).astype(np.int64)

def family_matrix(features,family,artifact=None):
    a=np.asarray(features)
    c.require(a.dtype==np.float64 and a.ndim==2 and a.shape[1]==882 and np.isfinite(a).all(),'ORIGINAL_FINITE_FP64_FULL_FEATURES_REQUIRED')
    if artifact is not None:a=guard.apply_guard(a,artifact)
    return a[:,family_columns(family)]

def select_alpha(risks):
    c.require(len(risks)==9,'EXISTING_NINE_ALPHA_RISKS_REQUIRED')
    best=0
    for i in range(1,len(risks)):
        value=float(risks[i]['mae']);old=float(risks[best]['mae'])
        c.require(np.isfinite(value) and np.isfinite(old),'FINITE_VALIDATION_RISKS_REQUIRED')
        if value<old-1e-12 or abs(value-old)<=1e-12 and ALPHAS[i]>ALPHAS[best]:best=i
    return best

def _cond_private():
    return Path(getattr(c,'COND_PRIVATE',c.ROOT.parent/'_condition_generalization_worktree'/'.cache/condition_generalization_20261028'))

def load_existing(split,family):
    c.require(split in ('G1','G2'),'NO_NEW_OR_RANDOM_RIDGE_SPLITS')
    name=family_name(family);base=_cond_private();directory=base/'ridge'/split
    receipt=c.read(directory/'receipt.json')
    for item in receipt['files']:c.authenticated(base,item)
    entry=next(row for row in receipt['grids'] if row['variant']==name)
    path=directory/(name.replace('+','_')+'.npz')
    c.require(c.sha(path)==entry['coefficient_sha256'],'EXISTING_COEFFICIENT_IDENTITY_CHANGED')
    z=c.load_npz(path)
    dim=len(family_columns(name))
    c.require(np.array_equal(z['alpha_grid'],np.asarray(ALPHAS)) and np.array_equal(z['query_cycles'],c.query_cycles()),'RIDGE_ALPHA_OR_QUERY_IDENTITY_CHANGED')
    c.require(z['coefficients'].shape==(9,128,dim) and z['intercepts'].shape==(9,128),'EXISTING_COEFFICIENT_SHAPE_CHANGED')
    c.require(np.isfinite(z['coefficients']).all() and np.isfinite(z['intercepts']).all(),'NONFINITE_EXISTING_COEFFICIENTS')
    index=int(z['selected_index'])
    c.require(index==entry['selected_index'] and ALPHAS[index]==entry['selected_alpha'],'OLD_SELECTED_ALPHA_CHANGED')
    c.require(np.array_equal(z['source_support'].shape,(128,)),'RIDGE_SOURCE_SUPPORT_SHAPE')
    unsupported=z['source_support']==0
    c.require(not z['coefficients'][:,unsupported].any() and not z['intercepts'][:,unsupported].any(),'UNSUPPORTED_QUERY_RULE_CHANGED')
    return z,entry,path

def query_predictions(X,anchor,coefficient,intercept):
    c.require(np.isfinite(X).all() and np.isfinite(anchor).all(),'NONFINITE_RIDGE_PREDICTOR_INPUT')
    result=X@coefficient.T+intercept[None,:]+np.asarray(anchor,dtype=np.float64)[:,None]
    c.require(np.isfinite(result).all(),'NONFINITE_RIDGE_PREDICTION')
    return result

def _summary(query,pack):
    return metrics.score(metrics.dense_from_queries(query),pack['target_encoded'],pack['target_mask'],
        pack['ids'],pack['sources'],pack['split_groups'])[0]

def _flat_summary(summary):
    # Public receipts contain source/group aggregate scalars, not raw group IDs.
    return {window:{k:v for k,v in value.items() if not isinstance(v,(dict,list,tuple))}
            for window,value in summary.items()}

def _audit_family(split,family,train_pack,val_pack,artifact):
    name=family_name(family)
    z,old,path=load_existing(split,name)
    c.require(artifact['split']==split,'CROSS_G_GUARD_FORBIDDEN')
    c.require(guard.array_hash(train_pack['features'])==artifact['train_full_features_sha256'],'RIDGE_GUARD_NOT_FITTED_FROM_THIS_FULL_TRAIN')
    ix=mapped_guard_columns(name,artifact)
    oldtrain=family_matrix(train_pack['features'],name)
    newtrain=family_matrix(train_pack['features'],name,artifact)
    c.require(np.array_equal(oldtrain,newtrain),'RIDGE_TRAIN_INPUT_CHANGED_NO_REFIT_AUTHORIZED')
    per_alpha=[float(np.max(np.abs(z['coefficients'][i,:,ix]),initial=0.)) for i in range(9)]
    c.require(not any(per_alpha),'NONZERO_RIDGE_COEFFICIENT_ON_EXACT_TRAIN_ZERO_COLUMN_CHECK_MAPPING')
    oldval=family_matrix(val_pack['features'],name)
    newval=family_matrix(val_pack['features'],name,artifact)
    oldrisks=[];newrisks=[];oldqueries=[];newqueries=[];query_diffs=[];risk_diffs=[]
    train_diffs=[]
    for i,alpha in enumerate(ALPHAS):
        qo=query_predictions(oldval,val_pack['anchor'],z['coefficients'][i],z['intercepts'][i])
        qn=query_predictions(newval,val_pack['anchor'],z['coefficients'][i],z['intercepts'][i])
        so,sn=_summary(qo,val_pack),_summary(qn,val_pack)
        oldrisks.append({'alpha':alpha,'mae':so['full']['mae'],'validation':_flat_summary(so)})
        newrisks.append({'alpha':alpha,'mae':sn['full']['mae'],'validation':_flat_summary(sn)})
        oldqueries.append(qo);newqueries.append(qn)
        query_diffs.append(float(np.max(np.abs(qo-qn),initial=0.)))
        risk_diffs.append(float(sn['full']['mae']-so['full']['mae']))
        tq0=query_predictions(oldtrain,train_pack['anchor'],z['coefficients'][i],z['intercepts'][i])
        tq1=query_predictions(newtrain,train_pack['anchor'],z['coefficients'][i],z['intercepts'][i])
        train_diffs.append(float(np.max(np.abs(tq0-tq1),initial=0.)))
    old_choice=select_alpha(oldrisks);new_choice=select_alpha(newrisks)
    c.require(old_choice==int(z['selected_index']),'OLD_NINE_ALPHA_REPLAY_SELECTION_CHANGED')
    # If the replay materially disagrees, it is not new Ridge gain.
    c.require(max(query_diffs)<=QUERY_TOLERANCE and max(abs(v) for v in risk_diffs)<=RISK_TOLERANCE,
              'RIDGE_GUARD_DIFFERENCE_EXCEEDS_REGISTERED_NUMERIC_TOLERANCE_CHECK_MAPPING_OR_IDENTITY')
    metrics.assert_same(_summary(oldqueries[old_choice],val_pack),old['validation'])
    directory=c.PRIVATE/'ridge'/split/name.replace('+','_')
    c.save_npz(directory/'validation_replay.npz',old_queries=np.stack(oldqueries),guard_queries=np.stack(newqueries),
        ids=val_pack['ids'],sources=val_pack['sources'],split_groups=val_pack['split_groups'],
        old_selected_index=np.asarray(old_choice),guard_selected_index=np.asarray(new_choice),alpha_grid=np.asarray(ALPHAS))
    result={'status':'COMPLETE','split':split,'family':name,'model':'Ridge-'+name,'seed':None,
        'coefficient_sha256':c.sha(path),'old_coefficient_relative_path':path.relative_to(_cond_private()).as_posix(),
        'feature_dimension':len(family_columns(name)),'FULL_guard_j0_sha256':artifact['j0_sha256'],
        'mapped_j0_indices':ix.tolist(),'mapped_j0_count':len(ix),'mapped_coefficients_exactly_zero_all_nine_alphas':True,
        'max_absolute_mapped_coefficient_by_alpha':per_alpha,'train_matrix_exactly_equal':True,
        'max_train_query_difference_by_alpha':train_diffs,'max_val_query_difference_by_alpha':query_diffs,
        'val_full_MAE_guard_minus_old_by_alpha':risk_diffs,
        'old_selected_index':old_choice,'old_selected_alpha':ALPHAS[old_choice],
        'selected_index':new_choice,'selected_alpha':ALPHAS[new_choice],
        'selection_reused':new_choice==old_choice and all(d==0 for d in risk_diffs),
        'selection_action':'REUSE' if new_choice==old_choice and all(d==0 for d in risk_diffs) else 'RESELECT_EXISTING_NINE_ALPHA_COEFFICIENTS',
        'old_alpha_grid':oldrisks,'guard_alpha_grid':newrisks,'validation':newrisks[new_choice]['validation'],
        'source_selection_only':True,'query_numeric_tolerance':QUERY_TOLERANCE,'risk_numeric_tolerance':RISK_TOLERANCE,
        'new_Ridge_fits':0,'new_alpha_candidates':0,'old_feature_scaler_reused':True,'test_values_read':False,
        'validation_replay_sha256':c.sha(directory/'validation_replay.npz')}
    c.write(directory/'receipt.json',result)
    return result

def revalidate_split(split,train_pack,val_pack,artifact):
    rows=[_audit_family(split,name,train_pack,val_pack,artifact) for name in FAMILIES]
    return {'status':'COMPLETE','split':split,'families':rows,'new_Ridge_fits':0,
        'all_train_matrices_exact':all(row['train_matrix_exactly_equal'] for row in rows),'test_values_read':False}

def predict(split,family,pack,artifact,selection,*,guarded=True,old_selection=False):
    """Predict selected existing coefficients; test access is controlled by caller."""
    name=family_name(family)
    z,old,path=load_existing(split,name)
    c.require(selection['split']==split and selection['family']==name and selection['coefficient_sha256']==c.sha(path),'RIDGE_SELECTION_OR_SPLIT_CHANGED')
    c.require(selection['FULL_guard_j0_sha256']==artifact['j0_sha256'],'RIDGE_GUARD_CHANGED')
    index=selection['old_selected_index'] if old_selection else selection['selected_index']
    c.require(0<=index<9 and ALPHAS[index]==(selection['old_selected_alpha'] if old_selection else selection['selected_alpha']),'SELECTED_ALPHA_CHANGED')
    X=family_matrix(pack['features'],name,artifact if guarded else None)
    return query_predictions(X,pack['anchor'],z['coefficients'][index],z['intercepts'][index])

def predict_pair(split,family,pack,artifact,selection):
    old=predict(split,family,pack,artifact,selection,guarded=False,old_selection=True)
    new=predict(split,family,pack,artifact,selection,guarded=True)
    diff=float(np.max(np.abs(old-new),initial=0.))
    c.require(diff<=QUERY_TOLERANCE,'RIDGE_TEST_PREDICTION_DIFFERENCE_CHECK_MAPPING_AND_IDENTITY')
    return old,new,{'status':'PASS','split':split,'family':family_name(family),
        'old_selected_alpha':selection['old_selected_alpha'],'guard_selected_alpha':selection['selected_alpha'],
        'max_query_difference':diff,'query_tolerance':QUERY_TOLERANCE,'new_Ridge_fits':0}
