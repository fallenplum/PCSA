"""FP64 masked-query ridge in a fixed linear-plus-RBF function space.

No validation or holdout data enter geometry or coefficient fitting. The sole
factorization is symmetric EIGH; dividing projected right-hand sides by
eigenvalue+alpha solves the regularized system without an explicit inverse.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

ALPHAS=(1e-4,1e-3,1e-2,.1,1.,10.,100.,1000.,10000.)
ETAS=(0.,.1,1.)
DISTANCE_ULPS=64
PSD_RELATIVE_TOLERANCE=1e-9
BACKWARD_ERROR_TOLERANCE=5e-12
SCHEMA='PCSA_CENTERED_MASKED_MIXED_KERNEL_V1'

def require(ok,why):
    if not ok:raise ValueError(why)

def numeric_policy():
    return {'dtype':'float64','distance_algorithm':'direct_difference_sum_of_squares',
        'negative_distance_tolerance':'64*float64_eps*max(1,max_abs_distance)',
        'PSD_relative_eigenvalue_tolerance':PSD_RELATIVE_TOLERANCE,
        'equation_normwise_backward_error_tolerance':BACKWARD_ERROR_TOLERANCE,
        'jitter':0.,'factorization':'symmetric_eigh_shared_across_nine_alphas',
        'PSD_roundoff_negative_eigenvalues':'verify_fixed_tolerance_then_set_to_zero',
        'query_prediction_tolerance':{'atol':1e-7,'rtol':1e-6},
        'validation_native_risk_absolute_tolerance':1e-8}

def _hash(a):
    a=np.ascontiguousarray(a)
    head=json.dumps({'shape':list(a.shape),'dtype':a.dtype.str},sort_keys=True).encode()
    return hashlib.sha256(head+b'\0'+a.tobytes()).hexdigest()

def _features(value):
    a=np.asarray(value)
    require(a.dtype==np.float64 and a.ndim==2 and min(a.shape)>0,'NONEMPTY_FINITE_FP64_FEATURE_MATRIX_REQUIRED')
    require(bool(np.isfinite(a).all()),'NONFINITE_FEATURE_INPUT')
    return a

def _distance_guard(d):
    require(np.asarray(d).dtype==np.float64 and bool(np.isfinite(d).all()),'NONFINITE_FP64_SQUARED_DISTANCE')
    tolerance=DISTANCE_ULPS*np.finfo(np.float64).eps*max(1.,float(np.abs(d).max(initial=0.)))
    require(float(d.min(initial=0.))>=-tolerance,'MATERIALLY_NEGATIVE_SQUARED_DISTANCE')
    negative=d<0
    result=d.copy();result[negative]=0.
    return result,{'negative_distance_roundoff_count':int(negative.sum()),'negative_distance_tolerance':tolerance}

def squared_distances(X,Y=None):
    """Direct differences avoid large-norm cancellation in the Gram identity."""
    X=_features(X);Y=X if Y is None else _features(Y)
    require(X.shape[1]==Y.shape[1],'FEATURE_DIMENSION_CHANGED')
    result=np.empty((len(X),len(Y)),np.float64)
    for start in range(0,len(X),16):
        diff=X[start:start+16,None,:]-Y[None,:,:]
        result[start:start+16]=np.einsum('ijk,ijk->ij',diff,diff,optimize=False)
    return _distance_guard(result)

def center_kernel(K):
    K=np.asarray(K)
    require(K.dtype==np.float64 and K.ndim==2 and K.shape[0]==K.shape[1] and len(K)>0,'SQUARE_FP64_KERNEL_REQUIRED')
    col=K.mean(0);row=K.mean(1);grand=float(K.mean())
    return K-row[:,None]-col[None,:]+grand,col,grand

def fit_geometry(X):
    X=_features(X)
    distances,roundoff=squared_distances(X)
    off=distances[np.triu_indices(len(X),1)]
    positive=off[off>0]
    KL=X@X.T
    require(bool(np.isfinite(KL).all()),'NONFINITE_LINEAR_KERNEL')
    KCL,_,_=center_kernel(KL);trace_l=float(np.trace(KCL))
    base={'schema':SCHEMA,'fit_role':'current_split_actual_train_prefix_features_only',
        'train_shape':list(X.shape),'actual_nonzero_columns':int(np.any(X!=0,axis=0).sum()),
        'actual_nonconstant_columns':int(np.any(X!=X[:1],axis=0).sum()),
        'train_features_sha256':_hash(X),'training_positive_offdiagonal_distances':int(len(positive)),
        'linear_centered_trace':trace_l,'uses_future_labels_or_validation_or_test':False,
        'numeric_policy':numeric_policy(),**roundoff}
    if not len(positive):
        return dict(base,status='DEGENERATE_FEATURE_GEOMETRY',reason='no_positive_training_pair_distance',
            ell2=None,s=None,rbf_centered_trace=None,allowed_etas=[0.])
    ell2=float(np.median(positive));KR=np.exp(-distances/(2*ell2))
    KCR,_,_=center_kernel(KR);trace_r=float(np.trace(KCR))
    if trace_l<=0 or trace_r<=0 or not np.isfinite(trace_l/trace_r):
        return dict(base,status='DEGENERATE_FEATURE_GEOMETRY',reason='nonpositive_or_degenerate_centered_trace',
            ell2=ell2,s=None,rbf_centered_trace=trace_r,allowed_etas=[0.])
    return dict(base,status='COMPLETE',reason=None,ell2=ell2,s=float(trace_l/trace_r),
        rbf_centered_trace=trace_r,allowed_etas=list(ETAS))

def kernel_matrix(X,Y,geometry,eta):
    X=_features(X);Y=_features(Y);eta=float(eta)
    require(eta in ETAS and eta in geometry['allowed_etas'],'UNREGISTERED_OR_DEGENERATE_ETA')
    require(X.shape[1]==Y.shape[1]==geometry['train_shape'][1],'KERNEL_FEATURE_DIMENSION_CHANGED')
    result=X@Y.T
    if eta:
        distances,_=squared_distances(X,Y)
        result=result+eta*geometry['s']*np.exp(-distances/(2*geometry['ell2']))
    require(result.dtype==np.float64 and bool(np.isfinite(result).all()),'NONFINITE_FP64_KERNEL')
    return result

def _spectrum(K):
    symmetric=(K+K.T)*.5
    values,vectors=np.linalg.eigh(symmetric)
    tolerance=PSD_RELATIVE_TOLERANCE*max(1.,float(np.abs(values).max(initial=0.)))
    require(float(values.min(initial=0.))>=-tolerance,'NUMERICALLY_INDEFINITE_CENTERED_KERNEL')
    info={'minimum_eigenvalue':float(values.min(initial=0.)),
        'maximum_eigenvalue':float(values.max(initial=0.)),
        'PSD_negative_eigenvalues_clamped':int((values<0).sum()),'PSD_absolute_tolerance':tolerance}
    return np.maximum(values,0.),vectors,info

def _targets(X,target,mask,anchor,query_indices):
    y=np.asarray(target);m=np.asarray(mask);anchor=np.asarray(anchor,dtype=np.float64)
    require(y.ndim==2 and y.shape==m.shape and y.shape[0]==len(X),'TARGET_SUPPORT_SHAPE_CHANGED')
    require(anchor.shape==(len(X),) and bool(np.isfinite(anchor).all()),'FINITE_OWN_ANCHOR_REQUIRED')
    require(bool(np.isin(m,(0,1)).all()),'BINARY_TARGET_MASK_REQUIRED')
    if query_indices is None:
        ix=np.rint(np.linspace(101.,5000.,128,dtype=np.float64)).astype(np.int64)-1
        require(y.shape[1]==5000,'DEFAULT_QUERY_TARGETS_REQUIRE_5000_COORDINATES')
    else:
        ix=np.asarray(query_indices)
        require(ix.ndim==1 and len(ix)>0 and np.issubdtype(ix.dtype,np.integer)
            and bool(((ix>=0)&(ix<y.shape[1])).all()) and len(np.unique(ix))==len(ix),'VALID_FIXED_QUERY_INDICES_REQUIRED')
        ix=ix.astype(np.int64)
    support=m[:,ix].astype(bool)
    selected=y[:,ix].astype(np.float64)
    require(bool(np.isfinite(selected[support]).all()),'NONFINITE_SUPPORTED_TRAIN_TARGET')
    residual=np.where(support,selected-anchor[:,None],0.)
    return residual,support,anchor,ix

def fit_grid(X,target,mask,anchor,*,query_indices=None,geometry=None,etas=ETAS,alphas=ALPHAS):
    X=_features(X);geometry=fit_geometry(X) if geometry is None else dict(geometry)
    require(geometry['schema']==SCHEMA and geometry['train_features_sha256']==_hash(X),'GEOMETRY_NOT_FITTED_TO_THESE_ACTUAL_TRAIN_FEATURES')
    requested=tuple(float(e) for e in etas);alphas=tuple(float(a) for a in alphas)
    require(requested and len(set(requested))==len(requested) and set(requested)<=set(ETAS),'REGISTERED_ETA_SUBSET_REQUIRED')
    require(alphas and len(set(alphas))==len(alphas) and set(alphas)<=set(ALPHAS),'REGISTERED_ALPHA_SUBSET_REQUIRED')
    etas=tuple(e for e in requested if e in geometry['allowed_etas'])
    if not etas:etas=(0.,)
    y,support,_,indices=_targets(X,target,mask,anchor,query_indices)
    n,Q=y.shape;candidate_pairs=[(e,a) for e in etas for a in alphas]
    dual=np.zeros((len(candidate_pairs),n,Q),np.float64)
    means=np.zeros(Q,np.float64)
    centers=np.zeros((len(etas),n,Q),np.float64)
    grands=np.zeros((len(etas),Q),np.float64)
    support_groups=defaultdict(list)
    for j in range(Q):support_groups[support[:,j].tobytes()].append(j)
    groups=[]
    for js in support_groups.values():
        ix=np.flatnonzero(support[:,js[0]])
        if len(ix):means[js]=y[np.ix_(ix,js)].mean(0)
        groups.append((np.asarray(js,np.int64),ix))
    diagnostics=[];ledger=[];total_decompositions=0;total_solves=0
    for ei,eta in enumerate(etas):
        K=kernel_matrix(X,X,geometry,eta)
        full_centered,_,_=center_kernel(K)
        full_values,full_vectors,full_info=_spectrum(full_centered)
        cache={tuple(range(n)):(full_values,full_vectors,full_info)}
        decompositions=1;solves=0;max_backward=0.;max_absolute=0.
        eta_records=[]
        for js,ix in groups:
            count=len(ix)
            rec={'eta':eta,'queries':js.tolist(),'source_cells':count,
                'support_sha256':hashlib.sha256(support[:,js[0]].tobytes()).hexdigest()}
            if count<2:
                eta_records.append(dict(rec,solver='NO_SOURCE_ZERO_RESIDUAL' if count==0 else 'ONE_SOURCE_INTERCEPT',factorizations=0))
                continue
            kq=K[np.ix_(ix,ix)];kc,col,grand=center_kernel(kq)
            centers[ei][np.ix_(ix,js)]=np.broadcast_to(col[:,None],(count,len(js)))
            grands[ei,js]=grand
            key=tuple(ix.tolist())
            if key in cache:values,vectors,info=cache[key];new_factor=0
            else:
                values,vectors,info=_spectrum(kc);cache[key]=(values,vectors,info)
                decompositions+=1;new_factor=1
            yc=y[np.ix_(ix,js)]-means[js]
            projected=vectors.T@yc
            max_b=0.;max_r=0.
            for ai,alpha in enumerate(alphas):
                weights=vectors@(projected/(values[:,None]+alpha))
                dual[ei*len(alphas)+ai][np.ix_(ix,js)]=weights
                residual=(kc+alpha*np.eye(count,dtype=np.float64))@weights-yc
                absolute=float(np.abs(residual).max(initial=0.))
                denominator=float(np.linalg.norm(kc+alpha*np.eye(count),ord=np.inf)*np.linalg.norm(weights,ord=np.inf)
                    +np.linalg.norm(yc,ord=np.inf))
                backward=absolute/max(denominator,np.finfo(np.float64).tiny)
                require(backward<=BACKWARD_ERROR_TOLERANCE,'KERNEL_EQUATION_BACKWARD_ERROR_EXCEEDS_FIXED_TOLERANCE')
                max_b=max(max_b,backward);max_r=max(max_r,absolute);solves+=len(js)
            max_backward=max(max_backward,max_b);max_absolute=max(max_absolute,max_r)
            eta_records.append(dict(rec,solver='CENTERED_FP64_EIGH_REGULARIZED_SOLVE',factorizations=new_factor,
                alpha_decomposition_reuses=len(alphas)-1,max_equation_absolute_residual=max_r,
                max_equation_normwise_backward_error=max_b,**info))
        for ai,alpha in enumerate(alphas):
            ledger.append({'eta':eta,'alpha':alpha,'candidate_index':ei*len(alphas)+ai,'status':'COMPLETE',
                'new_eigh_factorizations':decompositions if ai==0 else 0,
                'shared_eigh_factorizations':decompositions,'support_groups':len(groups),
                'query_equation_solves':sum(len(js) for js,ix in groups if len(ix)>=2),
                'source_zero_query_count':int((support.sum(0)==0).sum()),
                'source_singleton_query_count':int((support.sum(0)==1).sum()),
                'max_equation_absolute_residual_over_this_eta_grid':max_absolute,
                'max_equation_normwise_backward_error_over_this_eta_grid':max_backward,
                'jitter':0.,'neural_training':False})
        diagnostics.append({'eta':eta,'full_centered_kernel_PSD':full_info,'groups':eta_records,
            'actual_eigh_factorizations':decompositions,'query_equation_solves':solves,
            'alpha_decomposition_reuses':sum(len(alphas)-1 for js,ix in groups if len(ix)>=2)})
        total_decompositions+=decompositions;total_solves+=solves
    model={'schema':SCHEMA,'X_train':X.copy(),'support':support,'query_indices':indices,
        'duals':dual,'residual_means':means,'center_means':centers,'center_grands':grands,
        'etas':np.asarray(etas,np.float64),'alphas':np.asarray(alphas,np.float64),
        'geometry':geometry,'ledger':ledger,'diagnostics':diagnostics,
        'costs':{'candidate_combinations':len(candidate_pairs),'actual_eigh_factorizations':total_decompositions,
            'query_equation_solves':total_solves,'unique_target_support_groups':len(groups),
            'source_zero_query_count':int((support.sum(0)==0).sum()),
            'source_singleton_query_count':int((support.sum(0)==1).sum()),
            'new_neural_training':0,'inverse_matrices_computed':0}}
    require(bool(np.isfinite(dual).all()),'NONFINITE_KERNEL_COEFFICIENTS')
    return model

def predict(model,Xnew,anchor,eta,alpha):
    Xnew=_features(Xnew);X=_features(model['X_train'])
    require(model['schema']==SCHEMA and X.shape[1]==Xnew.shape[1],'KERNEL_MODEL_SCHEMA_OR_DIMENSION_CHANGED')
    anchor=np.asarray(anchor,dtype=np.float64)
    require(anchor.shape==(len(Xnew),) and bool(np.isfinite(anchor).all()),'FINITE_OWN_HOLDOUT_ANCHOR_REQUIRED')
    es=list(map(float,model['etas']));aa=list(map(float,model['alphas']))
    require(float(eta) in es and float(alpha) in aa,'UNFITTED_ETA_ALPHA_CANDIDATE')
    ei=es.index(float(eta));ci=ei*len(aa)+aa.index(float(alpha))
    K=kernel_matrix(Xnew,X,model['geometry'],float(eta))
    Q=model['support'].shape[1];out=np.broadcast_to(model['residual_means'],(len(Xnew),Q)).copy()
    grouped=defaultdict(list)
    for j in range(Q):grouped[model['support'][:,j].tobytes()].append(j)
    for js in grouped.values():
        ix=np.flatnonzero(model['support'][:,js[0]])
        if len(ix)<2:continue
        k=K[:,ix];col=model['center_means'][ei,ix,js[0]];grand=model['center_grands'][ei,js[0]]
        centered=k-k.mean(1)[:,None]-col[None,:]+grand
        out[:,js]+=centered@model['duals'][ci][np.ix_(ix,js)]
    out+=anchor[:,None]
    require(bool(np.isfinite(out).all()),'NONFINITE_KERNEL_QUERY_PREDICTION')
    return out

def predict_grid(model,Xnew,anchor):
    return {(float(e),float(a)):predict(model,Xnew,anchor,e,a) for e in model['etas'] for a in model['alphas']}

def save_model(path,model):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays={k:model[k] for k in ('X_train','support','query_indices','duals','residual_means','center_means','center_grands','etas','alphas')}
    meta={k:model[k] for k in ('schema','geometry','ledger','diagnostics','costs')}
    arrays['metadata_json']=np.asarray(json.dumps(meta,sort_keys=True,allow_nan=False))
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,**arrays)
    temporary.replace(path)

def load_model(path):
    with np.load(path,allow_pickle=False) as z:
        model={k:z[k].copy() for k in z.files if k!='metadata_json'}
        model.update(json.loads(str(z['metadata_json'])))
    require(model['schema']==SCHEMA and model['geometry']['train_features_sha256']==_hash(_features(model['X_train'])),'SAVED_KERNEL_TRAIN_IDENTITY_CHANGED')
    n=len(model['X_train']);Q=len(model['query_indices']);E=len(model['etas']);A=len(model['alphas'])
    require(model['support'].shape==(n,Q) and model['support'].dtype==np.bool_
        and model['duals'].shape==(E*A,n,Q) and model['center_means'].shape==(E,n,Q)
        and model['center_grands'].shape==(E,Q) and model['residual_means'].shape==(Q,), 'SAVED_KERNEL_STATE_SHAPE_CHANGED')
    for key in ('duals','center_means','center_grands','residual_means'):
        require(model[key].dtype==np.float64 and bool(np.isfinite(model[key]).all()),'SAVED_KERNEL_NONFINITE_OR_NONFP64')
    return model
