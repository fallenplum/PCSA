"""Source-only numerical acceptance of eta=0 against all saved Ridge alphas."""
from __future__ import annotations
import time
import numpy as np
from threadpoolctl import threadpool_limits
from . import common as c,data,kernel
from scripts.condition_generalization import metrics

def select(rows):
    """One whole-trajectory choice; fixed tie: smaller eta, then larger alpha."""
    c.require(bool(rows),'NO_KERNEL_VALIDATION_CANDIDATES')
    best=rows[0]
    for row in rows[1:]:
        if row['mae']<best['mae']-1e-12 or (abs(row['mae']-best['mae'])<=1e-12
                and (row.get('eta',0.),-row['alpha'])<(best.get('eta',0.),-best['alpha'])):
            best=row
    return best

def _summary(q,pack):
    return metrics.score(metrics.dense_from_queries(q),pack['target_encoded'],pack['target_mask'],
        pack['ids'],pack['sources'],pack['split_groups'])[0]

def _comparison(a,b):
    absdiff=np.abs(a-b)
    return {'shape':list(a.shape),'max_absolute_difference':float(absdiff.max(initial=0.)),
        'atol':1e-7,'rtol':1e-6,'allclose':bool(np.allclose(a,b,atol=1e-7,rtol=1e-6)),
        'maximum_tolerance_normalized_difference':float(np.max(absdiff/(1e-7+1e-6*np.abs(b)),initial=0.))}

def run():
    c.require((c.REPORT/'LITERATURE_POSITIONING.md').exists(),'SHORT_POSITIONING_TABLE_REQUIRED_BEFORE_ANY_SOURCE_SOLVE')
    data.validate_isu()
    units=[]
    for split in ('G1','G2'):
        train=data.load_pack('ISU_ILCC',split,'train');val=data.load_pack('ISU_ILCC',split,'val')
        art=data.guard_for('ISU_ILCC',split)
        for info in ('SM','FULL'):
            saved,old,path=data.old_ridge(split,info)
            X=data.matrix(train,info,art);V=data.matrix(val,info,art)
            directory=c.PRIVATE/'linear_equivalence'/(split+'__'+info)
            receipt_path=directory/'receipt.json'
            identity={'source':'ISU_ILCC','split':split,'information':info,
                'kernel_code_sha256':c.sha(c.ROOT/'scripts/regularized_nonlinear_matr/kernel.py'),
                'equivalence_code_sha256':c.sha(c.ROOT/'scripts/regularized_nonlinear_matr/equivalence.py'),
                'old_coefficient_sha256':c.sha(path),'guard_sha256':c.sha(c.PRIVATE/'guards'/('ISU_ILCC_'+split+'.json')),
                'train_input_sha256':kernel._hash(X),'validation_input_sha256':kernel._hash(V)}
            if receipt_path.exists():
                cached=c.read(receipt_path);c.require(cached['identity']==identity,'SOURCE_EQUIVALENCE_CACHE_IDENTITY_CHANGED')
                for item in cached['artifacts'].values():c.authenticated(c.PRIVATE,item)
                units.append(cached);continue
            start=time.perf_counter()
            geometry=kernel.fit_geometry(X)
            with threadpool_limits(limits=1):
                model=kernel.fit_grid(X,train['target_encoded'],train['target_mask'],train['anchor'],geometry=geometry,etas=(0.,))
                new_train=kernel.predict_grid(model,X,train['anchor'])
                new_val=kernel.predict_grid(model,V,val['anchor'])
            old_train=[];old_val=[];checks=[];new_risks=[];old_risks=[]
            for ai,alpha in enumerate(kernel.ALPHAS):
                tq=data.old_queries(split,info,train,ai,art);vq=data.old_queries(split,info,val,ai,art)
                tc=_comparison(new_train[(0.,alpha)],tq);vc=_comparison(new_val[(0.,alpha)],vq)
                c.require(tc['allclose'] and vc['allclose'],'LINEAR_KERNEL_QUERY_EQUIVALENCE_FAILED')
                ns=_summary(new_val[(0.,alpha)],val);os=_summary(vq,val)
                riskdiff=ns['full']['mae']-os['full']['mae']
                c.require(abs(riskdiff)<=1e-8,'LINEAR_KERNEL_NATIVE_RISK_EQUIVALENCE_FAILED')
                checks.append({'eta':0.,'alpha':alpha,'train':tc,'validation':vc,
                    'kernel_validation_full_native_mae':ns['full']['mae'],
                    'old_validation_full_native_mae':os['full']['mae'],
                    'validation_native_risk_difference':riskdiff,'risk_absolute_tolerance':1e-8})
                new_risks.append({'eta':0.,'alpha':alpha,'mae':ns['full']['mae'],'candidate_index':ai})
                old_risks.append({'eta':0.,'alpha':alpha,'mae':os['full']['mae'],'candidate_index':ai})
                old_train.append(tq);old_val.append(vq)
            new_best=select(new_risks);old_best=select(old_risks)
            c.require(new_best['candidate_index']==old_best['candidate_index']==int(saved['selected_index']),
                'LINEAR_KERNEL_ORIGINAL_GLOBAL_ALPHA_SELECTION_CHANGED')
            c.require(abs(old_best['mae']-old['validation']['full']['mae'])<=1e-12,'SAVED_RIDGE_SOURCE_VALIDATION_REPLAY_CHANGED')
            kernel.save_model(directory/'linear_kernel_model.npz',model)
            c.save_npz(directory/'queries.npz',old_train_queries=np.stack(old_train),old_val_queries=np.stack(old_val),
                kernel_train_queries=np.stack([new_train[(0.,a)] for a in kernel.ALPHAS]),
                kernel_val_queries=np.stack([new_val[(0.,a)] for a in kernel.ALPHAS]),
                alpha_grid=np.asarray(kernel.ALPHAS),query_indices=c.query_indices())
            receipt={'status':'PASS','identity':identity,'source':'ISU_ILCC','split':split,'information':info,
                'feature_dimension':X.shape[1],'alpha_candidates_checked':9,'selected_index':new_best['candidate_index'],
                'selected_alpha':new_best['alpha'],'old_selected_alpha':old_best['alpha'],
                'original_coefficients_are_used_for_formal_linear_selector':True,
                'all_nine_train_queries_within_tolerance':True,'all_nine_validation_queries_within_tolerance':True,
                'all_nine_validation_risks_within_tolerance':True,'selection_unchanged':True,
                'max_train_query_difference':max(x['train']['max_absolute_difference'] for x in checks),
                'max_validation_query_difference':max(x['validation']['max_absolute_difference'] for x in checks),
                'max_validation_native_risk_difference':max(abs(x['validation_native_risk_difference']) for x in checks),
                'checks':checks,'geometry':geometry,'costs':model['costs'],
                'max_equation_normwise_backward_error':max(x['max_equation_normwise_backward_error_over_this_eta_grid'] for x in model['ledger']),
                'test_values_or_labels_read':False,'neural_training':0,'elapsed_seconds':time.perf_counter()-start,
                'artifacts':{'model':c.item(directory/'linear_kernel_model.npz'),
                    'queries':c.item(directory/'queries.npz')}}
            c.public_guard(receipt);c.write(receipt_path,receipt);units.append(receipt)
            print('LINEAR_EQUIVALENCE',split,info,'PASS','alpha',new_best['alpha'],flush=True)
    result={'status':'PASS','units':units,'grid_units':4,'alpha_combinations_checked':36,
        'all_old_alpha_selections_unchanged':True,
        'actual_eigh_factorizations_for_numerical_acceptance':sum(u['costs']['actual_eigh_factorizations'] for u in units),
        'query_equation_solves_for_numerical_acceptance':sum(u['costs']['query_equation_solves'] for u in units),
        'neural_training':0,'test_values_or_labels_read':False,'formal_ISU_eta0_will_reuse_original_coefficients':True}
    c.public_guard(result);c.write(c.PUBLIC/'LINEAR_EQUIVALENCE.json',result)
    return result
