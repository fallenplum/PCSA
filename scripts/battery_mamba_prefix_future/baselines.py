"""Budget-matched frozen Ridge controls and conditional registered MATR grids.

Budget A omits planned metadata: RAW=A880 and S=S520. Budget B adds M2
on ISU or M3 on MATR. Shared S still retains coverage, so S is not SOH-only.
"""
from __future__ import annotations
import csv
import numpy as np
from . import common as c,data
from scripts.condition_generalization import metrics

ALPHAS=tuple(c.ALPHAS)
FAMILIES=('RAW','S')

def variant(budget,family):
    c.require(budget in ('A','B') and family in FAMILIES,'REGISTERED_INPUT_BUDGET_AND_FAMILY_REQUIRED')
    return ('A' if family=='RAW' else 'S')+('+M' if budget=='B' else '')

def columns(dimension,budget,family):
    variant(budget,family)
    c.require(dimension in (882,883),'EXPLICIT_ISU_M2_OR_MATR_M3_REQUIRED')
    base=np.arange(880 if family=='RAW' else 520,dtype=np.int64)
    return np.r_[base,np.arange(880,dimension,dtype=np.int64)] if budget=='B' else base

def guard_for(split):
    source='ISU_ILCC' if split in data.ISU_SPLITS else 'MATR'
    if source=='ISU_ILCC':private=c.REPAIR_PRIVATE/'guards'/(split+'.json');public=c.REPAIR_PUBLIC/'guards'/(split+'.json')
    else:private=c.KERNEL_PRIVATE/'guards'/('MATR_'+split+'.json');public=c.KERNEL_PUBLIC/'guards'/('MATR_'+split+'.json')
    c.require(c.sha(private)==c.sha(public),'FROZEN_GUARD_PRIVATE_PUBLIC_MISMATCH')
    art=c.read(private);ix=np.asarray(art['j0_indices'],dtype=np.int64)
    c.require(art['split']==split and np.array_equal(ix,np.unique(ix)),'GUARD_SPLIT_OR_COLUMN_ORDER_CHANGED')
    return art,private

def matrix(full,budget,family,artifact,*,guarded=True):
    a=np.asarray(full)
    c.require(a.dtype==np.float64 and a.ndim==2 and a.shape[1] in (882,883) and bool(np.isfinite(a).all()),'FROZEN_FULL_FP64_FEATURES_REQUIRED')
    ix=np.asarray(artifact['j0_indices'],dtype=np.int64)
    c.require(bool(((ix>=0)&(ix<a.shape[1])).all()),'OUT_OF_SCHEMA_GUARD_COLUMN')
    out=a.copy()
    if guarded:out[:,ix]=0.
    return out[:,columns(a.shape[1],budget,family)]

def _summary(q,pack):
    return metrics.score(metrics.dense_from_queries(q),pack['target_encoded'],pack['target_mask'],pack['ids'],pack['sources'],pack['split_groups'])[0]

def _flat(summary):
    return {w:{k:v for k,v in r.items() if not isinstance(v,(dict,list,tuple))} for w,r in summary.items()}

def _choice(rows):
    c.require(len(rows)==9,'ORIGINAL_NINE_ALPHAS_REQUIRED')
    best=0
    for i in range(1,len(rows)):
        a,b=rows[i]['validation']['full']['mae'],rows[best]['validation']['full']['mae']
        if a<b-1e-12 or abs(a-b)<=1e-12 and rows[i]['alpha']>rows[best]['alpha']:best=i
    return best

def _load_isu(split,budget,family):
    name=variant(budget,family);directory=c.COND_PRIVATE/'ridge'/split
    receipt=c.read(directory/'receipt.json')
    for item in receipt['files']:c.authenticated(c.COND_PRIVATE,item)
    row=next(r for r in receipt['grids'] if r['variant']==name)
    path=directory/(name.replace('+','_')+'.npz');c.require(c.sha(path)==row['coefficient_sha256'],'FROZEN_RIDGE_COEFFICIENT_CHANGED')
    z=c.load_npz(path);dim=len(columns(882,budget,family))
    c.require(z['coefficients'].shape==(9,128,dim) and z['intercepts'].shape==(9,128),'FROZEN_RIDGE_BUDGET_DIMENSION_MISMATCH')
    c.require(bool(np.isfinite(z['coefficients']).all() and np.isfinite(z['intercepts']).all()),'NONFINITE_FROZEN_RIDGE_COEFFICIENTS')
    c.require(np.array_equal(z['alpha_grid'],np.asarray(ALPHAS)) and np.array_equal(z['query_cycles'],c.query_cycles()),'FROZEN_RIDGE_ALPHA_QUERY_GRID_CHANGED')
    c.require(int(z['selected_index'])==row['selected_index'] and row['selected_alpha']==ALPHAS[row['selected_index']],'FROZEN_RIDGE_SELECTED_ALPHA_CHANGED')
    no=z['source_support']==0
    c.require(not z['coefficients'][:,no].any() and not z['intercepts'][:,no].any(),'NO_SOURCE_QUERY_RULE_CHANGED')
    return z,row,path

def _queries(X,anchor,coef,inter):return X@coef.T+inter[None,:]+np.asarray(anchor,np.float64)[:,None]

def ridge_revalidation(split,budget):
    """Replay all existing nine coefficients on source train/val; zero fits."""
    c.require(split in data.ISU_SPLITS,'ISU_REPLAY_ONLY_USE_MATR_REGISTERED_ENTRYPOINT')
    a,b=data.load_pack(split,'train'),data.load_pack(split,'val')
    fa,fb=data.load_features(split,'train'),data.load_features(split,'val')
    for p,f in ((a,fa),(b,fb)):
        for k in ('ids','anchor','sources','split_groups'):c.require(np.array_equal(p[k],f[k]),'PREFIX_FEATURE_SUPPORT_CHANGED_'+k)
    artifact,guard_path=guard_for(split);families=[]
    for family in FAMILIES:
        z,old,path=_load_isu(split,budget,family)
        ta,tb=matrix(fa['features'],budget,family,artifact,guarded=False),matrix(fa['features'],budget,family,artifact)
        va,vb=matrix(fb['features'],budget,family,artifact,guarded=False),matrix(fb['features'],budget,family,artifact)
        c.require(np.array_equal(ta,tb),'TRAIN_ZERO_GUARD_CHANGED_BASELINE_TRAIN')
        mapped=np.flatnonzero(np.isin(columns(fa['features'].shape[1],budget,family),artifact['j0_indices']))
        coefmax=[float(np.max(np.abs(z['coefficients'][ai,:,mapped]),initial=0.)) for ai in range(9)]
        c.require(not any(coefmax),'NONZERO_RIDGE_COEFFICIENT_ON_TRAIN_ZERO_COLUMN')
        risk=[];diff=[];traindiff=[]
        for ai,alpha in enumerate(ALPHAS):
            oldq=_queries(va,b['anchor'],z['coefficients'][ai],z['intercepts'][ai]);newq=_queries(vb,b['anchor'],z['coefficients'][ai],z['intercepts'][ai])
            oldrisk,newrisk=_summary(oldq,b),_summary(newq,b)
            md=float(np.max(np.abs(oldq-newq),initial=0.));rd=abs(oldrisk['full']['mae']-newrisk['full']['mae'])
            c.require(md<=1e-10 and rd<=1e-12,'RIDGE_GUARD_NUMERICAL_REPLAY_CHANGED')
            oq=_queries(ta,a['anchor'],z['coefficients'][ai],z['intercepts'][ai]);nq=_queries(tb,a['anchor'],z['coefficients'][ai],z['intercepts'][ai])
            traindiff.append(float(np.max(np.abs(oq-nq),initial=0.)));diff.append(md)
            risk.append({'alpha':alpha,'validation':_flat(newrisk),'guard_minus_old_full_MAE':newrisk['full']['mae']-oldrisk['full']['mae']})
        selected=_choice(risk);c.require(selected==int(z['selected_index']),'EXISTING_RIDGE_VALIDATION_SELECTION_CHANGED')
        current=_summary(_queries(vb,b['anchor'],z['coefficients'][selected],z['intercepts'][selected]),b)
        metrics.assert_same(current,old['validation'])
        model='Ridge_'+family+'_'+budget
        r={'status':'COMPLETE','source':'ISU_ILCC','split':split,'budget':budget,'family':family,'model':model,
            'old_variant':variant(budget,family),'feature_dimension':ta.shape[1],'mapped_guard_columns':mapped.tolist(),
            'guard_sha256':c.sha(guard_path),'coefficient_sha256':c.sha(path),'old_selected_index':int(z['selected_index']),
            'selected_index':selected,'selected_alpha':ALPHAS[selected],'selection_action':'REUSE_ALL_OLD_COEFFICIENTS_AND_CHOICE',
            'max_guard_coefficient_by_alpha':coefmax,'max_train_query_difference_by_alpha':traindiff,
            'max_val_query_difference_by_alpha':diff,'alpha_grid':risk,'validation':_flat(current),
            'new_fits':0,'new_alpha_candidates':0,'test_numeric_targets_decoded':False}
        c.public_guard(r);c.write(c.PRIVATE/'baselines'/split/(model+'_receipt.json'),r);families.append(r)
    result={'status':'COMPLETE','split':split,'budget':budget,'families':families,'new_fits':0}
    c.write(c.PUBLIC/'baselines'/(split+'_'+budget+'_REPLAY.json'),result);return result

def historical_baselines():
    """Read already published aggregates only; no current test arrays or scoring."""
    p=c.COND_PUBLIC/'TEST_OVERALL.csv'
    with p.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    out={}
    for budget in ('A','B'):
        for family in FAMILIES:
            original='Ridge-'+variant(budget,family)
            selected=[r for r in rows if r['scope']=='G' and r['model']==original and r['seed']=='mean' and r['population']=='all']
            c.require({r['window'] for r in selected}=={'full','near','mid','far'},'HISTORICAL_G_BASELINE_AGGREGATES_MISSING')
            out['Ridge_'+family+'_'+budget]={r['window']:{k:float(r[k]) for k in ('mae','rmse','bias')} for r in selected}
    with (c.KERNEL_PUBLIC/'MAIN_RESULTS.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    out['KRR_RAW_B']={r['window']:{k:float(r[k]) for k in ('mae','rmse','bias')} for r in rows
        if r['source']=='ISU_ILCC' and r['split']=='mean' and r['model']=='K-FULL' and r['population']=='all'}
    result={'status':'HISTORICAL_ALREADY_EXPOSED_AGGREGATES','models':out,
        'primary_same_budget_baselines':{'A':'Ridge_RAW_A','B':'Ridge_RAW_B'},'new_test_scoring_performed':False,
        'condition_csv_sha256':c.sha(p),'kernel_csv_sha256':c.sha(c.KERNEL_PUBLIC/'MAIN_RESULTS.csv')}
    c.public_guard(result);c.write(c.PUBLIC/'HISTORICAL_BASELINES.json',result);return result

def _archive(path,q,pack,identity):
    side=path.with_suffix('.identity.json')
    if path.exists():
        saved=c.read(side);c.require(saved['identity']==identity and saved['sha256']==c.sha(path),'BASELINE_PREDICTION_CACHE_CHANGED')
    else:
        c.save_npz(path,queries=q,prediction=metrics.dense_from_queries(q),
            **{k:pack[k] for k in (*data.TARGET_KEYS,'ids','sources','split_groups','anchor')},query_cycles=c.query_cycles(),query_indices=c.query_indices(),target_support=np.asarray('V1.1'))
        c.write(side,{'identity':identity,'sha256':c.sha(path)})
    return c.sha(path)

def baseline_test_spec(split,budget,family='RAW'):
    """A newly named frozen pipeline archive, gated by that phase's selection seal."""
    data.selection_seal(split);variant(budget,family)
    if split in data.MATR_SPLITS:return matr_baseline_test_spec(split,budget,family)
    model='Ridge_'+family+'_'+budget;rp=c.PRIVATE/'baselines'/split/(model+'_receipt.json')
    receipt=c.read(rp);pack=data.load_pack(split,'test');features=data.load_features(split,'test')
    for k in ('ids','anchor','sources','split_groups'):c.require(np.array_equal(pack[k],features[k]),'BASELINE_TEST_SUPPORT_CHANGED_'+k)
    artifact,gp=guard_for(split);z,_,cp=_load_isu(split,budget,family)
    c.require(receipt['coefficient_sha256']==c.sha(cp) and receipt['guard_sha256']==c.sha(gp),'BASELINE_SELECTED_PIPELINE_CHANGED')
    ai=receipt['selected_index'];q=_queries(matrix(features['features'],budget,family,artifact),pack['anchor'],z['coefficients'][ai],z['intercepts'][ai])
    seal,_=data.selection_seal(split);path=c.PRIVATE/'baseline_predictions'/split/(model+'.npz')
    identity={'lock_sha256':c.sha(c.LOCK),'phase_selection_sha256':c.sha(seal),'model':model,
        'coefficient_sha256':c.sha(cp),'selected_index':ai,'guard_sha256':c.sha(gp)}
    h=_archive(path,q,pack,identity)
    return {'source':'ISU_ILCC','split':split,'model':model,'seed':None,'budget':budget,'path':str(path),
        'sha256':h,'status':'COMPLETE','target_support':'V1.1','reused':True,'selected_alpha':ALPHAS[ai]}

def kernel_test_spec(split):
    """Previously exposed same-budget B nonlinear control; never a no-M control."""
    c.require(split in data.ISU_SPLITS,'ONLY_EXISTING_ISU_KERNEL_CONTROL')
    data.selection_seal(split)
    allspecs=c.read(c.KERNEL_PRIVATE/'TEST_ARCHIVE_MANIFEST.json')
    prior=next(s for s in allspecs if s['source']=='ISU_ILCC' and s['split']==split and s['model']=='K-FULL')
    c.require(c.sha(prior['path'])==prior['sha256'],'PRIOR_SELECTED_KERNEL_PREDICTION_CHANGED')
    return {**prior,'model':'KRR_RAW_B','budget':'B','reused':True,'seed':None}

def _matr_ridge_path(split,budget,family):return c.PRIVATE/'baselines'/split/('Ridge_'+family+'_'+budget+'.npz')

def prepare_matr_ridge(split,budget,*,registration_path=None):
    """Only P3-A needs new nine-alpha fits; P3-B reuses existing eta=0 kernels.

    A new A fit requires a separate frozen source-only baseline registration at
    MATR_BASELINE_FIT_LOCK.json. No future test labels are opened here.
    """
    c.require(split in data.MATR_SPLITS and budget in ('A','B'),'REGISTERED_MATR_BUDGET_REQUIRED')
    a,b=data.load_pack(split,'train'),data.load_pack(split,'val')
    fa,fb=data.load_features(split,'train'),data.load_features(split,'val');artifact,gp=guard_for(split)
    families=[]
    for family in FAMILIES:
        model='Ridge_'+family+'_'+budget;directory=c.PRIVATE/'baselines'/split;rp=directory/(model+'_receipt.json')
        if rp.exists():
            r=c.read(rp);c.require(r.get('lock_sha256')==c.sha(c.LOCK),'MATR_BASELINE_LOCK_CHANGED');families.append(r);continue
        X=matrix(fa['features'],budget,family,artifact);V=matrix(fb['features'],budget,family,artifact)
        if budget=='A':
            regpath=registration_path or c.PUBLIC/'MATR_BASELINE_FIT_LOCK.json';reg=c.read(regpath)
            c.require(reg.get('status')=='FROZEN' and reg.get('lock_sha256')==c.sha(c.LOCK)
                and any(u.get('split')==split and u.get('budget')=='A' and u.get('family')==family for u in reg.get('units',[])),
                'MATR_NO_META_NINE_ALPHA_FIT_MUST_BE_REGISTERED')
            from scripts.condition_generalization.ridge import fit_grid
            co,inter,support,solver=fit_grid(X,a['target_encoded'],a['target_mask'],a['anchor'].astype(np.float64))
            q=[_queries(V,b['anchor'],co[i],inter[i]) for i in range(9)]
            risks=[{'alpha':alpha,'validation':_flat(_summary(qq,b))} for alpha,qq in zip(ALPHAS,q)];best=_choice(risks)
            fp=_matr_ridge_path(split,budget,family)
            c.save_npz(fp,coefficients=co,intercepts=inter,source_support=support,alpha_grid=np.asarray(ALPHAS),
                selected_index=np.asarray(best),query_cycles=c.query_cycles())
            cost={'new_fits':1,'new_alpha_candidates':0,'alpha_candidates':9,'solver_groups':solver,
                'registration_sha256':c.sha(regpath),'coefficient_sha256':c.sha(fp)}
        else:
            from scripts.regularized_nonlinear_matr.kernel import load_model,predict
            info='FULL' if family=='RAW' else 'SM';prior=c.read(c.KERNEL_PRIVATE/'fits'/('MATR__'+split+'__'+info)/'receipt.json')
            fp=c.KERNEL_PRIVATE/'fits'/prior['unit_id']/'kernel_model.npz';c.require(c.sha(fp)==prior['model_sha256'],'PRIOR_MATR_KERNEL_COEFFICIENT_CHANGED')
            net=load_model(fp);q=[predict(net,V,b['anchor'],0.,alpha) for alpha in ALPHAS]
            risks=[{'alpha':alpha,'validation':_flat(_summary(qq,b))} for alpha,qq in zip(ALPHAS,q)];best=_choice(risks)
            c.require(ALPHAS[best]==prior['L']['alpha'],'PRIOR_MATR_LINEAR_SELECTION_CHANGED')
            cost={'new_fits':0,'new_alpha_candidates':0,'alpha_candidates':9,'coefficient_sha256':c.sha(fp),
                'prior_kernel_relative_path':fp.relative_to(c.KERNEL_PRIVATE).as_posix()}
        r={'status':'COMPLETE','source':'MATR','split':split,'budget':budget,'family':family,'model':model,
            'lock_sha256':c.sha(c.LOCK),'feature_dimension':X.shape[1],'guard_sha256':c.sha(gp),
            'selected_index':best,'selected_alpha':ALPHAS[best],'validation':risks[best]['validation'],'alpha_grid':risks,
            'test_numeric_targets_decoded':False,**cost}
        c.write(rp,r);families.append(r)
    result={'status':'COMPLETE','source':'MATR','split':split,'budget':budget,'families':families,
        'new_fits':sum(r['new_fits'] for r in families)}
    c.public_guard(result);c.write(c.PUBLIC/'baselines'/(split+'_'+budget+'_REPLAY.json'),result);return result

def matr_baseline_test_spec(split,budget,family='RAW'):
    seal,_=data.selection_seal(split);pack=data.load_pack(split,'test');features=data.load_features(split,'test')
    model='Ridge_'+family+'_'+budget;r=c.read(c.PRIVATE/'baselines'/split/(model+'_receipt.json'))
    c.require(r['lock_sha256']==c.sha(c.LOCK),'MATR_BASELINE_SELECTED_LOCK_CHANGED')
    artifact,gp=guard_for(split);X=matrix(features['features'],budget,family,artifact)
    if budget=='A':
        cp=_matr_ridge_path(split,budget,family);c.require(c.sha(cp)==r['coefficient_sha256'],'MATR_LINEAR_COEFFICIENT_CHANGED')
        z=c.load_npz(cp);i=r['selected_index'];q=_queries(X,pack['anchor'],z['coefficients'][i],z['intercepts'][i])
    else:
        from scripts.regularized_nonlinear_matr.kernel import load_model,predict
        cp=c.KERNEL_PRIVATE/r['prior_kernel_relative_path'];c.require(c.sha(cp)==r['coefficient_sha256'],'MATR_LINEAR_KERNEL_CHANGED')
        q=predict(load_model(cp),X,pack['anchor'],0.,r['selected_alpha'])
    path=c.PRIVATE/'baseline_predictions'/split/(model+'.npz')
    identity={'lock_sha256':c.sha(c.LOCK),'phase_selection_sha256':c.sha(seal),'coefficient_sha256':c.sha(cp),
        'selected_alpha':r['selected_alpha'],'guard_sha256':c.sha(gp),'model':model}
    h=_archive(path,q,pack,identity)
    return {'source':'MATR','split':split,'model':model,'seed':None,'budget':budget,'path':str(path),
        'sha256':h,'target_support':'V1.1','status':'COMPLETE','reused':budget=='B','selected_alpha':r['selected_alpha']}
