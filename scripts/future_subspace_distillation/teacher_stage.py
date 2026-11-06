"""Exactly eight registered source-train fits, each exactly 100 EM updates."""
import csv,json,time
import numpy as np
from . import common as c
from .teacher import MaskedFactorTeacher,pilot_mask,information_summary

def csv_write(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def quantiles(values,prefix):
    a=np.asarray(values,dtype=np.float64).ravel()
    return {prefix+'_'+k:float(v) for k,v in zip(('min','p05','p25','p50','p75','p95','max'),np.quantile(a,[0,.05,.25,.5,.75,.95,1]))} if len(a) else {}

def completion(teacher,y,visible,hidden):
    post=teacher.posterior(y,visible);estimate=teacher.reconstruct(post['code'])
    eligible=hidden&teacher.eligible[None]
    baseline=np.broadcast_to(teacher.mean,y.shape)
    rows=[]
    for name,pred,m in [('teacher',estimate,eligible),('training_mean',baseline,eligible)]:
        d=(pred-y)[m]
        rows.append(dict(comparator=name,points=int(m.sum()),MSE=float(np.square(d).mean()) if len(d) else None,
            MAE=float(np.abs(d).mean()) if len(d) else None,diagnostic='curve_completion_not_prefix_prediction'))
    interp=np.zeros_like(y);imask=np.zeros_like(hidden)
    for i in range(len(y)):
        obs=np.flatnonzero(visible[i]);requested=np.flatnonzero(eligible[i])
        if len(obs)<2:continue
        requested=requested[(requested>obs[0])&(requested<obs[-1])]
        interp[i,requested]=np.interp(c.QUERY[requested],c.QUERY[obs],y[i,obs]);imask[i,requested]=True
    for name,pred in [('within_support_linear_interpolation',interp),('teacher_on_interpolation_support',estimate),('mean_on_interpolation_support',baseline)]:
        d=(pred-y)[imask]
        rows.append(dict(comparator=name,points=int(imask.sum()),MSE=float(np.square(d).mean()) if len(d) else None,
            MAE=float(np.abs(d).mean()) if len(d) else None,diagnostic='curve_completion_not_prefix_prediction'))
    return rows

def run():
    c.PRIVATE.mkdir(parents=True,exist_ok=True)
    lockpath=c.REPORT/'TEACHER_FIT_LOCK.json'
    code={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/future_subspace_distillation').glob('*.py') if p.name in ('common.py','teacher.py','teacher_stage.py')}
    lock=dict(status='FROZEN_BEFORE_TEACHER_FITS',specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),
        code_sha256=code,data_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        units=c.read(c.SPEC)['teacher_units'],statistical_fits=8,em_passes_per_fit=100,maximum_em_passes=800,
        rank=8,noise_floor=1e-4,ridge=1e-8,seed=20261106,student_target_forward_calls=0)
    if lockpath.exists():assert c.read(lockpath)==lock
    else:c.write(lockpath,lock)
    manifest={};support_rows=[];completion_rows=[];spectral_rows=[];ledger=[]
    for fold in c.FOLDS:
        ids,domains,y,mask=c.load_teacher_labels(fold)
        folder=c.PRIVATE/'teachers'/fold;folder.mkdir(parents=True,exist_ok=True)
        visible,hidden=pilot_mask(ids,mask,c.QUERY)
        for phase,fitmask in [('pilot_visible80',visible),('final_all_source_train',mask)]:
            name=fold+'_teacher_'+phase;receiptpath=folder/(phase+'_receipt.json')
            path=folder/(phase+'.npz');started=time.perf_counter()
            if receiptpath.exists():
                receipt=c.read(receiptpath)
                assert c.sha(path)==receipt['teacher_sha256'] and receipt['fit_lock_sha256']==c.sha(lockpath)
                teacher=MaskedFactorTeacher.load(path)
            else:
                journal=folder/(phase+'_em_history.json')
                assert not journal.exists(),'INCOMPLETE_TEACHER_FIT_REQUIRES_SAME_EM_STATE_RECOVERY'
                history=[]
                def progress(row):
                    history.append(row);c.write(journal,history)
                teacher=MaskedFactorTeacher().fit(y,fitmask,100,callback=progress)
                teacher.save(path)
                receipt=dict(status='COMPLETE',fold=fold,phase=phase,unit=name,fit_lock_sha256=c.sha(lockpath),
                    teacher_sha256=c.sha(path),em_history_sha256=c.sha(journal),iterations=100,
                    neural_optimizer_updates=0,observed_query_points=int(fitmask.sum()),source_train_batteries=len(ids),
                    noise_variance=teacher.noise,seconds=time.perf_counter()-started,
                    rank=8,ineligible_queries=int((~teacher.eligible).sum()),fitted_source_domains=sorted(set(map(str,domains))),
                    target_batteries_used=0,source_validation_batteries_used=0)
                c.write(receiptpath,receipt)
            ledger.append(receipt)
            manifest[name]=dict(teacher_sha256=receipt['teacher_sha256'],receipt_sha256=c.sha(receiptpath),
                em_history_sha256=receipt['em_history_sha256'],iterations=100,phase=phase,fold=fold)
            if phase=='pilot_visible80':
                completion_rows.extend(dict(fold=fold,role='source_train_pilot',**r) for r in completion(teacher,y,visible,hidden))
                continue
            post=teacher.posterior(y,mask)
            product=folder/'training_products.npz'
            if not product.exists():c.save_npz(product,ids=ids,**post)
            with np.load(product,allow_pickle=False) as a:
                assert np.array_equal(a['ids'],ids)
                for key in post:np.testing.assert_array_equal(a[key],post[key])
            eig,trace,rank,anis=information_summary(post)
            active=post['support']>0
            if not mask.any() or not np.any(teacher.basis) or not np.any(post['information']):
                exception='NO_USABLE_TEACHER_SUPERVISION'
            elif np.all(anis[active]<1e-6):exception='SUB_NOT_INDEPENDENT_CONTRAST'
            else:exception=None
            # Never silently spend a degenerate contrast budget; caller must honour this registered exception.
            manifest[fold]=dict(final_teacher_sha256=c.sha(path),training_products_sha256=c.sha(product),
                product_relative_path=product.relative_to(c.ROOT).as_posix(),teacher_relative_path=path.relative_to(c.ROOT).as_posix(),
                source_train_batteries=len(ids),supervised_batteries=int(active.sum()),exception=exception)
            reconstruction=teacher.reconstruct(post['code']);err=(reconstruction-y)[mask&teacher.eligible[None]]
            support_rows.append(dict(fold=fold,batteries=len(ids),no_teacher_batteries=int((~active).sum()),no_teacher_fraction=float((~active).mean()),
                noise_variance=teacher.noise,train_reconstruction_MSE=float(np.square(err).mean()) if len(err) else None,
                train_reconstruction_MAE=float(np.abs(err).mean()) if len(err) else None,
                **quantiles(post['support'],'observed_queries'),**quantiles(trace,'C_trace'),**quantiles(rank,'C_effective_rank'),
                **quantiles(anis,'C_isotropic_relative_distance'),**quantiles(eig,'C_eigenvalue'),exception=exception))
            cov=np.cov(post['code'],rowvar=False,bias=True) if len(ids)>1 else np.zeros((8,8))
            for j,v in enumerate(np.linalg.eigvalsh(cov)[::-1]):spectral_rows.append(dict(fold=fold,component=j,code_covariance_eigenvalue=float(v),basis_singular_value=float(teacher.singular_values[j])))
            # Aggregate by observed-query count, not battery identity; no support enters the student.
            for count in sorted(set(post['support'])):
                ix=post['support']==count
                spectral_rows.append(dict(fold=fold,observed_queries=int(count),batteries=int(ix.sum()),C_trace_mean=float(trace[ix].mean()),
                    C_anisotropy_mean=float(anis[ix].mean()),C_effective_rank_mean=float(rank[ix].mean())))
    assert len(ledger)==8 and sum(r['iterations'] for r in ledger)==800
    csv_write('TEACHER_SUPPORT_SPECTRUM',support_rows)
    csv_write('TEACHER_CODE_SPECTRUM_AND_SUPPORT',spectral_rows)
    csv_write('TEACHER_MASKED_COMPLETION',completion_rows)
    csv_write('TEACHER_COMPUTE_LEDGER',ledger)
    c.write(c.PUBLIC/'TEACHER_FIT_MANIFEST.json',dict(status='ALL_8_SOURCE_ONLY_TEACHERS_FROZEN',fits=manifest,
        teacher_fit_lock_sha256=c.sha(lockpath),statistical_fits=8,em_passes=800,neural_optimizer_updates=0,
        data_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),target_accesses=0))
    print('FSD_TEACHERS_8_FITS_800_EM_COMPLETE',flush=True)
    return manifest

def load_training_products(fold,ids):
    entry=c.read(c.PUBLIC/'TEACHER_FIT_MANIFEST.json')['fits'][fold]
    path=c.ROOT/entry['product_relative_path'];assert c.sha(path)==entry['training_products_sha256']
    with np.load(path,allow_pickle=False) as a:
        np.testing.assert_array_equal(ids,a['ids'])
        return {k:a[k].astype(np.float32) for k in ('code','information')}

if __name__=='__main__':run()
