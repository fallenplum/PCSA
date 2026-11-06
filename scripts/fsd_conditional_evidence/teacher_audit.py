"""Read-only old teacher products; no fit or EM entry point is called."""
import csv
import numpy as np
from . import common as c
from .evidence import natural_parameters
ATOL=2e-8;RTOL=2e-8
DISTINCT_ABS=1e-10;DISTINCT_REL=1e-8
def csv_write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
def teacher_entry(fold):return c.read(c.FSD_PUBLIC/'TEACHER_FIT_MANIFEST.json')['fits'][fold]
def load_teacher(fold):
    from scripts.future_subspace_distillation.teacher import MaskedFactorTeacher
    e=teacher_entry(fold);path=c.fsd_root()/e['teacher_relative_path'];assert c.sha(path)==e['final_teacher_sha256']
    return MaskedFactorTeacher.load(path)
def load_training_products(fold,ids):
    e=teacher_entry(fold);path=c.fsd_root()/e['product_relative_path'];assert c.sha(path)==e['training_products_sha256']
    with np.load(path,allow_pickle=False) as a:
        np.testing.assert_array_equal(a['ids'],ids)
        return {key:a[key].astype(np.float32) for key in ('code','information')}
def run():
    contract=dict(status='FROZEN_BEFORE_SOURCE_EVIDENCE_AUDIT',atol=ATOL,rtol=RTOL,distinct_abs=DISTINCT_ABS,distinct_relative=DISTINCT_REL,
        new_teacher_fits=0,new_EM_iterations=0,constant_control='arithmetic_mean_of_all_frozen_source_train_posterior_codes_including_zero_rows',
        source_likelihood_scopes=['all_legal_eligible_source_validation_queries','fixed_previous_pilot_hash_hidden_queries'],
        source_likelihood='marginal_Gaussian_using_predicted_u_only;no_conditioning_on_other_future_labels',
        no_C_inverse_no_pseudoinverse_no_eigen_pruning=True)
    path=c.REPORT/'EVIDENCE_AUDIT_CONTRACT.json'
    if path.exists():assert c.read(path)==contract
    else:c.write(path,contract)
    records=[];manifest={};all_equivalent=True;max_C=0.;max_mu=0.
    for fold in c.FOLDS:
        e=teacher_entry(fold);teacher=load_teacher(fold);ids,domains,y,mask=c.load_labels(fold)
        p=c.fsd_root()/e['product_relative_path'];assert c.sha(p)==e['training_products_sha256']
        with np.load(p,allow_pickle=False) as a:
            np.testing.assert_array_equal(a['ids'],ids)
            mu=a['code'].copy();C=a['information'].copy();support=a['support'].copy()
        mask=mask&teacher.eligible[None]
        np.testing.assert_array_equal(support,mask.sum(1))
        d=np.einsum('nij,nj->ni',np.eye(8)[None]-C,mu)
        norms=np.linalg.norm(d,axis=1);munorm=np.linalg.norm(mu,axis=1)
        eig=np.linalg.eigvalsh(C)
        assert eig.min()>=-ATOL and eig.max()<=1+ATOL
        kappas=[];logdets=[];dc=[];dm=[]
        for i in range(len(ids)):
            n=natural_parameters(teacher.basis,teacher.mean,teacher.noise,y[i],mask[i])
            np.testing.assert_allclose(n['C'],C[i],atol=ATOL,rtol=RTOL)
            np.testing.assert_allclose(n['mu'],mu[i],atol=ATOL,rtol=RTOL)
            dc.append(float(np.max(np.abs(n['C']-C[i]))));dm.append(float(np.max(np.abs(n['mu']-mu[i]))))
            kappas.append(n['kappa']);logdets.append(n['logdet'])
            # Three fixed code vectors; compare direct marginal quadratic and the natural form.
            for u in (np.zeros(8),np.full(8,.1),mu[i]):
                b=teacher.basis[mask[i]];res=(y[i]-teacher.mean)[mask[i]]-b@u
                direct=float(res@np.linalg.solve(b@b.T+teacher.noise*np.eye(len(b)),res)) if len(b) else 0.
                natural=float(u@C[i]@u-2*u@mu[i]+n['kappa'])
                np.testing.assert_allclose(direct,natural,atol=ATOL,rtol=RTOL)
        equivalent=norms <= DISTINCT_ABS+DISTINCT_REL*munorm
        all_equivalent=all_equivalent and bool(equivalent.all())
        max_C=max(max_C,max(dc));max_mu=max(max_mu,max(dm))
        control=c.PRIVATE/'evidence_audit'/fold/'frozen_controls.npz';control.parent.mkdir(parents=True,exist_ok=True)
        c.save_npz(control,ids=ids,training_code_mean=mu.mean(0),kappa=np.asarray(kappas),logdet=np.asarray(logdets),support=support)
        manifest[fold]=dict(old_teacher_sha256=e['final_teacher_sha256'],old_products_sha256=e['training_products_sha256'],
            controls_relative_path=control.relative_to(c.ROOT).as_posix(),controls_sha256=c.sha(control),
            teacher_relative_path=e['teacher_relative_path'],products_relative_path=e['product_relative_path'],new_teacher_fits=0,new_EM_iterations=0)
        for domain in ['ALL']+sorted(set(map(str,domains))):
            ix=np.ones(len(ids),bool) if domain=='ALL' else domains==domain
            rows=norms[ix];rel=norms[ix]/np.maximum(munorm[ix],1e-12)
            records.append(dict(fold=fold,source_domain=domain,source_train_contexts=int(ix.sum()),without_teacher=int((support[ix]==0).sum()),
                equivalent_linear_signal_samples=int(equivalent[ix].sum()),d_norm_mean=float(rows.mean()),d_norm_median=float(np.median(rows)),d_norm_max=float(rows.max()),
                relative_d_norm_mean=float(rel.mean()),relative_d_norm_median=float(np.median(rel)),relative_d_norm_max=float(rel.max()),
                C_eigenvalue_min=float(eig[ix].min()),C_eigenvalue_max=float(eig[ix].max()),observed_queries_mean=float(support[ix].mean()),
                natural_C_max_difference=max(np.asarray(dc)[ix]),natural_mu_max_difference=max(np.asarray(dm)[ix]),
                new_teacher_fits=0,new_EM_iterations=0))
    csv_write('TEACHER_EVIDENCE_AUDIT',records)
    value=dict(status='NOT_DISTINCT_OBJECTIVE' if all_equivalent else 'DISTINCT_OBJECTIVE_AUTHENTICATED',folds=manifest,
        audit_contract_sha256=c.sha(path),audit_table_sha256=c.sha(c.PUBLIC/'TEACHER_EVIDENCE_AUDIT.csv'),
        maximum_C_identity_difference=max_C,maximum_mu_identity_difference=max_mu,new_teacher_fits=0,new_EM_iterations=0,
        original_teacher_manifest_sha256=c.sha(c.FSD_PUBLIC/'TEACHER_FIT_MANIFEST.json'),target_arrays_read=0)
    c.write(c.PUBLIC/'TEACHER_EVIDENCE_MANIFEST.json',value)
    print('EVIDENCE_SOURCE_AUDIT',value['status'],flush=True)
    return value
