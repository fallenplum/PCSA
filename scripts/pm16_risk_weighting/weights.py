"""Source-train-only risk coefficients and compact coefficient-mass accounting."""
import csv
import numpy as np
from . import common as c
from scripts.mamba_flow_fair_confirmation.train import epoch_order

CUTOFFS=(40,60,80,100)


def coefficients(domains,future_mask,anchor_valid):
    domains=np.asarray(domains).astype(str)
    future_mask=np.asarray(future_mask,dtype=bool)
    anchor_valid=np.asarray(anchor_valid,dtype=bool)
    count=len(domains)
    assert future_mask.shape[0]==count and anchor_valid.shape==(count,4)
    n=future_mask.sum(1).astype(np.int64)
    future=np.zeros(count,np.float64)
    anchor=np.zeros((count,4),np.float64)
    groups=sorted(set(domains))
    eligible={d:int(((domains==d)&(n>0)).sum()) for d in groups}
    future_domains=sum(value>0 for value in eligible.values())
    for d in groups:
        use=(domains==d)&(n>0)
        if eligible[d]: future[use]=count/(future_domains*eligible[d]*n[use])
    for column in range(4):
        per_domain={d:int(((domains==d)&anchor_valid[:,column]).sum()) for d in groups}
        nonempty=sum(value>0 for value in per_domain.values())
        for d in groups:
            use=(domains==d)&anchor_valid[:,column]
            if per_domain[d]: anchor[use,column]=count/(nonempty*per_domain[d])
    return dict(future_query_coefficient=future,anchor_coefficient=anchor,
        legal_query_counts=n,anchor_valid=anchor_valid)


def prepare_fold(fold):
    auth=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
    source=c.read(c.PRIVATE/'DATA_BINDINGS.json')[fold+'/train']
    assert c.sha(source)==auth['archives'][fold+'/train']['sha256']
    with np.load(source,allow_pickle=False) as archive:
        ids=archive['ids'].copy();domains=archive['domains'].astype(str)
        mask=archive['loss_mask'][:,c.QUERY-1].copy()
        anchor100=archive['anchor_capacity_state']==1
    auxiliary=c.legacy_root()/'.cache/state_dynamics_shared_flow_v1/data'/fold/'aux_support.npz'
    assert c.sha(auxiliary)==auth['folds'][fold]['aux_support_sha256']
    with np.load(auxiliary,allow_pickle=False) as archive:
        anchor=archive['capacity_state'][:,np.array(CUTOFFS)-1]==1
    assert np.array_equal(anchor[:,3],anchor100)
    assert fold not in set(domains)
    arrays=coefficients(domains,mask,anchor)
    path=c.PRIVATE/'weights'/(fold+'.npz')
    c.save_npz(path,ids=ids,domains=domains,cutoffs=np.array(CUTOFFS),**arrays)
    n=arrays['legal_query_counts'];N=len(n)
    rows=[]
    for domain in sorted(set(domains)):
        use=domains==domain
        supported=n[use]
        row=dict(fold=fold,source_domain=domain,cells=int(use.sum()),future_eligible_cells=int((supported>0).sum()),
            legal_queries_min=int(supported.min()),legal_queries_q25=float(np.quantile(supported,.25)),
            legal_queries_median=float(np.median(supported)),legal_queries_q75=float(np.quantile(supported,.75)),
            legal_queries_max=int(supported.max()),
            old_population_future_mass=float(supported.sum()/n.sum()) if n.sum() else None,
            balanced_population_future_mass=float((arrays['future_query_coefficient'][use]*n[use]).sum()/N))
        for j,K in enumerate(CUTOFFS):
            total=anchor[:,j].sum()
            row['anchor_'+str(K)+'_cells']=int(anchor[use,j].sum())
            row['old_population_anchor_'+str(K)+'_mass']=float(anchor[use,j].sum()/total) if total else None
            row['balanced_population_anchor_'+str(K)+'_mass']=float(arrays['anchor_coefficient'][use,j].sum()/N)
        rows.append(row)
    epoch_rows=[]
    for seed in (3407,2024):
        order=epoch_order(N,seed,1)
        accum={d:dict(old_future=0.,balanced_future=0.,old_anchor100=0.,balanced_anchor100=0.,
            old_aux_future=0.,balanced_aux_future=0.,old_aux_anchor=0.,balanced_aux_anchor=0.) for d in sorted(set(domains))}
        for step,start in enumerate(range(0,N,32)):
            ix=order[start:start+32];b=len(ix);j=step%3
            qden=n[ix].sum();aden=anchor[ix,3].sum();auxden=anchor[ix,j].sum()
            for domain,mass in accum.items():
                take=ix[domains[ix]==domain]
                mass['old_future']+=float(n[take].sum()/qden) if qden else 0.
                mass['balanced_future']+=float((arrays['future_query_coefficient'][take]*n[take]).sum()/b)
                mass['old_anchor100']+=float(anchor[take,3].sum()/aden) if aden else 0.
                mass['balanced_anchor100']+=float(arrays['anchor_coefficient'][take,3].sum()/b)
                mass['old_aux_future']+=.25*(float(n[take].sum()/qden) if qden else 0.)
                mass['balanced_aux_future']+=.25*float((arrays['future_query_coefficient'][take]*n[take]).sum()/b)
                mass['old_aux_anchor']+=.25*(float(anchor[take,j].sum()/auxden) if auxden else 0.)
                mass['balanced_aux_anchor']+=.25*float(arrays['anchor_coefficient'][take,j].sum()/b)
        for domain,mass in accum.items():
            epoch_rows.append(dict(fold=fold,seed=seed,source_domain=domain,
                batches=(N+31)//32,last_batch_size=N%32 or 32,**mass))
    receipt=dict(status='FROZEN_SOURCE_TRAIN_ONLY',fold=fold,N=N,
        source_archive_sha256=auth['archives'][fold+'/train']['sha256'],
        auxiliary_support_sha256=auth['folds'][fold]['aux_support_sha256'],archive_sha256=c.sha(path),
        future_eligible_domains=sum(r['future_eligible_cells']>0 for r in rows),
        anchor_eligible_domains={str(K):sum(r['anchor_'+str(K)+'_cells']>0 for r in rows) for K in CUTOFFS},
        empty_future_term_is_NA_and_differentiable_zero=not bool((n>0).any()),
        empty_anchor_term_is_NA_and_differentiable_zero={str(K):not bool(anchor[:,j].any()) for j,K in enumerate(CUTOFFS)},
        source_domain_information_used_only_in_training_loss=True,
        target_arrays_read=0,model_forward_calls=0,optimizer_updates=0,
        coefficient_mass_is_not_gradient_norm=True,first_epoch_only=True)
    c.write(c.PUBLIC/'weights'/(fold+'.json'),receipt)
    return rows,epoch_rows


def prepare():
    rows=[];epochs=[]
    for fold in c.FOLDS:
        a,b=prepare_fold(fold);rows+=a;epochs+=b
    for name,values in [('SOURCE_WEIGHT_MASS',rows),('FIRST_EPOCH_COEFFICIENT_MASS',epochs)]:
        with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(values[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(values)
    print('FOUR_SOURCE_TRAIN_WEIGHT_PACKS_FROZEN_NO_FORWARD_NO_OPTIMIZER',flush=True)


def load(fold,pack):
    path=c.PRIVATE/'weights'/(fold+'.npz')
    assert c.sha(path)==c.read(c.PUBLIC/'weights'/(fold+'.json'))['archive_sha256']
    with np.load(path,allow_pickle=False) as archive:
        values={name:archive[name].copy() for name in archive.files}
    np.testing.assert_array_equal(values['ids'],pack['ids'])
    np.testing.assert_array_equal(values['domains'],pack['domains'])
    np.testing.assert_array_equal(values['legal_query_counts'],pack['loss_mask'][:,c.QUERY-1].sum(1))
    np.testing.assert_array_equal(values['anchor_valid'],pack['capacity_state'][:,np.array(CUTOFFS)-1]==1)
    return values


if __name__=='__main__': prepare()
