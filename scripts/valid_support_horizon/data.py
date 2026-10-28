"""Reuse authenticated inputs, replacing only supervision/scoring support."""
from __future__ import annotations
import numpy as np
from . import common as c

COMMON_KEYS=('RAW','S','physical','soh_mask','point_mask','anchor','soh_real','ids','domains','query_cycles','query_indices')
TARGET_KEYS=('target_encoded','target_mask','provenance')

def load_manifest(task):
    index=c.read(c.PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.PRIVATE,index['tasks'][task]))

def load_pack(task,role,*,allow_inner=False):
    c.require(task in c.TASKS and role in ('train','val','inner_prefix','inner'),'UNKNOWN_ROLE')
    if role=='inner':
        c.require(allow_inner and (c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json').exists(),'INNER_REQUIRES_SOURCE_SELECTION_BARRIER')
        b=c.read(c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json')
        c.require(b.get('status')=='COMPLETE' and b.get('source_selection_complete') is True and
            b.get('lock_sha256')==c.sha(c.LOCK) and
            (b.get('neural_fits'),b.get('ridge_reselected_groups'),b.get('ridge_refit_groups'),b.get('control_contexts'))==(24,6,6,4),
            'INNER_REQUIRES_CURRENT_COMPLETE_SOURCE_BARRIER')
    manifest=load_manifest(task)
    original_role='inner_prefix' if role=='inner' else role
    p=c.authenticated(c.OLD_PRIVATE,manifest['files'][original_role])
    pack=c.load_npz(p,COMMON_KEYS+(TARGET_KEYS if role in ('train','val') else ()))
    c.require(np.array_equal(pack['query_cycles'],c.query_cycles()) and np.array_equal(pack['query_indices'],c.query_indices()),'QUERY_IDENTITY_CHANGED')
    if role in ('train','val','inner'):
        mask=c.load_npz(c.authenticated(c.PRIVATE,manifest['masks']['inner' if role=='inner' else role]))
        c.require(np.array_equal(mask['ids'],pack['ids']) and np.array_equal(mask['domains'],pack['domains']),'MASK_COHORT_CHANGED')
        if role=='inner':
            old=c.read(c.OLD_PRIVATE/'P0_DATA_MANIFEST.json')
            rows=[c.load_npz(c.authenticated(c.OLD_PRIVATE,old['cells'][str(b)]['target']),TARGET_KEYS) for b in pack['ids']]
            pack.update({k:np.stack([x[k] for x in rows]) for k in TARGET_KEYS})
        c.require(np.array_equal(pack['target_mask'],mask['mask_L']),'OLD_TARGET_MASK_CHANGED')
        pack['target_mask']=mask['mask_V'].copy()
    return pack

def _domain_support(ids,domains,mask):
    q=mask[:,c.query_indices()]
    return [{'query_cycle':int(cycle),'battery_count':int(q[:,j].sum()),
             'domain_count':sum(bool(q[domains==d,j].any()) for d in sorted(set(domains))),
             'by_domain':{str(d):int(q[domains==d,j].sum()) for d in sorted(set(domains))}}
            for j,cycle in enumerate(c.query_cycles())]

def prepare_data():
    effective=c.AUDIT_PRIVATE/'priority_v1_1/CENSUS_INDEX.json'
    repair=c.read(c.AUDIT_PRIVATE/'priority_v1_1/REPAIR_RECEIPT.json')
    public_repair=c.read(c.AUDIT_ROOT/'results/target_observation_validity_20261028/IMPLEMENTATION_REPAIR_CHECK.json')
    c.require(c.sha(c.AUDIT_PRIVATE/'priority_v1_1/REPAIR_RECEIPT.json')==public_repair['repair_receipt_sha256'],'CERTIFIED_REPAIR_RECEIPT_CHANGED')
    c.require(repair['status']=='PASS' and c.sha(effective)==repair['census_index_sha256'],'V1_1_SUPPORT_IDENTITY_CHANGED')
    c.require(c.sha(c.AUDIT_ROOT/'report/target_observation_validity_20261028/OBSERVATION_RULES_V1_1.json')==repair['rules_sha256'],'V1_1_RULES_CHANGED')
    census=c.read(effective);old=c.read(c.OLD_PRIVATE/'P0_DATA_MANIFEST.json')
    old_public=c.read(c.OLD_ROOT/'results/causal_delta_bridge_20261028/P0_DATA_SUMMARY.json')
    c.require(c.sha(c.OLD_PRIVATE/'P0_DATA_MANIFEST.json')==old_public['private_data_manifest_sha256'],'CERTIFIED_INPUT_MANIFEST_CHANGED')
    c.require(set(census['cells'])==set(old['cells']) and len(census['cells'])==576,'FIXED_COHORT_CHANGED')
    states={bid:c.load_npz(c.authenticated(c.AUDIT_PRIVATE,r['capacity_npz']),('capacity_state',))['capacity_state'] for bid,r in census['cells'].items()}
    index={'status':'COMPLETE','target_support':'V1.1','effective_census_sha256':c.sha(effective),
           'rules_sha256':repair['rules_sha256'],'old_data_manifest_sha256':c.sha(c.OLD_PRIVATE/'P0_DATA_MANIFEST.json'),'tasks':{}}
    summary={}
    for task in c.TASKS:
        original=c.read(c.authenticated(c.OLD_PRIVATE,old['tasks'][task]))
        m={**original,'target_support':'V1.1','selection_metric':'full_native_MAE_equal_source_domain','masks':{}}
        counts={}
        for role in ('train','val','inner'):
            file=original['files']['inner_prefix' if role=='inner' else role]
            keys=('ids','domains')+(('target_mask',) if role!='inner' else ())
            pack=c.load_npz(c.authenticated(c.OLD_PRIVATE,file),keys)
            ids=pack['ids'];domains=pack['domains']
            if role=='inner':
                l=np.stack([c.load_npz(c.authenticated(c.OLD_PRIVATE,old['cells'][str(b)]['target']),('target_mask',))['target_mask'] for b in ids])
            else:l=pack['target_mask']
            state=np.stack([states[str(b)] for b in ids]);v=l&(state==1)
            prior=c.load_npz(c.AUDIT_PRIVATE/'masks'/task/(role+'.npz'),('ids','mask_V'))
            c.require(np.array_equal(prior['ids'],ids) and np.array_equal(prior['mask_V'],v),'CERTIFIED_V_MASK_DIFFERS')
            path=c.PRIVATE/'tasks'/task/(role+'_masks.npz')
            c.save_npz(path,ids=ids,domains=domains,mask_L=l,mask_V=v,capacity_state=state)
            m['masks'][role]={'path':path.relative_to(c.PRIVATE).as_posix(),'sha256':c.sha(path)}
            counts[role]={'batteries':len(ids),'old_points':int(l.sum()),'V_points':int(v.sum()),
                          'invalid_points':int((l&(state==2)).sum()),'uncertain_points':int((l&(state==3)).sum()),
                          'query_removed':int((l[:,c.query_indices()]&~v[:,c.query_indices()]).sum())}
            if role=='train':m['source_query_support']=_domain_support(ids,domains,v)
        c.authenticated(c.OLD_PRIVATE,original['scaler'])
        path=c.PRIVATE/'tasks'/task/'manifest.json';c.write(path,m)
        index['tasks'][task]={'path':path.relative_to(c.PRIVATE).as_posix(),'sha256':c.sha(path)}
        summary[task]=counts
    c.write(c.PRIVATE/'DATA_MANIFEST.json',index)
    c.write(c.PUBLIC/'DATA_SUPPORT.json',{'status':'READY','target_support':'V1.1','tasks':summary,
            'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json'),'inputs_scaler_anchor_values_changed':False,
            'new_target_labels_added':0,'raw_VIQ_reprocessed':False,'inner_model_scores_computed':False})
    return index
