"""Reuse certified G1/G2 packs and scales; no split draw or old model fitting."""
from __future__ import annotations
import numpy as np
from . import common as c
from scripts.causal_delta_bridge import ridge as original

def validate_old():
    lock=c.read(c.OLD_REPORT/'EXECUTION_LOCK.json')
    complete=c.read(c.OLD_PUBLIC/'COMPLETE.json')
    c.require(complete['status']=='COMPLETE' and complete['lock_sha256']==c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),'OLD_LOCK_CHANGED')
    c.require(complete['selection_sha256']==c.sha(c.OLD_PUBLIC/'SELECTION_COMPLETE.json') and complete['readout_sha256']==c.sha(c.OLD_PUBLIC/'READOUT_COMPLETE.json'),'OLD_SEALS_CHANGED')
    for rel,h in lock['code_sha256'].items():
        c.require(c.sha(c.ROOT/rel)==h and c.sha(c.OLD_ROOT/rel)==h,'FROZEN_DEPENDENCY_CHANGED_'+rel)
    for filename,key in (('DATA_MANIFEST.json','data_manifest_sha256'),('SPLITS.json','private_split_sha256'),('CONDITION_CENSUS.json','private_census_sha256'),('CONDITION_SCHEMA.json','metadata_schema_sha256')):
        c.require(c.sha(c.OLD_PRIVATE/filename)==lock[key],'OLD_INPUT_CHANGED_'+filename)
    return lock

def original_manifest(split):
    c.require(split in c.SPLITS,'R_OR_NEW_SPLIT_FORBIDDEN')
    index=c.read(c.OLD_PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.OLD_PRIVATE,index['splits'][split]))

def prefix_pack(split,role):
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    if role=='test':
        seal=c.read(c.PUBLIC/'SELECTION_COMPLETE.json')
        c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.LOCK),'NEW_TEST_REQUIRES_NEW_SELECTION_SEAL')
    manifest=original_manifest(split)
    pack=c.load_npz(c.authenticated(c.OLD_PRIVATE,manifest['roles'][role]))
    original_index=c.read(c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json')
    oldlock=c.read(c.OLD_REPORT/'EXECUTION_LOCK.json')
    c.require(c.sha(c.BRIDGE_PRIVATE/'P0_DATA_MANIFEST.json')==oldlock['certified_lineage']['prefix_manifest_sha256'],'ORIGINAL_UNSTANDARDIZED_PREFIX_INDEX_CHANGED')
    raws=[]
    for bid,mask in zip(pack['ids'],pack['point_mask']):
        raw=c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,original_index['cells'][str(bid)]['prefix']),('RAW','point_mask','anchor_encoded'))
        c.require(np.array_equal(mask,raw['point_mask']),'CANONICAL_POINT_MASK_CHANGED')
        raws.append(raw['RAW'])
    pack['RAW_unstandardized']=np.stack(raws)
    if role=='test':
        spec=next(s for s in old_test_specs() if s['split']==split and s['model']=='Ridge-A+M')
        z=c.load_npz(spec['path'],('ids','sources','split_groups','target_encoded','target_mask','provenance'))
        c.require(c.sha(spec['path'])==spec['sha256'],'OLD_TEST_ARCHIVE_CHANGED')
        for k in ('ids','sources','split_groups','target_mask'):
            c.require(np.array_equal(z[k],pack[k]),'OLD_TEST_SUPPORT_IDENTITY_CHANGED_'+k)
        pack.update(target_encoded=z['target_encoded'],provenance=z['provenance'])
    return pack

def old_test_specs():
    allspecs=c.read(c.OLD_PRIVATE/'TEST_ARCHIVE_MANIFEST.json')
    selected=[s for s in allspecs if s['split'] in c.SPLITS]
    c.require(len(selected)==26,'OLD_CONTEXT_MATRIX_CHANGED')
    return selected

def ridge_scaler(split):
    receipt=c.read(c.OLD_PRIVATE/'ridge'/split/'receipt.json')
    for f in receipt['files']:c.authenticated(c.OLD_PRIVATE,f)
    return original.deserialize_scaler(c.read(c.OLD_PRIVATE/'ridge'/split/'feature_scaler.json'))

def prepare():
    c.require(not c.LOCK.exists(),'PREPARATION_AFTER_LOCK_FORBIDDEN')
    from . import features
    oldlock=validate_old();index={'splits':{},'old_lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),
        'old_split_sha256':c.sha(c.OLD_PRIVATE/'SPLITS.json'),'target_support':'V1.1','old_seal_sha256':c.sha(c.OLD_PUBLIC/'SELECTION_COMPLETE.json'),
        'old_readout_sha256':c.sha(c.OLD_PUBLIC/'READOUT_COMPLETE.json'),'old_scalers_reused_per_split':True}
    for split in c.SPLITS:
        directory=c.PRIVATE/'features'/split;scaler=ridge_scaler(split)
        packs={role:prefix_pack(split,role) for role in ('train','val')}
        bundles={role:features.extract_bundle(pack,scaler) for role,pack in packs.items()}
        mean_scaler=features.fit_mean_scaler(bundles['train'])
        c.write(directory/'mean_scaler.json',mean_scaler)
        manifest={'roles':{},'mean_scaler':c.item(directory/'mean_scaler.json'),
            'old_manifest_sha256':c.sha(c.OLD_PRIVATE/c.read(c.OLD_PRIVATE/'DATA_MANIFEST.json')['splits'][split]['path']),
            'old_ridge_scaler_sha256':c.sha(c.OLD_PRIVATE/'ridge'/split/'feature_scaler.json')}
        for role,pack in packs.items():
            bundle=features.add_mean_features(bundles[role],mean_scaler)
            arrays={k:v for k,v in bundle.items() if isinstance(v,np.ndarray)}
            arrays.update({k:pack[k] for k in ('ids','sources','split_groups','anchor','target_encoded','target_mask','capacity_state','provenance','physical_cell_ids') if k in pack})
            path=directory/(role+'.npz');c.save_npz(path,**arrays);manifest['roles'][role]=c.item(path)
            c.require(np.array_equal(arrays['features'],np.concatenate((original.transform_features(original.extract_features(pack),scaler,'A'),pack['metadata'].astype(np.float64)),axis=1)),'882_FEATURES_DIFFER_FROM_OLD_RIDGE_AM')
        c.write(directory/'manifest.json',manifest);index['splits'][split]=c.item(directory/'manifest.json')
    # Old test hashes are authenticated, never decoded here.
    reuse=[]
    oldseal=c.read(c.OLD_PUBLIC/'SELECTION_COMPLETE.json')
    for s in old_test_specs():
        c.require(c.sha(s['path'])==s['sha256'],'OLD_FROZEN_TEST_ARCHIVE_HASH_CHANGED')
        unit=next(u for u in oldseal['units'] if u['split']==s['split'] and u['model']==s['model'] and u['seed']==s['seed'])
        reuse.append({'split':s['split'],'model':s['model'],'seed':s['seed'],'status':'COMPLETE','archive_sha256':s['sha256'],'old_selected_identity':unit})
    index['reused_units']=reuse
    c.write(c.PRIVATE/'DATA_MANIFEST.json',index)
    c.write(c.PUBLIC/'DATA_REUSE.json',{'old_lock_sha256':index['old_lock_sha256'],'old_split_sha256':index['old_split_sha256'],
        'old_selection_sha256':index['old_seal_sha256'],'old_readout_sha256':index['old_readout_sha256'],
        'G1_G2_unchanged':True,'source':'ISU_ILCC','cohort':142,'M_dimension':2,'features':{'S':520,'F':360,'M':2,'FULL':882},
        'new_scaler_fits':'MEAN_90_columns_train_only_each_G','previous_raw_soh_metadata_and_ridge_scalers_reused':True,
        'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json'),'new_test_values_decoded':False})
    return index

def load_manifest(split):
    idx=c.read(c.PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.PRIVATE,idx['splits'][split]))

def load_pack(split,role):
    manifest=load_manifest(split)
    if role in ('train','val'):return c.load_npz(c.authenticated(c.PRIVATE,manifest['roles'][role]))
    c.require(role=='test','UNKNOWN_ROLE')
    seal=c.read(c.PUBLIC/'SELECTION_COMPLETE.json')
    c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.LOCK),'TEST_REQUIRES_CURRENT_SEAL')
    path=c.PRIVATE/'features'/split/'test.npz';side=path.with_suffix('.identity.json')
    identity={'lock_sha256':c.sha(c.LOCK),'selection_sha256':c.sha(c.PUBLIC/'SELECTION_COMPLETE.json'),
        'old_role_sha256':original_manifest(split)['roles']['test']['sha256']}
    if path.exists():
        r=c.read(side);c.require(r['identity']==identity and r['sha256']==c.sha(path),'TEST_FEATURE_CACHE_IDENTITY_CHANGED')
        return c.load_npz(path)
    from . import features
    prefix=prefix_pack(split,role);bundle=features.extract_bundle(prefix,ridge_scaler(split))
    bundle=features.add_mean_features(bundle,c.read(c.authenticated(c.PRIVATE,manifest['mean_scaler'])))
    arrays={k:v for k,v in bundle.items() if isinstance(v,np.ndarray)}
    arrays.update({k:prefix[k] for k in ('ids','sources','split_groups','anchor','target_encoded','target_mask','capacity_state','provenance','physical_cell_ids') if k in prefix})
    c.save_npz(path,**arrays);c.write(side,{'identity':identity,'sha256':c.sha(path)})
    return arrays
