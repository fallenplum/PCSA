"""Read-only authenticated V1 prefix/label reuse; no scaler fit or data rebuild.

New test targets require a new phase seal. The separately named historical
loader exists only for P0 frozen-model/support descriptions already exposed in
V1; it is never called by the new trainer.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from . import common as c

PREFIX_KEYS=('RAW','S','soh_mask','point_mask','metadata','anchor','ids','sources','split_groups')
TARGET_KEYS=('target_encoded','target_mask')
ISU_SPLITS=('G1','G2')
MATR_SPLITS=('MG1','MG2')
MANIFEST='DATA_MANIFEST.json'
ROOT_NAMES=('V1_PRIVATE','COND_PRIVATE','KERNEL_PRIVATE')

def _phase(split):
    c.require(split in ISU_SPLITS+MATR_SPLITS,'UNREGISTERED_FROZEN_SPLIT')
    return 'ISU' if split in ISU_SPLITS else 'MATR'

def _validate(pack,*,targets=False,metadata_dim=2):
    n=len(pack['ids'])
    c.require(n>0 and pack['RAW'].shape==(n,100,2,3,150) and pack['RAW'].dtype==np.float32,'ORIGINAL_RAW_B100_2_3_150_FLOAT32_REQUIRED')
    c.require(pack['S'].shape==pack['soh_mask'].shape==(n,100) and pack['point_mask'].shape==(n,100,2,150),'PREFIX_MASK_GEOMETRY_CHANGED')
    c.require(pack['soh_mask'].dtype==np.bool_ and pack['point_mask'].dtype==np.bool_ and bool(pack['soh_mask'][:,99].all()),'VALID_OBSERVED_SOH100_REQUIRED')
    c.require(pack['metadata'].shape==(n,metadata_dim) and pack['anchor'].shape==(n,),'SOURCE_METADATA_OR_OWN_ANCHOR_SHAPE_CHANGED')
    c.require(all(np.isfinite(pack[k]).all() for k in ('RAW','S','metadata','anchor')),'NONFINITE_FROZEN_PREFIX')
    observed=np.broadcast_to(pack['point_mask'][:,:,:,None,:],pack['RAW'].shape)
    c.require(not pack['RAW'][~observed].any() and not pack['S'][~pack['soh_mask']].any(),'MISSING_INPUT_MUST_REMAIN_ZERO')
    c.require(len(set(map(str,pack['ids'])))==n and all(len(pack[k])==n for k in ('sources','split_groups')),'CELL_ID_OR_GROUP_TRANSPORT_CHANGED')
    if targets:
        mask=pack['target_mask']
        c.require(pack['target_encoded'].shape==mask.shape==(n,5000) and mask.dtype==np.bool_ and not mask[:,:100].any(),'FROZEN_V1_1_TARGET_GEOMETRY_CHANGED')
        c.require(np.isfinite(pack['target_encoded'][mask]).all(),'NONFINITE_SUPPORTED_TARGET')
    return pack

def _reference(root,item):
    c.require(root in ROOT_NAMES,'EXPLICIT_READ_ONLY_ROOT_REQUIRED')
    return {'root':root,**item}

def _resolve(item):
    c.require(item.get('root') in ROOT_NAMES,'EXPLICIT_READ_ONLY_ROOT_REQUIRED')
    return c.authenticated(getattr(c,item['root']),item)

def _validate_v1_lineage():
    lock=c.read(c.V1_LOCK);complete=c.read(c.V1_PUBLIC/'COMPLETE.json')
    c.require(complete.get('status')=='COMPLETE' and complete.get('lock_sha256')==c.sha(c.V1_LOCK),'FROZEN_V1_COMPLETION_CHANGED')
    c.require(complete['selection_sha256']==c.sha(c.V1_PUBLIC/'ISU_SELECTION_COMPLETE.json')
        and complete['readout_sha256']==c.sha(c.V1_PUBLIC/'READOUT_COMPLETE.json'),'FROZEN_V1_SELECTION_OR_READOUT_CHANGED')
    c.require(c.sha(c.V1_PRIVATE/'DATA_MANIFEST.json')==lock['data_manifest_sha256'],'FROZEN_V1_DATA_MANIFEST_CHANGED')
    # Code bytes are authenticated without importing the old package into a new ROOT.
    for name,digest in lock.get('code_sha256',{}).items():
        c.require(c.sha(c.V1_ROOT/name)==digest,'FROZEN_V1_CODE_CHANGED_'+name)
    out={'v1_lock_sha256':c.sha(c.V1_LOCK),'v1_completion_sha256':c.sha(c.V1_PUBLIC/'COMPLETE.json'),
        'v1_data_manifest_sha256':c.sha(c.V1_PRIVATE/'DATA_MANIFEST.json'),
        'v1_matr_data_manifest_sha256':c.sha(c.V1_PRIVATE/'MATR_DATA_MANIFEST.json'),
        'v1_independent_verification_sha256':c.sha(c.V1_REPORT/'INDEPENDENT_VERIFICATION.json')}
    for source,folder in (('ISU',c.V1_PUBLIC),('MATR',c.V1_PUBLIC/'MATR_P3')):
        seal=c.read(c.V1_PUBLIC/(source+'_SELECTION_COMPLETE.json'));readout=c.read(folder/'READOUT_COMPLETE.json')
        c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.V1_LOCK)
            and readout['selection_sha256']==c.sha(c.V1_PUBLIC/(source+'_SELECTION_COMPLETE.json')),'FROZEN_V1_PHASE_SEAL_CHANGED')
        for name,digest in readout['public_sha256'].items():c.require(c.sha(folder/name)==digest,'FROZEN_V1_READOUT_ARTIFACT_CHANGED')
        out[source+'_selected_archive_manifest_sha256']=c.sha(c.V1_PRIVATE/(source+'_TEST_ARCHIVE_MANIFEST.json'))
        out[source+'_selection_sha256']=c.sha(c.V1_PUBLIC/(source+'_SELECTION_COMPLETE.json'))
    return out

def validate_lineage():
    out=_validate_v1_lineage()
    lock=c.read(c.V2_LOCK);done=c.read(c.V2_PUBLIC/'COMPLETE.json')
    c.require(done.get('status')=='COMPLETE' and done.get('lock_sha256')==c.sha(c.V2_LOCK),'FROZEN_V2_COMPLETION_CHANGED')
    c.require(c.sha(c.V2_PRIVATE/'DATA_MANIFEST.json')==lock['data_manifest_sha256'],'FROZEN_V2_DATA_REFERENCE_CHANGED')
    index=c.read(c.V2_PRIVATE/'DATA_MANIFEST.json')
    c.authenticated(c.V2_PRIVATE,index['role_identities'])
    for name,digest in lock['code_sha256'].items():c.require(c.sha(c.V2_ROOT/name)==digest,'FROZEN_V2_CODE_CHANGED_'+name)
    for phase in ('P1','P2'):
        seal=c.read(c.V2_PUBLIC/(phase+'_SELECTION_COMPLETE.json'));donephase=c.read(c.V2_PUBLIC/phase/'READOUT_COMPLETE.json')
        c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.V2_LOCK)
            and donephase['selection_sha256']==c.sha(c.V2_PUBLIC/(phase+'_SELECTION_COMPLETE.json')),'FROZEN_V2_PHASE_SELECTION_CHANGED')
        for name,digest in donephase['public_sha256'].items():c.require(c.sha(c.V2_PUBLIC/phase/name)==digest,'FROZEN_V2_READOUT_CHANGED')
    out.update(v2_lock_sha256=c.sha(c.V2_LOCK),v2_completion_sha256=c.sha(c.V2_PUBLIC/'COMPLETE.json'),
        v2_data_manifest_sha256=c.sha(c.V2_PRIVATE/'DATA_MANIFEST.json'),
        v2_role_identities_sha256=index['role_identities']['sha256'],
        v2_P3_gate_sha256=c.sha(c.V2_PUBLIC/'P3_GATE.json'))
    return out


def prepare():
    """Create references and identity metadata; no RAW or future labels decoded."""
    path=c.PRIVATE/MANIFEST
    lineage=validate_lineage()
    if path.exists():
        out=c.read(path);c.require(out['lineage']==lineage,'V1_PARENT_LINEAGE_CHANGED')
        for split,entry in out['splits'].items():
            for item in (*entry['roles'].values(),*entry['scalers'].values(),entry['test_target_archive']):_resolve(item)
        if 'role_identities' not in out:
            c.require(not c.LOCK.exists(),'ROLE_IDENTITY_INVENTORY_MISSING_AFTER_LOCK')
            out['role_identities']=_identity_inventory(out);c.write(path,out)
        c.authenticated(c.PRIVATE,out['role_identities'])
        return out
    c.require(not c.LOCK.exists(),'NEW_DATA_REFERENCE_AFTER_LOCK_FORBIDDEN')
    isu=c.read(c.V1_PRIVATE/'DATA_MANIFEST.json');matr=c.read(c.V1_PRIVATE/'MATR_DATA_MANIFEST.json')
    out={'status':'PREPARED','lineage':lineage,'splits':{},'target_support':'V1.1',
        'scalers_refitted':False,'prefixes_recomputed':False,'new_raw_arrays_copied':False,
        'new_splits':False,'numeric_test_targets_decoded':False,'historical_development_exposure_retained':True}
    for source,index,splits in (('ISU',isu,ISU_SPLITS),('MATR',matr,MATR_SPLITS)):
        archive_manifest=c.read(c.V1_PRIVATE/(source+'_TEST_ARCHIVE_MANIFEST.json'))
        for split in splits:
            entry=index['splits'][split];roles={};scalers={}
            for role in ('train','val','test_prefix'):
                key=role if source=='ISU' or role!='test_prefix' else 'test'
                root='COND_PRIVATE' if source=='ISU' and role!='test_prefix' else 'V1_PRIVATE'
                roles[role]=_reference(root,entry['roles'][key]);_resolve(roles[role])
            for name in ('prefix_scaler','metadata_scaler'):
                key=name if source=='ISU' else 'old_'+name
                scalers[name]=_reference('COND_PRIVATE' if source=='ISU' else 'KERNEL_PRIVATE',entry[key]);_resolve(scalers[name])
            archive=next(x for x in archive_manifest if x['split']==split and x['model']=='Ridge_RAW_A' and x.get('seed') is None)
            ap=Path(archive['path']).resolve()
            c.require(ap.is_relative_to(c.V1_PRIVATE.resolve()) and c.sha(ap)==archive['sha256'],'V1_FROZEN_TARGET_ARCHIVE_CHANGED')
            target=_reference('V1_PRIVATE',{'path':ap.relative_to(c.V1_PRIVATE.resolve()).as_posix(),'sha256':archive['sha256']})
            out['splits'][split]={'source':'ISU_ILCC' if source=='ISU' else 'MATR','metadata_dim':2 if source=='ISU' else 3,
                'roles':roles,'scalers':scalers,'test_target_archive':target,
                'future_target_origin':'V1_selected_Ridge_RAW_A_archive_original_labels_and_V1_1_mask_only',
                'old_predictions_never_training_targets':True}
    for split,entry in out['splits'].items():
        old=c.read(c.V2_PRIVATE/'DATA_MANIFEST.json')['splits'][split]
        c.require(all(entry[k]==old[k] for k in ('roles','scalers','test_target_archive')),'V2_FROZEN_REFERENCE_RECONSTRUCTION_CHANGED')
    out['role_identities']=_identity_inventory(out)
    c.write(path,out);return out

def _identity_inventory(index):
    rows={}
    for split,entry in index['splits'].items():
        roles={}
        for role,item in entry['roles'].items():
            values=c.load_npz(_resolve(item),('ids','sources','split_groups'))
            n=len(values['ids'])
            c.require(n>0 and len(set(map(str,values['ids'])))==n
                and all(len(values[k])==n for k in ('sources','split_groups')),'FROZEN_ROLE_IDENTITY_GEOMETRY_CHANGED')
            c.require(set(map(str,values['sources']))=={entry['source']},'FROZEN_ROLE_SOURCE_CHANGED')
            roles['test' if role=='test_prefix' else role]={**{k:list(map(str,v)) for k,v in values.items()},
                'cells':n,'protocol_groups':len(set(map(str,values['split_groups']))),'artifact':item}
        sets={r:set(v['ids']) for r,v in roles.items()}
        c.require(not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test']),'WITHIN_SPLIT_ROLE_CELL_OVERLAP')
        rows[split]={'source':entry['source'],'roles':roles}
    alias_files={}
    for source,root,name in (('ISU_ILCC','COND_PRIVATE','SPLITS.json'),('MATR','KERNEL_PRIVATE','matr/SPLITS.json')):
        path=getattr(c,root)/name
        alias_files[source]=_reference(root,{'path':name,'sha256':c.sha(path)})
    path=c.PRIVATE/'ROLE_IDENTITIES.json'
    c.write(path,{'status':'COMPLETE','splits':rows,'frozen_identity_alias_provenance':alias_files,
        'new_physical_alias_resolution':False,'new_split_or_sample_selection':False,
        'identities_private_only':True,'RAW_or_future_targets_decoded':False,
        'cross_split_training_overlap_not_removed_or_claimed_independent':True})
    return c.item(path,c.PRIVATE)

def prepare_isu():return prepare()
def prepare_matr():return prepare()

def _entry(split):
    _phase(split)
    path=c.PRIVATE/MANIFEST
    if c.LOCK.exists():
        lock=c.read(c.LOCK)
        if 'data_manifest_sha256' in lock:c.require(c.sha(path)==lock['data_manifest_sha256'],'NEW_LOCK_DATA_REFERENCE_CHANGED')
    return c.read(path)['splits'][split]

def selection_seal(split,phase=None):
    source=_phase(split)
    c.require(phase in ('P1','P2','P3'),'EXPLICIT_NEW_TEST_PHASE_REQUIRED')
    c.require((source=='ISU' and phase in ('P1','P2')) or (source=='MATR' and phase=='P3'),'TEST_PHASE_SOURCE_MISMATCH')
    path=c.PUBLIC/(phase+'_SELECTION_COMPLETE.json')
    c.require(path.exists(),'NEW_PHASE_SELECTION_MUST_BE_SEALED_BEFORE_TEST_TARGETS')
    seal=c.read(path)
    c.require(c.LOCK.exists() and seal.get('status')=='COMPLETE' and seal.get('lock_sha256')==c.sha(c.LOCK),'NEW_PHASE_SELECTION_MUST_BE_SEALED_BEFORE_TEST_TARGETS')
    if 'phase' in seal:c.require(seal['phase']==phase,'NEW_SELECTION_PHASE_CHANGED')
    return path,seal

def load_prefix(split,role):
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    entry=_entry(split);key='test_prefix' if role=='test' else role
    pack=c.load_npz(_resolve(entry['roles'][key]),PREFIX_KEYS)
    pack['query_cycles']=c.query_cycles();pack['query_indices']=c.query_indices()
    return _validate(pack,metadata_dim=entry['metadata_dim'])

def _load_targets(split,role):
    entry=_entry(split)
    pack=load_prefix(split,role)
    if role!='test':
        targets=c.load_npz(_resolve(entry['roles'][role]),TARGET_KEYS)
    else:
        old=c.load_npz(_resolve(entry['test_target_archive']),(*TARGET_KEYS,'ids','sources','split_groups','anchor'))
        for key in ('ids','sources','split_groups','anchor'):
            c.require(np.array_equal(pack[key],old[key]),'V1_PREFIX_TARGET_SUPPORT_CHANGED_'+key)
        targets={key:old[key] for key in TARGET_KEYS}
    pack.update(targets)
    return _validate(pack,targets=True,metadata_dim=entry['metadata_dim'])

def load_pack(split,role,*,phase=None):
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    if role=='test':selection_seal(split,phase)
    return _load_targets(split,role)

def load_frozen_v1_pack(split,role):
    """P0 historical frozen-model descriptions only, not new predictor scoring."""
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    # V1 sealed lineage was authenticated in prepare; per-file hashes below
    # continue to authenticate every old archive actually decoded.
    return _load_targets(split,role)



def load_frozen_pack(split,role):
    """Historical V1/V2 contract only; never a new candidate test entrypoint."""
    return load_frozen_v1_pack(split,role)
