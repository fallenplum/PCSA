"""Read-only reference and phase barriers on synthetic four-split artifacts."""
from pathlib import Path
import numpy as np
import pytest
from scripts.mamba_query_observability import common as c,data


def synthetic_pack(source,role,metadata_dim,n=2):
    mask=np.ones((n,5000),bool);mask[:,:100]=False
    return dict(RAW=np.zeros((n,100,2,3,150),np.float32),S=np.zeros((n,100),np.float32),
        soh_mask=np.ones((n,100),bool),point_mask=np.ones((n,100,2,150),bool),
        metadata=np.ones((n,metadata_dim),np.float64),anchor=np.zeros(n,np.float32),
        ids=np.array([source+'_'+role+'_'+str(i) for i in range(n)]),sources=np.repeat(source,n),
        split_groups=np.repeat('synthetic_protocol',n),target_encoded=np.ones((n,5000),np.float32),target_mask=mask)


@pytest.fixture
def refs(tmp_path,monkeypatch):
    for key,relative in [('PRIVATE','new/private'),('PUBLIC','new/public'),('V1_PRIVATE','old/private'),
                         ('COND_PRIVATE','condition'),('KERNEL_PRIVATE','kernel'),('V2_PRIVATE','old_v2/private')]:
        monkeypatch.setattr(c,key,tmp_path/relative)
    monkeypatch.setattr(c,'LOCK',tmp_path/'new/lock.json')
    monkeypatch.setattr(data,'validate_lineage',lambda:{'frozen':'old_parent'})
    old_isu={'splits':{}};old_matr={'splits':{}};archives={'ISU':[],'MATR':[]};saved={}
    for split in data.ISU_SPLITS+data.MATR_SPLITS:
        is_isu=split in data.ISU_SPLITS;source='ISU_ILCC' if is_isu else 'MATR';dim=2 if is_isu else 3
        entry={'roles':{}}
        for role in ('train','val','test'):
            pack=synthetic_pack(source,role,dim);saved[(split,role)]=pack
            root=c.COND_PRIVATE if is_isu and role!='test' else c.V1_PRIVATE
            path=root/'prefixes'/split/(role+'.npz')
            arrays=pack if role!='test' else {k:pack[k] for k in data.PREFIX_KEYS}
            c.save_npz(path,**arrays)
            key='test_prefix' if is_isu and role=='test' else role
            entry['roles'][key]=c.item(path,root)
            if role=='test':
                ap=c.V1_PRIVATE/'old_selected'/split/'Ridge_RAW_A.npz'
                c.save_npz(ap,**{k:pack[k] for k in (*data.TARGET_KEYS,'ids','sources','split_groups','anchor')},
                    queries=np.zeros((len(pack['ids']),128)))
                archives['ISU' if is_isu else 'MATR'].append({'split':split,'model':'Ridge_RAW_A','seed':None,
                    'path':str(ap),'sha256':c.sha(ap)})
        for name in ('prefix_scaler','metadata_scaler'):
            root=c.COND_PRIVATE if is_isu else c.KERNEL_PRIVATE
            path=root/'scalers'/split/(name+'.json');c.write(path,{'source_train_only':True})
            entry[name if is_isu else 'old_'+name]=c.item(path,root)
        (old_isu if is_isu else old_matr)['splits'][split]=entry
    c.write(c.V1_PRIVATE/'DATA_MANIFEST.json',old_isu);c.write(c.V1_PRIVATE/'MATR_DATA_MANIFEST.json',old_matr)
    c.write(c.COND_PRIVATE/'SPLITS.json',{'canonical_aliases':'frozen_ISU'})
    c.write(c.KERNEL_PRIVATE/'matr/SPLITS.json',{'canonical_aliases':'frozen_MATR'})
    for source,items in archives.items():c.write(c.V1_PRIVATE/(source+'_TEST_ARCHIVE_MANIFEST.json'),items)
    mirror={'splits':{}}
    for split,entry in {**old_isu['splits'],**old_matr['splits']}.items():
        isu=split in data.ISU_SPLITS
        roles={}
        for role in ('train','val','test_prefix'):
            key=role if isu or role!='test_prefix' else 'test'
            root='COND_PRIVATE' if isu and role!='test_prefix' else 'V1_PRIVATE'
            roles[role]={'root':root,**entry['roles'][key]}
        scalers={name:{'root':'COND_PRIVATE' if isu else 'KERNEL_PRIVATE',**entry[name if isu else 'old_'+name]}
            for name in ('prefix_scaler','metadata_scaler')}
        ap=next(x for x in archives['ISU' if isu else 'MATR'] if x['split']==split)
        target={'root':'V1_PRIVATE','path':Path(ap['path']).relative_to(c.V1_PRIVATE).as_posix(),'sha256':ap['sha256']}
        mirror['splits'][split]={'roles':roles,'scalers':scalers,'test_target_archive':target}
    c.write(c.V2_PRIVATE/'DATA_MANIFEST.json',mirror)
    return saved


def test_prepare_authenticates_identity_only_without_decoding_inputs_targets_or_mutating_old_globals(refs,monkeypatch):
    from scripts.battery_mamba_prefix_future import common as old_c
    old_paths=(old_c.ROOT,old_c.PRIVATE,old_c.PUBLIC)
    original=c.load_npz
    def identities_only(path,keys=None):
        assert keys==('ids','sources','split_groups')
        return original(path,keys)
    monkeypatch.setattr(c,'load_npz',identities_only)
    result=data.prepare()
    assert result['scalers_refitted'] is False and result['numeric_test_targets_decoded'] is False
    assert not result['new_raw_arrays_copied'] and set(result['splits'])=={'G1','G2','MG1','MG2'}
    identities=c.read(c.authenticated(c.PRIVATE,result['role_identities']))
    assert all(set(v['roles'])=={'train','val','test'} for v in identities['splits'].values())
    assert (old_c.ROOT,old_c.PRIVATE,old_c.PUBLIC)==old_paths
    assert data.prepare()==result


def test_source_arrays_targets_and_scalers_are_reused_exactly(refs):
    data.prepare()
    for split in data.ISU_SPLITS+data.MATR_SPLITS:
        for role in ('train','val'):
            old=refs[(split,role)];new=data.load_pack(split,role)
            assert all(np.array_equal(new[k],old[k]) for k in (*data.PREFIX_KEYS,*data.TARGET_KEYS))
            assert np.array_equal(new['query_cycles'],c.query_cycles())
        prefix=data.load_prefix(split,'test')
        assert not set(data.TARGET_KEYS)&set(prefix)
        assert all(np.array_equal(prefix[k],refs[(split,'test')][k]) for k in data.PREFIX_KEYS)


def test_new_test_seal_is_checked_before_any_npz_decode_and_is_phase_specific(refs,monkeypatch):
    data.prepare();c.write(c.LOCK,{'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json')})
    original=c.load_npz
    monkeypatch.setattr(c,'load_npz',lambda *a,**k:(_ for _ in ()).throw(AssertionError('must not open before seal')))
    with pytest.raises(RuntimeError,match='EXPLICIT_NEW_TEST_PHASE'):data.load_pack('G1','test')
    with pytest.raises(RuntimeError,match='MUST_BE_SEALED'):data.load_pack('G1','test',phase='P1')
    with pytest.raises(RuntimeError,match='SOURCE_MISMATCH'):data.load_pack('MG1','test',phase='P2')
    c.write(c.PUBLIC/'P1_SELECTION_COMPLETE.json',{'status':'COMPLETE','phase':'P1','lock_sha256':c.sha(c.LOCK)})
    with pytest.raises(RuntimeError,match='MUST_BE_SEALED'):data.load_pack('G1','test',phase='P2')
    monkeypatch.setattr(c,'load_npz',original)
    new=data.load_pack('G1','test',phase='P1')
    assert np.array_equal(new['target_encoded'],refs[('G1','test')]['target_encoded'])


def test_historical_P0_target_access_is_separate_from_new_predictor_barrier(refs):
    data.prepare();old=data.load_frozen_v1_pack('MG1','test')
    assert np.array_equal(old['target_mask'],refs[('MG1','test')]['target_mask'])
    with pytest.raises(RuntimeError,match='MUST_BE_SEALED'):data.load_pack('MG1','test',phase='P3')


def test_changed_old_artifact_or_new_locked_reference_fails_closed(refs):
    out=data.prepare();role=out['splits']['G1']['roles']['train']
    p=c.COND_PRIVATE/role['path'];p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(RuntimeError,match='ARTIFACT_HASH'):data.load_pack('G1','train')
    c.write(c.LOCK,{'data_manifest_sha256':'not_current'})
    with pytest.raises(RuntimeError,match='REFERENCE_CHANGED'):data.load_prefix('G2','train')


def test_target_id_and_anchor_cannot_silently_change_between_prefix_and_old_archive(refs):
    data.prepare();entry=data._entry('MG1');path=data._resolve(entry['test_target_archive'])
    z=c.load_npz(path);z['anchor'][0]=5;c.save_npz(path,**z)
    index=c.read(c.PRIVATE/'DATA_MANIFEST.json');index['splits']['MG1']['test_target_archive']['sha256']=c.sha(path)
    c.write(c.PRIVATE/'DATA_MANIFEST.json',index)
    with pytest.raises(RuntimeError,match='SUPPORT_CHANGED_anchor'):data.load_frozen_v1_pack('MG1','test')


def test_invalid_mask_fill_and_future_prefix_support_are_rejected(refs):
    pack=refs[('G1','train')];pack['point_mask'][0,0,0,0]=False;pack['RAW'][0,0,0,0,0]=1
    with pytest.raises(RuntimeError,match='MISSING_INPUT'):data._validate(pack,targets=True)
    pack['RAW'][0,0,0,0,0]=0;pack['target_mask'][0,0]=True
    with pytest.raises(RuntimeError,match='V1_1_TARGET'):data._validate(pack,targets=True)


def test_reconstructed_references_must_match_frozen_V2_contract(refs):
    mirror=c.read(c.V2_PRIVATE/'DATA_MANIFEST.json')
    mirror['splits']['G1']['roles']['train']['sha256']='changed_reference'
    c.write(c.V2_PRIVATE/'DATA_MANIFEST.json',mirror)
    with pytest.raises(RuntimeError,match='V2_FROZEN_REFERENCE_RECONSTRUCTION_CHANGED'):data.prepare()

