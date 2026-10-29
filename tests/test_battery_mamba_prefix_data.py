import numpy as np
import pytest
from scripts.battery_mamba_prefix_future import common as c,data,baselines

def pack(n=2,m=2,targets=False):
    rng=np.random.default_rng(5)
    out={'RAW':rng.normal(size=(n,100,2,3,150)).astype(np.float32),'S':rng.normal(size=(n,100)).astype(np.float32),
        'point_mask':np.ones((n,100,2,150),bool),'soh_mask':np.ones((n,100),bool),
        'metadata':rng.normal(size=(n,m)).astype(np.float64),'anchor':np.arange(n,dtype=np.float32),
        'ids':np.asarray(['synthetic'+str(i) for i in range(n)]),'sources':np.asarray(['ISU_ILCC']*n),
        'split_groups':np.asarray(['synthetic_group']*n)}
    if targets:out.update(target_encoded=np.zeros((n,5000),np.float32),target_mask=np.ones((n,5000),bool))
    return out

@pytest.mark.parametrize('m',[2,3])
def test_prefix_schema_and_own_anchor(m):
    p=pack(m=m,targets=True);assert data._validate(p,targets=True,metadata_dim=m) is p
    p['soh_mask'][0,99]=False
    with pytest.raises(RuntimeError,match='SOH100'):data._validate(p,targets=True,metadata_dim=m)

def test_original_missing_values_must_remain_zero():
    p=pack();p['point_mask'][0,1,0,2]=False;p['RAW'][0,1,0,:,2]=0
    data._validate(p)
    p['RAW'][0,1,0,0,2]=1
    with pytest.raises(RuntimeError,match='MISSING_RAW'):data._validate(p)

@pytest.mark.parametrize('dim',[882,883])
def test_budget_a_never_contains_metadata(dim):
    rng=np.random.default_rng(8);x=rng.normal(size=(3,dim)).astype(np.float64)
    artifact={'j0_indices':[1,521]};old=x.copy();changed=x.copy();changed[:,880:]=1e6
    for f,d in [('RAW',880),('S',520)]:
        assert baselines.matrix(x,'A',f,artifact).shape==(3,d)
        assert np.array_equal(baselines.matrix(x,'A',f,artifact),baselines.matrix(changed,'A',f,artifact))
        assert baselines.matrix(x,'B',f,artifact).shape==(3,d+dim-880)
    assert np.array_equal(x,old)

def test_guard_mapping_does_not_shift_metadata_into_s():
    x=np.arange(882,dtype=np.float64)[None,:];g={'j0_indices':[1,521,880]}
    y=baselines.matrix(x,'B','S',g)
    assert y.shape==(1,522) and y[0,1]==0 and y[0,520]==0 and y[0,521]==881
    assert baselines.matrix(x,'A','RAW',g).shape==(1,880)
    x[0,1]=np.inf
    with pytest.raises(RuntimeError,match='FP64'):baselines.matrix(x,'A','S',g)

def test_phase_test_label_barrier_precedes_any_array_read(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path/'public');monkeypatch.setattr(c,'LOCK',tmp_path/'lock.json')
    monkeypatch.setattr(c,'load_npz',lambda *a,**k:pytest.fail('blocked test entry must not decode arrays'))
    with pytest.raises(FileNotFoundError):data.load_pack('G1','test')
    with pytest.raises(FileNotFoundError):data.load_pack('MG1','test')
    c.write(c.LOCK,{'synthetic':True})
    c.write(c.PUBLIC/'MATR_SELECTION_COMPLETE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK)})
    with pytest.raises(FileNotFoundError):data.load_pack('G1','test')
    c.write(c.PUBLIC/'ISU_SELECTION_COMPLETE.json',{'status':'COMPLETE','lock_sha256':'changed'})
    with pytest.raises(RuntimeError,match='PHASE_SELECTION'):data.load_pack('G1','test')

def test_alpha_tie_prefers_larger_registered_value():
    risks=[{'alpha':a,'validation':{'full':{'mae':1.}}} for a in c.ALPHAS]
    assert baselines._choice(risks)==8

def test_whitelist_contains_no_future_status_or_targets():
    assert not {'target_encoded','target_mask','capacity_state','physical','soh_real'} & set(data.PREFIX_KEYS)
    assert set(data.PREFIX_KEYS)=={'RAW','S','soh_mask','point_mask','metadata','anchor','ids','sources','split_groups'}

def test_lazy_matr_reuses_existing_split_scalers_and_blocks_test(tmp_path,monkeypatch):
    new=tmp_path/'new';kernel=tmp_path/'kernel';bridge=tmp_path/'bridge';pub=tmp_path/'public'
    monkeypatch.setattr(c,'PRIVATE',new);monkeypatch.setattr(c,'KERNEL_PRIVATE',kernel)
    monkeypatch.setattr(c,'KERNEL_PUBLIC',tmp_path/'old_public');monkeypatch.setattr(c,'BRIDGE_PRIVATE',bridge)
    monkeypatch.setattr(c,'KERNEL_REPORT',tmp_path/'old_report')
    monkeypatch.setattr(c,'PUBLIC',pub);monkeypatch.setattr(c,'LOCK',tmp_path/'main_lock.json')
    c.write(c.LOCK,{'synthetic':True})
    c.write(c.KERNEL_PUBLIC/'MATR_SCOPE.json',{'status':'TWO_SPLIT_INTERNAL_PROTOCOL_HOLDOUT','feasible_splits':['MG1','MG2']})
    index={'splits':{}};p0={'cells':{}}
    for si,split in enumerate(('MG1','MG2')):
        base=kernel/'matr'/split
        scaler={'schema':'CANONICAL_PREFIX_MASKED_SOURCE_SCALER_V1','fit_role':'source_train_only',
            'delta_specific_scaler':False,'raw_mean':np.full((2,3),si).tolist(),
            'raw_std':np.ones((2,3)).tolist(),'soh_mean':.95+si*.05,'soh_std':.05}
        c.write(base/'prefix_scaler.json',scaler)
        for kind in ('feature_scaler','metadata_scaler'):c.write(base/(kind+'.json'),{'synthetic':True})
        m={'roles':{},'prefix_scaler':c.item(base/'prefix_scaler.json',kernel),
            'feature_scaler':c.item(base/'feature_scaler.json',kernel),'metadata_scaler':c.item(base/'metadata_scaler.json',kernel)}
        for role in ('train','val','test'):
            bid=split+'_'+role;soh=np.linspace(1,.9,100,dtype=np.float32)
            anchor=np.float32((soh[-1]-np.float32(.8))/np.float32(.2))
            raw=np.full((100,2,3,150),2.,np.float32);pm=np.ones((100,2,150),bool)
            c.save_npz(bridge/(bid+'.npz'),RAW=raw,point_mask=pm,soh_real=soh,soh_mask=np.ones(100,bool),anchor_encoded=np.asarray(anchor))
            c.save_npz(bridge/(bid+'_target.npz'),target_encoded=np.full(5000,7.,np.float32))
            p0['cells'][bid]={'prefix':c.item(bridge/(bid+'.npz'),bridge),'target':c.item(bridge/(bid+'_target.npz'),bridge)}
            arrays={'features':np.zeros((1,883),np.float64),'ids':np.asarray([bid]),'sources':np.asarray(['MATR']),
                'split_groups':np.asarray([role]),'anchor':np.asarray([anchor]),'target_mask':np.ones((1,5000),bool)}
            arrays['features'][0,880:]=[1.,2.,3.]
            if role!='test':arrays['target_encoded']=np.zeros((1,5000),np.float32)
            fp=base/(role+'.npz');c.save_npz(fp,**arrays);m['roles'][role]=c.item(fp,kernel)
        mp=base/'manifest.json';c.write(mp,m);index['splits'][split]=c.item(mp,kernel)
    c.write(kernel/'matr/DATA_MANIFEST.json',index);c.write(kernel/'matr/SPLITS.json',{'synthetic':True})
    c.write(bridge/'P0_DATA_MANIFEST.json',p0)
    scope=c.read(c.KERNEL_PUBLIC/'MATR_SCOPE.json')
    scope.update(data_manifest_sha256=c.sha(kernel/'matr/DATA_MANIFEST.json'),split_identity_sha256=c.sha(kernel/'matr/SPLITS.json'),
        source_lineage={'prefix_manifest_sha256':c.sha(bridge/'P0_DATA_MANIFEST.json')})
    c.write(c.KERNEL_PUBLIC/'MATR_SCOPE.json',scope)
    c.write(kernel/'DATA_MANIFEST.json',{'MATR_scope':scope})
    c.write(c.KERNEL_REPORT/'RESEARCH_LOCK.json',{'data_manifest_sha256':c.sha(kernel/'DATA_MANIFEST.json')})
    before=c.sha(kernel/'matr/MG1/prefix_scaler.json')
    out=data.prepare_matr();assert not out['scalers_refitted']
    assert c.sha(kernel/'matr/MG1/prefix_scaler.json')==before
    a=data.load_pack('MG1','train');b=data.load_pack('MG2','train')
    assert np.array_equal(a['metadata'],[[1.,2.,3.]]) and a['RAW'][0,0,0,0,0]==2 and b['RAW'][0,0,0,0,0]==1
    testpath=new/out['splits']['MG1']['roles']['test']['path']
    with np.load(testpath,allow_pickle=False) as z:assert 'target_encoded' not in z.files and 'target_mask' not in z.files
    with pytest.raises(FileNotFoundError):data.load_pack('MG1','test')
    c.write(pub/'MATR_SELECTION_COMPLETE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK)})
    test=data.load_pack('MG1','test');assert np.all(test['target_encoded']==7) and test['RAW'].shape==(1,100,2,3,150)
