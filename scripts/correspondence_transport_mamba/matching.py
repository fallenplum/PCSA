"""Fixed, label-free, adjacent-record monotone correspondence and prefix cache."""
from pathlib import Path
from contextlib import ExitStack
import math, time
import numpy as np
from . import common as c


def monotone_path(cost, current, previous, band=3):
    """Return row stochastic W and whether a full banded path was unavailable."""
    n,m=len(current),len(previous); w=np.zeros((15,15),np.float32)
    if not n or not m:return w,False
    dp=np.full((n,m),np.inf,np.float64);back=np.full((n,m),-1,np.int8)
    for a,j in enumerate(current):
        for b,l in enumerate(previous):
            if abs(int(j)-int(l))>band:continue
            if a==0 and b==0:dp[a,b]=cost[j,l];continue
            # Exact ties retain the first: diagonal, current, previous.
            options=(dp[a-1,b-1] if a and b else np.inf,
                     dp[a-1,b] if a else np.inf,dp[a,b-1] if b else np.inf)
            v=min(options); k=options.index(v)
            if np.isfinite(v):dp[a,b]=cost[j,l]+v;back[a,b]=k
    if not np.isfinite(dp[-1,-1]):
        common=np.intersect1d(current,previous);w[common,common]=1
        return w,True
    a,b=n-1,m-1
    while True:
        w[current[a],previous[b]]=1
        if a==b==0:break
        k=back[a,b]
        if k==0:a-=1;b-=1
        elif k==1:a-=1
        elif k==2:b-=1
        else:raise AssertionError('BROKEN_DP_BACKTRACE')
    w/=np.maximum(w.sum(-1,keepdims=True),1)
    return w,False


def prefix_correspondence(raw,point_mask):
    """raw already has authenticated source-train CHANNEL-POOLED scaling."""
    raw=np.asarray(raw);mask=np.asarray(point_mask,dtype=bool)
    if raw.shape[-4:]!=(100,2,150,3) or mask.shape!=raw.shape[:-1]:raise ValueError('VIQ_GEOMETRY')
    if not np.isfinite(raw[mask]).all():raise ValueError('NONFINITE_LEGAL_PREFIX')
    shape=mask.shape[:-1]+(15,10)
    patches=mask.reshape(shape);count=patches.sum(-1);valid=count>0
    z=np.where(mask[...,None],raw,0).reshape(raw.shape[:-2]+(15,10,3)).sum(-2)/np.maximum(count[...,None],1)
    u=np.arange(15,dtype=np.float64)/14
    position=.25*(u[:,None]-u[None,:])**2
    w=np.zeros(raw.shape[:-4]+(100,2,15,15),np.float32)
    features=np.zeros(raw.shape[:-4]+(100,2,15,7),np.float32)
    features[...,5]=count/10
    fallback=np.zeros(raw.shape[:-4]+(100,2),bool)
    for b in range(len(raw)):
        for k in range(1,100):
            for p in range(2):
                curr=np.flatnonzero(valid[b,k,p]);prev=np.flatnonzero(valid[b,k-1,p])
                if not len(curr) or not len(prev):continue
                cost=((z[b,k,p,:,None]-z[b,k-1,p,None,:])**2).mean(-1)+position
                ww,fb=monotone_path(cost,curr,prev);w[b,k,p]=ww;fallback[b,k,p]=fb
                pair=ww.sum(-1)>0
                features[b,k,p,:,0:3]=np.where(pair[:,None],z[b,k,p]-ww@z[b,k-1,p],0)
                features[b,k,p,:,3]=np.where(pair,u-ww@u,0)
                ent=-(ww*np.log(np.where(ww>0,ww,1))).sum(-1)/max(math.log(len(prev)),1)
                features[b,k,p,:,4]=np.where(pair,ent,0)
                features[b,k,p,:,6]=pair
    return dict(ct_w=w,ct_features=features,ct_fallback=fallback)


def scaler_contract(fold):
    path=c.legacy_root()/'.cache/state_dynamics_shared_flow_v1/data'/fold/'scaler.json'
    scaler=c.read(path);auth=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
    assert c.sha(path)==auth['folds'][fold]['scaler_sha256']
    assert scaler['fit_role']=='source_train_only' and scaler['point_index_specific'] is False
    assert scaler['schema']=='CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1'
    assert scaler['fit_axes']==['battery','provided_record','phase','storage_point']
    assert len(scaler['mean'])==len(scaler['scale'])==3 and all(v>0 for v in scaler['scale'])
    assert scaler['zero_variance_scale']==1.
    return dict(scaler_sha256=c.sha(path),matching_scale='reuse_identical_authenticated_source_train_global_3_channel_scaling',
        position_specific=False,zero_variance_scale=1.,future_records_used=False)


def attach_cache(pack,fold,role):
    path=c.PRIVATE/'correspondence'/fold/(role+'.npz')
    source=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold+'/'+role]['sha256']
    identity=dict(input_archive_sha256=source,scaler=scaler_contract(fold),matching_code_sha256=c.sha(Path(__file__)),
        algorithm=c.read(c.SPEC)['matching'],no_labels_or_future_support_used=True)
    receipt=path.with_suffix('.json')
    with ExitStack() as stack:
        deadline=time.monotonic()+300
        while True:
            try:
                stack.enter_context(c.process_lock(path.with_suffix('.lock')));break
            except BlockingIOError:
                if time.monotonic()>deadline:raise
                time.sleep(.1)
        if not receipt.exists():
            start=time.perf_counter();arrays=prefix_correspondence(pack['raw'],pack['point_mask'])
            c.save_npz(path,**arrays)
            c.write(receipt,dict(status='COMPLETE',identity=identity,archive_sha256=c.sha(path),
                seconds=time.perf_counter()-start,records=100,cells=len(pack['raw'])))
        saved=c.read(receipt);assert saved['identity']==identity and saved['archive_sha256']==c.sha(path)
    with np.load(path,allow_pickle=False) as archive:
        pack.update({k:archive[k].copy() for k in archive.files})
    return pack


def prepare_source_caches():
    rows={}
    for fold in c.FOLDS:
        for role in ('train','val'):
            path=Path(c.read(c.PRIVATE/'DATA_BINDINGS.json')[fold+'/'+role])
            auth=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold+'/'+role]
            assert c.sha(path)==auth['sha256']
            with np.load(path,allow_pickle=False) as archive:
                pack={key:archive[key].copy() for key in ('raw','point_mask')}
            attach_cache(pack,fold,role)
            receipt=c.PRIVATE/'correspondence'/fold/(role+'.json')
            rows[fold+'/'+role]=dict(receipt_sha256=c.sha(receipt),**c.read(receipt))
            del pack
    c.write(c.PUBLIC/'MATCHING_CACHE_MANIFEST.json',dict(status='SOURCE_PREFIX_CACHES_FROZEN',archives=rows,
        test_arrays_read=False,SOH_used_for_matching=False,future_support_used_for_matching=False))
