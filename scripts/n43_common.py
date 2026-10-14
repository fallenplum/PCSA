"""N43 information-condition study; no N42 module is reused or modified."""
from n40_common import *
import n40_common as inherited
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT=ROOT/'results/n43'; LOCK=ROOT/'configs/N43_INFORMATION_CONDITIONS_LOCK.json'
FEATURES=ROOT/'.cache/n42_inputs/prefix_operating_features.npz'
LABELS={'P0':'latest SOH','P1':'SOH history','P2':'SOH + static curves',
        'P3':'SOH + static + mean-reference evolution',
        'P4':'SOH + static + spectral-OT reference evolution',
        'P5':'SOH + static + Euclidean-medoid evolution',
        'P6':'SOH + static + wrong-battery OT evolution',
        'P7':'P4 + observed prefix conditions'}


def load_task(task):
    inherited.prior.n14.DATA_CACHE.clear()
    data,tr,va,te,path,audit=inherited.prior.load_task(task)
    lock=json.loads(LOCK.read_text());contract=lock['source_contracts'][taskname(task)]
    assert sha(path)==contract['corpus_sha256'] and audit==contract['split_audit']
    for role,ix in [('train',tr),('val',va),('inner',te)]:
        assert set(data['file_name'][ix].astype(str))==set(contract['ids'][role])
    return data,tr,va,te,audit


def operating(names,k):
    with np.load(FEATURES,allow_pickle=False) as a:
        ids={str(b):i for i,b in enumerate(a['file_name'])}
        ix=[ids[b] for b in names]
        valid=a['temperature_valid'][ix,:k]
        channels=np.stack([np.log1p(a['current_mean_abs_C_rate'][ix,:k]),
            np.log1p(a['current_p95_abs_C_rate'][ix,:k]),
            np.log(np.maximum(a['cycle_duration_seconds'][ix,:k],1.)),
            np.where(valid,a['temperature_mean_C'][ix,:k],np.nan),
            np.where(valid,np.log1p(np.maximum(a['temperature_std_C'][ix,:k],0)),np.nan),
            valid.astype(float)],-1).astype(np.float64)
    count=np.isfinite(channels).sum(1);total=np.nansum(channels,1)
    mean=np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)
    centered=np.where(np.isfinite(channels),channels-mean[:,None],0.)
    sd=np.sqrt(np.divide((centered**2).sum(1),count,out=np.full_like(total,np.nan),where=count>0))
    t=np.linspace(-1,1,k)[None,:,None];ok=np.isfinite(channels)
    slope=np.divide((centered*t).sum(1),(t*t*ok).sum(1),out=np.full_like(total,np.nan),where=(t*t*ok).sum(1)>0)
    return np.concatenate([mean,sd,slope],-1),channels


def reference_features(curves,tr):
    """Early8 curves, paper hyperparameters; fixed raw representation, no neural embedding."""
    x=curves.astype(np.float32)
    mean=x[tr].mean((0,1,3));std=x[tr].std((0,1,3));std=np.maximum(std,1e-6)
    x=(x-mean[None,None,:,None])/std[None,None,:,None]
    u=x.reshape(len(x),x.shape[1],3,15,20).mean(-1).reshape(len(x),x.shape[1],45)
    e=x[:,:8]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # rFFT along the unchanged within-cycle resampled INDEX axis, not physical time.
    xt=torch.from_numpy(e).to(device);xt=xt-xt.mean(-1,keepdim=True)
    psd=torch.fft.rfft(xt,dim=-1).abs().square()
    psd=torch.nn.functional.adaptive_avg_pool1d(psd.flatten(0,2).unsqueeze(1),24).reshape(len(x),8,72)
    psd=psd+1e-8;psd=psd/psd.sum(-1,keepdim=True)
    f=torch.arange(24,device=device).float()/23
    freq=f.repeat(3);channel=torch.arange(3,device=device).repeat_interleave(24)
    cost=(freq[:,None]-freq[None,:]).square()+.25*(channel[:,None]!=channel[None,:]).float()
    kernel=torch.exp(-cost/.08);weighted=kernel*cost
    ai,bi=np.triu_indices(8,1);a=psd[:,ai].reshape(-1,72);b=psd[:,bi].reshape(-1,72)
    v=torch.ones_like(b);uu=torch.ones_like(a)
    for _ in range(50):
        uu=a/(v@kernel.T).clamp_min(1e-20)
        v=b/(uu@kernel).clamp_min(1e-20)
    dist=(uu*(v@weighted.T)).sum(-1).reshape(len(x),28)
    marginal=(uu*(v@kernel.T)-a).abs().sum(-1).max()
    d=torch.zeros(len(x),8,8,device=device);d[:,ai,bi]=dist;d[:,bi,ai]=dist
    med=d.sum(-1).argmin(-1);selected=d[torch.arange(len(x),device=device),:,med]
    weights=(-selected/.15).softmax(-1).cpu().numpy()
    rawearly=u[:,:8];eu=np.sqrt(((rawearly[:,:,None]-rawearly[:,None])**2).mean(-1))
    em=eu.sum(-1).argmin(-1);ew=np.exp(-eu[np.arange(len(x)),:,em]/.15);ew/=ew.sum(-1,keepdims=True)
    refs={'mean':rawearly.mean(1),'ot':(rawearly*weights[:,:,None]).sum(1),'euclidean':(rawearly*ew[:,:,None]).sum(1)}
    diagnostics={'normalization_scope':'source-train curves observed at this K only',
        'curve_mean':mean.tolist(),'curve_std':std.tolist(),'OT_max_l1_marginal_error':float(marginal),
        'OT_mean_effective_cycles':float(np.mean(1/(weights**2).sum(1))),
        'OT_medoid_histogram':np.bincount(med.cpu().numpy(),minlength=8).tolist(),
        'OT_max_weight_mean':float(weights.max(1).mean()),
        'mean_OT_vs_arithmetic_reference_l2':float(np.sqrt(((refs['ot']-refs['mean'])**2).mean(-1)).mean()),
        'paper_defaults':{'cycles':8,'bins':24,'tau':.15,'sinkhorn_iterations':50,'cross_channel_cost':.25,'epsilon':.08},
        'distance':'expected ground cost under entropically regularized transport plan; diagonal set0',
        'adaptation':'fixed normalized raw V/I/Q spectra, not learned DITING embeddings; no tri-coupled module',
        'weights_sha256':hashlib.sha256(weights.tobytes()).hexdigest()}
    assert np.isfinite(weights).all() and np.allclose(weights.sum(1),1)
    return u,refs,diagnostics


def wrong_within_partition(values,domains,names,partitions):
    out=values.copy();single=0
    for part in partitions:
        for domain in sorted(set(domains[part])):
            ix=sorted([i for i in part if domains[i]==domain],key=lambda i:names[i])
            if len(ix)<2:single+=len(ix)
            else:out[ix]=values[np.roll(ix,1)]
    return out,single


def inputs(data,k,tr,partitions):
    names=data['file_name'].astype(str);domains=data['canonical_dataset_id'].astype(str)
    soh=data['soh_input'][:,:k].astype(np.float64)
    curves=data['cycle_curve_data'][:,:k,:3].astype(np.float32)
    u,refs,diag=reference_features(curves,tr)
    static=np.concatenate([u[:,:8].mean(1),u[:,-min(5,k):].mean(1)],-1)
    evolution={}
    bins=np.array_split(np.arange(k),4)
    for name,r in refs.items():
        evolution[name]=np.concatenate([(u[:,ix]-r[:,None]).mean(1) for ix in bins],-1)
    wrong,single=wrong_within_partition(evolution['ot'],domains,names,partitions)
    cond,_=operating(names,k)
    base=np.concatenate([soh,static],-1)
    values={'P0':soh[:,-1:], 'P1':soh, 'P2':base,
        'P3':np.c_[base,evolution['mean']], 'P4':np.c_[base,evolution['ot']],
        'P5':np.c_[base,evolution['euclidean']], 'P6':np.c_[base,wrong],
        'P7':np.c_[base,evolution['ot'],cond]}
    diag['wrong_control_singletons']=single
    return values,soh,diag


def target_arrays(data,k):
    y=data['soh_trajectory'].astype(np.float64)
    mask=data['trajectory_mask'].astype(bool).copy()
    assert np.array_equal(y[:,:100].astype(np.float32),data['soh_input'].astype(np.float32))
    mask[:,:100]=data['cycle_attn_mask'].astype(bool)&np.isfinite(data['soh_input'])
    mask[:,:k]=False
    positions=np.linspace(k,4999,128);indices=np.rint(positions).astype(int)
    anchor=data['soh_input'][:,k-1].astype(np.float64)
    return y,mask,positions,indices,anchor


def transform(x,tr):
    count=np.isfinite(x[tr]).sum(0)
    mean=np.divide(np.where(np.isfinite(x[tr]),x[tr],0).sum(0),count,out=np.zeros(x.shape[1]),where=count>0)
    filled=np.where(np.isfinite(x),x,mean)
    scaler=StandardScaler().fit(filled[tr]);a=scaler.transform(filled).astype(np.float32)
    assert np.isfinite(a).all()
    return a,hashlib.sha256(mean.tobytes()+scaler.mean_.tobytes()+scaler.scale_.tobytes()).hexdigest()


def ridge_queries(x,tr,y,mask,indices,anchor,alpha):
    v=mask[tr][:,indices];r=y[tr][:,indices]-anchor[tr,None]
    out=np.zeros((len(x),128));groups={};supported=[];params=0
    for j in range(128):groups.setdefault(np.packbits(v[:,j]).tobytes(),[]).append(j)
    for js in groups.values():
        keep=v[:,js[0]]
        if keep.sum()<5:continue
        model=Ridge(alpha=alpha,solver='cholesky').fit(x[tr][keep],r[keep][:,js])
        out[:,js]=model.predict(x).reshape(len(x),len(js));supported.extend(js)
        params+=(x.shape[1]+1)*len(js)
    assert 0 in supported
    last=0
    for j in range(128):
        if j in supported:last=j
        else:out[:,j]=out[:,last]
    return out,{'supported_queries':len(supported),'max_supported_cycle_index':float(indices[max(supported)]),
        'total_params':params,'unsupported_policy':'carry last supported query; all valid future points remain scored'}


def full_prediction(q,positions,anchor):
    return np.stack([np.interp(np.arange(5000),positions,v+anchor[i]) for i,v in enumerate(q)])


def metrics(full,y,mask,ix,names,domains,k):
    p=.8+.2*full;t=.8+.2*y;rows=[]
    for i in ix:
        valid=mask[i] & (t[i]>.01) & np.isfinite(t[i]);assert valid.any()
        err=np.abs(p[i]-t[i]);row={'battery_id':names[i],'domain':domains[i],
            'mape_percent':float(np.mean(err[valid]/t[i,valid])*100),'mae_soh_pp':float(err[valid].mean()*100),
            'future_points':int(valid.sum()),'common_post100_mape_percent':float(np.mean(err[valid&(np.arange(5000)>=100)]/t[i,valid&(np.arange(5000)>=100)])*100)}
        for h in [50,100,200]:
            j=k-1+h;row[f'tau{h}_mape_percent']=float(100*err[j]/t[i,j]) if valid[j] else None
        rows.append(row)
    macro=float(np.mean([np.mean([r['mape_percent'] for r in rows if r['domain']==d]) for d in set(domains[ix])]))
    return rows,macro
