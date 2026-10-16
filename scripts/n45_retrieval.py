"""Fixed source-only, masked, anchored retrieval. No neural forecasting model."""
import hashlib,re
import numpy as np

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def pack(dataset,stats,labels=True):
    rows=dataset.rows
    soh=np.stack([r['soh_prefix'].numpy() for r in rows]).astype(np.float64)*.2+.8
    result={'soh':soh,'anchor':soh[:,99], 'ids':[r['battery_id'] for r in rows],
        'domains':[r['dataset'] for r in rows]}
    # Fingerprints use only observed prefix, never targets or future masks.
    result['fingerprint']=[hashlib.sha256(r['curves'].numpy().tobytes()+r['soh_prefix'].numpy().tobytes()+r['cycle_mask'].numpy().tobytes()).hexdigest() for r in rows]
    result['canonical_id']=[re.sub(r'\.(pkl|pickle|npz)$','',x.replace('\\','/').split('/')[-1],flags=re.I).replace('-#','--').casefold() for x in result['ids']]
    if labels:
        result['target']=np.stack([r['target'].numpy() for r in rows]).astype(np.float64)*.2+.8
        result['mask']=np.stack([r['target_mask'].numpy() for r in rows]).astype(bool)
        result['mask'][:,:100]=False
    return result

def groups(packs):
    keys=[(k,i) for k,p in packs.items() for i in range(len(p['ids']))]
    parent=list(range(len(keys)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for n,(k,i) in enumerate(keys):
        for tag in ('canonical_id','fingerprint'):
            key=(tag,packs[k][tag][i])
            if key in seen:parent[root(n)]=root(seen[key])
            else:seen[key]=n
    members={}
    for n,key in enumerate(keys):members.setdefault(root(n),[]).append(key)
    out={k:['']*len(p['ids']) for k,p in packs.items()}
    for mm in members.values():
        name=hashlib.sha256('|'.join(sorted(packs[k]['ids'][i] for k,i in mm)).encode()).hexdigest()
        for k,i in mm:out[k][i]=name
    return out

def descriptors(x):
    t=np.linspace(0,1,100);t=t-t.mean()
    return np.stack([x[:,99],x[:,99]-x[:,:5].mean(1),x@t/(t@t)],1)

class Bank:
    def __init__(self,source,group):
        self.original_source_count=len(source['ids']);keep=[];used=set()
        for i in sorted(range(len(group)),key=lambda i:source['ids'][i]):
            if group[i] not in used:keep.append(i);used.add(group[i])
        self.keep=np.array(keep);self.group=np.array(group)[keep]
        self.ids=np.array(source['ids'])[keep];self.domains=np.array(source['domains'])[keep]
        self.soh=source['soh'][keep];self.anchor=source['anchor'][keep]
        self.mask=source['mask'][keep].copy()
        self.value=source['target'][keep]-self.anchor[:,None]
        self.value=np.where(self.mask,self.value,0.) # zero is algebraic neutral, not an imputed label.
        f=descriptors(self.soh);self.mean=f.mean(0);self.std=np.maximum(f.std(0),1e-6);self.f=(f-self.mean)/self.std
        self.center=self.soh-self.soh.mean(1,keepdims=True)
        self.center/=np.maximum(np.linalg.norm(self.center,axis=1,keepdims=True),1e-12)
        # Construct a derangement in index space from a random cyclic ordering.
        order=np.random.default_rng(4501).permutation(len(keep));self.permutation=np.empty(len(keep),int)
        self.permutation[order]=np.roll(order,1);assert np.all(self.permutation!=np.arange(len(keep)))

    def query(self,p,group,pearson=False,permuted=False):
        f=(descriptors(p['soh'])-self.mean)/self.std
        center=p['soh']-p['soh'].mean(1,keepdims=True)
        center/=np.maximum(np.linalg.norm(center,axis=1,keepdims=True),1e-12)
        corr=np.clip(center@self.center.T,-1,1)
        delta=(f[:,None,:]-self.f[None,:,:])**2
        sim=corr if pearson else -(delta[:,:,0]+delta[:,:,1:].mean(2)+1-corr)/3
        exclude=np.array(group)[:,None]==self.group[None,:]
        if permuted:exclude|=np.array(group)[:,None]==self.group[self.permutation][None,:]
        sim=np.where(exclude,-np.inf,sim)
        ix=np.argsort(-sim,axis=1,kind='stable')[:,:5]
        selected=np.take_along_axis(sim,ix,axis=1);assert np.isfinite(selected).all()
        w=np.exp((selected-selected.max(1,keepdims=True))/.1);w/=w.sum(1,keepdims=True)
        donors=self.permutation[ix] if permuted else ix
        masks=self.mask[donors];mass=(w[:,:,None]*masks).sum(1);count=masks.sum(1)
        valid=(count>=2)&(mass>=.2);valid[:,:100]=False
        residual=(w[:,:,None]*self.value[donors]*masks).sum(1)/np.maximum(mass,1e-12)
        pred=p['anchor'][:,None]+residual;pred[:,99]=p['anchor']
        return {'pred':pred,'valid':valid,'mass':mass,'count':count,'ix':ix,'donors':donors,'weights':w,'similarity':selected}

    def mean_prediction(self,p):
        count=self.mask.sum(0);res=(self.value*self.mask).sum(0)/np.maximum(count,1)
        pred=p['anchor'][:,None]+res[None,:];valid=np.broadcast_to(count>=2,pred.shape).copy();valid[:,:100]=False
        pred[:,99]=p['anchor'];return pred,valid,count

def blend(base,retrieved,valid,alpha=.25):
    result=base.copy();result[valid]=(1-alpha)*base[valid]+alpha*retrieved[valid]
    return result

def ridge(source,queries):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    scale=StandardScaler().fit(source['soh']);x=scale.transform(source['soh']);q=scale.transform(queries['soh'])
    out=np.broadcast_to(queries['anchor'][:,None],(len(q),5000)).copy()
    masks=source['mask'];groups={}
    for h in range(100,5000):groups.setdefault(masks[:,h].tobytes(),[]).append(h)
    fitted=0
    for key,hh in groups.items():
        valid=np.frombuffer(key,dtype=bool)
        if valid.sum()<2:continue
        y=source['target'][valid][:,hh]-source['anchor'][valid,None]
        model=Ridge(alpha=10.,fit_intercept=True,solver='cholesky').fit(x[valid],y)
        out[:,hh]+=np.asarray(model.predict(q)).reshape(len(q),len(hh));fitted+=len(hh)
    out[:,99]=queries['anchor'];return out,{'fitted_horizons':fitted,'fitted_parameters':fitted*101,'alpha':10,'fallback':'anchor prior if fewer than 2 source targets'}
