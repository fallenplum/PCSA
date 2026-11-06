"""FP64 masked linear-Gaussian factor teacher, fixed observed-coordinate mean."""
import hashlib
import numpy as np

class MaskedFactorTeacher:
    def __init__(self,rank=8,noise_floor=1e-4,ridge=1e-8,seed=20261106):
        self.rank=rank;self.noise_floor=noise_floor;self.ridge=ridge;self.seed=seed

    @staticmethod
    def clean(y,mask):
        y=np.asarray(y,dtype=np.float64);mask=np.asarray(mask,dtype=bool)
        if y.ndim!=2 or y.shape!=mask.shape:raise ValueError('LABEL_MASK_SHAPE')
        if not np.isfinite(y[mask]).all():raise ValueError('NONFINITE_OBSERVED_LABEL')
        return np.where(mask,y,0.),mask

    def posterior(self,y,mask):
        y,mask=self.clean(y,mask)
        if y.shape[1]!=len(self.mean):raise ValueError('QUERY_DIMENSION')
        mask=mask&self.eligible[None]
        eye=np.eye(self.rank,dtype=np.float64)
        gram=np.einsum('nq,qi,qj->nij',mask,self.basis,self.basis,optimize=True)/self.noise
        gram=(gram+gram.transpose(0,2,1))*.5
        sigma=np.linalg.solve(eye[None]+gram,np.broadcast_to(eye,gram.shape))
        sigma=(sigma+sigma.transpose(0,2,1))*.5
        rhs=(np.where(mask,y-self.mean,0.)@self.basis)/self.noise
        z=np.einsum('nij,nj->ni',sigma,rhs)
        info=eye[None]-sigma
        absent=~mask.any(1)
        z[absent]=0.;sigma[absent]=eye;info[absent]=0.
        return dict(code=z,covariance=sigma,information=(info+info.transpose(0,2,1))*.5,support=mask.sum(1))

    def fit(self,y,mask,iterations=100,callback=None):
        y,mask=self.clean(y,mask)
        self.eligible=mask.any(0)
        count=mask.sum(0)
        self.mean=np.divide(y.sum(0),count,out=np.zeros(y.shape[1]),where=count>0)
        residual=np.where(mask,y-self.mean,0.)
        total=int(mask.sum());variance=float(np.square(residual).sum()/max(total,1))
        rng=np.random.default_rng(self.seed)
        self.basis=rng.normal(size=(y.shape[1],self.rank))*.1*np.sqrt(max(variance,self.noise_floor)/self.rank)
        self.basis[~self.eligible]=0.
        self.noise=max(.5*variance,self.noise_floor)
        self.history=[]
        for iteration in range(iterations):
            post=self.posterior(y,mask);z=post['code']
            ezz=post['covariance']+z[:,:,None]*z[:,None,:]
            lhs=np.einsum('nq,nij->qij',mask,ezz,optimize=True)
            rhs=residual.T@z
            basis=np.linalg.solve(lhs+self.ridge*np.eye(self.rank)[None],rhs[...,None])[...,0]
            basis[~self.eligible]=0.
            linear=z@basis.T
            expected_square=np.einsum('qi,nij,qj->nq',basis,ezz,basis,optimize=True)
            expected_error=np.where(mask,residual**2-2*residual*linear+expected_square,0.)
            self.basis=basis
            self.noise=max(float(expected_error.sum()/max(total,1)),self.noise_floor)
            if not np.isfinite(self.basis).all() or not np.isfinite(self.noise):raise FloatingPointError('NONFINITE_TEACHER_EM')
            record=dict(iteration=iteration+1,noise_variance=self.noise,expected_observed_error=float(expected_error.sum()/max(total,1)))
            self.history.append(record)
            if callback is not None:callback(record)
        u,s,_=np.linalg.svd(self.basis,full_matrices=False)
        self.basis=u[:,:self.rank]*s[None,:self.rank]
        for j in range(self.rank):
            if self.basis[np.argmax(np.abs(self.basis[:,j])),j]<0:self.basis[:,j]*=-1
        self.basis[~self.eligible]=0.
        self.singular_values=s[:self.rank]
        self.variance_at_initialization=variance
        self.posterior(y,mask) # Validate final gauge; cached codes are always recomputed.
        return self

    def reconstruct(self,code):return self.mean+np.asarray(code)@self.basis.T
    def save(self,path):
        np.savez_compressed(path,mean=self.mean,basis=self.basis,noise=np.asarray(self.noise),eligible=self.eligible,
            rank=np.asarray(self.rank),singular_values=self.singular_values)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            t=cls(rank=int(a['rank']));t.mean=a['mean'].copy();t.basis=a['basis'].copy();t.noise=float(a['noise']);t.eligible=a['eligible'].copy();t.singular_values=a['singular_values'].copy()
        return t

def pilot_mask(ids,mask,query):
    visible=np.array(mask,dtype=bool,copy=True);hidden=np.zeros_like(visible)
    for i,name in enumerate(ids):
        legal=np.flatnonzero(mask[i]);n=len(legal)
        if n<5:continue
        interior=legal[1:-1]
        ordered=sorted(interior,key=lambda q:hashlib.sha256(('future_teacher_pilot_v1|'+str(name)+'|'+str(int(query[q]))).encode()).digest())
        size=min(max(1,int(np.floor(.2*n))),n-2,len(ordered))
        hidden[i,ordered[:size]]=True;visible[i,ordered[:size]]=False
    return visible,hidden

def information_summary(post):
    eig=np.linalg.eigvalsh(post['information'])
    trace=eig.sum(1);den=np.square(eig).sum(1)
    rank=np.divide(trace**2,den,out=np.zeros_like(trace),where=den>0)
    iso=np.eye(eig.shape[1])[None]*trace[:,None,None]/eig.shape[1]
    norm=np.linalg.norm(post['information'],axis=(1,2))
    anis=np.linalg.norm(post['information']-iso,axis=(1,2))/np.maximum(norm,1e-12)
    return eig,trace,rank,anis
