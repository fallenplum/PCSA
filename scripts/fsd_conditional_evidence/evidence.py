"""FP64 natural-parameter identities using only B and observation-space solves."""
import numpy as np
def natural_parameters(B,mean,noise,y,mask):
    y=np.asarray(y,dtype=np.float64);mask=np.asarray(mask,dtype=bool)
    if not np.isfinite(y[mask]).all():raise ValueError('NONFINITE_LEGAL_OBSERVATION')
    b=np.asarray(B,dtype=np.float64)[mask];t=y[mask]-np.asarray(mean)[mask];r=B.shape[1]
    if len(t)==0:return dict(mu=np.zeros(r),C=np.zeros((r,r)),kappa=0.,logdet=0.,support=0)
    R=b@b.T+float(noise)*np.eye(len(b))
    solved=np.linalg.solve(R,np.column_stack((b,t)))
    C=b.T@solved[:,:r];mu=b.T@solved[:,r]
    sign,logdet=np.linalg.slogdet(R)
    if sign!=1:raise FloatingPointError('NON_POSITIVE_OBSERVATION_COVARIANCE')
    return dict(mu=mu,C=(C+C.T)*.5,kappa=float(t@solved[:,r]),logdet=float(logdet),support=len(t))
def code_scores(u,parameters,B,mean,y,mask):
    u=np.asarray(u,dtype=np.float64);p=parameters
    quadratic=float(u@p['C']@u-2*u@p['mu']+p['kappa'])
    # No clipping: retain roundoff, disclose scale, and fail on material negativity.
    if quadratic < -2e-8*(1+abs(p['kappa'])):raise FloatingPointError('NEGATIVE_MAHALANOBIS_QUADRATIC')
    support=p['support']
    e=(np.asarray(mean)+np.asarray(B)@u-np.asarray(y))[mask]
    return dict(NLL=.5*(quadratic+p['logdet']+support*np.log(2*np.pi)),
        NLL_per_observation=.5*(quadratic+p['logdet']+support*np.log(2*np.pi))/support if support else None,
        query_MSE=float(np.square(e).mean()) if support else None,query_MAE=float(np.abs(e).mean()) if support else None,
        observable_gradient_residual=float(np.linalg.norm(p['C']@u-p['mu'])),support=support,
        evidence_without_constant=float((u@p['C']@u-2*u@p['mu'])/len(u)))
