"""Necessary numeric and information-boundary checks without data-backed training."""
import numpy as np
from scripts.condition_generalization import ridge as r, common as c
from scripts.causal_delta_bridge.prefix import fit_source_scaler,apply_source_scaler

def test_ridge_unpenalized_intercept_and_unsupported_tail():
    x=np.asarray([[1.,-1.],[2.,0.],[4.,2.],[8.,4.]])
    anchor=np.asarray([.1,.2,.3,.4])
    y=np.zeros((4,5000));mask=np.zeros_like(y,dtype=bool)
    idx=c.query_indices()[0];mask[:,idx]=True;y[:,idx]=anchor+np.asarray([1.,1.5,2.,3.])
    co,inter,support,_=r.fit_grid(x,y,mask,anchor)
    xc=x-x.mean(0);yc=(y[:,idx]-anchor)-(y[:,idx]-anchor).mean()
    for i,a in enumerate(r.ALPHAS):
        expected=np.linalg.solve(xc.T@xc+a*np.eye(2),xc.T@yc)
        np.testing.assert_allclose(co[i,0],expected,atol=1e-10)
        np.testing.assert_allclose(inter[i,0],(y[:,idx]-anchor).mean()-x.mean(0)@expected,atol=1e-10)
    assert not co[:,1:].any() and not inter[:,1:].any() and not support[1:].any()

def test_scaler_uses_only_supported_prefix_and_preserves_own_anchor():
    raw=np.ones((100,2,3,150),np.float32);pm=np.ones((100,2,150),bool);pm[0]=False
    raw[0]=float('nan')
    row={'RAW':raw,'point_mask':pm,'soh_real':np.ones(100,np.float32),'soh_mask':np.ones(100,bool),
         'anchor_encoded':np.asarray((np.float32(1)-np.float32(.8))/np.float32(.2),np.float32)}
    sc=fit_source_scaler([row]); p=apply_source_scaler(row,sc)
    assert np.isfinite(p['RAW']).all() and not p['RAW'][0].any()
    assert p['anchor_encoded']==row['anchor_encoded']
    assert not p['physical'][:,1:].any()
