"""Information-boundary and contrast tests, without datasets or optimization."""
import numpy as np
from scripts.normalized_clock_flow.diagnostic import clock_geometry
from scripts.normalized_clock_flow.report import CONTRASTS

def test_nonaffinity_distinguishes_linear_speed_from_shape():
    tau=np.linspace(.001,4.9,128);linear=2*tau;curved=tau+.3*tau*tau
    k,n=clock_geometry(np.stack([linear,curved]),tau)
    assert abs(k[0]-2)<1e-12 and n[0]<1e-12 and n[1]>.05

def test_affine_surrogate_does_not_take_labels_or_masks():
    import inspect
    assert list(inspect.signature(clock_geometry).parameters)==['T','tau']
    tau=np.linspace(.001,4.9,128);T=np.stack([tau+.3*tau*tau])
    a,b=clock_geometry(T,tau)
    aa,bb=clock_geometry(T[:,::-1],tau[::-1]);np.testing.assert_allclose(a,aa);np.testing.assert_allclose(b,bb)

def test_registered_contrast_direction():
    assert CONTRASTS['RATE_VS_COND']==('NC-COND','NC-RATE')
    assert CONTRASTS['GLOBAL_VS_COND']==('NC-COND','NC-GLOBAL')
    assert CONTRASTS['PM16_VS_COND']==('NC-COND','PM16')
    assert CONTRASTS['AQ_VS_COND']==('NC-COND','PA16-QUERY')
