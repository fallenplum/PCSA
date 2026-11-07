"""Regression tests for signed local kernels and preregistered factor signs."""
import numpy as np
import torch
from scripts.self_reference_selection.model import selection_kernel
from scripts.self_reference_selection.independent_review import numpy_kernel
from scripts.self_reference_selection.report import factor_coefficients,linear_intervals
from scripts.self_reference_selection import common as c


def test_kernel_matches_independent_serial_signed_expansion():
    rng=np.random.default_rng(33)
    d=rng.uniform(.01,.2,(2,15,4))
    a=-rng.uniform(.1,2,4)
    b=rng.normal(size=(2,15,4));cv=rng.normal(size=(2,15,4))
    actual=selection_kernel(*(torch.tensor(v) for v in (d,a,b,cv))).numpy()
    expected=numpy_kernel(dict(delta=d,A=a,B=b,C=cv))
    np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=1e-13)
    assert (actual<0).any()


def test_factor_coefficients_recover_main_pair_and_triple_effects():
    terms=factor_coefficients()
    assert len(terms)==7
    for expected,operator in [('E_delta',lambda d,b,cv:10-2*d),
                              ('I_delta_B',lambda d,b,cv:10-2*d*b),
                              ('I_delta_B_C',lambda d,b,cv:10-2*d*b*cv)]:
        values={}
        for arm in c.FACTOR_ARMS:
            bits=(0,0,0) if arm=='PM16' else tuple(map(int,arm[-3:]))
            values[arm]=operator(*bits)
        effect=sum(terms[expected][a]*v for a,v in values.items())
        assert effect==2.
    assert all(sum(v.values())==0 for v in terms.values())


def test_primary_interval_includes_bonferroni_and_preserves_positive_gain():
    means=np.zeros((10,3));means[0]=3.;means[7]=2.
    draws=np.repeat(means[None],10000,axis=0)
    out=linear_intervals(means,draws,{'PM16':1,'SR-111':-1},True)
    assert out['MAPE']['estimate']==1.
    assert out['MAPE']['conditional_Bonferroni_98p333333']['coverage']==1-.05/3
