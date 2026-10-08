import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from m3_diagnostics import diagnostic_row, trend_numpy, trend_group, quadrant, macro, unique_batteries


def test_units_origin_and_mask():
    target=np.zeros(5000); pred=np.zeros(5000); base=np.zeros(5000)
    pred[100:110]=.01; pred[500:]=-.02
    mask=np.ones(5000,dtype=bool); mask[100]=False
    row=diagnostic_row(pred,base,target,mask,np.zeros(100))
    assert row["startup_points"]==9
    assert abs(row["startup_signed_bias_soh_pp"]-.2)<1e-12
    assert abs(row["startup_mape_percent"]-.25)<1e-12
    assert abs(row["long_signed_bias_soh_pp"]+.4)<1e-12
    assert row["origin_actual_jump_soh_pp"] is None
    assert row["origin_correction_soh_pp"]==.2


def test_linear_observable_trend_and_sign():
    prefix=np.tile(np.arange(100)*-.001,(2,1))
    features=trend_numpy(prefix)
    np.testing.assert_allclose(features[:,:2],-1,rtol=0,atol=1e-10)
    np.testing.assert_allclose(features[:,2],0,atol=1e-12)
    assert trend_group(-1,[-.5,0])=="fast_decreasing"
    assert trend_group(.1,[-.5,0])=="slow_or_increasing"


def test_conflict_and_one_vote_per_physical_battery():
    assert quadrant(-.1,.2)=="short_harm_long_gain"
    assert quadrant(.1,-.2)=="short_gain_long_harm"
    assert quadrant(0,.1)=="tie"
    rows=[{"battery_id":"a","dataset":"d","gain":1.},{"battery_id":"a","dataset":"d","gain":-1.},
          {"battery_id":"b","dataset":"d","gain":2.}]
    result=unique_batteries(rows,["gain"])
    assert len(result)==2 and result[0]["gain"]==0 and result[0]["appearances"]==2


def test_domain_macro_is_not_battery_micro():
    rows=[{"dataset":"a","x":1.},{"dataset":"a","x":3.},{"dataset":"b","x":10.}]
    assert macro(rows,"x")==6.
