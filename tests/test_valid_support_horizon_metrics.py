import numpy as np
from scripts.valid_support_horizon import metrics

def test_native_mae_keeps_zero_target_when_positive_mape_empty():
    y=np.zeros((2,5000),np.float32);y[0,100]=-4
    pred=y.astype(np.float64);pred[:,100]+=1
    mask=np.zeros_like(y,dtype=bool);mask[:,100]=True
    summary,_=metrics.score(pred,y,mask,np.array(['synthetic_a','synthetic_b']),np.array(['x','y']))
    assert abs(summary['full']['mae']-.2)<1e-12
    assert summary['full']['batteries']==2
    assert summary['full']['mape_batteries']==1
    assert summary['full']['mape_points']==1

def test_domain_macro_not_point_or_battery_pooling():
    y=np.zeros((3,5000),np.float32);pred=np.zeros_like(y,dtype=np.float64)
    pred[0,100]=1;pred[1,100]=1;pred[2,100]=3
    mask=np.zeros_like(y,dtype=bool);mask[:,100]=True
    summary,_=metrics.score(pred,y,mask,np.array(['a','b','c']),np.array(['x','x','y']))
    assert abs(summary['full']['mae']-.4)<1e-12
