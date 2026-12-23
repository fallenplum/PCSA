"""Train_578 折外预测的分跨度归因。只依赖 NumPy，不负责训练或构建折。
调用 split_gap(y, valid, stop, s, d_ref, d_alt) 传入单个电池、前缀及种子。
d_ref/d_alt 是相对锚点的 SOH 变化，索引 0 对应第 s+1 圈。正差值有利于 ref。
执行 python ElectroSSM_V5b_跨度归因.py --self-test 进行合成检查。
"""
import argparse
import numpy as np

BANDS = ((1,200),(201,500),(501,1000),(1001,None))

def split_gap(y, valid, stop, s, d_ref, d_alt):
    """stop 为最后一圈编号（含）。无合法锚点或未来标签时返回 None。
    contrib 对没有覆盖的区间为 0，band_gap 对空区间为 NaN。所有 MSE 乘 1e6。
    """
    y=np.asarray(y,dtype=float)
    v=np.asarray(valid,dtype=bool)
    d0,d1=[np.asarray(z,dtype=float) for z in (d_ref,d_alt)]
    s,end=int(s),min(int(stop),len(y))
    if not (y.ndim==v.ndim==d0.ndim==d1.ndim==1 and y.shape==v.shape and s>=1):
        raise ValueError('要求一维输入和从 1 开始的圈号')
    if s>=end or not v[s-1]:
        return None
    idx=np.flatnonzero(v[s:end])
    if not len(idx):
        return None
    if max(idx)>=min(len(d0),len(d1)):
        raise ValueError('预测没有覆盖全部有效标签，不能静默截断')
    target=y[s+idx]-y[s-1]
    e0=(d0[idx]-target)**2*1e6
    e1=(d1[idx]-target)**2*1e6
    if not (np.isfinite(e0).all() and np.isfinite(e1).all()):
        raise ValueError('有效点出现非有限值')
    gap=e1-e0
    h=idx+1
    n,contrib,band_gap=[],[],[]
    for lo,hi in BANDS:
        ix=(h>=lo)
        if hi is not None:
            ix&=(h<=hi)
        n.append(int(ix.sum()))
        contrib.append(float(gap[ix].sum()/len(idx)))
        band_gap.append(float(gap[ix].mean()) if ix.any() else np.nan)
    if sum(n)!=len(idx) or not np.isclose(sum(contrib),gap.mean(),rtol=1e-10,atol=1e-8):
        raise ArithmeticError('区间贡献未还原全轨迹差值')
    return dict(n=n,contrib=contrib,band_gap=band_gap,ref=float(e0.mean()),
                alt=float(e1.mean()),gap=float(gap.mean()))

def self_test():
    rng=np.random.default_rng(773)
    y=np.linspace(1.,.75,1600)
    v=np.ones_like(y,bool)
    zero=np.zeros(1500)
    for S in (10,25,50,100):
        for stop in [S, S+1,S+200,S+201,S+500,S+501,S+1000,S+1001,1500]:
            mask=rng.random(len(y))>.22
            mask[S-1]=True
            for j in (200,201,500,501,1000,1001):
                mask[S+j-1]=True
            d0=rng.normal(0,.05,size=1500)
            d1=rng.normal(0,.05,size=1500)
            res=split_gap(y,mask,stop,S,d0,d1)
            if res is None:
                assert not mask[S:stop].any()
                continue
            inds=np.flatnonzero(mask[S:stop])
            obs=y[inds+S]-y[S-1]
            expected=1e6*(np.mean((d1[inds]-obs)**2)-np.mean((d0[inds]-obs)**2))
            np.testing.assert_allclose(sum(res['contrib']),expected,rtol=1e-10,atol=1e-8)
    y.fill(1.)
    alt=zero.copy()
    alt[[199,200,499,500,999,1000]]=.001
    a=split_gap(y,v,1101,100,zero,alt)
    np.testing.assert_allclose(np.array(a['contrib'])*1001,[1,2,2,1])
    b=split_gap(y,v,300,100,zero,alt)
    assert b['n']==[200,0,0,0] and np.isnan(b['band_gap'][1]) and b['contrib'][1]==0
    v[99]=False
    assert split_gap(y,v,400,100,zero,alt) is None
    print('通过。已核对时间索引、截尾、缺标、分段边界、差值方向与加和恒等式。')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test()
    else:
        p.print_help()
