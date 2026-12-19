#!/usr/bin/env python3
"""V3.1b · 在 PCSA 的 504560f 仓库根目录，与 ElectroSSM_V31_复核.py 并排运行。

python ElectroSSM_V31b.py --self-test
python ElectroSSM_V31b.py --audit-only
python ElectroSSM_V31b.py

仅用 Train_578。--audit-only 用已经发布的汇总表，不需要训练缓存。
常规运行复用 V3.1 窗口和外折。主比较为 native / shared，flags 和 tuned 作敏感性检查。
native 保留 [0,1] 的覆盖特征，不以近零标准差缩放。flags 仅保留末值、斜率可用标志。
shared 在各外折用基准模型的内折最优 alpha，tuned 为每个模型单独选 alpha。
交互项为斜率 × 已知的材料类别与充、放电倍率，未使用数据集 ID。没有训练 Mamba。
"""
import argparse
import json
import sys
from pathlib import Path
import ElectroSSM_V31_复核 as v
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

HERE=Path(__file__).resolve().parent
CORE='CORE_7_POOLED'
NAMES=('base','last','slope','both','slope_cond','both_cond')
PAIRS=(('base','slope'),('last','both'),('base','slope_cond'),
       ('slope','slope_cond'),('last','both_cond'),('both','both_cond'))

def sensitivity_table(gain):
    """按域样本量还原七域评分。删域仅用于诊断，不重新训练。"""
    rows=[]
    for key,grp in gain.groupby(['S','H','control','add_to']):
        a=grp[grp.scope==CORE].iloc[0]
        parts=grp[grp.scope.isin(v.CORE)]
        if parts.n.sum()!=a.n:
            raise ValueError('分域样本数量不一致')
        for col in ['gain_1e6','mse_control_1e6','mse_new_1e6']:
            np.testing.assert_allclose(np.average(parts[col],weights=parts.n),a[col],atol=1e-6,rtol=1e-9)
        for d in v.CORE:
            keep=parts[parts.scope!=d]
            if len(keep)==len(parts) or not keep.n.sum():
                continue
            rem=np.average(keep.gain_1e6,weights=keep.n)
            rows.append(dict(S=key[0],H=key[1],control=key[2],add_to=key[3],omit_score_only=d,
                original_gain=a.gain_1e6,remaining_n=keep.n.sum(),
                remaining_gain=rem,sign_flip=bool(a.gain_1e6*rem<0),
                omitted_share_pct=100*(parts.loc[parts.scope==d,'mse_control_1e6']*
                                    parts.loc[parts.scope==d,'n']).sum()/(a.n*a.mse_control_1e6) if a.mse_control_1e6>0 else np.nan))
    return pd.DataFrame(rows)

def audit_old(root):
    result=sensitivity_table(pd.read_csv(root/'paired_gain.csv'))
    if len(result[['S','H','control','add_to']].drop_duplicates())!=32:
        raise ValueError('旧表缺少部分评分')
    print(result.query("control=='base' and add_to=='slope' and (omit_score_only=='SNL' or (S==100 and H==200 and omit_score_only=='MATR'))").round(3).to_string(index=False))
    return result

def design(x,q,drift,tr,va,mode):
    """训练折拟合所有插补及常规标准化。q 有自然尺度。保持无斜率时交互项为 0。"""
    if not (np.isfinite(q).all() and (q>=0).all() and (q<=1).all()):
        raise ValueError('覆盖率超出 [0,1]')
    X=np.c_[x,drift]
    ztr,zva=v.transform(X,tr,va)
    designs=[]
    for idx,z in ((tr,ztr),(va,zva)):
        quality=q[idx] if mode=='native' else np.isfinite(drift[idx]).astype(float)
        base=np.c_[z[:,:-2],quality]
        last,slope=z[:,-2].copy(),z[:,-1].copy()
        last[~np.isfinite(drift[idx,0])]=0.
        slope[~np.isfinite(drift[idx,1])]=0.
        # D3 的前五列是材料指示变量，第 10、11 列是 log1p 充放电倍率。
        flags=np.nan_to_num(x[idx,:5],nan=0.)
        cond=np.c_[flags,np.clip(z[:,9:11],-3,3)]
        interaction=slope[:,None]*cond
        mats={'base':base,'last':np.c_[base,last],'slope':np.c_[base,slope],
              'both':np.c_[base,last,slope],
              'slope_cond':np.c_[base,slope,interaction],
              'both_cond':np.c_[base,last,slope,interaction]}
        if not np.isfinite(mats['both_cond']).all():
            raise ValueError('特征含非有限值')
        designs.append(mats)
    return designs

def probes(x,q,drift,y,g,fold,mode):
    # 每种模型一次内层选参，同时计算同 alpha、独立 alpha 两种口径。
    pp={key:{n:np.full(len(y),np.nan) for n in NAMES} for key in ('shared','tuned')}
    logs=[]
    for f in np.unique(fold):
        tr,va=np.flatnonzero(fold!=f),np.flatnonzero(fold==f)
        if np.intersect1d(g[tr],g[va]).size:
            raise ValueError('工况组跨折')
        k=min(4,len(np.unique(g[tr])))
        if k<2:
            raise RuntimeError('内折工况组不足')
        losses={n:np.zeros(len(v.ALPHAS)) for n in NAMES}
        for it,iv in GroupKFold(k).split(tr,groups=g[tr]):
            a,b=design(x,q,drift,tr[it],tr[iv],mode)
            for n in NAMES:
                for j,alpha in enumerate(v.ALPHAS):
                    pred=Ridge(alpha=alpha).fit(a[n],y[tr[it]]).predict(b[n])
                    losses[n][j]+=np.sum((pred-y[tr[iv]])**2)
        best={n:v.ALPHAS[int(np.argmin(losses[n]))] for n in NAMES}
        a,b=design(x,q,drift,tr,va,mode)
        for n in NAMES:
            for rule,alpha in [('shared',best['base']),('tuned',best[n])]:
                p=Ridge(alpha=alpha).fit(a[n],y[tr]).predict(b[n])
                pp[rule][n][va]=p
                logs.append(dict(quality=mode,rule=rule,fold=int(f),model=n,alpha=alpha,n_valid=len(va),
                    max_abs_feature=float(np.abs(b[n]).max()),max_abs_q=float(np.abs(q[va]).max()),
                    max_abs_pred=float(np.abs(p).max()),max_abs_target=float(np.abs(y[va]).max()),
                    mse_1e6=float(np.mean((p-y[va])**2)*1e6)))
    for p in pp.values():
        assert all(np.isfinite(a).all() for a in p.values())
    return pp,logs

def score(pp,y,ds,groups):
    for rule,models in pp.items():
        for left,right in PAIRS:
            e0=(models[left]-y)**2*1e6
            e1=(models[right]-y)**2*1e6
            for scope,m in v.scopes(ds):
                if not m.any():
                    continue
                gain=e0[m]-e1[m]
                lo,hi=v.diff_interval(gain,groups[m])
                yield dict(rule=rule,control=left,add_to=right,scope=scope,n=int(m.sum()),
                    n_groups=len(np.unique(groups[m])),mse_control_1e6=e0[m].mean(),
                    mse_new_1e6=e1[m].mean(),gain_1e6=gain.mean(),ci_low=lo,ci_high=hi,
                    win_rate=float((gain>0).mean()),median_gain=float(np.median(gain)))

def run(args):
    out=args.out.resolve()
    data_root=args.data.resolve()
    old=args.old.resolve()
    sensitivity=audit_old(old)
    coverage=pd.read_csv(old/'coverage.csv')
    if out.exists():
        raise FileExistsError('已有输出，请用 --out 指定新的目录')
    import torch
    sys.path.insert(0,str(HERE))
    from scripts.phase_v3_feasibility import run_v3_feasibility as v3
    cache=data_root/'cache'
    bundle=data_root/'phase6_bundle_notest.pt'
    meta=cache/'phase3x_raw_meta_ir.pt'
    temp=cache/'d3_causal_temp_notest.npz'
    data,pre=v3.build_train578_aligned_drift(*map(str,(bundle,cache/'intramamba_cache_notest.npz',meta,temp)))
    if (data['tr_sha']!=v.TRAIN_HASH or data['active_pair'].sum()!=55945 or
        data['dis_curr_matched'].sum()!=54402 or tuple(v3.PREFIX_GRID)!=v.PREFIX):
        raise RuntimeError('训练集或筛选口径与 V3.1 不符')
    b=torch.load(bundle,map_location='cpu',weights_only=False)
    tr=b['train']
    assert list(tr['file_name'])==data['train_files']
    metadata=torch.load(meta,map_location='cpu',weights_only=False)['train']
    with np.load(temp,allow_pickle=False) as z:
        ext=v3.extract_z_and_echem_for_split(tr,metadata,z['train_temp'].astype(np.float32),b['raw_r3_tr'])
    soh=tr['soh_target'].numpy().astype(float)
    valid=tr['soh_label_valid'].numpy().astype(bool)
    dom=data['ds_arr']
    out.mkdir(parents=True,exist_ok=False)
    sensitivity.to_csv(out/'old_score_sensitivity.csv',index=False)
    rows,logs=[],[]
    for S in v.PREFIX:
        drift,q=v.drift_stats(data['y_dis'],data['dis_curr_matched'],S)
        anchor=np.asarray(ext['a_S_by_S'][S],float).reshape(-1)
        assert ext['z_by_S'][S].shape==(578,13)
        x=np.column_stack((ext['z_by_S'][S],anchor,ext['soh_dyn_by_S'][S])).astype(float)
        for H in (200,500):
            j=S+H-1
            good=(data['eol_cyc']>=S+H)&valid[:,j]&np.isfinite(soh[:,j])&np.isfinite(anchor)
            ref=coverage[(coverage.S==S)&(coverage.H==H)].set_index('scope')
            for scope,sel in v.scopes(dom):
                use=sel&good
                actual=[int(use.sum()),int(np.isfinite(drift[use,0]).sum()),int(np.isfinite(drift[use,1]).sum())]
                if list(ref.loc[scope,['n_target','n_last','n_slope']])!=actual:
                    raise ValueError(f'覆盖变化 {S=} {H=} {scope=}')
            y=anchor[good]-soh[good,j]
            g=data['ac_arr'][good]
            fold=data['fold_id'][good]
            for mode in ('native','flags'):
                pred,flog=probes(x[good],q[good],drift[good],y,g,fold,mode)
                logs.extend(dict(S=S,H=H,**r) for r in flog)
                rows.extend(dict(S=S,H=H,quality=mode,**r) for r in score(pred,y,dom[good],g))
            print(f'已完成 S={S} H={H}，训练集可评 {len(y)} 颗',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/'paired_gain.csv',index=False)
    tables=[sensitivity_table(part).assign(quality=mode,rule=rule)
            for (mode,rule),part in df.groupby(['quality','rule'])]
    pd.concat(tables,ignore_index=True).to_csv(out/'new_score_sensitivity.csv',index=False)
    pd.DataFrame(logs).to_csv(out/'fold_checks.csv',index=False)
    keep=df[(df.scope==CORE)&(df.quality=='native')&(df.rule=='shared')]
    keep.to_csv(out/'core_primary.csv',index=False)
    pre.update(dict(review='V3.1b',coverage_matches_v31=True,quality_modes=['native','flags'],
                    main_rule='shared',sensitivity_rule='tuned',source='504560f'))
    (out/'receipt.json').write_text(json.dumps(pre,indent=2,ensure_ascii=False),encoding='utf-8')
    print(out)

def self_test():
    rng=np.random.default_rng(1241)
    g=np.repeat(np.arange(50),2)
    fold=g%5
    x=np.zeros((len(g),14))
    x[:,0]=rng.integers(0,2,len(g))
    x[:,1]=1-x[:,0]
    drift=rng.normal(size=(len(g),2))
    y=(x[:,0]-x[:,1])*drift[:,1]*0.01
    q=np.ones((len(g),4))
    q[0,0]=0.995
    q[fold==3,0]=0.01
    tr,va=np.where(fold!=3)[0],np.where(fold==3)[0]
    bad=v.transform(q,tr,va)[1]
    assert np.max(np.abs(bad))>1000
    safe=design(x,q,drift,tr,va,'native')[1]['base'][:,-4:]
    assert np.max(np.abs(safe))<=1
    print(f'合成压力测试，旧版覆盖特征最大绝对值 {np.max(np.abs(bad)):.2f}，修订后 {np.max(np.abs(safe)):.2f}')
    drift[0,:]=np.nan
    for mode in ('native','flags'):
        pp,logs=probes(x,q,drift,y,g,fold,mode)
        for f in range(5):
            assert len({r['alpha'] for r in logs if r['fold']==f and r['rule']=='shared'})==1
        res=list(score(pp,y,np.repeat('MATR',len(y)),g))
        assert any(r['scope']==CORE and r['control']=='slope' and r['add_to']=='slope_cond'
                   and r['gain_1e6']>0 and r['rule']=='tuned' for r in res)
    print('合成自检通过。未使用真实电池数据。')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--data',type=Path,default=v.ROOT)
    ap.add_argument('--out',type=Path,default=HERE/'reports'/'phase_v31b')
    ap.add_argument('--old',type=Path,default=HERE/'reports'/'phase_v31_review')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--audit-only',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        self_test()
    elif args.audit_only:
        audit_old(args.old)
    else:
        run(args)
