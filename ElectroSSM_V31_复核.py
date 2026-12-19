#!/usr/bin/env python3
"""Train_578 的 V3 复核。脚本从 PCSA 根目录运行。--self-test 不需要仓库或电池数据。
复用 71523c3 的 Stage 0。检查缓存中的工步顺序，评估已观测放电漂移的折外增量。
只对已观测前缀做特征提取，不在充电时预测同圈放电。无 Mamba 训练。
"""
from __future__ import annotations
import argparse, csv, json, os, sys, warnings
from pathlib import Path
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.stats import theilslopes, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

TRAIN_HASH = '56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1'
CORE = ('CALCE','HUST','ISU_ILCC','MATR','SNL','Stanford_2','Tongji')
ROOT = Path('/data1/chen_home/phase6_ce_mamba')
PREFIX = (10,25,50,100)
ALPHAS = (0.1,1.,10.,100.,1000.,10000.)
def write(path, rows):
    if not rows:
        raise ValueError(f'空结果 {path}')
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def scopes(dom):
    yield 'ALL_TRAIN_578',np.ones(len(dom),bool)
    yield 'CORE_7_POOLED',np.isin(dom,CORE)
    for d in sorted(set(dom)):
        yield d,dom==d

def classify(st,dt,t_ok):
    """不以首个工步下结论。严格顺序要求所有充电点均在所有放电点前。"""
    c,d = np.flatnonzero(st==0),np.flatnonzero(st==2)
    if min(c.size,d.size)<5:
        return 'insufficient'
    if d[-1]<c[0]:
        return 'dis_first'
    if d[0]<c[-1]:
        return 'interleaved'
    seg=dt[c[0]+1:d[-1]+1]
    if not t_ok or not np.all(np.isfinite(seg)&(seg>0)):
        return 'charge_first_bad_time'
    return 'charge_first_ok'

def audit(data,st,dt,t_ok):
    active=data['active_pair']
    cat=np.full(active.shape,'unused',dtype='U26')
    for i,c in np.argwhere(active):
        cat[i,c]=classify(st[i,c],dt[i,c],t_ok[i,c])
    rows=[]
    for mode,mask in [('raw',active),('matched',data['dis_curr_matched'])]:
        for S in PREFIX:
            ok=mask[:,:S]
            for scope,sel in scopes(data['ds_arr']):
                a=ok[sel]
                cs=cat[sel,:S]
                counts={k:int((a&(cs==k)).sum()) for k in
                        ['charge_first_ok','charge_first_bad_time','dis_first','interleaved','insufficient']}
                assert sum(counts.values())==int(a.sum())
                keep=a&(cs=='charge_first_ok')
                rows.append(dict(mode=mode,S=S,scope=scope,n_cells=int(sel.sum()),
                    active_cells=int(a.any(1).sum()),pairs=int(a.sum()),**counts,
                    ok_cells=int(keep.any(1).sum()),ok_3plus_cells=int((keep.sum(1)>=3).sum())))
    return rows,cat

def drift_stats(y,mask,S):
    """截至第 S 圈已观察到的匹配放电末值与每 100 圈的 Theil–Sen 斜率。"""
    n=len(y)
    vals=np.full((n,2),np.nan)
    quality=np.zeros((n,4))
    for i in range(n):
        t=np.flatnonzero(mask[i,:S]&np.isfinite(y[i,:S]))
        if t.size:
            vals[i,0]=y[i,t[-1]]
            quality[i]=[len(t)/S,(t[-1]-t[0])/S,(S-1-t[-1])/S,int(t.size>=3)]
        if t.size>=3:
            vals[i,1]=100*theilslopes(y[i,t],t)[0]
    return vals,quality

def transform(x,train,valid):
    a,b=x[train],x[valid]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.where(np.isfinite(a),a,np.nan),axis=0)
    med=np.where(np.isfinite(med),med,0.)
    a=np.where(np.isfinite(a),a,med)
    b=np.where(np.isfinite(b),b,med)
    sc=StandardScaler().fit(a)
    return sc.transform(a),sc.transform(b)

def oof(x,y,g,fold):
    """同一电池只占一行。外折固定为 V3 的五折，内折同样按工况选正则强度。"""
    pred=np.full(len(y),np.nan)
    pars=[]
    for f in np.unique(fold):
        tr,va=np.flatnonzero(fold!=f),np.flatnonzero(fold==f)
        assert not set(g[tr])&set(g[va])
        k=min(4,len(np.unique(g[tr])))
        if k<2:
            raise RuntimeError('有效工况组不足，无法进行嵌套分组交叉验证')
        loss=np.zeros(len(ALPHAS))
        for it,iv in GroupKFold(k).split(x[tr],groups=g[tr]):
            a,b=transform(x,tr[it],tr[iv])
            for j,alpha in enumerate(ALPHAS):
                model=Ridge(alpha=alpha).fit(a,y[tr[it]])
                loss[j]+=np.sum((y[tr[iv]]-model.predict(b))**2)
        alpha=ALPHAS[int(loss.argmin())]
        a,b=transform(x,tr,va)
        pred[va]=Ridge(alpha=alpha).fit(a,y[tr]).predict(b)
        pars.append((int(f),alpha))
    assert np.isfinite(pred).all()
    return pred,pars

def diff_interval(delta,group):
    """固定 OOF 预测，配对重抽工况组。正值为 MSE 降低，不能反映重新训练的全部波动。"""
    ids,inv=np.unique(group,return_inverse=True)
    if len(ids)<5:
        return np.nan,np.nan
    total=np.bincount(inv,weights=delta)
    size=np.bincount(inv)
    ii=np.random.default_rng(2024).integers(0,len(ids),size=(2000,len(ids)))
    stats=total[ii].sum(1)/size[ii].sum(1)
    return np.quantile(stats,[.025,.975])

def evaluate(data,ext,soh,lv,out):
    dom,g,fold=data['ds_arr'],data['ac_arr'],data['fold_id']
    y=data['y_dis']
    # 主口径复用 M1 同一放电倍率掩码，与 M3 的 raw 末值对照。
    mask=data['dis_curr_matched']
    rows,preds,params,cover,corr=[],[],[],[],[]
    for si,S in enumerate(PREFIX):
        v,q=drift_stats(y,mask,S)
        anchor=np.asarray(ext['a_S_by_S'][S],float).reshape(-1)
        z=np.column_stack((ext['z_by_S'][S],anchor,ext['soh_dyn_by_S'][S],q)).astype(float)
        mats={'base':z,'last':np.c_[z,v[:,0]],'slope':np.c_[z,v[:,1]],'both':np.c_[z,v]}
        drop=data['future_soh_drop'][:,si]
        for scope,sel in scopes(dom):
            for j,kind in enumerate(['last','slope']):
                use=sel&np.isfinite(v[:,j])&np.isfinite(drop)
                rho=np.nan
                if use.sum()>=4 and np.ptp(v[use,j])>0 and np.ptp(drop[use])>0:
                    rho=spearmanr(v[use,j],drop[use])[0]
                corr.append(dict(S=S,scope=scope,matched_stat=kind,n=int(use.sum()),rho_old_drop=rho))
        for H in (200,500):
            k=S+H-1
            if k>=soh.shape[1]:
                raise ValueError('SOH 长度不足')
            good=(data['eol_cyc']>=S+H)&lv[:,k]&np.isfinite(soh[:,k])&np.isfinite(anchor)
            for scope,sel in scopes(dom):
                use=sel&good
                cover.append(dict(S=S,H=H,scope=scope,n_all=int(sel.sum()),n_target=int(use.sum()),
                    n_last=int((use&np.isfinite(v[:,0])).sum()),n_slope=int((use&np.isfinite(v[:,1])).sum()),
                    n_groups=len(np.unique(g[use]))))
            if np.unique(g[good]).size<6 or np.unique(fold[good]).size<2:
                continue
            target=anchor[good]-soh[good,k]
            pp={}
            for kind,x in mats.items():
                pp[kind],alphas=oof(x[good],target,g[good],fold[good])
                params.extend(dict(S=S,H=H,kind=kind,fold=f,alpha=a) for f,a in alphas)
            for j,i in enumerate(np.flatnonzero(good)):
                preds.append(dict(S=S,H=H,cell_index=int(i),domain=dom[i],group=g[i],fold=fold[i],
                          target_drop=target[j],last_mV=v[i,0],slope_mV_per100=v[i,1],
                          **{'pred_'+key:val[j] for key,val in pp.items()}))
            for scope,sel in scopes(dom):
                m=sel[good]
                if not m.any():
                    continue
                for base,new in [('base','last'),('base','slope'),('base','both'),('last','both')]:
                    err0=(target[m]-pp[base][m])**2*1e6
                    err1=(target[m]-pp[new][m])**2*1e6
                    diff=err0-err1
                    lo,hi=diff_interval(diff,g[good][m])
                    rows.append(dict(S=S,H=H,scope=scope,n=int(m.sum()),n_groups=len(np.unique(g[good][m])),
                              control=base,add_to= new,mse_control_1e6=err0.mean(),mse_new_1e6=err1.mean(),
                              gain_1e6=diff.mean(),ci_low=lo,ci_high=hi))
    for name,values in [('coverage',cover),('matched_corr',corr),('paired_gain',rows),('cell_oof',preds),('alphas',params)]:
        write(out/(name+'.csv'),values)

def real_run(args):
    repo=args.repo.resolve()
    out=args.out.resolve()
    root=args.data.resolve()
    sys.path.insert(0,str(repo))
    import torch
    from scripts.phase_v3_feasibility import run_v3_feasibility as v3
    if tuple(v3.PREFIX_GRID)!=PREFIX:
        raise RuntimeError('版本不符，请复核前缀')
    cache=root/'cache'
    b=root/'phase6_bundle_notest.pt'
    im=cache/'intramamba_cache_notest.npz'
    meta=cache/'phase3x_raw_meta_ir.pt'
    temp=cache/'d3_causal_temp_notest.npz'
    data,pre=v3.build_train578_aligned_drift(str(b),str(im),str(meta),str(temp))
    if data['tr_sha']!=TRAIN_HASH or data['active_pair'].sum()!=55945 or data['dis_curr_matched'].sum()!=54402:
        raise RuntimeError('与 71523c3 训练集或倍率筛选不一致，先确认数据版本')
    out.mkdir(parents=True,exist_ok=False)
    with np.load(im,allow_pickle=False) as f:
        order,_=audit(data,f['train_step_id'],f['train_dt_sec'],f['train_time_cont_ok'])
    write(out/'order.csv',order)
    (out/'precheck.json').write_text(json.dumps(pre,indent=2,ensure_ascii=False),encoding='utf-8')
    bundle=torch.load(b,map_location='cpu',weights_only=False)
    tr=bundle['train']
    assert list(tr['file_name'])==data['train_files']
    rawmeta=torch.load(meta,map_location='cpu',weights_only=False)['train']
    with np.load(temp,allow_pickle=False) as f:
        temperature=f['train_temp'].astype(np.float32)
    ext=v3.extract_z_and_echem_for_split(tr,rawmeta,temperature,bundle['raw_r3_tr'])
    evaluate(data,ext,tr['soh_target'].numpy().astype(float),tr['soh_label_valid'].numpy().astype(bool),out)
    print(out)

def self_test():
    import tempfile
    for a,expect in [([0]*5+[1]+[2]*5,'charge_first_ok'),([2]*5+[0]*5,'dis_first'),
                     ([0]*4+[2]*6+[0],'interleaved'),([2,0],'insufficient')]:
        assert classify(np.array(a),np.ones(len(a)),True)==expect
    assert classify(np.r_[np.zeros(5),np.full(5,2)],np.zeros(10),True)=='charge_first_bad_time'
    rng=np.random.default_rng(731)
    n=60
    g=np.repeat(np.arange(n//2),2)
    fold=g%5
    mask=np.ones((n,100),bool)
    mask[:,:3]=False
    mask[0]=False
    slopes=rng.normal(size=n)
    y=slopes[:,None]*np.arange(100)[None,:]
    a,q=drift_stats(y,mask,10)
    assert np.isnan(a[0]).all() and np.allclose(a[1:,1],100*slopes[1:])
    y2=y.copy()
    y2[:,10:]=1e4
    assert np.allclose(a,drift_stats(y2,mask,10)[0],equal_nan=True)
    data=dict(ds_arr=np.array(['HUST']*n),ac_arr=g,fold_id=fold,y_dis=y,dis_curr_matched=mask,eol_cyc=np.full(n,601),
              active_pair=mask,future_soh_drop=np.tile(slopes[:,None],(1,4)))
    st=np.broadcast_to(np.r_[np.zeros(5),np.full(5,2)],(n,100,10))
    check,_=audit(data,st,np.ones_like(st),np.ones_like(mask))
    assert check[0]['charge_first_ok']==(n-1)*7
    ext=dict(a_S_by_S={s:np.ones(n) for s in PREFIX},z_by_S={s:np.zeros((n,2)) for s in PREFIX},
             soh_dyn_by_S={s:np.zeros((n,3)) for s in PREFIX})
    soh=1-slopes[:,None]*np.arange(601)[None,:]/1e4
    valid=np.ones_like(soh,dtype=bool)
    valid[2,209]=False
    data['eol_cyc'][3]=209
    with tempfile.TemporaryDirectory() as d:
        evaluate(data,ext,soh,valid,Path(d))
        with open(Path(d)/'paired_gain.csv',encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        assert all(float(r['gain_1e6'])>0 for r in rows if r['control']=='base' and r['add_to']=='slope')
        assert int(rows[0]['n'])==58
    print('合成数据自检通过。未加载真实电池数据。')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--repo',type=Path,default=Path.cwd())
    ap.add_argument('--data',type=Path,default=ROOT)
    ap.add_argument('--out',type=Path,default=Path('reports/phase_v31_review'))
    args=ap.parse_args()
    if args.self_test:
        self_test()
    else:
        real_run(args)
