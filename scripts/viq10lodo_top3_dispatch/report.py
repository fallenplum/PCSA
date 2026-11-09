import json,hashlib
from pathlib import Path
import numpy as np
from scripts.viq10lodo import common as base
from scripts.viq10lodo_seed_extension import common as extension
from scripts.viq10lodo_top3_native import common as n
from scripts.viq10lodo_top3_ablation import common as a
from scripts.signal_only_4lodo_epo import metrics
from .main import ROOT,PRIVATE,PUBLIC,REPORT
def generate():
    assert (PUBLIC/'GLOBAL_SOURCE_SELECTIONS_SEALED.json').exists()
    units=[]
    for c in (n,a):
        for u in c.units():units.append((u,c.PRIVATE/'evaluations'/u['name']/'target.npz',c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')))
    old_units=base.units()
    for u in old_units:
        if u['seed']==2024 and u['arm'] in n.ARMS+('SR-111','Vanilla-Mamba2-Flow'):
            units.append((u,base.PRIVATE/'evaluations'/u['name']/'target.npz',base.PUBLIC/'evaluation_receipts'/(u['name']+'.json')))
    for u in extension.units():
        if u['seed'] in (31415,1234):units.append((u,extension.PRIVATE/'evaluations'/u['name']/'target.npz',extension.PUBLIC/'evaluation_receipts'/(u['name']+'.json')))
    old=ROOT.parent/'pcsa_sr_module_ablation_record100_20261108'
    for r in a.read(a.PUBLIC/'REUSE_AUTHENTICATION.json')['units']:
        u=dict(name=r['old_name'],arm=r['arm'],fold=r['fold'],seed=2024,action='reuse')
        units.append((u,old/'.cache/sr_module_ablation_record100_v1/evaluations'/u['name']/'target.npz',old/'results/sr_module_ablation_record100_v1/evaluation_receipts'/(u['name']+'.json')))
    assert len(units)==180 and len({(u['arm'],u['fold'],u['seed']) for u,_,_ in units})==180
    allrows=[];summary=[];index=[]
    for u,path,rp in units:
        receipt=base.read(rp)
        assert receipt['status']=='COMPLETE' and base.sha(path)==receipt['outputs']['target']['archive_sha256']
        with np.load(path,allow_pickle=False) as data:
            # Rebuild dense arrays independently from the retained 128 queries.
            dense=metrics.dense_from_queries(data['queries']);np.testing.assert_array_equal(dense,data['prediction'])
            score,rows=metrics.score(dense,data['target_encoded'],data['score_mask'],data['domains'],data['ids'])
        oldscore=receipt['outputs']['target']['scoring']
        for w in metrics.WINDOWS:
            for k in ('MAPE','MAE','RMSE'):
                if score[w][k] is not None:assert abs(score[w][k]-oldscore[w][k])<1e-10
        allrows.extend(dict(r,arm=u['arm'],fold=u['fold'],seed=u['seed']) for r in rows)
        summary.append(dict(arm=u['arm'],fold=u['fold'],seed=u['seed'],windows=score))
        index.append(dict(unit=u,archive_path=str(path),archive_sha256=base.sha(path),receipt_sha256=base.sha(rp)))
    base.write(PRIVATE/'PER_BATTERY_RISKS.json',allrows);base.write(PRIVATE/'AUTHENTICATED_ARRAY_INDEX.json',index)
    arms=tuple(sorted({r['arm'] for r in allrows}));by_domain={};overall={};by_seed={}
    for arm in arms:
        by_domain[arm]={};by_seed[arm]={}
        for fold in base.FOLDS:
            by_domain[arm][fold]={}
            for w in metrics.WINDOWS:
                rr=[r for r in allrows if r['arm']==arm and r['fold']==fold and r['window']==w]
                ids={r['battery_id'] for r in rr}
                paired={i:[r for r in rr if r['battery_id']==i] for i in ids}
                assert all({r['seed'] for r in v}=={31415,2024,1234} and len(v)==3 for v in paired.values())
                by_domain[arm][fold][w]=dict(cells=len(ids),**{k:float(np.mean([np.mean([r[k] for r in v]) for v in paired.values()])) if ids else None for k in ('MAPE','MAE','RMSE')})
        overall[arm]={w:{k:float(np.mean([by_domain[arm][d][w][k] for d in base.FOLDS if by_domain[arm][d][w][k] is not None])) for k in ('MAPE','MAE','RMSE')} for w in metrics.WINDOWS}
        for seed in (31415,2024,1234):by_seed[arm][str(seed)]={w:{k:float(np.mean([r['windows'][w][k] for r in summary if r['arm']==arm and r['seed']==seed and r['windows'][w][k] is not None])) for k in ('MAPE','MAE','RMSE')} for w in metrics.WINDOWS}
    comparisons={}
    for arm in arms:
        if arm=='SR-111':continue
        detail={};better=worse=equal=0
        for fold in base.FOLDS:
            detail[fold]={w:{k:by_domain[arm][fold][w][k]-by_domain['SR-111'][fold][w][k] if by_domain[arm][fold][w][k] is not None else None for k in ('MAPE','MAE','RMSE')} for w in metrics.WINDOWS}
            rr=[r for r in allrows if r['fold']==fold and r['window']=='full' and r['arm'] in (arm,'SR-111')]
            for i in {r['battery_id'] for r in rr}:
                left=np.mean([r['MAPE'] for r in rr if r['battery_id']==i and r['arm']==arm]);right=np.mean([r['MAPE'] for r in rr if r['battery_id']==i and r['arm']=='SR-111'])
                better+=int(left>right);worse+=int(left<right);equal+=int(left==right)
        comparisons[arm]=dict(control_minus_SR111=overall[arm]['full']['MAPE']-overall['SR-111']['full']['MAPE'],domains=detail,paired_battery_counts=dict(SR111_better=better,SR111_worse=worse,equal=equal),leave_one_domain_out={d:float(np.mean([detail[t]['full']['MAPE'] for t in base.FOLDS if t!=d])) for d in base.FOLDS})
    out=dict(status='COMPLETE',main_units=180,new_fits=92,reused_units=88,seeds=[31415,2024,1234],seed_selection='posthoc_SR111_target_results;conditional_analysis_not_unbiased_generalization_confirmation',input='first100_provided_records_VIQ_only',cohort=576,overall=overall,by_domain=by_domain,by_seed=by_seed,comparisons=comparisons,independent_array_replays=180,individual_battery_identifiers_public=False)
    base.write(PUBLIC/'FINAL_SUMMARY.json',out);base.write(PUBLIC/'UNIT_AGGREGATES.json',summary)
    lines=['# 三种子10LODO基线与模块消融','', '已完成92次新增训练，复用88个单元，共180个主评价单元。种子31415、2024、1234由历史SR-111目标域结果后选，本轮是条件比较，不能视作独立泛化确认。','', '输入为前100条提供记录的VIQ及point mask，不等于已认证的前100个物理循环。所有新增source选模封存后才统一评分target。','', '| 模型 | 十域等权MAPE % | native MAE | native RMSE |','|---|---:|---:|---:|']
    for arm in sorted(arms,key=lambda arm:overall[arm]['full']['MAPE']):
        r=overall[arm]['full'];lines.append(f"| {arm} | {r['MAPE']:.6f} | {r['MAE']:.6f} | {r['RMSE']:.6f} |")
    lines+=['','完整逐域、逐种子、六窗口、同电池改善比例及十次删一域描述性敏感性见FINAL_SUMMARY.json。逐电池风险、预测、标签和mask保存在私有工件中。', '', '优势：相同冻结队列、信息与监督支持下比较，保留原生source辅助目标，并对全部预测独立复算。局限：三种子按SR目标结果后选，域已有研发曝光，跨模型官方训练预算不同，NoCross参数量更少；这些差异须一并解释。']
    REPORT.mkdir(parents=True,exist_ok=True);(REPORT/'FINAL_REPORT.md').write_text(chr(10).join(lines)+chr(10),encoding='utf-8')
    print('ALL_180_UNITS_REPORTED',flush=True)
