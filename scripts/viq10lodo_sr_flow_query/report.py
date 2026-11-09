from collections import defaultdict
from pathlib import Path
import shutil
import time
import numpy as np
from . import common as c
from scripts.common_flow_state_encoder_factorial.evaluate import load_archive,check_cohort,score_archive
from scripts.mamba_flow_fair_confirmation.replay import Checks
from scripts.signal_only_4lodo_epo import metrics


def native(values):
    return (np.float32(.8)+np.float32(.2)*values.astype(np.float32)).astype(np.float64)


def generate():
    c.verify_source_seal()
    started=time.time();checks=Checks();rows=[];components=[];units=[];authentication=[];packs={}
    entries=[]
    for unit in c.units():
        receipt_path=c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')
        receipt=c.read(receipt_path)
        entries.append(dict(arm='SR111-QUERY',unit=unit,
            archive=c.PRIVATE/'evaluations'/unit['name']/'target.npz',
            sha256=receipt['outputs']['target']['archive_sha256'],receipt_sha256=c.sha(receipt_path)))
    for row in c.read(c.PRIVATE/'FLOW_BINDINGS.json'):
        archive=c.ROOT/row['target_archive']
        if not archive.exists():
            assert c.sha(Path(row['target_origin']))==row['target_archive_sha256']
            shutil.copyfile(row['target_origin'],archive)
        entries.append(dict(arm='SR111-FLOW',unit=row['unit'],archive=archive,
            sha256=row['target_archive_sha256'],receipt_sha256=row['evaluation_receipt_sha256']))
    assert len(entries)==60
    for entry in entries:
        unit=entry['unit'];fold=unit['fold'];arm=entry['arm'];path=entry['archive']
        assert c.sha(path)==entry['sha256']
        if fold not in packs:packs[fold]=c.load_data(fold,'test')
        archive=load_archive(path);check_cohort(archive,packs[fold])
        scores,cells=score_archive(archive,checks,arm+'/'+fold+'/'+str(unit['seed']))
        rows.extend(dict(row,arm=arm,fold=fold,seed=unit['seed']) for row in cells)
        units.append(dict(arm=arm,fold=fold,seed=unit['seed'],windows=scores))
        authentication.append(dict(arm=arm,fold=fold,seed=unit['seed'],archive_sha256=entry['sha256'],receipt_sha256=entry['receipt_sha256']))
        prediction,truth=native(archive['prediction']),native(archive['target_encoded'])
        anchor,true_anchor=native(archive['learned_anchor']),native(archive['anchor_label_encoded'])
        for index,name in enumerate(archive['ids'].astype(str)):
            if archive['anchor_capacity_state'][index]!=1:continue
            a=float(anchor[index]-true_anchor[index])
            for window,(left,right) in metrics.WINDOWS.items():
                mask=archive['score_mask'][index].copy() & (truth[index]>.01)
                mask[:left-1]=False;mask[right:]=False
                if not mask.any():continue
                e=prediction[index,mask]-truth[index,mask];d=e-a
                assert abs(float(np.mean(e*e))-a*a-2*a*float(d.mean())-float(np.mean(d*d)))<1e-12
                components.append(dict(arm=arm,fold=fold,seed=unit['seed'],battery_id=str(name),window=window,
                    points=int(mask.sum()),anchor_error=a,anchor_MAE=abs(a),anchor_MSE=a*a,
                    change_MAE=float(np.abs(d).mean()),change_MSE=float(np.mean(d*d)),
                    cross_term=2*a*float(d.mean()),original_MSE=float(np.mean(e*e)),
                    true_anchor_oracle_MAE=float(np.abs(d).mean()),true_change_oracle_MAE=abs(a)))
    c.write(c.PRIVATE/'PER_BATTERY_RISKS.json',rows)
    c.write(c.PRIVATE/'PER_BATTERY_COMPONENTS.json',components)
    grouped=defaultdict(dict)
    for row in rows:
        key=(row['arm'],row['fold'],row['window'],row['battery_id'])
        assert row['seed'] not in grouped[key];grouped[key][row['seed']]=row
    averaged={}
    for key,values in grouped.items():
        assert set(values)==set(c.SEEDS)
        averaged[key]={risk:float(np.mean([v[risk] for v in values.values()])) for risk in ('MAPE','MAE','RMSE','signed_bias','level_MSE','centered_MSE')}
    arms=('SR111-FLOW','SR111-QUERY');domain={};overall={};by_seed={}
    for arm in arms:
        domain[arm]={}
        for fold in c.FOLDS:
            domain[arm][fold]={}
            for window in metrics.WINDOWS:
                values=[value for key,value in averaged.items() if key[:3]==(arm,fold,window)]
                domain[arm][fold][window]=dict(cells=len(values),**{
                    risk:float(np.mean([v[risk] for v in values])) if values else None
                    for risk in ('MAPE','MAE','RMSE','signed_bias','level_MSE','centered_MSE')})
        overall[arm]={window:{risk:float(np.mean([domain[arm][fold][window][risk] for fold in c.FOLDS
                    if domain[arm][fold][window]['cells']])) for risk in ('MAPE','MAE','RMSE')}
                    for window in metrics.WINDOWS}
        by_seed[arm]={str(seed):{window:{risk:float(np.mean([u['windows'][window][risk] for u in units
                    if u['arm']==arm and u['seed']==seed and u['windows'][window]['cells']]))
                    for risk in ('MAPE','MAE','RMSE')} for window in metrics.WINDOWS} for seed in c.SEEDS}
    rng=np.random.default_rng(20261110);replicates=np.zeros(10000);improved=0;worsened=0;joint=[]
    for fold in c.FOLDS:
        names=sorted(key[3] for key in averaged if key[:3]==('SR111-FLOW',fold,'full'))
        gains=np.array([averaged[('SR111-FLOW',fold,'full',name)]['MAPE']-averaged[('SR111-QUERY',fold,'full',name)]['MAPE'] for name in names])
        draws=rng.integers(0,len(gains),size=(10000,len(gains)))
        replicates+=gains[draws].mean(1)/10
        improved+=int((gains>0).sum());worsened+=int((gains<0).sum())
        for name in names:
            if ('SR111-FLOW',fold,'near',name) not in averaged or ('SR111-FLOW',fold,'tail',name) not in averaged:continue
            joint.append(tuple(averaged[('SR111-FLOW',fold,w,name)]['MAE']-averaged[('SR111-QUERY',fold,w,name)]['MAE'] for w in ('near','tail')))
    component_groups=defaultdict(list)
    for row in components:component_groups[(row['arm'],row['fold'],row['window'],row['battery_id'])].append(row)
    component_cells=defaultdict(list)
    fields=('anchor_MAE','anchor_error','anchor_MSE','change_MAE','change_MSE','cross_term','original_MSE',
            'true_anchor_oracle_MAE','true_change_oracle_MAE')
    for (arm,fold,window,name),values in component_groups.items():
        assert {v['seed'] for v in values}==set(c.SEEDS) and len(values)==3
        component_cells[(arm,fold,window)].append({field:float(np.mean([v[field] for v in values])) for field in fields})
    public_components={arm:{fold:{window:dict(cells=len(component_cells[(arm,fold,window)]),**{
        field:float(np.mean([v[field] for v in component_cells[(arm,fold,window)]]))
        if component_cells[(arm,fold,window)] else None for field in fields}) for window in metrics.WINDOWS}
        for fold in c.FOLDS} for arm in arms}
    newfits=[c.read(c.PUBLIC/'fits'/(unit['name']+'.json')) for unit in c.units()]
    assert all(row['status']=='COMPLETE' for row in newfits)
    summary=dict(status='COMPLETE',new_fits=30,reused_flow_controls=30,main_units=60,seeds=list(c.SEEDS),
        overall=overall,by_domain=domain,by_seed=by_seed,
        primary=dict(contrast='Flow_minus_Query_MAPE_pp',estimate=overall['SR111-FLOW']['full']['MAPE']-overall['SR111-QUERY']['full']['MAPE'],
                     conditional_CI95=np.quantile(replicates,[.025,.975]).tolist(),paired_cells=576,
                     improved_cells=improved,worsened_cells=worsened,equal_cells=576-improved-worsened),
        paired_near_tail=dict(cells=len(joint),both_improve=sum(a>0 and b>0 for a,b in joint),
            both_worsen=sum(a<0 and b<0 for a,b in joint),near_gain_tail_cost=sum(a>0 and b<0 for a,b in joint),
            near_cost_tail_gain=sum(a<0 and b>0 for a,b in joint)),
        component_diagnostics=public_components,
        successful_new_updates=sum(v['successful_updates'] for v in newfits),
        nonfinite_skips=sum(v['amp_skips'] for v in newfits),training_failures_final=0,
        optimizer_updates_in_engineering_acceptance=0,
        parameters=dict(Flow=100525,Query=100517),
        independent_checks=checks.count,maximum_scoring_difference=checks.maximum_absolute_difference,
        checkpoint_selection='source_only',end_to_end_common_parameters_can_drift=True,
        historical_target_exposure_and_posthoc_seed_selection=True,
        original_target_support_retained=True,oracle_metrics_in_baseline_ranking=False,seconds=time.time()-started)
    c.write(c.PUBLIC/'FINAL_SUMMARY.json',summary)
    c.write(c.PUBLIC/'UNIT_AGGREGATES.json',units)
    c.write(c.PUBLIC/'FINAL_ACCEPTANCE.json',dict(status='PASS',arrays_replayed=60,units=authentication,
        independent_checks=checks.count,maximum_scoring_difference=checks.maximum_absolute_difference))
    lines=['# SR-111编码器下Flow与普通时间Query的匹配比较','',
        '新增30次Query正式训练，复用30个认证Flow控制。所有新source选模封存后统一评价目标。参数量分别为100517和100525，输入、原anchor定义及监督、共享参数初值、BOTH损失与训练预算一致。端到端训练后的表示与anchor数值允许变化。','',
        '| 模型 | 十域等权MAPE % | native MAE | native RMSE |','|---|---:|---:|---:|']
    for arm in arms:
        v=overall[arm]['full'];lines.append(f"| {arm} | {v['MAPE']:.6f} | {v['MAE']:.6f} | {v['RMSE']:.6f} |")
    lines+=['',f"Flow减Query的MAPE差为{summary['primary']['estimate']:+.6f}个百分点，95%条件区间为{summary['primary']['conditional_CI95']}。",'',
        '| 域 | Flow MAPE % | Query MAPE % |','|---|---:|---:|']
    for fold in c.FOLDS:lines.append(f"| {fold} | {domain[arms[0]][fold]['full']['MAPE']:.6f} | {domain[arms[1]][fold]['full']['MAPE']:.6f} |")
    lines+=['','JSON保留十域、三种子、六窗口、逐电池改善数、同电池近远端交换及anchor/变化量分解。分量oracle保持独立诊断口径，未放入正式模型排名。','',
        '本对照检验固定时间查询头替换后的端到端结果。共享初值不保证训练完成后编码器或anchor相同，结果不能单独归因于某个已训练固定表示上的解析Flow。Query使用原仓库50→22→1普通共享读出，输入为16维state、16维mean、16维log1p(rate)及已知时间坐标；保留所有生成器参数的实际梯度路径。','',
        '仍使用前100条provided records，物理循环编号尚未完成严格认证，上游phase mask的静态容量阈值依赖继续披露。三个种子由既有SR目标结果后选，域已有研发曝光。配对电池bootstrap在固定域与已拟合种子条件下解释，未覆盖完整训练随机性及历史搜索。']
    (c.REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('ALL60_FLOW_QUERY_UNITS_REPORTED',flush=True)
