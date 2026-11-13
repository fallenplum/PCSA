"""Preregistered primary contrasts and complete three-factor mechanism analysis."""
import csv
from itertools import product
import numpy as np
from . import common as c
from scripts.common_flow_state_encoder_factorial import report as shared

WINDOWS, METRICS = shared.WINDOWS, shared.METRICS
GROUPS = {'MATCHED_TWO': c.SEEDS, 'SEED3407': (3407,), 'SEED2024': (2024,)}
PRIMARY = {'G_base': 'PM16', 'G_norm': 'NORM', 'G_fusion': 'FUSE'}


def csv_write(name, rows):
    assert rows
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (c.PUBLIC/(name+'.csv')).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


class Tables(shared.Tables):
    def __init__(self, units=None):
        units = c.units() if units is None else units
        self.units = {(u['arm'], u['seed'], u['fold']):u for u in units}
        assert set(self.units) == set(product(c.ARMS, c.SEEDS, c.FOLDS)) and len(units) == 80
        self.cache = {}

    def cells(self, arm, seeds, role='target', window='full'):
        # Reuse the original aggregation, with this stage's private artifact root.
        saved = shared.c
        try:
            shared.c = c
            return super().cells(arm, seeds, role, window)
        finally:
            shared.c = saved


def factor_coefficients():
    """Risk coefficients, with positive meaning error reduction or synergy."""
    factors = {name:{} for name in ('E_delta','E_B','E_C','I_delta_B','I_delta_C','I_B_C','I_delta_B_C')}
    for bits in product((0,1), repeat=3):
        arm = 'PM16' if bits == (0,0,0) else 'SR-' + ''.join(map(str,bits))
        for index, name in enumerate(('E_delta','E_B','E_C')):
            factors[name][arm] = (1-2*bits[index])/4
        for i,j,name in ((0,1,'I_delta_B'),(0,2,'I_delta_C'),(1,2,'I_B_C')):
            factors[name][arm] = -(1-2*bits[i])*(1-2*bits[j])/2
        # Change in pair synergy when the third factor is enabled.
        factors['I_delta_B_C'][arm] = float(np.prod([1-2*b for b in bits]))
    return factors


def bootstrap_risks(table):
    data = {a:table.cells(a,c.SEEDS) for a in c.ARMS}
    for arm in c.ARMS:
        shared.assert_matched(data['PM16'], data[arm])
    rng = np.random.default_rng(20261107)
    means, samples = [], []
    for fold in c.FOLDS:
        names = sorted(data['PM16'][fold])
        values = np.asarray([[[data[a][fold][name][m] for m in ('MAPE','MAE','RMSE')]
                              for a in c.ARMS] for name in names])
        index = rng.integers(len(names),size=(10000,len(names)))
        draws = np.empty((10000,len(c.ARMS),3))
        for a in range(len(c.ARMS)):
            for metric in range(3):
                draws[:,a,metric] = values[:,a,metric][index].mean(1)
        means.append(values.mean(0));samples.append(draws)
    return np.mean(means,0), np.mean(samples,0)


def linear_intervals(means, samples, coefficients, primary=False):
    vector = np.asarray([coefficients.get(arm,0.) for arm in c.ARMS])
    estimates, draws = vector @ means, np.einsum('a,ram->rm',vector,samples)
    result = {}
    for index,metric in enumerate(('MAPE','MAE','RMSE')):
        result[metric] = dict(estimate=float(estimates[index]))
        for coverage, label in ((.95,'conditional_95'), (1-.05/3,'conditional_Bonferroni_98p333333')):
            if not primary and label != 'conditional_95':
                continue
            tail = (1-coverage)/2
            lower,upper = np.quantile(draws[:,index],[tail,1-tail])
            result[metric][label] = dict(lower=float(lower),upper=float(upper),coverage=coverage)
    return result


def all_intervals(table):
    means, samples = bootstrap_risks(table)
    primary = {name:linear_intervals(means,samples,{control:1.,'SR-111':-1.},True)
               for name,control in PRIMARY.items()}
    factors = {name:linear_intervals(means,samples,coefficients)
               for name,coefficients in factor_coefficients().items()}
    return dict(primary=primary,factorial_exploratory=factors,
        bootstrap=dict(replicates=10000,seed=20261107,all_ten_models_share_draws=True,
            unit='paired_provided_battery_within_fixed_domain_after_seed_risk_average',
            includes_full_training_randomness=False, historical_target_development_exposure=True),
        factorial_coefficients=factor_coefficients())


def generate():
    c.verify_lock();c.verify_diagnostic_seal()
    table = Tables()
    domain, aggregate, ledger, costs, contrasts, joint, source_domains = [], [], [], [], [], [], []
    for unit in c.units():
        receipt = c.read(c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json'))
        assert receipt['status']=='COMPLETE' and not receipt['target_used_for_selection']
        fit_path = (c.PUBLIC/'fits'/(unit['name']+'.json') if unit['action']=='new_train'
                    else c.base_binding(unit)['fit_receipt_path'])
        fit = c.read(fit_path)
        row = dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],
                   reused=unit['action']=='reuse',new_successful_updates=fit['successful_updates'] if unit['action']=='new_train' else 0,
                   original_successful_updates=fit['successful_updates'],selected_update=fit['selected_update'],
                   attempts=fit['attempts'],recovery_materializations=fit['recovery']['materialized'],
                   parameters=receipt['parameters'],checkpoint_sha256=fit['selected_checkpoint_sha256'])
        ledger.append(row)
        cost = dict(row,training_seconds=fit['training_seconds'],validation_seconds=fit['validation_seconds'],
                    peak_gpu_allocated_bytes=fit['peak_gpu_allocated_bytes'],peak_gpu_reserved_bytes=fit['peak_gpu_reserved_bytes'],
                    sample_presentations=fit['sample_presentations'],
                    current_stage_training_cost=unit['action']=='new_train',
                    target_full_forward_seconds=receipt['target_inference_cost']['wall_seconds'],
                    target_cells=receipt['target_inference_cost']['cells'],
                    target_inference_seconds_per_cell=receipt['target_inference_cost']['wall_seconds']/receipt['target_inference_cost']['cells'])
        for key in ('main_future_label_presentations','main_anchor_label_presentations','auxiliary_future_label_presentations',
                    'auxiliary_anchor_label_presentations','cuda_event_seconds','training_main_forward_microbatches','training_auxiliary_forward_microbatches'):
            cost[key] = fit.get(key)
        costs.append(cost)
        for role in ('source','target'):
            for window,score in receipt['outputs'][role]['scoring'].items():
                for source, values in score['sources'].items():
                    source_domains.append(dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],
                                               role=role,window=window,source_domain=source,**values))
    for role in ('source','target'):
        for group,seeds in GROUPS.items():
            for arm in c.ARMS:
                for window in WINDOWS:
                    cells = table.cells(arm,seeds,role,window)
                    for fold in c.FOLDS:
                        rows=list(cells[fold].values())
                        domain.append(dict(role=role,group=group,arm=arm,window=window,fold=fold,cells=len(rows),
                            points=sum(r['points'] for r in rows),**{m:shared.mean([r[m] for r in rows]) for m in METRICS}))
                    all_rows=[r for fold in c.FOLDS for r in cells[fold].values()]
                    aggregate.append(dict(role=role,group=group,arm=arm,window=window,cells=len(all_rows),
                        **{m:shared.mean([shared.mean([r[m] for r in cells[f].values()]) for f in c.FOLDS]) for m in METRICS},
                        **{'battery_equal_'+m:shared.mean([r[m] for r in all_rows]) for m in METRICS}))
            for name,control in PRIMARY.items():
                for window in WINDOWS:
                    for row in shared.differences(table,'SR-111',control,seeds,window,role):
                        contrasts.append(dict(role=role,group=group,comparison=name,window=window,**row))
                if role=='target':
                    joint.extend(dict(group=group,comparison=name,**r) for r in shared.joint_windows(table,'SR-111',control,seeds))
    intervals=all_intervals(table)
    factorial=[]
    for group in GROUPS:
        for role in ('source','target'):
            for window in WINDOWS:
                for fold in (*c.FOLDS,'EQUAL_FOUR_DOMAINS'):
                    risks={arm:next(r for r in (aggregate if fold=='EQUAL_FOUR_DOMAINS' else domain)
                        if r['arm']==arm and r['role']==role and r['group']==group and r['window']==window
                        and (fold=='EQUAL_FOUR_DOMAINS' or r['fold']==fold)) for arm in c.FACTOR_ARMS}
                    for effect,coefficients in factor_coefficients().items():
                        factorial.append(dict(group=group,role=role,window=window,fold=fold,effect=effect,
                            **{m:(sum(coefficients[a]*risks[a][m] for a in c.FACTOR_ARMS)
                                  if all(risks[a][m] is not None for a in c.FACTOR_ARMS) else None)
                               for m in ('MAPE','MAE','RMSE')}))
    deletion=[]
    for name,control in PRIMARY.items():
        rows=shared.differences(table,'SR-111',control,c.SEEDS)
        for removed in c.FOLDS:
            kept=[r for r in rows if r['fold']!=removed]
            deletion.append(dict(comparison=name,removed_fold=removed,descriptive_only=True,
                **{m+'_gain':float(np.mean([r[m+'_gain'] for r in kept])) for m in ('MAPE','MAE','RMSE')}))
    strata=[]
    for arm in c.ARMS:
        cells=table.cells(arm,c.SEEDS)
        for fold in c.FOLDS:
            with np.load(c.PRIVATE/'views'/fold/'test.npz',allow_pickle=False) as view:
                membership={str(i):bool(v) for i,v in zip(view['ids'],view['reference_valid'])}
            for valid in (True,False):
                rows=[r for name,r in cells[fold].items() if membership[name]==valid]
                strata.append(dict(arm=arm,fold=fold,stratum='reference_valid' if valid else 'fallback',cells=len(rows),
                    points=sum(r['points'] for r in rows),**{m:shared.mean([r[m] for r in rows]) for m in METRICS}))
    for name,rows in (('RUN_LEDGER',ledger),('COMPUTE_AND_LABEL_COST',costs),('DOMAIN_METRICS',domain),
        ('AGGREGATE_METRICS',aggregate),('SOURCE_DOMAIN_METRICS',source_domains),('PRIMARY_COMPARISONS',contrasts),
        ('SAME_CELL_NEAR_FAR',joint),('FACTORIAL_EFFECTS',factorial),('LEAVE_ONE_DOMAIN_OUT',deletion),('REFERENCE_STRATA',strata)):
        csv_write(name,rows)
    c.write(c.PUBLIC/'PRIMARY_AND_FACTORIAL_INTERVALS.json',intervals)
    total=sum(r['new_successful_updates'] for r in ledger)
    assert len(ledger)==80 and sum(not r['reused'] for r in ledger)==72 and total<=288000
    c.write(c.PUBLIC/'RESULT_SUMMARY.json',dict(status='ALL_80_MAIN_UNITS_SCORED',new_training_complete=72,
        reused_selected=8,main_units=80,new_successful_updates=total,update0_selected=0,
        training_failures_unresolved=len(list((c.PUBLIC/'failures').glob('*.json'))),
        resolved_incident_records=len(list((c.PUBLIC/'resolved_incidents').glob('*resolution.json'))),
        primary_candidate='SR-111',primary=intervals['primary'],factorial_exploratory=intervals['factorial_exploratory']))
    write_final(aggregate,contrasts,joint,intervals,ledger,costs,factorial)


def write_final(aggregate,contrasts,joint,intervals,ledger,costs,factorial):
    def selected(arm):
        return next(r for r in aggregate if r['role']=='target' and r['group']=='MATCHED_TWO' and r['arm']==arm and r['window']=='full')
    lines=['# 自参考选择路由 Mamba 完整机制分解 V1','',
        '## 执行与信息边界','',
        f"完成72次新增端到端训练，复用8个原PM16，统一评价80个单元。新增成功更新合计{sum(r['new_successful_updates'] for r in ledger):,}次，上限288,000次。调试优化器更新0次，update0不参与选模。",
        '所有新配置从认证未训练PM16公共初值开始。SR系列与NORM为100,525个可训练参数，FUSE为108,781个。FUSE比SR多8,256参数。双视图共享embedding、LayerNorm和局部投影。',
        '新参考视图scaler是登记的处理变化，使用各折reference有效source-train电池拟合。原R、标签、mask、split、原scaler、128个query、BOTH监督和16维Flow保持原合同。',
        '输入限于前100条合法VIQ及mask。K40/60/80/100共用前20条参考。相位0/1沿用存储定义，未解释为真实充放电。I/q_ref未解释为认证C-rate。原上游phase mask使用静态容量阈值的披露继续保留。',
        '四个目标域有历史研发曝光。新分支及source封存不能消除历史曝光。坐标为provided-record偏移，未认证为物理循环间距。','',
        '## 主结果','', '| 配置 | 四域等权MAPE % | native MAE | native RMSE | 电池等权MAPE % |','|---|---:|---:|---:|---:|']
    for arm in c.ARMS:
        r=selected(arm)
        lines.append(f"| {arm} | {r['MAPE']:.6f} | {r['MAE']:.6f} | {r['RMSE']:.6f} | {r['battery_equal_MAPE']:.6f} |")
    lines+=['','先平均同电池两个种子的风险，再计算域内电池均值，最后四域等权。该结果不是预测集成。','',
        '## 三项预登记主要比较','', '| 比较，正值有利于SR-111 | MAPE收益，百分点 | 95%条件区间 | 98.3333%条件区间 |','|---|---:|---|---|']
    for name,control in PRIMARY.items():
        r=intervals['primary'][name]['MAPE'];a=r['conditional_95'];b=r['conditional_Bonferroni_98p333333']
        lines.append(f"| {control}减SR-111 | {r['estimate']:+.6f} | [{a['lower']:+.6f}, {a['upper']:+.6f}] | [{b['lower']:+.6f}, {b['upper']:+.6f}] |")
    confirmed=all(intervals['primary'][n]['MAPE']['conditional_Bonferroni_98p333333']['lower']>0 for n in PRIMARY)
    lines+=['','固定四域内配对电池bootstrap10,000次，种子20261107。区间不覆盖完整训练随机性、历史研发搜索或未知目标来源。',
        '', '## 研究决定','',
        ('SR-111在三项主要比较的校正条件区间均显示正增益，保留为后续独立确认候选。仍需结合来源、种子和近远端代价评价适用范围。' if confirmed else
         '本轮不足以同时确认SR-111超过原PM16、普通归一化与普通融合。不替换主基线。保留完整因素结果作为限定条件下的机制探索，不按目标榜单改换主要候选。'),
        '', '## Δ、B、C主效应与交互','', '| 探索效应，正值表示降误差或协同 | MAPE估计 | 95%条件区间 |','|---|---:|---|']
    for effect,r in intervals['factorial_exploratory'].items():
        v=r['MAPE'];a=v['conditional_95']
        lines.append(f"| {effect} | {v['estimate']:+.6f} | [{a['lower']:+.6f}, {a['upper']:+.6f}] |")
    lines+=['','七项因素效应均为预登记探索。三阶交互采用R000−R100−R010−R001＋R110＋R101＋R011−R111，表示启用第三因素后的二阶协同变化。未将探索中的有利项称为独立确认。',
        '', '## 逐域、逐种子与近远端反例','']
    for name in PRIMARY:
        relevant=[r for r in contrasts if r['role']=='target' and r['group']=='MATCHED_TWO' and r['window']=='full' and r['comparison']==name]
        lines.append(f"### {name}")
        lines.append('')
        for r in relevant:
            lines.append(f"- {r['fold']}，MAPE收益{r['MAPE_gain']:+.6f}个百分点，MAE收益{r['MAE_gain']:+.6f}，逐电池MAPE改善{r['MAPE_improved_cells']}/{r['cells']}。")
        for group in ('SEED3407','SEED2024'):
            rows=[r for r in contrasts if r['role']=='target' and r['group']==group and r['window']=='full' and r['comparison']==name]
            lines.append(f"- {group}，四域等权MAPE收益{np.mean([r['MAPE_gain'] for r in rows]):+.6f}个百分点。")
        for r in [r for r in joint if r['group']=='MATCHED_TWO' and r['comparison']==name]:
            lines.append(f"- {r['fold']}同电池近远端支持{r['cells']}块，近端MAE收益{r['near_MAE_gain']:+.6f}，远端MAE收益{r['far_MAE_gain']:+.6f}，近差远好{r['near_bad_far_good']}块，近好远差{r['near_good_far_bad']}块。")
        lines.append('')
    lines+=['## 机制解释与证据边界','',
        'SR-111的局部Δ/B/C和K共同尺度不变性由计算依赖保证。通过检查只验证实现符合结构，不保证真实预测改善。K可为负，未解释为注意力概率。Δ同时改变衰减和写入，B控制状态写入方向，C参与线性状态读出。后续z门控、归一化、残差和跨记录模块仍存在。',
        '内容、z、残差、路径长度继续来自R，因而完整预测仍可利用绝对幅值。没有证明完整预测尺度不变，也没有证明识别真实电化学状态或存在容量捷径。',
        'NORM对比同时改变内容及路径长度，不能解释为单边因果效应。FUSE具有更多参数及普通可学习融合，计算成本也不同。所有干预限定source，缩放样本未赋予真实SOH标签。',
        '', '## 优势与劣势','',
        '完整因素矩阵分离Δ、B、C信息来源，普通归一化和较强融合提供直接控制。全部source选模和机制诊断封存后统一target评分。',
        '两种子和历史暴露四域限制外推证据。源验证上下文重叠，不能将上下文出现数相加称独立电池。无fallback支持时，该分层结论为无法估计。共享服务器计时受争用影响，不能据Mamba名称声明效率优势。',
        '', '## 计算成本与保存','',
        f"新增训练累计墙钟记录{sum(r['training_seconds']+r['validation_seconds'] for r in costs if r['current_stage_training_cost'])/3600:.3f} GPU任务小时，包含共享环境争用。8个复用PM16第一阶段成本单列于COMPUTE_AND_LABEL_COST.csv。",
        '本地保留完整selected/resume、训练与恢复记录、逐电池预测及标签mask、原scaler、新scaler、物理输入缓存、source机制数组和已核验传输归档。Git仅提交代码、固定规格、脱敏聚合结果及认证摘要。',
        '', '完整逐域逐种子六窗口在DOMAIN_METRICS.csv，主比较与改善比例在PRIMARY_COMPARISONS.csv，同电池近远端在SAME_CELL_NEAR_FAR.csv，七项因素在FACTORIAL_EFFECTS.csv，四次删一域在LEAVE_ONE_DOMAIN_OUT.csv，reference分层在REFERENCE_STRATA.csv，source核诊断在SELECTION_MECHANISM_DIAGNOSTICS.json。',
        '', '本轮执行身份与指标可复算性的置信度以独立复核报告为准。新机制优于既有方法的判断限定本轮比较及条件区间。未启动追加训练或关闭支线。','']
    c.REPORT.mkdir(parents=True,exist_ok=True)
    (c.REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
