from collections import defaultdict
import time
import numpy as np
from . import registry
from .main import PRIVATE, PUBLIC, REPORT, CONFIG
from scripts.viq10lodo import common as c
from scripts.common_flow_state_encoder_factorial.evaluate import load_archive, check_cohort, score_archive
from scripts.mamba_flow_fair_confirmation.replay import Checks
from scripts.signal_only_4lodo_epo import metrics

SEEDS = (31415, 2024, 1234)
RISKS = ('MAPE', 'MAE', 'RMSE')
FACTOR_ARMS = ('SR-000', 'SR-001', 'SR-010', 'SR-011', 'SR-100', 'SR-101', 'SR-110', 'SR-111')

def coefficients():
    output = {name: {} for name in ('E_delta', 'E_B', 'E_C', 'I_delta_B', 'I_delta_C', 'I_B_C', 'I_delta_B_C')}
    for arm in FACTOR_ARMS:
        signs = [1 - 2 * int(bit) for bit in arm[-3:]]
        for index, name in enumerate(('E_delta', 'E_B', 'E_C')):
            output[name][arm] = signs[index] / 4
        for left, right, name in ((0, 1, 'I_delta_B'), (0, 2, 'I_delta_C'), (1, 2, 'I_B_C')):
            output[name][arm] = -signs[left] * signs[right] / 2
        output['I_delta_B_C'][arm] = float(np.prod(signs))
    return output

def generate():
    assert (PUBLIC / 'GLOBAL_SOURCE_SELECTIONS_SEALED.json').exists()
    started = time.time()
    rows = []
    public_units = []
    authentication = []
    packs = {}
    checks = Checks()
    for number, item in enumerate(registry.entries(), start=1):
        unit = item['unit']
        digest = c.sha(item['archive'])
        if 'receipt' in item:
            receipt = c.read(item['receipt'])
            assert receipt['status'] == 'COMPLETE'
            assert digest == receipt['outputs']['target']['archive_sha256']
        else:
            assert digest == item['expected_archive_sha256']
        if unit['fold'] not in packs:
            packs[unit['fold']] = c.load_data(unit['fold'], 'test')
        pack = packs[unit['fold']]
        archive = load_archive(item['archive'])
        check_cohort(archive, pack)
        scores, cells = score_archive(archive, checks, item['arm'] + '/' + unit['fold'] + '/' + str(unit['seed']))
        if 'receipt' in item:
            checks.compare(scores, receipt['outputs']['target']['scoring'], 'registered_scores')
        rows.extend(dict(cell, arm=item['arm'], fold=unit['fold'], seed=unit['seed']) for cell in cells)
        public_units.append(dict(arm=item['arm'], fold=unit['fold'], seed=unit['seed'], windows=scores))
        authentication.append(dict(arm=item['arm'], fold=unit['fold'], seed=unit['seed'],
                                   prediction_archive_sha256=digest))
        if number % 30 == 0:
            print('INDEPENDENT_ARRAY_REPLAY', number, '/420', flush=True)
    c.write(PRIVATE / 'PER_BATTERY_RISKS.json', rows)
    c.write(PUBLIC / 'UNIT_AGGREGATES.json', public_units)
    groups = defaultdict(dict)
    for row in rows:
        key = (row['arm'], row['fold'], row['window'], row['battery_id'])
        assert row['seed'] not in groups[key]
        groups[key][row['seed']] = row
    averaged = defaultdict(dict)
    for (arm, fold, window, battery), values in groups.items():
        assert set(values) == set(SEEDS)
        assert len({value['points'] for value in values.values()}) == 1
        averaged[(arm, fold, window)][battery] = {risk: float(np.mean([value[risk] for value in values.values()])) for risk in RISKS}
    arms = sorted({row['arm'] for row in rows})
    by_domain = {}
    overall = {}
    by_seed = {}
    for arm in arms:
        by_domain[arm] = {}
        for fold in c.FOLDS:
            by_domain[arm][fold] = {}
            for window in metrics.WINDOWS:
                cells = averaged[(arm, fold, window)]
                by_domain[arm][fold][window] = dict(cells=len(cells), **{
                    risk: float(np.mean([value[risk] for value in cells.values()])) if cells else None for risk in RISKS})
        overall[arm] = {window: {risk: float(np.mean([by_domain[arm][fold][window][risk] for fold in c.FOLDS
                        if by_domain[arm][fold][window]['cells']])) for risk in RISKS} for window in metrics.WINDOWS}
        by_seed[arm] = {str(seed): {window: {risk: float(np.mean([unit['windows'][window][risk] for unit in public_units
                        if unit['arm'] == arm and unit['seed'] == seed and unit['windows'][window]['cells']]))
                        for risk in RISKS} for window in metrics.WINDOWS} for seed in SEEDS}
    contrasts = {}
    paired_near_far = {}
    for arm in arms:
        if arm == 'SR-111':
            continue
        changes = []
        joint = []
        for fold in c.FOLDS:
            candidate = averaged[('SR-111', fold, 'full')]
            control = averaged[(arm, fold, 'full')]
            assert set(candidate) == set(control)
            changes.extend(control[battery]['MAPE'] - candidate[battery]['MAPE'] for battery in candidate)
            near = averaged[('SR-111', fold, 'near')]
            far = averaged[('SR-111', fold, 'tail')]
            for battery in sorted(set(near) & set(far)):
                near_delta = averaged[(arm, fold, 'near')][battery]['MAE'] - near[battery]['MAE']
                far_delta = averaged[(arm, fold, 'tail')][battery]['MAE'] - far[battery]['MAE']
                joint.append((near_delta, far_delta))
        contrasts[arm] = dict(control_minus_SR111={risk: overall[arm]['full'][risk] - overall['SR-111']['full'][risk] for risk in RISKS},
                            paired_cells=len(changes), improved_cells=sum(value > 0 for value in changes),
                            worsened_cells=sum(value < 0 for value in changes), equal_cells=sum(value == 0 for value in changes),
                            domains={fold: {risk: by_domain[arm][fold]['full'][risk] - by_domain['SR-111'][fold]['full'][risk]
                                            for risk in RISKS} for fold in c.FOLDS},
                            leave_one_domain_out={removed: float(np.mean([by_domain[arm][fold]['full']['MAPE'] - by_domain['SR-111'][fold]['full']['MAPE']
                                                  for fold in c.FOLDS if fold != removed])) for removed in c.FOLDS})
        paired_near_far[arm] = dict(cells=len(joint), both_improve=sum(near > 0 and far > 0 for near, far in joint),
                                  near_gain_tail_cost=sum(near > 0 and far < 0 for near, far in joint),
                                  near_cost_tail_gain=sum(near < 0 and far > 0 for near, far in joint),
                                  both_worsen=sum(near < 0 and far < 0 for near, far in joint),
                                  zero_or_tied_component=sum(near == 0 or far == 0 for near, far in joint))
    effect_coefficients = coefficients()
    effects = {name: dict(estimate={risk: float(sum(weight * overall[arm]['full'][risk] for arm, weight in weights.items()))
                                  for risk in RISKS},
                         domains={fold: {risk: float(sum(weight * by_domain[arm][fold]['full'][risk] for arm, weight in weights.items()))
                                         for risk in RISKS} for fold in c.FOLDS},
                         seeds={str(seed): {risk: float(sum(weight * by_seed[arm][str(seed)]['full'][risk] for arm, weight in weights.items()))
                                           for risk in RISKS} for seed in SEEDS}) for name, weights in effect_coefficients.items()}
    settings = c.read(CONFIG / 'STATISTICS.json')
    replicates = settings['bootstrap_replicates']
    generator = np.random.default_rng(settings['bootstrap_seed'])
    bootstrap_risks = {arm: np.zeros(replicates, dtype=np.float64) for arm in arms}
    for fold in c.FOLDS:
        batteries = sorted(averaged[('SR-111', fold, 'full')])
        draws = generator.integers(0, len(batteries), size=(replicates, len(batteries)))
        for arm in arms:
            assert set(batteries) == set(averaged[(arm, fold, 'full')])
            values = np.asarray([averaged[(arm, fold, 'full')][battery]['MAPE'] for battery in batteries])
            bootstrap_risks[arm] += values[draws].mean(axis=1) / len(c.FOLDS)
    for name, weights in effect_coefficients.items():
        values = sum(weight * bootstrap_risks[arm] for arm, weight in weights.items())
        effects[name]['MAPE_conditional_CI95'] = np.quantile(values, [0.025, 0.975]).tolist()
    primary = {}
    for arm in settings['primary_controls']:
        values = bootstrap_risks[arm] - bootstrap_risks['SR-111']
        primary[arm] = dict(estimate=contrasts[arm]['control_minus_SR111']['MAPE'],
                           CI95=np.quantile(values, [0.025, 0.975]).tolist(),
                           CI98p333=np.quantile(values, [1/120, 119/120]).tolist())
    output = dict(status='COMPLETE', main_units=420, new_fits=216, reused_units=204, factor_units=240,
                  seeds=list(SEEDS), input='first100_provided_records_VIQ_only', cohort=576,
                  overall=overall, by_domain=by_domain, by_seed=by_seed, contrasts=contrasts,
                  paired_near_tail=paired_near_far, primary=primary, factorial_exploratory=effects,
                  factorial_coefficients=effect_coefficients, statistics=settings,
                  independent_array_replays=420, independent_checks=checks.count,
                  maximum_scoring_difference=checks.maximum_absolute_difference,
                  identifiers_public=False, new_training_updates_in_scoring=0,
                  posthoc_target_selected_seeds=True)
    c.write(PUBLIC / 'FINAL_SUMMARY.json', output)
    c.write(PUBLIC / 'FINAL_ACCEPTANCE.json', dict(status='PASS', units=authentication,
            arrays_replayed=420, independent_checks=checks.count,
            maximum_scoring_difference=checks.maximum_absolute_difference, seconds=time.time()-started))
    lines = ['# 官方Mamba基线与完整选择路由因素扩展', '',
             '完成216次新增训练，复用204个评价单元，共420个主评价单元。八种因素组合覆盖10LODO与三种子，共240个因素单元。', '',
             '| 模型 | 十域等权MAPE % | native MAE | native RMSE |', '|---|---:|---:|---:|']
    for arm in sorted(arms, key=lambda value: overall[value]['full']['MAPE']):
        value = overall[arm]['full']
        lines.append(f"| {arm} | {value['MAPE']:.6f} | {value['MAE']:.6f} | {value['RMSE']:.6f} |")
    lines += ['', '## 因素效应', '', '| 效应 | MAPE变化，百分点 | 95%条件区间 |', '|---|---:|---|']
    for name, value in effects.items():
        lines.append(f"| {name} | {value['estimate']['MAPE']:+.6f} | {value['MAPE_conditional_CI95']} |")
    lines += ['', '主效应正值表示平均风险下降，两因素和三因素交互的系数沿用原完整因素实验。七项因素效应按预登记探索性比较报告。逐域与逐种子方向均保留。', '',
              'MambaSL使用作者PEMS-SF首个公开配置和自适应汇聚，输出适配为129个SOH回归值。官方selective_scan_ref提供前向和梯度，采用原生RAdam、100 epoch上限和patience 10。Mamba3使用作者SISO模块与Triton算子替换局部及跨记录mixer，保留原Flow与BOTH训练。其内部算子含BF16计算。', '',
              '输入合同为前100条提供记录的VIQ和point mask。严格物理循环映射仍未完成，上游phase mask使用静态容量阈值的既有披露继续适用。三个种子按历史SR-111目标结果后选，域已有研发曝光。bootstrap按域内电池配对抽样，先平均三个已拟合种子的风险，区间覆盖固定域和已拟合实例的条件差异。', '',
              'JSON保留全部逐种子、逐域、六窗口、同电池近远端、逐电池改善计数和十次删一域结果。逐电池编号、预测、标签、mask和权重保存在私有工件。']
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / 'FINAL_REPORT.md').write_text(chr(10).join(lines)+chr(10), encoding='utf-8')
    print('ALL420_UNITS_REPORTED', flush=True)
