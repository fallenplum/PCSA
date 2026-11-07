"""Locked three-arm comparisons for the two-stage frozen PM16 experiment."""
import csv
from itertools import product

import numpy as np

from . import common as c
from scripts.common_flow_state_encoder_factorial import report as shared


ARMS = c.ARMS
SEEDS = c.SEEDS
WINDOWS = shared.WINDOWS
METRICS = shared.METRICS
GROUPS = {'MATCHED_TWO': SEEDS, 'SEED3407': (3407,), 'SEED2024': (2024,)}
CONTRASTS = {
    'RATE_VS_CLOCK': ('FNC-CLOCK', 'FNC-RATE'),
    'PM16_VS_CLOCK': ('FNC-CLOCK', 'PM16'),
    'PM16_VS_RATE': ('FNC-RATE', 'PM16'),
}


def csv_write(name, rows):
    assert rows, 'EMPTY_REQUIRED_TABLE_' + name
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = c.PUBLIC / (name + '.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


class Tables:
    def __init__(self, units):
        self.units = {(u['arm'], u['seed'], u['fold']): u for u in units}
        assert len(self.units) == 24
        assert set(self.units) == set(product(ARMS, SEEDS, c.FOLDS))
        self.cache = {}

    def cells(self, arm, seeds, role='target', window='full'):
        answer = {}
        for fold in c.FOLDS:
            runs = []
            for seed in seeds:
                unit = self.units[(arm, seed, fold)]
                key = (unit['name'], role)
                if key not in self.cache:
                    path = c.PRIVATE / 'evaluations' / unit['name'] / (role + '_cells.json')
                    self.cache[key] = c.read(path)
                selected = [row for row in self.cache[key] if row['window'] == window]
                indexed = {row['battery_id']: row for row in selected}
                assert len(indexed) == len(selected)
                runs.append(indexed)
            assert all(set(run) == set(runs[0]) for run in runs)
            answer[fold] = {}
            for name in sorted(runs[0]):
                assert len({run[name]['points'] for run in runs}) == 1
                assert len({run[name]['domain'] for run in runs}) == 1
                answer[fold][name] = dict(
                    points=runs[0][name]['points'], domain=runs[0][name]['domain'],
                    **{metric: shared.mean([run[name][metric] for run in runs]) for metric in METRICS},
                )
        return answer


def matched_intervals(table):
    target = {arm: table.cells(arm, SEEDS) for arm in ARMS}
    for arm in ARMS:
        shared.assert_matched(target[ARMS[0]], target[arm])
    rng = np.random.default_rng(20261107)
    means, replicates = [], []
    for fold in c.FOLDS:
        names = sorted(target[ARMS[0]][fold])
        values = np.asarray([
            [[target[arm][fold][name][metric] for metric in ('MAPE', 'MAE', 'RMSE')]
             for arm in ARMS]
            for name in names
        ], dtype=np.float64)
        assert len(values) > 0
        index = rng.integers(len(values), size=(10000, len(values)))
        samples = np.empty((10000, len(ARMS), 3))
        for arm in range(len(ARMS)):
            for metric in range(3):
                samples[:, arm, metric] = values[:, arm, metric][index].mean(1)
        means.append(values.mean(0))
        replicates.append(samples)
    mean, draws = np.mean(means, axis=0), np.mean(replicates, axis=0)
    answer = {}
    for name, (candidate, control) in CONTRASTS.items():
        a, b = ARMS.index(candidate), ARMS.index(control)
        answer[name] = {}
        for metric_index, metric in enumerate(('MAPE', 'MAE', 'RMSE')):
            low, high = np.quantile(draws[:, b, metric_index] - draws[:, a, metric_index], [.025, .975])
            answer[name][metric] = dict(
                estimate=float(mean[b, metric_index] - mean[a, metric_index]),
                lower=float(low), upper=float(high), coverage=.95,
                replicates=10000, bootstrap_seed=20261107,
                primary=name == 'RATE_VS_CLOCK' and metric == 'MAPE',
                practical=name == 'PM16_VS_CLOCK',
                all_three_arms_share_draws=True,
                sampling_unit='provided_battery_within_fixed_domain_after_seed_risk_average',
                full_training_randomness_or_new_domain_coverage=False,
            )
    return answer


def _costs(units):
    ledger, old_cost, adapter_cost, gradients = [], [], [], []
    for unit in units:
        binding = c.base_binding(unit)
        old = c.read(binding['fit_receipt_path'])
        if unit['action'] == 'reuse':
            row = dict(
                unit=unit['name'], arm='PM16', fold=unit['fold'], seed=unit['seed'],
                stage='original_PM16_training', parameters=100525,
                trainable_parameters=100525, successful_updates=old['successful_updates'],
                selected_update=old['selected_update'], attempts=old['attempts'],
                training_seconds=old['training_seconds'], validation_seconds=old['validation_seconds'],
                original_fit_receipt_sha256=binding['fit_receipt_sha256'],
                selected_checkpoint_sha256=binding['selected_checkpoint_sha256'],
                newly_executed=False,
            )
            old_cost.append(row)
            ledger.append(row)
            continue
        fit = c.read(c.PUBLIC / 'fits' / (unit['name'] + '.json'))
        assert fit['unit'] == unit and fit['status'] == 'COMPLETE'
        assert fit['build']['parameters'] == 100848
        assert fit['build']['trainable_parameters'] == 323
        row = dict(
            unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'],
            stage='frozen_PM16_adapter_training', parameters=100848,
            frozen_parameters=100525, trainable_parameters=323,
            successful_updates=fit['successful_updates'], attempts=fit['attempts'],
            selected_update=fit['selected_update'], selected_update0=fit['selected_update'] == 0,
            training_seconds=fit['training_seconds'], validation_seconds=fit['validation_seconds'],
            validation_count=fit['validation_count'],
            source_validation_cached_forward_calls=fit['source_validation_cached_forward_calls'],
            source_validation_scored_label_visits=fit['validation_count'] * fit['source_validation']['full']['points'],
            fit_receipt_sha256=c.sha(c.PUBLIC / 'fits' / (unit['name'] + '.json')),
            selected_checkpoint_sha256=fit['selected_checkpoint_sha256'],
            frozen_PM16_checkpoint_sha256=binding['selected_checkpoint_sha256'],
            frozen_base_state_sha256=fit['build']['frozen_base_state_sha256'],
            original_PM16_training_updates=old['successful_updates'],
            original_PM16_training_seconds=old['training_seconds'], newly_executed=True,
            recovery_materializations=fit['recovery']['materialized'],
        )
        for key in (
            'sample_presentations', 'successful_sample_presentations',
            'auxiliary_input_presentations', 'training_main_forward_microbatches',
            'training_auxiliary_forward_microbatches', 'main_future_label_presentations',
            'main_anchor_label_presentations', 'auxiliary_future_label_presentations',
            'auxiliary_anchor_label_presentations', 'cuda_event_seconds',
            'peak_gpu_allocated_bytes', 'peak_gpu_reserved_bytes',
        ):
            if key in fit:
                row[key] = fit[key]
        adapter_cost.append(row)
        ledger.append(row)
        gradients.extend(dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'], **entry)
                         for entry in fit['clock_gradient_diagnostics'])
    assert len(old_cost) == 8 and len(adapter_cost) == 16
    csv_write('FIRST_STAGE_PM16_COST', old_cost)
    csv_write('ADAPTER_COST', adapter_cost)
    csv_write('COMPUTE_LEDGER', ledger)
    csv_write('TRAINING_GRADIENTS', gradients)
    return old_cost, adapter_cost


def write_clock_tables(diagnostics):
    activation, risks = [], []
    for receipt in diagnostics:
        unit, value = receipt['unit'], receipt['activation']
        common = dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'],
                      selected_update=receipt['selected_update'], selected_update0=receipt['selected_update0'],
                      source_cell_appearances=receipt['source_cells'])
        activation.append(dict(
            common,
            nonaffinity_mean=value['fixed_grid_nonaffinity']['mean'],
            affine_k_mean=value['fixed_grid_affine_k']['mean'],
            gamma_mean=value['gamma']['mean'] if value['gamma'] else None,
            onset_mean=value['onset']['mean'] if value['onset'] else None,
            width_mean=value['width']['mean'] if value['width'] else None,
            speed_min=value['fixed_grid_speed']['min'], speed_max=value['fixed_grid_speed']['max'],
            legal_speed_min=value['legal_speed']['min'], legal_speed_max=value['legal_speed']['max'],
            legal_nonaffine_fraction=value['legal_nonaffine_fraction']['mean'],
            legal_transition_band_fraction=value['legal_transition_band_fraction']['mean']
                if value['legal_transition_band_fraction'] else None,
            onset_within_legal_span_cells=value['onset_within_legal_span_cells'],
            multiplier_min=value['rate_multipliers']['min'], multiplier_max=value['rate_multipliers']['max'],
            encoder_forward_calls=receipt['encoder_forward_calls'],
            cached_readout_microbatches=receipt['cached_readout_microbatches'],
            source_query_change_from_PM16=receipt['base_prediction_change']['fixed_query_encoded_MAE'],
            source_legal_native_change_from_PM16=receipt['base_prediction_change']['legal_native_MAE'],
            within_original_PM16_restore_tolerance=receipt['base_prediction_change']['queries_within_original_restore_tolerance'],
        ))
        for mode, intervention in receipt['interventions'].items():
            for window, scores in intervention['scoring'].items():
                original = receipt['interventions']['ORIGINAL']['scoring'][window]
                risks.append(dict(
                    common, mode=mode, window=window, cells=scores['cells'], points=scores['points'],
                    **{metric: scores[metric] for metric in METRICS},
                    MAPE_change_from_original=scores['MAPE'] - original['MAPE'] if scores['MAPE'] is not None else None,
                    MAE_change_from_original=scores['MAE'] - original['MAE'] if scores['MAE'] is not None else None,
                    all_fixed_query_encoded_MAE=intervention['all_fixed_query_encoded_MAE'],
                    legal_native_output_MAE=intervention['legal_native_output_MAE'],
                ))
    csv_write('SOURCE_CLOCK_ACTIVATION', activation)
    csv_write('SOURCE_FROZEN_READOUT_RISKS', risks)


def generate():
    c.verify_lock()
    c.verify_source_seal()
    c.verify_diagnostic_seal()
    units = c.units()
    table = Tables(units)
    domain, source_details = [], []
    for unit in units:
        receipt = c.read(c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json'))
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
        assert not receipt['target_used_for_selection']
        for role, output in receipt['outputs'].items():
            assert c.sha(c.PRIVATE / 'evaluations' / unit['name'] / (role + '.npz')) == output['archive_sha256']
            for window, scores in output['scoring'].items():
                domain.append(dict(
                    arm=unit['arm'], fold=unit['fold'], seed=unit['seed'], role=role, window=window,
                    cells=scores['cells'], points=scores['points'], point_MAPE=scores['point_MAPE'],
                    **{metric: scores[metric] for metric in METRICS},
                ))
                if role == 'source':
                    source_details.extend(dict(
                        arm=unit['arm'], context=unit['fold'], seed=unit['seed'], window=window,
                        source_domain=name, **values,
                    ) for name, values in scores['sources'].items())
    per_seed = []
    for arm, seed, role, window in product(ARMS, SEEDS, ('source', 'target'), WINDOWS):
        selected = [row for row in domain if (row['arm'], row['seed'], row['role'], row['window']) == (arm, seed, role, window)]
        assert len(selected) == 4
        per_seed.append(dict(arm=arm, seed=seed, role=role, window=window,
                             **{metric: shared.mean([row[metric] for row in selected]) for metric in METRICS}))
    primary, windows, contrasts, joint, removals, warnings = [], [], [], [], [], []
    for group, seeds in GROUPS.items():
        for arm, role, window in product(ARMS, ('source', 'target'), WINDOWS):
            selected = [row for row in per_seed if row['arm'] == arm and row['role'] == role
                        and row['window'] == window and row['seed'] in seeds]
            cells = table.cells(arm, seeds, role, window)
            row = dict(
                group=group, arm=arm, role=role, window=window,
                cell_appearances=sum(len(values) for values in cells.values()),
                **{metric: shared.mean([entry[metric] for entry in selected]) for metric in METRICS},
                **{'battery_equal_' + metric: shared.mean([entry[metric] for values in cells.values() for entry in values.values()])
                   for metric in ('MAPE', 'MAE', 'RMSE')},
            )
            windows.append(row)
            if window == 'full':
                primary.append(row)
        for name, (candidate, control) in CONTRASTS.items():
            for role, window in product(('source', 'target'), WINDOWS):
                contrasts.extend(dict(comparison=name, group=group, role=role, window=window, **row)
                                 for row in shared.differences(table, candidate, control, seeds, role=role, window=window))
            for row in shared.joint_windows(table, candidate, control, seeds):
                joint.append(dict(comparison=name, group=group, **row))
                for window, metric in product(('near', 'far1000'), ('MAPE', 'MAE', 'RMSE')):
                    warnings.append(dict(comparison=name, group=group, fold=row['fold'], window=window,
                                         metric=metric, cells=row['cells'], points=row[window + '_points'],
                                         control=row[window + '_control_' + metric], candidate=row[window + '_candidate_' + metric],
                                         absolute_increase=row[window + '_' + metric + '_absolute_increase'],
                                         relative_degradation=row[window + '_' + metric + '_relative_degradation']))
            selected = [row for row in contrasts if (row['comparison'], row['group'], row['role'], row['window']) == (name, group, 'target', 'full')]
            for omitted in c.FOLDS:
                keep = [row for row in selected if row['fold'] != omitted]
                removals.append(dict(comparison=name, group=group, descriptively_omitted_domain=omitted,
                                     **{'gain_' + metric: shared.mean([row[metric + '_gain'] for row in keep])
                                        for metric in ('MAPE', 'MAE', 'RMSE')}))
    assert sum(len(values) for values in table.cells('FNC-CLOCK', SEEDS).values()) == 337
    assert all(sum(row['cells'] for row in joint if row['group'] == 'MATCHED_TWO' and row['comparison'] == name) == 288
               for name in CONTRASTS)
    intervals = matched_intervals(table)
    for name, rows in (
        ('PRIMARY_RESULTS', primary), ('PER_SEED', per_seed), ('PER_DOMAIN', domain),
        ('WINDOW_RESULTS', windows), ('SOURCE_DOMAIN_DETAILS', source_details),
        ('PAIRED_CELL_GAINS', contrasts), ('NEAR_FAR_SAME_CELL', joint),
        ('DOMAIN_WINDOW_RISKS', warnings), ('DOMAIN_REMOVAL_SENSITIVITY', removals),
    ):
        csv_write(name, rows)
    old_cost, adapter_cost = _costs(units)
    c.write(c.PUBLIC / 'PRIMARY_COMPARISON.json', dict(
        primary='RATE_VS_CLOCK_MAPE', practical='PM16_VS_CLOCK_MAPE', intervals=intervals,
        additional_control='PM16_VS_RATE',
    ))
    diagnostics = [c.read(c.PUBLIC / 'source_diagnostic_receipts' / (unit['name'] + '.json'))
                   for unit in units if unit['action'] == 'new_train']
    write_clock_tables(diagnostics)
    update0 = {arm: sum(row['selected_update0'] for row in adapter_cost if row['arm'] == arm) for arm in c.NEW_ARMS}
    updates = sum(row['successful_updates'] for row in adapter_cost)
    assert updates <= 64000
    status = dict(
        status='COMPLETE_VERIFIED', new_training_completed=16, reused_units=8, evaluation_units=24,
        new_successful_updates=updates, max_new_successful_updates=64000,
        failed_training=0, unstarted_training=0, selected_update0=update0,
        frozen_base_parameters=100525, total_adapter_model_parameters=100848,
        trainable_adapter_parameters=323,
        reconstruction_AdamW_materializations=sum(row['recovery_materializations'] for row in adapter_cost),
        new_optimizer_updates_in_evaluation=0, target_used_for_selection=False,
    )
    phase_attempts = {}
    for phase in ('source', 'source_diagnostic', 'evaluate'):
        events = c.read(c.PRIVATE / ('WORKER_EVENTS_' + phase + '.json'))
        starts = [row for row in events if row['event'] == 'START']
        exits = [row for row in events if row['event'] == 'EXIT']
        assert len(starts) == len(exits)
        phase_attempts[phase] = dict(
            dispatches=len(starts), successful_attempts=sum(row['receipt_COMPLETE'] for row in exits),
            failed_attempts=sum(not row['receipt_COMPLETE'] for row in exits),
            unique_completed=len({row['unit'] for row in exits if row['receipt_COMPLETE']}),
            first_start=min(row['unix'] for row in starts), last_exit=max(row['unix'] for row in exits),
        )
    assert phase_attempts['source']['unique_completed'] == 16
    assert phase_attempts['source_diagnostic']['unique_completed'] == 16
    assert phase_attempts['evaluate']['unique_completed'] == 24
    assert phase_attempts['source']['last_exit'] < phase_attempts['source_diagnostic']['first_start']
    assert phase_attempts['source_diagnostic']['last_exit'] < phase_attempts['evaluate']['first_start']
    status['phase_attempts'] = phase_attempts
    c.write(c.PUBLIC / 'EXECUTION_STATUS.json', status)
    write_report(primary, per_seed, intervals, contrasts, joint, diagnostics, old_cost, adapter_cost, status)
    c.write(c.PUBLIC / 'COMPLETE.json', dict(
        **status,
        source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
        source_diagnostic_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json'),
        source_lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
    ))
    print('FROZEN_CLOCK_16_FITS_24_EVALUATIONS_COMPLETE', flush=True)
    return intervals


def write_report(primary, per_seed, intervals, contrasts, joint, diagnostics, old_cost, adapter_cost, status):
    def risk(arm, role='target'):
        return next(row for row in primary if (row['arm'], row['group'], row['role']) == (arm, 'MATCHED_TWO', role))

    guard = c.read(c.PUBLIC / 'CACHE_INPUT_GUARD_REVIEW.json')
    assert guard['status'] == 'PASS'
    lines = [
        '**冻结基座后的时钟增量验证已完成16次新增训练和24个评价单元。**', '',
        f"新增成功更新{status['new_successful_updates']}/64000。原PM16的100525参数及buffers保持冻结与eval，两个模型总参数均为100848，实际训练323参数。", '',
        f"source缓存首次生成代码直接调用原PM16 infer，显式前缀shape、mask与finite校验在全部生成完成后、正式锁前补入。随后只读核验{guard['source_input_contexts']}个source输入上下文、{guard['source_cache_manifests_verified']}份缓存与{guard['source_cache_batches_verified']}个chunk，结果PASS。生成代码SHA和补丁后SHA分别保存，缓存数值修改0、重编码0、复核优化更新0。", '',
        '|模型|四域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|',
        '|---|---:|---:|---:|---:|',
    ]
    for arm in ARMS:
        row = risk(arm)
        lines.append(f"|{arm}|{row['MAPE']:.6f}|{row['MAE']:.9f}|{row['RMSE']:.9f}|{row['battery_equal_MAPE']:.6f}|")
    lines.extend(['', '|比较 control−candidate|MAPE差 pp|95%条件区间|native MAE差|native RMSE差|', '|---|---:|---|---:|---:|'])
    for name, metrics in intervals.items():
        value = metrics['MAPE']
        lines.append(f"|{name}|{value['estimate']:+.6f}|[{value['lower']:+.6f},{value['upper']:+.6f}]|{metrics['MAE']['estimate']:+.9f}|{metrics['RMSE']['estimate']:+.9f}|")
    lines.extend(['', '主机制比较为RATE−CLOCK，实用比较为PM16−CLOCK，两者分别解释。同电池两个已拟合种子的风险先平均，固定域内电池配对bootstrap10000次，seed20261107，三臂共用抽样。区间条件于这四个已曝光域和已拟合实例，完整训练随机性、历史研发搜索及未知来源的覆盖仍有限。', '',
                  '|比较|seed3407 MAPE差|seed2024 MAPE差|', '|---|---:|---:|'])
    directions = {}
    for name, (candidate, control) in CONTRASTS.items():
        directions[name] = []
        for seed in SEEDS:
            def select(arm):
                return next(row for row in per_seed if (row['arm'], row['seed'], row['role'], row['window']) == (arm, seed, 'target', 'full'))
            a, b = select(candidate), select(control)
            directions[name].append(dict(seed=seed, MAPE_gain=b['MAPE'] - a['MAPE'], MAE_gain=b['MAE'] - a['MAE']))
        lines.append(f"|{name}|{directions[name][0]['MAPE_gain']:+.6f}|{directions[name][1]['MAPE_gain']:+.6f}|")
    lines.extend(['', '|比较|域|电池|MAPE差 pp|MAE差|改善电池|', '|---|---|---:|---:|---:|---:|'])
    for row in contrasts:
        if (row['group'], row['role'], row['window']) == ('MATCHED_TWO', 'target', 'full'):
            lines.append(f"|{row['comparison']}|{row['fold']}|{row['cells']}|{row['MAPE_gain']:+.6f}|{row['MAE_gain']:+.9f}|{row['MAPE_improved_cells']}/{row['cells']}|")
    lines.extend(['', '|比较|域|近远共同支持|近端MAE差|远端MAE差|近好远差|近差远好|', '|---|---|---:|---:|---:|---:|---:|'])
    for row in joint:
        if row['group'] == 'MATCHED_TWO':
            lines.append(f"|{row['comparison']}|{row['fold']}|{row['cells']}|{row['near_MAE_gain']:+.9f}|{row['far_MAE_gain']:+.9f}|{row['near_good_far_bad']}|{row['near_bad_far_good']}|")
    lines.extend(['', '主结果支持337块电池，近端101–200与远端501–1000的同电池交集288块。六窗口、水平MSE、去均值残余MSE和全部四种删一域敏感性见聚合表。删域只作描述。', '',
                  '|适配器|selected update0|选中非零更新|source输出超出原恢复数值容差|', '|---|---:|---:|---:|'])
    for arm in c.NEW_ARMS:
        count = status['selected_update0'][arm]
        changed = sum(not row['base_prediction_change']['queries_within_original_restore_tolerance']
                      for row in diagnostics if row['unit']['arm'] == arm)
        lines.append(f'|{arm}|{count}/8|{8-count}/8|{changed}/8|')
    lines.extend(['', 'update0恢复固定PM16预测，登记训练仍按完整预算和早停规则完成。selected update大于0表示选择了训练后的控制器，实际输出变化另由source作用量给出。', '',
                  '|source作用量|固定网格nonaffinity均值|gamma均值|合法支持非仿射偏离比例|', '|---|---:|---:|---:|'])
    for arm in c.NEW_ARMS:
        group = [row['activation'] for row in diagnostics if row['unit']['arm'] == arm]
        nonaffinity = np.mean([row['fixed_grid_nonaffinity']['mean'] for row in group])
        gamma = f"{np.mean([row['gamma']['mean'] for row in group]):+.7g}" if arm == 'FNC-CLOCK' else 'NA'
        fraction = np.mean([row['legal_nonaffine_fraction']['mean'] for row in group])
        lines.append(f'|{arm}|{nonaffinity:.7g}|{gamma}|{fraction:.7g}|')
    lines.extend(['', 'source机制只使用同一冻结PM16的FP32缓存。CLOCK的IDENTITY与AFFINE读出保持该selected的基座和控制器权重，k只由128个固定已知query上的模型时钟拟合。冻结读出风险与重新训练的RATE控制分别报告。起点和渐近终点由固定PM16确定，CLOCK保持初始右导数。对于固定F的L-Lipschitz区间和时钟二阶导界M，局部输出变化界为LMτ²/2，样本级可用M=|γ|/[4w(1+γp0)]。这约束输出变化，101–200窗口预测误差仍需按真实评分检验。', '',
                  f"第一阶段复用8个PM16训练，共{sum(row['successful_updates'] for row in old_cost)}次历史成功更新，历史训练计时合计{sum(row['training_seconds'] for row in old_cost):.3f}秒。第二阶段新增16个适配器，共{status['new_successful_updates']}次更新，适配训练计时合计{sum(row['training_seconds'] for row in adapter_cost):.3f}秒。共享GPU计时按实际运行条件解释，缓存和标签访问另行记账。", ''])
    mechanism = intervals['RATE_VS_CLOCK']['MAPE']
    practical = intervals['PM16_VS_CLOCK']['MAPE']
    if mechanism['estimate'] > 0:
        mechanism_text = 'CLOCK相对同容量RATE的四域均值有利。'
    else:
        mechanism_text = 'CLOCK相对同容量RATE的四域均值未获改善。'
    if practical['estimate'] > 0:
        practical_text = 'CLOCK相对固定PM16的四域均值有利，候选价值仍须按种子、来源和时距范围限定。'
    else:
        practical_text = 'CLOCK相对固定PM16的四域均值未获改善，本轮保留原PM16基线。'
    lines.extend([mechanism_text, practical_text,
                  '两个比较的条件区间、双种子方向、逐域反例和update0比例共同界定证据。区间跨零时保留不确定性。', '',
                  '本轮比较的优势是固定同一已训练轨迹族、统一缓存与监督，并配套同容量RATE控制。限制包括四域研发曝光、两个已拟合种子、上游phase mask静态容量阈值，以及未知未来使用情境。冻结改变了函数集合、优化条件和训练噪声，当前结果对旧端到端实验失败原因的解释仍有边界。',
                  '时钟是VIQ条件下的预测坐标。物理损伤识别、Mamba独有机制和论文原创性需要各自独立证据。', '',
                  f"执行账本完成16/16，失败未完成0，未启动0。失败派发分别为source {status['phase_attempts']['source']['failed_attempts']}次、source诊断 {status['phase_attempts']['source_diagnostic']['failed_attempts']}次、统一评价 {status['phase_attempts']['evaluate']['failed_attempts']}次。恢复AdamW物化{status['reconstruction_AdamW_materializations']}次。",
                  '缓存成本、验证标签访问、执行恢复和独立数组复算分别保存，完整结果和私有工件保留。'])
    c.write(c.PUBLIC / 'RESEARCH_DECISION.json', dict(
        status='MECHANISM_AND_PRACTICAL_VALUE_REPORTED_SEPARATELY',
        mechanism=mechanism_text, practical=practical_text,
        intervals=intervals, seed_directions=directions,
        selected_update0=status['selected_update0'],
        development_domains_previously_exposed=True,
        full_training_randomness_covered=False,
        additional_training_dispatched=False,
    ))
    path = c.REPORT / 'FINAL_RESEARCH_ANSWER.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
