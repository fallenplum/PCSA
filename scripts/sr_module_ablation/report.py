"""Six-arm, paired record100 module analysis after the sixteen-source seal."""
import csv
from itertools import product

import numpy as np

from . import common as c
from scripts.signal_only_4lodo_epo import metrics
from scripts.common_flow_state_encoder_factorial import report as shared


WINDOWS = shared.WINDOWS
METRICS = shared.METRICS
GROUPS = {'MATCHED_TWO': c.SEEDS, 'SEED3407': (3407,), 'SEED2024': (2024,)}
PRIMARY = {'INDIVIDUAL_REFERENCE': 'SR-GlobalRef', 'CROSS_RECORD_STACK': 'SR-NoCross'}
RISK_METRICS = ('MAPE', 'MAE', 'RMSE')
BOOTSTRAP_SEED = 20261108
REPLICATES = 10000


def csv_write(name, rows):
    assert rows, 'EMPTY_REQUIRED_TABLE_' + name
    c.PUBLIC.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (c.PUBLIC/(name+'.csv')).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def all_units():
    bindings = c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    assert len(bindings) == 32
    reused = [dict(value['unit'], name=name, action='reuse') for name, value in bindings.items()]
    units = [*c.units(), *reused]
    expected = set(product(c.ARMS, c.SEEDS, c.FOLDS))
    assert {(row['arm'], row['seed'], row['fold']) for row in units} == expected
    assert len(units) == len(expected) == 48
    return units


def archive_identity(unit, role):
    c.verify_source_seal()
    assert role in ('source', 'target')
    name = unit['name']
    if unit['action'] == 'reuse':
        binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[name]
        auth = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')['units'][name]
        for field in ('selected_checkpoint_sha256', 'source_archive_sha256', 'target_archive_sha256'):
            assert binding[field] == auth[field]
        assert c.sha(c.resolve(binding['selected_path'])) == binding['selected_checkpoint_sha256']
        return c.resolve(binding[role+'_archive']), binding[role+'_archive_sha256']
    receipt = c.read(c.PUBLIC/'evaluation_receipts'/(name+'.json'))
    assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
    assert not receipt['target_used_for_selection']
    assert receipt['source_selection_seal_sha256'] == c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert receipt['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    fit = c.read(c.PUBLIC/'fits'/(name+'.json'))
    assert receipt['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
    assert c.sha(c.PRIVATE/'fits'/name/'selected.pt') == fit['selected_checkpoint_sha256']
    return c.PRIVATE/'evaluations'/name/(role+'.npz'), receipt['outputs'][role]['archive_sha256']


def read_archive(unit, role):
    c.verify_source_seal()
    path, digest = archive_identity(unit, role)
    assert c.sha(path) == digest
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key].copy() for key in archive.files}
    np.testing.assert_array_equal(result['query_records'], c.QUERY)
    np.testing.assert_array_equal(result['prediction'], metrics.dense_from_queries(result['queries']))
    return result


def fit_receipt(unit):
    if unit['action'] == 'reuse':
        binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[unit['name']]
        path = c.resolve(binding['fit_receipt_path'])
    else:
        path = c.PUBLIC/'fits'/(unit['name']+'.json')
    receipt = c.read(path)
    assert receipt['status'] == 'COMPLETE'
    return receipt, path


class Tables:
    def __init__(self, units, rows):
        self.units = {(unit['arm'], unit['seed'], unit['fold']): unit for unit in units}
        assert len(self.units) == 48
        self.cache = rows

    def cells(self, arm, seeds, role='target', window='full'):
        c.verify_source_seal()
        result = {}
        for fold in c.FOLDS:
            runs = []
            for seed in seeds:
                unit = self.units[(arm, seed, fold)]
                selected = [row for row in self.cache[(unit['name'], role)] if row['window'] == window]
                run = {row['battery_id']: row for row in selected}
                assert len(run) == len(selected), 'DUPLICATE_BATTERY_RISK'
                runs.append(run)
            assert all(set(run) == set(runs[0]) for run in runs), 'SEED_SUPPORT_DIFFERS'
            result[fold] = {}
            for name in sorted(runs[0]):
                assert len({run[name]['points'] for run in runs}) == 1
                assert len({run[name]['domain'] for run in runs}) == 1
                result[fold][name] = dict(points=runs[0][name]['points'], domain=runs[0][name]['domain'],
                    **{metric: shared.mean([run[name][metric] for run in runs]) for metric in METRICS})
        return result


def primary_intervals(table):
    """Two contrasts share fixed-domain battery draws after averaging seed risks."""
    data = {arm: table.cells(arm, c.SEEDS) for arm in c.ARMS}
    for arm in c.ARMS:
        shared.assert_matched(data['SR-111'], data[arm])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    domain_means, domain_samples, support = [], [], {}
    for fold in c.FOLDS:
        names = sorted(data['SR-111'][fold])
        assert names, 'PRIMARY_DOMAIN_SUPPORT_REQUIRED'
        values = np.asarray([[[data[arm][fold][name][metric] for metric in RISK_METRICS]
            for arm in c.ARMS] for name in names], dtype=np.float64)
        assert np.isfinite(values).all()
        indices = rng.integers(len(names), size=(REPLICATES, len(names)))
        draws = np.empty((REPLICATES, len(c.ARMS), len(RISK_METRICS)))
        for index in range(len(c.ARMS)):
            draws[:, index] = values[:, index][indices].mean(1)
        domain_means.append(values.mean(0))
        domain_samples.append(draws)
        support[fold] = len(names)
    means, samples = np.mean(domain_means, axis=0), np.mean(domain_samples, axis=0)
    primary = {}
    candidate = c.ARMS.index('SR-111')
    for name, control in PRIMARY.items():
        index = c.ARMS.index(control)
        estimates, draws = means[index]-means[candidate], samples[:, index]-samples[:, candidate]
        primary[name] = {}
        for metric_index, metric in enumerate(RISK_METRICS):
            row = dict(estimate=float(estimates[metric_index]))
            for coverage, label in ((.95, 'conditional_95'), (.975, 'conditional_Bonferroni_97p5')):
                tail = (1-coverage)/2
                lower, upper = np.quantile(draws[:, metric_index], [tail, 1-tail])
                row[label] = dict(lower=float(lower), upper=float(upper), coverage=coverage)
            primary[name][metric] = row
    return dict(primary=primary, bootstrap=dict(replicates=REPLICATES, seed=BOOTSTRAP_SEED,
        unit='paired_battery_within_fixed_domain_after_two_fitted_seed_risk_average',
        shared_draws_across_six_models=True, cells_by_domain=support,
        family_primary_metric='full_trajectory_equal_four_domain_MAPE', primary_family_size=2,
        MAE_RMSE_secondary=True, full_training_randomness_covered=False,
        historical_target_development_exposure=True, source_contexts_not_independent=True))


def ledger_and_costs(units):
    ledger, costs = [], []
    for unit in units:
        fit, path = fit_receipt(unit)
        new = unit['action'] == 'new_train'
        parameters = int(fit['build']['parameters'])
        assert parameters == (44093 if unit['arm'] == 'SR-NoCross' else 108781 if unit['arm'] == 'FUSE' else 100525)
        if new:
            assert 2500 <= fit['successful_updates'] <= 4000 and fit['selected_update'] >= 100
        row = dict(unit=unit['name'], arm=unit['arm'], seed=unit['seed'], fold=unit['fold'],
            reused=not new, parameters=parameters, selected_update=fit['selected_update'],
            original_successful_updates=fit['successful_updates'],
            new_successful_updates=fit['successful_updates'] if new else 0,
            attempts=fit['attempts'], amp_skips=fit['amp_skips'],
            recovery_materializations=fit['recovery']['materialized'],
            original_pending_steps=fit['recovery']['original_pending'],
            pending_physical_step_status=fit['recovery']['physical_pending_step_state'],
            checkpoint_sha256=fit['selected_checkpoint_sha256'], fit_receipt_sha256=c.sha(path))
        ledger.append(row)
        cost = dict(row, current_stage_training_cost=new, training_seconds=fit['training_seconds'],
            validation_seconds=fit['validation_seconds'], cuda_event_seconds=fit.get('cuda_event_seconds'),
            peak_gpu_allocated_bytes=fit['peak_gpu_allocated_bytes'],
            peak_gpu_reserved_bytes=fit['peak_gpu_reserved_bytes'],
            sample_presentations=fit['sample_presentations'],
            current_stage_inference_reused=not new,
            target_forward_wall_seconds=None, target_forward_cells=None)
        if new:
            evaluation = c.read(c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json'))
            for role in ('source', 'target'):
                recorded = evaluation['inference_cost'][role]
                cost[role+'_forward_wall_seconds'] = recorded['wall_seconds']
                cost[role+'_forward_cells'] = recorded['cells']
                cost[role+'_seconds_per_cell'] = recorded['wall_seconds']/recorded['cells']
        for key in ('main_future_label_presentations', 'main_anchor_label_presentations',
                    'auxiliary_future_label_presentations', 'auxiliary_anchor_label_presentations',
                    'training_main_forward_microbatches', 'training_auxiliary_forward_microbatches'):
            cost[key] = fit.get(key)
        costs.append(cost)
    return ledger, costs


def engineering_records():
    categories = ('runtime_actual', 'remote_runtime_receipts', 'failures', 'resolved_incidents')
    rows = []
    for category in categories:
        for path in sorted((c.PUBLIC/category).glob('*.json')):
            value = c.read(path)
            unit = value.get('unit') or {}
            rows.append(dict(category=category, receipt=path.name, receipt_sha256=c.sha(path),
                status=value.get('status'), unit=unit.get('name'), mode=value.get('mode'),
                exception_type=value.get('exception_type')))
    p0_path = c.PUBLIC/'P0_ATTEMPT_HISTORY.json'
    p0 = c.read(p0_path) if p0_path.exists() else []
    accepted = {path.stem: dict(receipt_sha256=c.sha(path), receipt=c.read(path))
                for path in (c.PUBLIC/'P0_ACCEPTANCE_CPU.json', c.PUBLIC/'P0_ACCEPTANCE.json') if path.exists()}
    cpu_history = c.PUBLIC/'CPU_P0_ATTEMPT_HISTORY.json'
    cpu = c.read(cpu_history) if cpu_history.exists() else []
    publication_path = c.PUBLIC/'PUBLICATION_SCHEMA_RECOVERY.json'
    publication = (dict(receipt=publication_path.name, receipt_sha256=c.sha(publication_path),
                        record=c.read(publication_path)) if publication_path.exists() else None)
    cache_path = c.PUBLIC/'CANONICAL_SOURCE_CACHE_RECOVERY.json'
    cache = dict(receipt_sha256=c.sha(cache_path), receipt=c.read(cache_path)) if cache_path.exists() else None
    return dict(P0_attempts=p0, CPU_P0_attempts=cpu, final_P0_receipts=accepted, execution_records=rows,
        canonical_source_cache_recovery=cache,
        publication_schema_recovery=publication,
        P0_attempts_are_not_formal_training_units=True,
        record_counts_are_not_unique_failed_training_counts=True,
        unresolved_formal_failure_records=len(list((c.PUBLIC/'failures').glob('*.json'))))


def generate():
    c.verify_source_seal()
    c.verify_lock()
    units = all_units()
    rows, signatures, archive_index, source_rows = {}, {}, {}, []
    import hashlib
    for unit in units:
        for role in ('source', 'target'):
            archive = read_archive(unit, role)
            signature = hashlib.sha256()
            for field in ('ids', 'domains', 'target_encoded', 'score_mask', 'loss_mask',
                          'anchor_label_encoded', 'anchor_capacity_state', 'query_records', 'scaler_sha256'):
                value = np.ascontiguousarray(archive[field])
                signature.update(field.encode()+str(value.dtype).encode()+str(value.shape).encode()+value.tobytes())
            key = (unit['fold'], role)
            digest = signature.hexdigest()
            assert signatures.setdefault(key, digest) == digest, 'COHORT_TARGET_MASK_OR_SCALER_IDENTITY_DIFFERS'
            scores, cells = metrics.score(archive['prediction'], archive['target_encoded'],
                archive['score_mask'], archive['domains'], archive['ids'])
            rows[(unit['name'], role)] = cells
            destination = c.PRIVATE/'analysis_cells'/unit['name']/(role+'.json')
            c.write(destination, cells)
            path, archive_sha = archive_identity(unit, role)
            archive_index[unit['name']+'/'+role] = dict(archive_sha256=archive_sha,
                cell_table_sha256=c.sha(destination), support_signature=digest)
            if unit['action'] == 'new_train':
                expected = c.read(c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json'))
                from scripts.frozen_clock_value.independent_review import Review
                Review().compare(scores, expected['outputs'][role]['scoring'])
            for window, score in scores.items():
                for domain, values in score['sources'].items():
                    source_rows.append(dict(unit=unit['name'], arm=unit['arm'], seed=unit['seed'],
                        fold=unit['fold'], role=role, window=window, source_domain=domain, **values))
    table = Tables(units, rows)
    domain_rows, aggregate, contrasts, joint = [], [], [], []
    for role in ('source', 'target'):
        for group, seeds in GROUPS.items():
            for arm in c.ARMS:
                for window in WINDOWS:
                    cells = table.cells(arm, seeds, role, window)
                    all_cells = [row for fold in c.FOLDS for row in cells[fold].values()]
                    for fold in c.FOLDS:
                        selected = list(cells[fold].values())
                        domain_rows.append(dict(role=role, group=group, arm=arm, window=window, fold=fold,
                            cells=len(selected), points=sum(row['points'] for row in selected),
                            **{metric: shared.mean([row[metric] for row in selected]) for metric in METRICS}))
                    aggregate.append(dict(role=role, group=group, arm=arm, window=window,
                        cells=sum(len(cells[fold]) for fold in c.FOLDS),
                        unique_cell_count=len({name for fold in c.FOLDS for name in cells[fold]}),
                        points=sum(row['points'] for row in all_cells),
                        **{metric: shared.mean([shared.mean([row[metric] for row in cells[fold].values()])
                            for fold in c.FOLDS]) for metric in METRICS},
                        **{'battery_equal_'+metric: shared.mean([row[metric] for row in all_cells]) for metric in METRICS},
                        repeated_source_contexts=role == 'source'))
            for comparison, control in PRIMARY.items():
                for window in WINDOWS:
                    contrasts.extend(dict(role=role, group=group, comparison=comparison, window=window, **row)
                        for row in shared.differences(table, 'SR-111', control, seeds, window, role))
                if role == 'target':
                    joint.extend(dict(group=group, comparison=comparison, **row)
                        for row in shared.joint_windows(table, 'SR-111', control, seeds))
    intervals = primary_intervals(table)
    deletion = []
    for name in PRIMARY:
        available = [row for row in contrasts if row['role'] == 'target' and row['group'] == 'MATCHED_TWO'
                     and row['window'] == 'full' and row['comparison'] == name]
        for removed in c.FOLDS:
            kept = [row for row in available if row['fold'] != removed]
            deletion.append(dict(comparison=name, removed_fold=removed, descriptive_only=True,
                **{metric+'_gain': shared.mean([row[metric+'_gain'] for row in kept]) for metric in RISK_METRICS}))
    ledger, costs = ledger_and_costs(units)
    incidents = engineering_records()
    total = sum(row['new_successful_updates'] for row in ledger)
    assert total == c.verify_source_seal()['new_successful_updates'] and total <= 64000
    assert len(ledger) == 48 and sum(not row['reused'] for row in ledger) == 16
    for name, values in (('RUN_LEDGER', ledger), ('COMPUTE_AND_LABEL_COST', costs),
        ('DOMAIN_METRICS', domain_rows), ('AGGREGATE_METRICS', aggregate),
        ('SOURCE_DOMAIN_METRICS', source_rows), ('PRIMARY_COMPARISONS', contrasts),
        ('SAME_CELL_NEAR_FAR', joint), ('LEAVE_ONE_DOMAIN_OUT', deletion)):
        csv_write(name, values)
    c.write(c.PUBLIC/'PRIMARY_INTERVALS.json', intervals)
    c.write(c.PUBLIC/'ENGINEERING_EVENTS.json', incidents)
    c.write(c.PRIVATE/'ANALYSIS_ARCHIVE_INDEX.json', archive_index)
    summary = dict(status='ALL_48_RECORD_PROTOCOL_UNITS_SCORED', new_training_complete=16,
        reused_selected=32, main_units=48, new_successful_updates=total, update0_selected=0,
        primary_candidate='SR-111', primary=intervals['primary'],
        data_contract='first100_provided_records;strict_physical100_confirmation_deferred',
        source_contexts_overlap=True, historical_target_exposure_retained=True,
        unresolved_formal_failure_records=incidents['unresolved_formal_failure_records'],
        private_archive_index_sha256=c.sha(c.PRIVATE/'ANALYSIS_ARCHIVE_INDEX.json'))
    c.write(c.PUBLIC/'RESULT_SUMMARY.json', summary)
    write_final(aggregate, contrasts, joint, deletion, intervals, ledger, costs, incidents)
    return summary


def write_final(aggregate, contrasts, joint, deletion, intervals, ledger, costs, incidents):
    def select(arm, group='MATCHED_TWO'):
        return next(row for row in aggregate if row['arm'] == arm and row['group'] == group
                    and row['role'] == 'target' and row['window'] == 'full')
    def number(value):
        return '无支持' if value is None else f'{value:.6f}'
    lines = ['# SR-Mamba模块级消融 V1', '', '## 数据合同与执行', '',
        f"完成16次新增端到端训练，复用32个认证selected模型，统一评价48个单元。新增成功更新{sum(row['new_successful_updates'] for row in ledger):,}次，上限64,000次。update0不参与选模。",
        '输入沿用前100条提供记录的VIQ与mask。576块电池、四个LODO划分、种子3407与2024、标签支持、128个query、BOTH多前缀损失及16维解析Flow保持登记身份。真实SOH及SOH100继续作为监督，部署输入限于VIQ。',
        '原物理循环合同恢复仍处于DEFERRED。删圈、重编号、RPT与形成圈原点尚未全部认证，本轮结论属于既有加工数据上的回顾性机制比较。四个目标域已有研发曝光，source选模封存的保护范围限于本轮新增训练。',
        '物理单位的VIQ记为X，R是X经原source-train通道仿射标准化后的视图。N的V沿用R_V，I和Q先除以早期参考尺度，再经冻结参考scaler标准化。原始幅值内容路径以R表示，其数值经过标准化。',
        '', '## 六组主结果', '',
        '| 配置 | 四域等权MAPE % | native MAE | native RMSE | 电池等权MAPE % | 参数 |',
        '|---|---:|---:|---:|---:|---:|']
    parameters = {row['arm']: row['parameters'] for row in ledger}
    for arm in c.ARMS:
        row = select(arm)
        lines.append(f"| {arm} | {number(row['MAPE'])} | {number(row['MAE'])} | {number(row['RMSE'])} | {number(row['battery_equal_MAPE'])} | {parameters[arm]:,} |")
    lines.extend(['', '先对同电池两个已拟合种子的风险取平均，再做域内电池平均，最后对四域等权。这一统计针对两次训练的风险，预测集成未参与评分。各窗口RMSE也沿用逐电池风险平均。',
        '', '## 两项预登记主要比较', '',
        '| 对照减SR-111，正值有利于SR-111 | MAPE差，百分点 | 95%条件区间 | Bonferroni 97.5%条件区间 |',
        '|---|---:|---|---|'])
    for name, control in PRIMARY.items():
        value = intervals['primary'][name]['MAPE']
        a, b = value['conditional_95'], value['conditional_Bonferroni_97p5']
        lines.append(f"| {control}减SR-111 | {value['estimate']:+.6f} | [{a['lower']:+.6f}, {a['upper']:+.6f}] | [{b['lower']:+.6f}, {b['upper']:+.6f}] |")
    lines.extend(['', '固定域内配对电池bootstrap10,000次，随机种子20261108，同电池两个种子的风险先均值。两项全轨迹MAPE组成同一主要比较家族。MAE与RMSE为次要风险，六时距及删一域结果提供适用边界。区间没有覆盖完整训练随机性、历史研发搜索或未知来源。',
        '', '## 逐域、逐种子及近远端代价', ''])
    for comparison, control in PRIMARY.items():
        lines.extend([f'### {control}减SR-111', ''])
        for row in contrasts:
            if row['comparison'] == comparison and row['role'] == 'target' and row['window'] == 'full' and row['group'] == 'MATCHED_TWO':
                lines.append(f"- {row['fold']}，MAPE差{row['MAPE_gain']:+.6f}个百分点，MAE差{row['MAE_gain']:+.6f}，SR-111的逐电池MAPE改善{row['MAPE_improved_cells']}/{row['cells']}。")
        for group in ('SEED3407', 'SEED2024'):
            rows = [row for row in contrasts if row['comparison'] == comparison and row['role'] == 'target'
                    and row['window'] == 'full' and row['group'] == group]
            lines.append(f"- {group}，四域等权MAPE差{np.mean([row['MAPE_gain'] for row in rows]):+.6f}个百分点，MAE差{np.mean([row['MAE_gain'] for row in rows]):+.6f}。")
        for row in joint:
            if row['comparison'] == comparison and row['group'] == 'MATCHED_TWO':
                lines.append(f"- {row['fold']}同电池近远端共同支持{row['cells']}块，近端MAE差{number(row['near_MAE_gain'])}，远端MAE差{number(row['far_MAE_gain'])}，近差远好{row['near_bad_far_good']}块，近好远差{row['near_good_far_bad']}块。")
        removed = [row for row in deletion if row['comparison'] == comparison]
        lines.append('- 四次描述性删一域MAPE差为' + '，'.join(f"去掉{row['removed_fold']}后{row['MAPE_gain']:+.6f}" for row in removed) + '个百分点。')
        lines.append('')
    lines.extend(['## 机制结论与归因边界', ''])
    for comparison, control in PRIMARY.items():
        interval = intervals['primary'][comparison]['MAPE']['conditional_Bonferroni_97p5']
        direction = ('校正条件区间整体为正' if interval['lower'] > 0 else
                     '校正条件区间整体为负' if interval['upper'] < 0 else '校正条件区间跨零')
        lines.append(f"{control}减SR-111的{direction}。")
        if comparison == 'INDIVIDUAL_REFERENCE':
            statement = ('该控制下保留个体分母的风险优势获得条件支持。' if interval['lower'] > 0 else
                         '该控制下固定人群参考的风险更低，个体分母的优势未保留。' if interval['upper'] < 0 else
                         '个体分母相对固定人群参考的优势尚不确定，跨零区间不能作为等价证据。')
        else:
            statement = ('完整跨记录栈的条件预测价值获得支持，参数量和训练随机性差异仍参与解释。' if interval['lower'] > 0 else
                         '删除完整跨记录栈的控制风险更低，本轮不足以支持保留该完整栈的收益主张。' if interval['upper'] < 0 else
                         '保留完整跨记录栈的收益尚不确定，局部序列混合仍存在于两组中。')
        lines.append(statement)
    lines.extend(['',
        'GlobalRef使用reference有效source-train电池q_i的电池等权FP64中位数，固定原SR-111参考scaler与validity/fallback。该对照检验在固定数值坐标中保留个体分母的价值，同时改变选择输入的分布与优化条件。冻结scaler仍含训练人群的自参考统计，个体参考的增益不能直接解释为真实物理状态识别。',
        'NoCross移除两层完整跨记录condition_blocks，参数从100,525降至44,093，保留64维记录token、record_position、condition_norm、masked mean与last-valid形成的128维summary以及全部原Flow。局部Mamba及跨patch状态混合仍存在。删除跨记录栈也改变dropout随机数消耗，因此比较包含容量、栈功能与训练噪声的共同差异。单独将差值归因于递推的解释超出本轮设计。',
        '参考有效性、mask、支持及冻结scaler固定时，个体自参考路由对物理I/Q共同缩放的K不变性限于局部SSD线性混合核，位于门控归一化、输出投影及残差之前。R内容、z门控和后续网络仍可利用尺度，完整预测的尺度不变性超出该推导。',
        'PM16、NORM、FUSE与SR-111复用原认证模型。所有六组的未来Flow一致。本轮对局部自参考选择路由的支撑须同时结合普通归一化、普通双视图融合以及两项新增对照。继承的跨记录栈、历史汇聚和Flow可作为架构组成叙述，其新颖性需另行论证。',
        '', '## Source风险与支持', '',
        'SOURCE_DOMAIN_METRICS.csv保留每折、每种子、每配置、每窗口的原source-domain风险及电池和点支持。DOMAIN_METRICS.csv与AGGREGATE_METRICS.csv中的source结果按验证上下文报告。相同电池可出现在多个source上下文，出现数与独立电池数分别列出，source上下文未作为独立电池bootstrap样本。',
        '', '## 计算、失败与恢复', '',
        f"新增16次训练的训练与验证累计任务墙钟为{sum(row['training_seconds']+row['validation_seconds'] for row in costs if row['current_stage_training_cost'])/3600:.3f}小时。复用32份模型的原source训练与验证累计任务墙钟为{sum(row['training_seconds']+row['validation_seconds'] for row in costs if not row['current_stage_training_cost'])/3600:.3f}小时，作为历史成本单列。本轮复用预测引入的新增训练为0。",
        f"GPU P0登记尝试共{len(incidents['P0_attempts'])}项。训练前验收及身份封锁失败按P0事件保留，正式训练失败记录另列。当前未解决正式失败文件{incidents['unresolved_formal_failure_records']}份。完整事件与SHA在ENGINEERING_EVENTS.json，逐单元成功更新、attempts、跳过、恢复materializations与原pending状态在RUN_LEDGER.csv。",
        '首个GPU工程检查通过后的代码身份封锁失败属于训练前工程事件，正式训练在有效执行锁建立后进行。执行者补记两次CPU P0均通过、每次44次固定source小样本forward及0优化更新，计数依据执行者报告、验收代码和最终CPU回执。首CPU及首GPU完整P0回执后来被覆盖，首GPU检查通过与封锁失败由attempt-history及私有append日志保留。补记与现存机器回执分别归档。共享服务器墙钟和CUDA事件计时受排队及其他作业争用影响，任务墙钟求和也包含并行重叠。',
        *(['统一评价回传与推送期间，通用隐私字段检查将聚合inference_cost中的target键与恢复误差中的prediction标量拦截为待审元数据，导致本地controller中断。修复范围限于未锁定的发布审查，增加严格scalar-metric schema与有限恢复差值类型检查后，从既有source封存及evaluation断点接续。服务器评价在此期间继续执行，该事件单列为回传与发布中断。科学代码和执行锁保持原身份，正式训练重跑0次。事件及审查恢复摘要保存在PUBLICATION_SCHEMA_RECOVERY.json，并由ENGINEERING_EVENTS.json绑定SHA。']
          if incidents.get('publication_schema_recovery') else []),
        ('最终本地工件核对发现Windows与Linux的NPZ creator-system元数据不同，导致容器SHA不同。8份实际Linux source视图已完整回传，并逐成员比较未压缩NPY内容SHA，全部一致。原Windows容器保留私有备份，缓存封装差异与模型输入数组、预测或指标变化分别记录。CANONICAL_SOURCE_CACHE_RECOVERY.json及其ENGINEERING_EVENTS绑定保留完整核验。'
         if incidents['canonical_source_cache_recovery'] else '本地source视图容器的跨平台身份核验另行记录。'),
        'COMPUTE_AND_LABEL_COST.csv单列参数、训练/验证时间、显存峰值、标签访问与前向microbatch计数。重复标签访问数属于训练呈现成本，不能换算为独立标签数量。',
        '', '## 优势、风险与置信度', '',
        '优势是复用认证控制、完整保留两种子与四域，并通过source封存后统一评价约束本轮执行。独立数组复算及selected source恢复结果为执行身份与指标一致性提供直接证据，置信度以独立复核状态为准。',
        '主要风险是原记录合同的物理坐标缺口、既有开发曝光、两个种子覆盖有限，以及NoCross的容量和随机性混杂。这些限制保留在全部结果解释中。对未知来源的预测改善、论文级原创性和电化学因果结论，当前证据置信度低。',
        '', '## 研究决定', '',
        '本轮按预登记两项比较判断个体参考及完整跨记录栈的条件价值，保留所有负向来源与近远端交换。局部选择路由的独立贡献须结合六组完整风险。严格物理前100圈确认继续等待原数据合同恢复，当前任务没有登记自动追加模型或种子。',
        '', '完整指标见DOMAIN_METRICS.csv、AGGREGATE_METRICS.csv、SOURCE_DOMAIN_METRICS.csv、PRIMARY_COMPARISONS.csv、SAME_CELL_NEAR_FAR.csv、LEAVE_ONE_DOMAIN_OUT.csv和PRIMARY_INTERVALS.json。逐电池预测、标签、mask与checkpoint保存在私有工件中。',''])
    c.REPORT.mkdir(parents=True, exist_ok=True)
    (c.REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    generate()
