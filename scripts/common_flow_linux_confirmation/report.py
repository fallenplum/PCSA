"""Report the fixed Linux-completed factorial and execution-path sensitivity."""
from itertools import product
from pathlib import Path
import csv
import shutil

import numpy as np

from . import common as c
from .evaluate import (LINUX_SOURCE, load_archive, prediction_difference,
    verify_source_replay_seal)
from scripts.common_flow_state_encoder_factorial import report as original


ARMS = original.ARMS
SEEDS = original.SEEDS
GROUPS = original.GROUPS
WINDOWS = original.WINDOWS
METRICS = original.METRICS
COMPARISONS = original.COMPARISONS
BOOTSTRAP_SEED = original.BOOTSTRAP_SEED
PRIMARY_COVERAGE = original.PRIMARY_COVERAGE
mean = original.mean
differences = original.differences
joint_windows = original.joint_windows
paired_bootstrap = original.paired_bootstrap
summary = original.summary
assert_matched = original.assert_matched


def csv_write(name, rows, empty_fields=None):
    assert rows or empty_fields, 'REQUIRED_TABLE_WITHOUT_SCHEMA'
    path = c.PUBLIC/(name+'.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else empty_fields
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


class Tables:
    def __init__(self, units):
        self.units = {(u['arm'], u['seed'], u['fold']): u for u in units}
        assert len(self.units) == 32
        assert set(self.units) == set(product(ARMS, SEEDS, c.FOLDS))
        self.cache = {}

    def cells(self, arm, seeds, role='target', window='full'):
        result = {}
        for fold in c.FOLDS:
            runs = []
            for seed in seeds:
                unit = self.units[(arm, seed, fold)]
                key = (unit['name'], role)
                if key not in self.cache:
                    self.cache[key] = c.read(c.PRIVATE/'evaluations'/unit['name']/(role+'_cells.json'))
                selected = [row for row in self.cache[key] if row['window'] == window]
                table = {row['battery_id']: row for row in selected}
                assert len(table) == len(selected)
                runs.append(table)
            assert all(set(runs[0]) == set(run) for run in runs)
            result[fold] = {}
            for name in sorted(runs[0]):
                assert len({run[name]['points'] for run in runs}) == 1
                assert len({run[name]['domain'] for run in runs}) == 1
                result[fold][name] = dict(points=runs[0][name]['points'], domain=runs[0][name]['domain'],
                    **{key: mean([run[name][key] for run in runs]) for key in METRICS})
        return result


def _ledger(units, lock):
    ledger, costs = [], []
    bindings = c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    for unit in units:
        reused = unit['action'] == 'reuse'
        receipt_path = Path(bindings[unit['name']]['fit_receipt_path']) if reused else c.PUBLIC/'fits'/(unit['name']+'.json')
        fit = c.read(receipt_path)
        initial = lock['initializations'][unit['arm']+'/'+str(unit['seed'])]
        assert fit['build']['initial_state_sha256'] == initial['initial_state_sha256']
        row = dict(unit=unit['name'], original_unit=c.base_name(unit), arm=unit['arm'],
            fold=unit['fold'], seed=unit['seed'], reused=reused,
            new_successful_updates=0 if reused else fit['successful_updates'],
            selected_update=fit['selected_update'], selected_training_total_updates=fit['successful_updates'],
            parameters=initial['parameters'], active_parameters=initial['active_parameters'],
            initial_state_sha256=initial['initial_state_sha256'], fit_receipt_sha256=c.sha(receipt_path))
        for key in ('attempts', 'amp_skips', 'sample_presentations', 'successful_sample_presentations',
                'auxiliary_input_presentations', 'training_seconds', 'validation_seconds', 'cuda_event_seconds',
                'cuda_event_scope', 'main_future_label_presentations', 'main_anchor_label_presentations',
                'auxiliary_future_label_presentations', 'auxiliary_anchor_label_presentations',
                'training_main_forward_microbatches', 'training_auxiliary_forward_microbatches',
                'peak_gpu_allocated_bytes', 'peak_gpu_reserved_bytes', 'cap_reached', 'patience_reached'):
            row[key] = fit.get(key)
        row['recovery_materializations'] = fit.get('recovery', {}).get('materialized')
        row['physical_pending_step_state'] = fit.get('recovery', {}).get('physical_pending_step_state')
        ledger.append(row)
        if reused:
            continue
        assert fit['successful_updates'] <= 4000
        for phase in ('main', 'auxiliary'):
            costs.append(dict(unit=unit['name'], phase=phase, cutoff=100 if phase == 'main' else '40/60/80',
                attempts=fit['attempts'], sample_presentations=fit['sample_presentations'] if phase == 'main' else fit['auxiliary_input_presentations'],
                forward_microbatches=fit['training_'+phase+'_forward_microbatches'],
                future_label_visits=fit[phase+'_future_label_presentations'],
                anchor_label_visits=fit[phase+'_anchor_label_presentations'], accounting='completed_fit_receipt_total'))
        for cutoff, block in fit['per_cutoff_supervision'].items():
            costs.append(dict(unit=unit['name'], phase='auxiliary', cutoff=int(cutoff),
                attempts=block['attempts'], sample_presentations=block['samples'], forward_microbatches=None,
                future_label_visits=block['future_label_visits'], anchor_label_visits=block['anchor_label_visits'],
                accounting='completed_fit_receipt_cutoff;microbatch_split_not_recorded'))
    assert len([row for row in ledger if not row['reused']]) == 11
    assert sum(row['new_successful_updates'] for row in ledger) <= 44000
    return ledger, costs


def _history():
    identities = []
    names = ('PRIMARY_RESULTS.csv', 'PER_SEED.csv', 'PER_DOMAIN.csv', 'WINDOW_RESULTS.csv',
        'NEAR_FAR_SAME_CELL.csv', 'PAIRED_CELL_GAINS.csv', 'DOMAIN_REMOVAL_SENSITIVITY.csv',
        'DOMAIN_WINDOW_RISKS.csv', 'FACTORIAL_CONTRASTS.json', 'PAIRED_INTERVALS.json',
        'INTERACTION.json', 'TRAINING_LEDGER.csv', 'SUPERVISION_AND_CUTOFF_COST.csv')
    for name in names:
        source = c.OLD_PUBLIC/name
        destination = c.PUBLIC/('MIXED_ORIGINAL_'+name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        assert c.sha(source) == c.sha(destination)
        identities.append(dict(source=name, source_sha256=c.sha(source), copy=destination.name))
    c.write(c.PUBLIC/'HISTORICAL_RESULT_IDENTITY.json', dict(status='ORIGINAL_MIXED_32_PRESERVED_BYTE_IDENTICALLY',
        identities=identities, original_main_results_not_overwritten=True,
        original_three_seed_BOTH_signal_retained=True, coordinate_and_hard_sharing_NO_GO_retained=True))
    with (c.OLD_PUBLIC/'PRIMARY_RESULTS.csv').open(encoding='utf-8-sig', newline='') as handle:
        return [row for row in csv.DictReader(handle) if row['group'] == 'MATCHED_TWO']


def _replay_tables(units, receipts):
    source_rows, heldout_rows, limits = [], [], []
    for unit in units:
        replay = c.read(c.PUBLIC/'source_replay_receipts'/(unit['name']+'.json'))
        row = dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'],
            reused=unit['action'] == 'reuse', main_prediction_source=replay['main_prediction_source'],
            linux_replay_available=replay['linux_replay_available'],
            source_replay_within_tolerance=replay['source_replay_within_tolerance'],
            fallback_reason=replay['fallback_reason'], **(replay['source_prediction_difference'] or {}))
        for metric in ('MAPE', 'MAE', 'RMSE', 'point_MAPE'):
            row['original_source_'+metric] = replay['reference_source_scoring']['full'][metric]
            row['Linux_source_'+metric] = replay['linux_source_scoring']['full'][metric] if replay['linux_source_scoring'] else None
            row['main_source_'+metric] = replay['main_source_scoring']['full'][metric]
        source_rows.append(row)
        if replay['main_prediction_source'] != LINUX_SOURCE:
            limits.append(dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'],
                reason=replay['fallback_reason'], main_prediction_source=replay['main_prediction_source']))
        evaluation = receipts[unit['name']]
        if evaluation['heldout_replay_has_visible_difference']:
            difference = evaluation['heldout_prediction_difference']
            row = dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'],
                main_prediction_source=evaluation['main_prediction_source'], **difference)
            for metric in METRICS:
                row['original_'+metric] = evaluation['original_heldout']['scoring']['full'][metric]
                row['Linux_replay_'+metric] = evaluation['linux_replay']['heldout']['scoring']['full'][metric]
                row['main_'+metric] = evaluation['outputs']['target']['scoring']['full'][metric]
            heldout_rows.append(row)
    csv_write('SOURCE_REPLAY_COMPARISONS', source_rows)
    csv_write('HELDOUT_REPLAY_DIFFERENCES', heldout_rows, empty_fields=['unit', 'maximum_encoded_difference'])
    c.write(c.PUBLIC/'REPLAY_ENVIRONMENT_LIMITATIONS.json', dict(status='SOURCE_FIXED_ARCHIVE_POLICY',
        fallback_units=limits, fallback_count=len(limits), fresh_Linux_main_units=32-len(limits),
        heldout_visible_difference_units=len(heldout_rows), tolerance=1e-10,
        source_only_main_choice_preserved=True, target_difference_did_not_change_main_choice=True))
    return limits


def _environment_sensitivity(units, receipts):
    overrides_path = c.PRIVATE/'HISTORICAL_BINDINGS.json'
    overrides = c.read(overrides_path) if overrides_path.exists() else {}
    rows = []
    for unit in units:
        if unit['action'] != 'new_train':
            continue
        base = c.base_name(unit)
        old_binding = overrides.get(base, {})
        old_receipt_path = Path(old_binding.get('evaluation_receipt_path', c.OLD_PUBLIC/'evaluation_receipts'/(base+'.json')))
        old_evaluation = c.read(old_receipt_path)
        old_fit_path = Path(old_binding.get('fit_receipt_path', c.OLD_PUBLIC/'fits'/(base+'.json')))
        old_fit = c.read(old_fit_path)
        fit = c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
        assert old_fit['build']['initial_state_sha256'] == fit['build']['initial_state_sha256']
        for role in ('source', 'target'):
            old_path = Path(old_binding.get(role+'_archive', c.OLD_PRIVATE/'evaluations'/base/(role+'.npz')))
            assert c.sha(old_path) == old_evaluation['outputs'][role]['archive_sha256']
            new_path = c.PRIVATE/'evaluations'/unit['name']/(role+'.npz')
            difference = prediction_difference(load_archive(old_path), load_archive(new_path))
            a = old_evaluation['outputs'][role]['scoring']['full']
            b = receipts[unit['name']]['outputs'][role]['scoring']['full']
            row = dict(unit=unit['name'], original_unit=base, arm=unit['arm'], fold=unit['fold'],
                seed=unit['seed'], role=role, old_selected_update=old_fit['selected_update'],
                Linux_selected_update=fit['selected_update'], old_total_updates=old_fit['successful_updates'],
                Linux_total_updates=fit['successful_updates'], **difference)
            for metric in (*METRICS, 'point_MAPE'):
                row['old_'+metric] = a[metric]
                row['Linux_'+metric] = b[metric]
                row[metric+'_risk_change_Linux_minus_old'] = b[metric]-a[metric]
            rows.append(row)
    assert len(rows) == 22
    csv_write('EXECUTION_ENVIRONMENT_SENSITIVITY', rows)
    c.write(c.PUBLIC/'ENVIRONMENT_SENSITIVITY_SCOPE.json', dict(registered_retrained_units=11,
        source_and_heldout_rows=len(rows), same_full_initialization_hashes_verified=True,
        measurement='execution_environment_and_training_selection_path_joint_sensitivity',
        hardware_only_causal_effect_identified=False, old_new_results_never_selected_by_better_risk=True))
    return rows


def generate(units=None):
    units = c.units() if units is None else units
    lock = c.verify_lock()
    assert lock['statistics']['bootstrap_seed'] == BOOTSTRAP_SEED
    assert lock['statistics']['primary_comparison_coverage'] == PRIMARY_COVERAGE
    assert lock['statistics']['replicates'] == 10000
    c.verify_source_seal()
    verify_source_replay_seal()
    assert len(units) == 32 and sum(unit['action'] == 'new_train' for unit in units) == 11
    seal_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    replay_sha = c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json')
    receipts = {unit['name']: c.read(c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')) for unit in units}
    for unit in units:
        row = receipts[unit['name']]
        assert row['status'] == 'COMPLETE' and row['unit'] == unit
        assert row['source_selection_seal_sha256'] == seal_sha and row['source_replay_seal_sha256'] == replay_sha
        assert row['new_optimizer_updates'] == 0 and not row['target_used_for_selection']
        for role in ('source', 'target'):
            assert c.sha(c.PRIVATE/'evaluations'/unit['name']/(role+'.npz')) == row['outputs'][role]['archive_sha256']
    table = Tables(units)
    ledger, costs = _ledger(units, lock)
    per_domain, source_details = [], []
    for unit in units:
        for role, block in receipts[unit['name']]['outputs'].items():
            for window, score in block['scoring'].items():
                per_domain.append(dict(arm=unit['arm'], seed=unit['seed'], fold=unit['fold'], role=role,
                    window=window, cells=score['cells'], points=score['points'], **{key: score[key] for key in METRICS}))
                if role == 'source':
                    for domain, value in score['sources'].items():
                        source_details.append(dict(arm=unit['arm'], seed=unit['seed'], context=unit['fold'],
                            source_domain=domain, window=window, **value))
    per_seed = []
    for arm, seed, role, window in product(ARMS, SEEDS, ('source', 'target'), WINDOWS):
        selected = [row for row in per_domain if (row['arm'], row['seed'], row['role'], row['window']) == (arm, seed, role, window)]
        assert len(selected) == 4
        per_seed.append(dict(arm=arm, seed=seed, role=role, window=window,
            supported_contexts=sum(row['MAPE'] is not None for row in selected),
            **{key: mean([row[key] for row in selected]) for key in METRICS}))
    primary, windows = [], []
    for group, seeds in GROUPS.items():
        for arm, role, window in product(ARMS, ('source', 'target'), WINDOWS):
            selected = [row for row in per_seed if row['arm'] == arm and row['seed'] in seeds and row['role'] == role and row['window'] == window]
            cells = table.cells(arm, seeds, role, window)
            row = dict(group=group, seeds='/'.join(map(str, seeds)), arm=arm, role=role, window=window,
                cell_appearances=sum(len(values) for values in cells.values()),
                supported_contexts=sum(bool(values) for values in cells.values()),
                **{key: mean([row[key] for row in selected]) for key in METRICS},
                **{'battery_equal_'+key: mean([value[key] for domain in cells.values() for value in domain.values()]) for key in ('MAPE', 'MAE', 'RMSE')})
            windows.append(row)
            if window == 'full':
                primary.append(row)
    paired, removals, near_far, warnings, intervals = [], [], [], [], {}
    for label, candidate, control, is_primary in COMPARISONS:
        for group, seeds in GROUPS.items():
            domains = differences(table, candidate, control, seeds)
            paired += [dict(comparison=label, group=group, seeds='/'.join(map(str, seeds)), candidate=candidate, control=control, **row) for row in domains]
            for omitted in c.FOLDS:
                selected = [row for row in domains if row['fold'] != omitted]
                removals.append(dict(comparison=label, group=group, descriptively_omitted_domain=omitted,
                    MAPE_gain=mean([row['MAPE_gain'] for row in selected]), MAE_gain=mean([row['MAE_gain'] for row in selected])))
            joint = [dict(comparison=label, group=group, seeds='/'.join(map(str, seeds)), **row)
                for row in joint_windows(table, candidate, control, seeds)]
            near_far += joint
            for row in joint:
                for window, metric in product(('near', 'far1000'), ('MAPE', 'MAE', 'RMSE')):
                    warnings.append(dict(comparison=label, group=group, fold=row['fold'],
                        cells=row['cells'], points=row[window+'_points'], window=window, metric=metric,
                        candidate=row[window+'_candidate_'+metric], control=row[window+'_control_'+metric],
                        absolute_increase=row[window+'_'+metric+'_absolute_increase'],
                        relative_degradation=row[window+'_'+metric+'_relative_degradation'],
                        over5pct_warning=row[window+'_'+metric+'_over5pct_warning'],
                        native_MAE_absolute_increase=row[window+'_MAE_absolute_increase']))
        a, b = table.cells(candidate, SEEDS), table.cells(control, SEEDS)
        assert_matched(a, b)
        intervals[label] = {key: paired_bootstrap({fold: [b[fold][name][key]-a[fold][name][key]
            for name in sorted(a[fold])] for fold in c.FOLDS}, PRIMARY_COVERAGE if is_primary and key == 'MAPE' else .95)
            for key in ('MAPE', 'MAE', 'RMSE')}
    risks = {arm: table.cells(arm, SEEDS) for arm in ARMS}
    for arm in ARMS:
        assert_matched(risks['OM16'], risks[arm])
    interaction = {key: paired_bootstrap({fold: [(risks['PM16'][fold][name][key]-risks['OM16'][fold][name][key])
        -(risks['PA16'][fold][name][key]-risks['OA16'][fold][name][key])
        for name in sorted(risks['OM16'][fold])] for fold in c.FOLDS}, .95) for key in ('MAPE', 'MAE', 'RMSE')}
    summaries = {label: summary(label, candidate, control, is_primary, primary, per_seed, table, intervals[label])
        for label, candidate, control, is_primary in COMPARISONS}
    source_cells = table.cells('OM16', SEEDS, role='source')
    source_ids = {name for values in source_cells.values() for name in values}
    source_appearances = sum(len(values) for values in source_cells.values())
    assert source_appearances == 191 and len(source_ids) == 56
    assert sum(len(values) for values in risks['OM16'].values()) == 337
    for name, rows in (('PRIMARY_RESULTS', primary), ('PER_DOMAIN', per_domain), ('PER_SEED', per_seed),
            ('WINDOW_RESULTS', windows), ('PAIRED_CELL_GAINS', paired), ('SOURCE_DOMAIN_DETAILS', source_details),
            ('DOMAIN_REMOVAL_SENSITIVITY', removals), ('NEAR_FAR_SAME_CELL', near_far),
            ('DOMAIN_WINDOW_RISKS', warnings), ('TRAINING_LEDGER', ledger), ('SUPERVISION_AND_CUTOFF_COST', costs)):
        csv_write(name, rows)
    c.write(c.PUBLIC/'FACTORIAL_CONTRASTS.json', summaries)
    c.write(c.PUBLIC/'PAIRED_INTERVALS.json', dict(comparisons=intervals,
        primary_MAPE_family=['D_M', 'D_A'], primary_MAPE_coverage=.975,
        correction='Bonferroni_two_MAPE_contrasts_only;percentile_bootstrap_nominal',
        nominal_familywise_coverage=.95, other_contrasts_exploratory=True,
        source_bootstrap_performed=False, source_context_appearances=191, source_provided_IDs=56))
    c.write(c.PUBLIC/'INTERACTION.json', dict(I=interaction, formula='D_M-D_A', exploratory=True,
        four_absolute_risks_required_for_interpretation=True))
    historical = _history()
    limitations = _replay_tables(units, receipts)
    sensitivity = _environment_sensitivity(units, receipts)
    decision = _write_final(primary, summaries, interaction, historical, limitations, sensitivity, ledger, warnings)
    c.write(c.PUBLIC/'STRUCTURE_DECISION.json', decision)
    replays = [c.read(c.PUBLIC/'source_replay_receipts'/(unit['name']+'.json')) for unit in units]
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json', dict(status='PASS', evaluation_units=32,
        expected_private_prediction_archives=64,
        independent_checks=sum(row['independent_checks'] for row in receipts.values())+sum(row['independent_checks'] for row in replays),
        maximum_scoring_difference=max(row['maximum_scoring_difference'] for row in list(receipts.values())+replays),
        validation_snapshots_replayed=sum(row['validation_snapshots_replayed'] for row in replays),
        validation_snapshot_model_forward_calls=0, old_training_step_JSONs_read_for_reporting=0,
        new_optimizer_updates=0, archive_fallback_units=len(limitations)))
    status = dict(status='COMPLETE_VERIFIED', new_training_completed=11, reused_units=21,
        core_evaluation_units=32, successful_updates=sum(row['new_successful_updates'] for row in ledger),
        failed_training=0, unstarted_authorized_training=0, target_used_for_selection=False,
        archive_fallback_units=len(limitations), old_mixed_table_preserved=True)
    c.write(c.PUBLIC/'EXECUTION_STATUS.json', status)
    files = [path for path in c.PUBLIC.glob('*') if path.is_file() and path.name not in ('COMPLETE.json', 'RUN_STATUS.json')]
    files.append(c.REPORT/'FINAL_RESEARCH_ANSWER.md')
    c.write(c.PUBLIC/'COMPLETE.json', dict(**status, lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=seal_sha, source_replay_seal_sha256=replay_sha,
        outputs=[dict(path=path.relative_to(c.ROOT).as_posix(), sha256=c.sha(path)) for path in files]))
    print('LINUX_CONFIRMATION_COMPLETE_VERIFIED 11 NEW 21 REUSED 32 EVALUATED', flush=True)
    return summaries


def _write_final(primary, summaries, interaction, historical, limitations, sensitivity, ledger, warnings):
    source_alignment = {label: all(row['MAPE_gain'] > 0 and row['MAE_gain'] > 0
        for row in summaries[label]['seed_directions']['source']) for label in ('D_M', 'D_A')}
    condition_supported = {label: summaries[label]['resource_standards_met'] and source_alignment[label]
        for label in ('D_M', 'D_A')}
    if all(condition_supported.values()):
        interpretation = '两种条件骨干均有符合本轮实用性参考及source同向的观测器增量。'
        main_decision = 'OBSERVED_CROSS_BACKBONE_INCREMENT_WITHIN_REGISTERED_SCOPE'
    elif any(condition_supported.values()):
        interpretation = '仅部分条件骨干达到本轮实用性参考及source同向要求，观测器价值具有条件范围。'
        main_decision = 'CONDITION_SPECIFIC_INCREMENT_ONLY'
    else:
        interpretation = '本轮尚未建立同时满足实用性参考与source同向要求的通用观测器优势。'
        main_decision = 'NO_GENERAL_OBSERVER_PROMOTION'
    text = ['# 共同Flow四臂的Linux环境补齐结果', '',
        '**11条新增Linux训练、21个预先固定复用单元、32个核心评价完成。**', '',
        interpretation, '',
        '新表固定使用11个新Linux selected与21个历史Linux selected。各单元的主评价归档来源在source重放时确定，全部source重放封存后统一评价target。原四域已有开发曝光。', '',
        '## 原混合环境与Linux补齐主表', '',
        '|表|方法|队列|MAPE %|native MAE|电池等权MAPE %|', '|---|---|---|---:|---:|---:|']
    for row in historical:
        text.append(f"|原混合环境|{row['arm']}|{row['role']}|{float(row['MAPE']):.6f}|{float(row['MAE']):.9f}|{float(row['battery_equal_MAPE']):.6f}|")
    for row in primary:
        if row['group'] == 'MATCHED_TWO':
            text.append(f"|Linux补齐|{row['arm']}|{row['role']}|{row['MAPE']:.6f}|{row['MAE']:.9f}|{row['battery_equal_MAPE']:.6f}|")
    text += ['', '新主表先平均同电池两seed风险，随后域内电池等权、四域等权。电池等权列保留另一种权重定义。source先在context内按来源等权，再平均四context。', '',
        '## 共同未来Flow下的观测器增量', '']
    for label in ('D_M', 'D_A'):
        result = summaries[label]
        m, a = result['intervals']['MAPE'], result['intervals']['MAE']
        text += [f'### {label}', '',
            f"R({result['control']})−R({result['candidate']})的MAPE增益为{m['estimate']:+.6f}个百分点，97.5%条件区间[{m['lower']:+.6f}, {m['upper']:+.6f}]。native MAE增益为{a['estimate']:+.9f}，探索性95%区间[{a['lower']:+.9f}, {a['upper']:+.9f}]。",
            'target两seed的MAPE/MAE增益为'+'，'.join(f"{row['seed']} {row['MAPE_gain']:+.6f}/{row['MAE_gain']:+.9f}" for row in result['seed_directions']['heldout'])+'。',
            'source两seed的MAPE/MAE增益为'+'，'.join(f"{row['seed']} {row['MAPE_gain']:+.6f}/{row['MAE_gain']:+.9f}" for row in result['seed_directions']['source'])+'。',
            f"全部四项实用性参考满足为{result['resource_standards_met']}。逐项为{result['resource_standards']}。source两seed同向为{source_alignment[label]}。",
            '逐域MAPE/MAE增益和MAPE改善电池数为'+'，'.join(f"{row['fold']} {row['MAPE_gain']:+.6f}/{row['MAE_gain']:+.9f}，{row['MAPE_improved_cells']}/{row['cells']}" for row in result['per_domain'])+'。', '']
    text += ['两个主MAPE各97.5%域内配对电池bootstrap区间用于名义95%的两项家族控制，共10000次。其它指标、骨干次比较和I使用探索性95%区间。先平均seed风险，区间条件于已拟合seed及固定已曝光四域，未覆盖完整训练随机性和未知来源。', '',
        '## 骨干比较与交互', '',
        '|对比|MAPE增益 pp|探索性95%区间|native MAE增益|', '|---|---:|---|---:|']
    for label in ('BACKBONE_O', 'BACKBONE_P'):
        result = summaries[label]
        value = result['intervals']['MAPE']
        text.append(f"|{label}|{value['estimate']:+.6f}|[{value['lower']:+.6f}, {value['upper']:+.6f}]|{result['MAE_gain']:+.9f}|")
    value = interaction['MAPE']
    text += ['', f"I=D_M−D_A为{value['estimate']:+.6f}个百分点，探索性95%区间[{value['lower']:+.6f}, {value['upper']:+.6f}]。I须结合四臂绝对风险和两个D解释。包含零的区间不足以建立等价性。", '',
        '## 各域同电池近远端代价', '',
        '主队列保留337块电池。近端101–200、远端501–1000使用同电池交集，偏移沿provided record坐标。完整near/mid/far/tail、各seed、支持数及全部四次删域敏感性保存在配套表。', '',
        '|比较|组别|域|窗口|电池数|对照MAE|候选MAE|绝对增加|相对恶化|',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    noted = [row for row in warnings if row['metric'] == 'MAE' and row['over5pct_warning']]
    for row in noted:
        relative = f"{100*row['relative_degradation']:.2f}%" if row['relative_degradation'] is not None else 'control=0'
        text.append(f"|{row['comparison']}|{row['group']}|{row['fold']}|{row['window']}|{row['cells']}|{row['control']:.9f}|{row['candidate']:.9f}|{row['native_MAE_absolute_increase']:+.9f}|{relative}|")
    if not noted:
        text.append('|全部比较|全部组别|—|—|—|—|—|—|未触发>5% MAE警示|')
    text += ['', '窗口限制分别报告，平均正增量及局部负结果同时保留。所有四次删域仅作描述。', '',
        '## source重放与评价环境边界', '',
        f'32个固定selected先做source复核，容差保持1e−10。新11个selected均通过同环境source恢复。21个复用单元中有{len(limitations)}个按source固定规则使用认证原归档作为主评价。',
        'SOURCE_REPLAY_COMPARISONS完整列出source原值与Linux重放，HELDOUT_REPLAY_DIFFERENCES只列确有输出差异的复用单元。target差异没有改变预先固定的主评价来源。归档回退单元的评价环境限制在REPLAY_ENVIRONMENT_LIMITATIONS中逐项保留。', '',
        '## 11个确定重训单元的执行敏感性', '',
        '|单元|队列|旧MAPE %|新MAPE %|旧selected|新selected|旧总更新|新总更新|最大encoded预测差|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in sensitivity:
        text.append(f"|{row['original_unit']}|{row['role']}|{row['old_MAPE']:.6f}|{row['Linux_MAPE']:.6f}|{row['old_selected_update']}|{row['Linux_selected_update']}|{row['old_total_updates']}|{row['Linux_total_updates']}|{row['maximum_encoded_difference']:.9g}|")
    text += ['', 'source的实际选模指标K100全程point_MAPE与各指标变化均在EXECUTION_ENVIRONMENT_SENSITIVITY单列。该对照同时包含执行环境、训练轨迹、停止及选模变化，未识别GPU硬件的纯因果效应。没有按风险挑选平台、seed或预测集成。', '',
        '## 四个研究问题的答复', '',
        f"1. 固定未来Flow及BOTH监督下，M条件的观测器平均增量为{summaries['D_M']['MAPE_gain']:+.6f}个百分点，A条件为{summaries['D_A']['MAPE_gain']:+.6f}个百分点。{interpretation}",
        f"2. 跨记录骨干差异由两个骨干对比和I={value['estimate']:+.6f}共同描述。四臂保留循环内局部Mamba，当前结果的范围为跨记录条件路径。统计交互本身不能识别唯一物理机制。",
        f"3. D_M在{sum(row['MAPE_gain'] > 0 for row in summaries['D_M']['per_domain'])}/4域全程MAPE有利，D_A在{sum(row['MAPE_gain'] > 0 for row in summaries['D_A']['per_domain'])}/4域有利。各seed与时距代价以上述同电池结果为准。",
        '4. 本轮提供固定网络、监督及初值下的环境补齐和结构对照。方法原创性、通用观测器优势及潜在状态的LLI/LAM含义仍需各自的独立证据。已有RKN式预测—更新和Mamba结构本身提供文献背景。', '',
        '## 优势、风险与成本', '',
        '优势为按身份补齐确定的11个单元，保留21个固定权重和完整原混合环境表。新增轨迹从认证未训练canonical及Windows CPU pooled projection四张量初值开始，完整state hash沿原锁。',
        '限制包括历史21条与新11条运行时间不同、部分旧驱动/库细节证据可能不完整、同型号环境类不保证所有历史浮点路径相同，以及source/target开发曝光。上游静态容量阈值对相位mask的影响继续保留，部署输入仍为前100条VIQ与point_mask。',
        'source191次context出现仅对应56个提供ID。source未进行独立电池bootstrap。新种子未创造新测试电池。',
        f"新增正式训练11/11，认证复用21/21，核心评价32/32，共{sum(row['new_successful_updates'] for row in ledger)}次新增逻辑成功更新，上限44000。主预测、标签、mask共64个私有NPZ归档。",
        'TRAINING_LEDGER与SUPERVISION_AND_CUTOFF_COST使用完成收据计数，未再次遍历旧86000个step JSON。按cutoff未记录的前向微批数保留NA。CUDA event跨度包含主机排队和共享GPU争用，恢复物化及未知partial成本沿原收据单列。', '',
        '## 本轮决定', '', interpretation,
        '窗口风险分别限定可写的稳健性范围。历史BOTH多前缀正结果、COORD未晋级及硬共享NO-GO完整保留。本轮环境补齐在上述固定预算与报告交付处结束。', '']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(text), encoding='utf-8', newline='\n')
    return dict(main_decision=main_decision, source_alignment=source_alignment,
        registered_practical_standards={label: summaries[label]['resource_standards'] for label in ('D_M', 'D_A')},
        condition_specific_support=condition_supported, window_risks_reported_separately=True,
        archive_fallback_units=len(limitations), new_model_or_training_authorized=False,
        original_mixed_evidence_retained=True, hardware_causal_effect_identified=False)


if __name__ == '__main__':
    generate()
