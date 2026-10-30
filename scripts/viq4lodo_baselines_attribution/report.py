"""Finite-study tables from sealed archives; no fitting or model selection."""
from __future__ import annotations

from collections import defaultdict
import csv
import math

import numpy as np

from . import common as c
from scripts.signal_only_4lodo_epo import metrics


MODELS = (*c.OLD_ARMS, *c.ARMS)
ROLES = ('SOURCE_VAL_PRIMARY', 'TARGET_TEST_HISTORICALLY_EXPOSED')
METRICS = ('MAPE', 'MAE', 'RMSE', 'point_MAPE', 'signed_bias', 'level_MSE', 'centered_MSE')
PAIRINGS = tuple((new, old) for new in c.ARMS for old in c.OLD_ARMS) + (
    ('BatteryMFormer-VIQ', 'CPTransformer-VIQ'), ('B1', 'B0'), ('B3', 'B1'), ('B3', 'B4'))
TOL = 1e-12


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _equal_source(rows, name):
    groups = defaultdict(list)
    for row in rows:
        groups[row['domain']].append(row[name])
    return _mean([_mean(values) for values in groups.values()])


def _unit_name(fold, arm):
    return fold + '_' + arm + ('' if arm in ('RAW_SUMMARY', 'PATH_SUMMARY') else '_seed42')


def source_receipt(fold, arm):
    prior = arm in c.OLD_ARMS
    family = 'ridge' if arm in ('RAW_SUMMARY', 'PATH_SUMMARY') else 'fits'
    root = c.PRIOR_PUBLIC if prior else c.PUBLIC
    path = root / family / (_unit_name(fold, arm) + '.json')
    return path, c.read(path)


def prediction_archive(fold, arm, role):
    prior = arm in c.OLD_ARMS
    root = c.PRIOR_PRIVATE if prior else c.PRIVATE
    name = _unit_name(fold, arm)
    source_path, source = source_receipt(fold, arm)
    c.require(source['status'] == 'COMPLETE', 'REPORT_INCOMPLETE_SOURCE_FIT')
    if role == ROLES[0]:
        family = 'ridge' if arm in ('RAW_SUMMARY', 'PATH_SUMMARY') else 'fits'
        path = root / family / name / 'source_validation.npz'
        expected = source['validation_archive_sha256']
        scores = source['source_validation']
    else:
        target_root = c.PRIOR_PUBLIC if prior else c.PUBLIC
        target_path = target_root / 'target_receipts' / (name + '.json')
        target = c.read(target_path)
        c.require(target['status'] == 'COMPLETE' and target['source_only_selection'],
                  'REPORT_TARGET_WITHOUT_SOURCE_SELECTION')
        path = root / 'target' / (name + '.npz')
        expected, scores = target['archive_sha256'], target['scores']
    c.require(c.sha(path) == expected, 'REPORT_CHANGED_PREDICTION_ARCHIVE_' + name)
    archive = c.load_npz(path)
    restored = metrics.dense_from_queries(archive['queries'])
    c.require(np.array_equal(restored, archive['prediction']), 'REPORT_QUERY_INTERPOLATION_CHANGED')
    if not prior:
        c.require(np.array_equal(archive['queries'], archive['raw_dense'][:, c.queries() - 1])
                  and np.array_equal(archive['learned_anchor'], archive['raw_dense'][:, 99]),
                  'REPORT_DIRECT_OUTPUT_COORDINATES_CHANGED')
    return archive, {'source_receipt_sha256': c.sha(source_path),
                     'archive_sha256': expected, 'recorded_scores': scores,
                     'old_reused': prior, 'name': name}


def recompute_archives():
    records, all_cells, identities, metric_rows = [], {}, [], []
    private_cell_archive = {}
    for role in ROLES:
        for fold in c.FOLDS:
            expected_cohort = None
            for arm in MODELS:
                archive, identity = prediction_archive(fold, arm, role)
                cohort = {key: archive[key] for key in ('ids', 'domains', 'target_encoded', 'score_mask')}
                if expected_cohort is None:
                    expected_cohort = cohort
                else:
                    for key in cohort:
                        value, expected = cohort[key], expected_cohort[key]
                        equal = np.array_equal(value, expected, equal_nan=True) if value.dtype.kind in 'fc' else np.array_equal(value, expected)
                        c.require(equal, 'REPORT_MODELS_HAVE_DIFFERENT_SCORING_SUPPORT_' + key)
                scores, cells = metrics.score(archive['prediction'], archive['target_encoded'],
                    archive['score_mask'], archive['domains'], archive['ids'])
                for window in metrics.WINDOWS:
                    for key in METRICS:
                        aa, bb = scores[window][key], identity['recorded_scores'][window][key]
                        c.require((aa is None and bb is None) or
                            (aa is not None and bb is not None and abs(aa-bb) <= 1e-11 * max(1., abs(bb))),
                            'REPORT_RECORDED_METRIC_CHANGED_' + identity['name'])
                    agg = scores[window]
                    metric_rows.append({'role': role, 'fold': fold, 'arm': arm, 'window': window,
                        'domain': '__EQUAL_SOURCE_MACRO__', 'cells': agg['cells'], 'points': agg['points'],
                        'source_count': agg['source_count'], **{key: agg[key] for key in METRICS}})
                    metric_rows.extend({'role': role, 'fold': fold, 'arm': arm, 'window': window,
                        'domain': domain, 'source_count': 1, **value}
                        for domain, value in sorted(agg['sources'].items()))
                if role == ROLES[1]:
                    c.require('legacy_score_mask' in archive, 'REPORT_OLD_MASK_REPLAY_REQUIRES_SAVED_MASK')
                    legacy, _ = metrics.score(archive['prediction'], archive['target_encoded'],
                        archive['legacy_score_mask'], archive['domains'], archive['ids'])
                else:
                    legacy = None
                records.append({'role': role, 'fold': fold, 'arm': arm, 'scores': scores,
                                'legacy_scores': legacy})
                all_cells[(role, fold, arm)] = cells
                private_cell_archive[role + '/' + fold + '/' + arm] = cells
                identities.append({'role': role, 'fold': fold, 'arm': arm,
                    **{key: value for key, value in identity.items() if key != 'recorded_scores'}})
    c.write(c.PRIVATE / 'report' / 'PER_CELL_METRICS.json', private_cell_archive)
    return records, all_cells, identities, metric_rows


def four_fold_summaries(records, legacy=False):
    output = []
    for role in ROLES:
        if legacy and role != ROLES[1]:
            continue
        for arm in MODELS:
            entries = [r for r in records if r['role'] == role and r['arm'] == arm]
            c.require({r['fold'] for r in entries} == set(c.FOLDS), 'REPORT_FOUR_FOLDS_REQUIRED')
            for window in metrics.WINDOWS:
                values = [r['legacy_scores' if legacy else 'scores'][window] for r in entries]
                output.append({'role': role, 'arm': arm, 'window': window,
                    'mask': 'LEGACY_REPLAY_NO_RESELECTION' if legacy else 'FROZEN_LEGAL_CAPACITY_SUPPORT',
                    'folds_in_scope': 4, 'evaluable_folds': sum(v['MAPE'] is not None for v in values),
                    'sum_cells_appearances': sum(v['cells'] for v in values),
                    'sum_points_appearances': sum(v['points'] for v in values),
                    'distinct_ids_full_scope': 56 if role == ROLES[0] else 337,
                    'aggregation': 'within_fold_cell_then_equal_source;then_equal_evaluable_folds',
                    **{key: _mean([v[key] for v in values]) for key in METRICS}})
    return output


def paired_comparison(candidate, control, role, fold, arm, base_arm, window, domain=None):
    left = {r['battery_id']: r for r in candidate if r['window'] == window
            and (domain is None or r['domain'] == domain)}
    right = {r['battery_id']: r for r in control if r['window'] == window
             and (domain is None or r['domain'] == domain)}
    c.require(set(left) == set(right), 'REPORT_PAIRED_CELL_SUPPORT_CHANGED')
    names = sorted(left)
    rr, ll = [right[n] for n in names], [left[n] for n in names]
    out = {'role': role, 'fold': fold, 'candidate': arm, 'control': base_arm,
        'window': window, 'domain': domain or '__EQUAL_SOURCE_MACRO__',
        'paired_cells_appearances': len(names), 'points': sum(r['points'] for r in ll),
        'tie_tolerance': TOL}
    for metric in ('MAPE', 'MAE', 'RMSE'):
        delta = np.array([right[n][metric] - left[n][metric] for n in names])
        out.update({metric + '_improved_cells': int((delta > TOL).sum()),
                    metric + '_worsened_cells': int((delta < -TOL).sum()),
                    metric + '_tied_cells': int((np.abs(delta) <= TOL).sum()),
                    metric + '_improved_fraction': float((delta > TOL).mean()) if names else None})
    for metric in ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE'):
        bb, aa = _equal_source(rr, metric), _equal_source(ll, metric)
        out['control_' + metric], out['candidate_' + metric] = bb, aa
        out['gain_' + metric] = bb-aa if names else None
    return out


def near_far_comparison(candidate, control, role, fold, arm, base_arm, far='far1000'):
    lookup = lambda rows, window: {r['battery_id']: r for r in rows if r['window'] == window}
    cn, cf, bn, bf = lookup(candidate, 'near'), lookup(candidate, far), lookup(control, 'near'), lookup(control, far)
    c.require(set(cn) == set(bn) and set(cf) == set(bf), 'REPORT_NEAR_FAR_MODEL_SUPPORT_CHANGED')
    names = sorted(set(cn) & set(cf))
    domains = sorted({cn[n]['domain'] for n in names})
    output = []
    for domain in [None, *domains]:
        ids = [n for n in names if domain is None or cn[n]['domain'] == domain]
        near = np.array([bn[n]['MAE'] - cn[n]['MAE'] for n in ids])
        distant = np.array([bf[n]['MAE'] - cf[n]['MAE'] for n in ids])
        output.append({'role': role, 'fold': fold, 'candidate': arm, 'control': base_arm,
            'domain': domain or '__EQUAL_SOURCE_MACRO__', 'near_window': 'near', 'far_window': far,
            'joint_cells_appearances': len(ids),
            'near_points': sum(cn[n]['points'] for n in ids), 'far_points': sum(cf[n]['points'] for n in ids),
            'both_MAE_improved': int(((near > TOL) & (distant > TOL)).sum()),
            'near_improved_far_worse': int(((near > TOL) & (distant < -TOL)).sum()),
            'near_worse_far_improved': int(((near < -TOL) & (distant > TOL)).sum()),
            'both_MAE_worse': int(((near < -TOL) & (distant < -TOL)).sum()),
            'ties_or_mixed_zero': int(((np.abs(near) <= TOL) | (np.abs(distant) <= TOL)).sum()),
            'near_MAE_gain_same_cells': (_equal_source([bn[n] for n in ids], 'MAE') - _equal_source([cn[n] for n in ids], 'MAE')) if ids else None,
            'far_MAE_gain_same_cells': (_equal_source([bf[n] for n in ids], 'MAE') - _equal_source([cf[n] for n in ids], 'MAE')) if ids else None,
            'tie_tolerance': TOL})
    return output


def paired_tables(cells):
    paired, joint = [], []
    for role in ROLES:
        for fold in c.FOLDS:
            for arm, baseline in PAIRINGS:
                candidate, control = cells[(role, fold, arm)], cells[(role, fold, baseline)]
                for window in metrics.WINDOWS:
                    domains = sorted({r['domain'] for r in candidate if r['window'] == window})
                    paired.append(paired_comparison(candidate, control, role, fold, arm, baseline, window))
                    paired.extend(paired_comparison(candidate, control, role, fold, arm, baseline, window, domain)
                                  for domain in domains)
                for far in ('far800', 'far1000'):
                    joint.extend(near_far_comparison(candidate, control, role, fold, arm, baseline, far))
    return paired, joint


def training_ledger():
    rows = []
    for unit in c.units():
        path, receipt = source_receipt(unit['fold'], unit['arm'])
        root = c.PRIVATE / 'fits' / unit['name']
        c.require(receipt['lock_sha256'] == c.sha(c.LOCK)
            and c.sha(root / 'selected.pt') == receipt['selected_checkpoint_sha256']
            and c.sha(root / 'history.json') == receipt['history_sha256'], 'REPORT_FIT_IDENTITY_CHANGED')
        history = c.read(root / 'history.json')
        c.require(len(history) == receipt['epochs_completed']
            and history[-1]['optimizer_updates'] == receipt['optimizer_updates'], 'REPORT_LEDGER_HISTORY_INCONSISTENT')
        cfg = receipt['config']
        rows.append({'unit': unit['name'], 'fold': unit['fold'], 'arm': unit['arm'], 'seed': 42,
            'status': receipt['status'], 'epochs_completed': receipt['epochs_completed'],
            'epoch_cap': cfg['train_epochs'], 'patience': cfg['patience'],
            'selected_epoch': receipt['selected_epoch'], 'stop_reason': receipt['stop_reason'],
            'trailing_nonimproving_epochs': receipt['trailing_nonimproving_epochs'],
            'optimizer_updates': receipt['optimizer_updates'], 'optimizer_attempts': receipt['optimizer_attempts'],
            'amp_overflow_skipped_updates': receipt['amp_overflow_skipped_updates'],
            'parameters_registered': receipt['build']['parameters'],
            'effective_batch': cfg['batch_size'], 'microbatch': cfg['microbatch'],
            'learning_rate': cfg['learning_rate'], 'weight_decay': cfg['weight_decay'], 'dropout': cfg['dropout'],
            'seconds_this_invocation': receipt['seconds_this_invocation'],
            'peak_gpu_allocated_bytes': receipt['peak_gpu_allocated_bytes'],
            'peak_gpu_reserved_bytes': receipt['peak_gpu_reserved_bytes'],
            'source_selected_point_MAPE': receipt['source_validation']['full']['point_MAPE'],
            'selected_checkpoint_sha256': receipt['selected_checkpoint_sha256'],
            'validation_archive_sha256': receipt['validation_archive_sha256'],
            'history_sha256': receipt['history_sha256'], 'receipt_sha256': c.sha(path)})
    c.require(len(rows) == 8 and all(r['status'] == 'COMPLETE' for r in rows), 'REPORT_ALL_EIGHT_COMPLETED_FITS_REQUIRED')
    c.require(not list((c.PUBLIC / 'failures').glob('*.json')), 'REPORT_CANNOT_HIDE_FAILED_UNITS')
    return rows


def _csv_read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _num(value):
    return float(value) if value not in (None, '') else None


def _format(value):
    if value is None:
        return 'NA'
    if isinstance(value, (float, np.floating)):
        return f'{value:.3e}' if value != 0. and abs(value) < 1e-5 else f'{value:.6f}'
    return str(value)


def _table(rows, columns):
    lines = ['| ' + ' | '.join(label for _, label in columns) + ' |',
             '| ' + ' | '.join('---' for _ in columns) + ' |']
    lines.extend('| ' + ' | '.join(_format(row.get(key)) for key, _ in columns) + ' |' for row in rows)
    return '\n'.join(lines)


def common_error_profiles(metric_rows):
    groups = defaultdict(dict)
    wanted = ('B0', 'B1', *c.ARMS)
    for row in metric_rows:
        if row['arm'] in wanted and row['domain'] != '__EQUAL_SOURCE_MACRO__':
            groups[(row['role'], row['fold'], row['domain'], row['window'])][row['arm']] = row
    result = []
    for key, models in sorted(groups.items()):
        c.require(set(models) == set(wanted), 'REPORT_COMMON_ERROR_MODEL_SUPPORT_CHANGED')
        row = dict(zip(('role', 'fold', 'domain', 'window'), key))
        support = {(r['cells'], r['points']) for r in models.values()}
        c.require(len(support) == 1, 'REPORT_COMMON_ERROR_SCORE_SUPPORT_CHANGED')
        row['cells_appearances'], row['points'] = next(iter(support))
        signs = []
        for arm in wanted:
            value = models[arm]
            for metric in ('MAPE', 'MAE', 'signed_bias', 'level_MSE', 'centered_MSE'):
                row[arm + '_' + metric] = value[metric]
            row[arm + '_MSE'] = value['level_MSE'] + value['centered_MSE']
            signs.append(np.sign(value['signed_bias']))
        row['all_four_mean_bias_same_nonzero_sign'] = bool(signs[0] != 0 and all(s == signs[0] for s in signs))
        row['interpretation'] = 'observed_error_pattern_only_not_anchor_or_physical_cause'
        result.append(row)
    return result


def _diagnostic_report_sections():
    anchor = c.read(c.PUBLIC / 'P0_ANCHOR_DIAGNOSTIC.json')
    epo = c.read(c.PUBLIC / 'P0_EPO_DIAGNOSTIC.json')
    c.require(anchor['status'] == epo['status'] == 'COMPLETE'
        and anchor['new_optimizer_updates'] == epo['new_optimizer_updates'] == 0,
        'REPORT_P0_NOT_COMPLETE_OR_TRAINING_ADDED')
    for receipt in (anchor, epo):
        for name, digest in receipt['public_table_sha256'].items():
            c.require(c.sha(c.PUBLIC / name) == digest, 'REPORT_P0_TABLE_CHANGED')
    decomposition = _csv_read(c.PUBLIC / 'ANCHOR_INCREMENT_DECOMPOSITION.csv')
    oracle = _csv_read(c.PUBLIC / 'FROZEN_ANCHOR_INTERVENTION.csv')
    activation = _csv_read(c.PUBLIC / 'EPO_ACTIVATION_SUMMARY.csv')
    area = _csv_read(c.PUBLIC / 'FROZEN_AREA_INTERVENTION.csv')
    sections = ['## 起点与未来增量：冻结权重诊断', '',
        'SOURCE_VAL是解释主依据。下表每个context先逐电池再等source，保留合法SOH100且有相同窗口支持的子集；目标端只作历史曝光描述。total MSE恒等于起点平方项、交叉项和增量MSE之和，交叉项可为负；不能把这些项套到MAE或宏RMSE的平方上。', '']
    for role in ROLES:
        role_rows = [r for r in decomposition if r['role'] == role and r['window'] == 'full'
                     and r['domain'] == '__EQUAL_SOURCE_MACRO__']
        # Target has one source per fold, so its original domain row is already
        # the per-fold macro and no duplicate macro row is generated by P0.
        if role == ROLES[1]:
            role_rows = [r for r in decomposition if r['role'] == role and r['window'] == 'full'
                         and r['domain'] != '__EQUAL_SOURCE_MACRO__']
        sections += ['### ' + role, '', _table([
            {key: _num(value) if key in ('anchor_error', 'anchor_squared_error', 'anchor_increment_cross_term', 'increment_MSE', 'total_MSE') else value
             for key, value in row.items()} for row in role_rows],
            [('fold', 'context'), ('arm', '模型'), ('cells_eligible', '合法电池'),
             ('anchor_error', '起点有符号误差'), ('anchor_squared_error', '起点平方项'),
             ('anchor_increment_cross_term', '交叉项'), ('increment_MSE', '增量MSE'), ('total_MSE', '总MSE')]), '']
    oracle_macro = []
    for role in ROLES:
        for arm in ('B0', 'B1', 'B3', 'B4'):
            for window in ('full', 'near', 'far1000'):
                selected = [r for r in oracle if r['role'] == role and r['arm'] == arm and r['window'] == window
                            and (r['domain'] == '__EQUAL_SOURCE_MACRO__' if role == ROLES[0] else r['domain'] != '__EQUAL_SOURCE_MACRO__')]
                oracle_macro.append({'role': role, 'arm': arm, 'window': window,
                    'contexts': len(selected), 'cells': sum(int(r['cells_eligible']) for r in selected),
                    **{key: _mean([_num(r[key]) for r in selected])
                       for key in ('original_MAE', 'oracle_MAE', 'gain_MAE', 'original_MAPE', 'oracle_MAPE')}})
    sections += ['### 同一合法子集的起点替换', '',
        '`LABEL_USING_DIAGNOSTIC_NOT_DEPLOYABLE`：使用真实标签起点替换学习起点，不进入正式模型表，不是性能上界，也不是A或任何可部署模型。下面仍按context等权汇总，不能当作独立电池总体估计。', '',
        _table(oracle_macro, [('role', '角色'), ('arm', '模型'), ('window', '窗口'), ('cells', '支持出现数'),
            ('original_MAE', '原MAE'), ('oracle_MAE', '替换MAE'), ('gain_MAE', 'MAE减小量'),
            ('original_MAPE', '原MAPE%'), ('oracle_MAPE', '替换MAPE%')]), '',
        f"原预测主表没有删除起点不支持电池。原anchor诊断新前向数{anchor['new_model_forward_calls']}、新训练更新0；所有逐电池分解与标签干预留在私有目录。", '',
        '## EPO二阶通路：实际数值与冻结移除', '',
        '以下是实测范数，不设新的放大系数、阈值或选模门槛。token/head观测不能充当独立电池。G初始std=.02只提供尺度线索，训练后实值见表。', '']
    measures = ('INITIAL_G_frobenius_per_head_signal', 'TRAINED_G_frobenius_per_head_signal',
        'Omega1_frobenius_per_supported_token_head', 'Omega2_frobenius_per_supported_token_head',
        'transition_full_minus_no_area_frobenius_per_supported_token_head',
        'readout_state_term_L2_per_supported_token_head', 'D_times_x_bypass_L2_per_supported_token_head')
    shown = [r for r in activation if r['measure'] in measures]
    sections += [_table([{key: _num(value) if key in ('mean', 'rms', 'q50', 'q95', 'q99', 'q100') else value
                          for key, value in row.items()} for row in shown],
        [('fold', 'context'), ('role', '角色'), ('measure', '量'), ('observations', '观测数'),
         ('mean', '均值'), ('q50', '中位'), ('q95', '95分位'), ('q100', '最大')]), '']
    area_rows = [r for r in area if r['domain'] == '__EQUAL_SOURCE_MACRO__' and r['window'] in ('full', 'near', 'far1000')]
    sections += [_table([{key: _num(value) if key in ('original_MAPE', 'area_off_MAPE', 'gain_MAPE', 'original_MAE', 'area_off_MAE', 'gain_MAE') else value
                          for key, value in row.items()} for row in area_rows],
        [('fold', 'context'), ('window', '窗口'), ('original_MAPE', '原MAPE%'), ('area_off_MAPE', '关闭面积MAPE%'),
         ('gain_MAPE', 'MAPE减小量'), ('original_MAE', '原MAE'), ('area_off_MAE', '关闭面积MAE'), ('gain_MAE', 'MAE减小量')]), '',
        '冻结B3关闭Omega2且保留完整面积输入，仅表示该selected权重的使用敏感性；重新训练的B4是学习算法对照，二者不能互相替代。转移指数差与FP32实现误差的对照均保留在EPO_ACTIVATION_SUMMARY.csv，不能把接近数值精度的变化当作有效机制。旧EPO不晋级决定不变。', '']
    return sections


def generate():
    proof = c.read(c.PUBLIC / 'INDEPENDENT_REPLAY.json')
    c.require(proof['status'] == 'PASS' and proof['lock_sha256'] == c.sha(c.LOCK)
        and proof['source_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTION_SEAL.json')
        and proof['target_results_sha256'] == c.sha(c.PUBLIC / 'TARGET_RESULTS.json'),
        'REPORT_REQUIRES_CURRENT_INDEPENDENT_REPLAY')
    ledger = training_ledger()
    records, cells, identities, metric_rows = recompute_archives()
    summary = four_fold_summaries(records)
    legacy_summary = four_fold_summaries(records, legacy=True)
    paired, joint = paired_tables(cells)
    profiles = common_error_profiles(metric_rows)
    for name, rows in (('COMPARE.csv', metric_rows), ('PAIRED_CELL_GAINS.csv', paired),
                       ('SAME_CELL_NEAR_FAR.csv', joint), ('TRAINING_LEDGER.csv', ledger),
                       ('MODEL_ARCHIVE_IDENTITIES.csv', identities), ('COMMON_ERROR_PROFILE.csv', profiles),
                       ('FOUR_FOLD_SUMMARIES.csv', summary), ('LEGACY_MASK_REPLAY.csv', legacy_summary)):
        c.csv_write(c.PUBLIC / name, rows)
    c.write(c.PUBLIC / 'FOUR_FOLD_SUMMARIES.json', {'legal_support': summary, 'legacy_replay': legacy_summary,
        'source_validation_appearances': 191, 'source_validation_distinct_provided_ids': 56,
        'target_distinct_provided_ids': 337, 'new_split': False,
        'validation_contexts_are_independent': False, 'target_historically_exposed': True})
    historical = _csv_read(c.PRIOR_REPORT / 'BASELINE_REUSE_STATUS.csv')
    c.csv_write(c.REPORT / 'HISTORICAL_BASELINES_REFERENCE.csv', historical)
    decision = {'decision': 'STOP_AFTER_ATTRIBUTION_AND_STRONG_BASELINES_NO_NEW_MODEL_SEARCH',
        'basis': 'finite_task_complete;no_followup_model_search_authorized',
        'old_EPO_nonpromotion_decision_preserved': True, 'new_neural_fits_completed': 8,
        'new_neural_fit_failures': 0, 'new_neural_fits_unstarted': 0, 'new_ridge_fits': 0,
        'new_real_debug_optimizer_updates': 0, 'source_selection_complete_before_new_target_readout': True,
        'new_model_is_declared_formal_winner_using_target': False,
        'old_and_new_anchor_objectives_identical': False,
        'oracle_is_deployable_model_or_upper_bound': False,
        'frozen_area_removal_equals_retrained_B4': False,
        'physical_cause_or_CCF_acceptance_established': False,
        'architecture_search_or_more_seeds_launched': False}
    c.write(c.PUBLIC / 'DECISION.json', decision)
    lines = ['# 严格VIQ四LODO：强基线与误差归因闭环', '',
        '**本轮完成8/8新增神经训练，0新增Ridge；保留原EPO不晋级，停止在本任务后自动搜索新模型。** 本报告的模型比较不把历史目标成绩改成选模依据。', '',
        '## 完成范围与信息合同', '',
        '复用原四折和首100条provided records的记录局部VIQ/point_valid、每折source-train scaler、原标签与冻结容量支持。没有输入SOH100、SOH历史、额定容量、化学/温度/工况、数据集ID、未来有效长度或寿命。上游相位支持仍继承静态额定容量阈值，不能称全加工链从未使用元数据。', '',
        f"实际新增8个fit，成功更新合计{sum(r['optimizer_updates'] for r in ledger)}；AMP溢出跳过{sum(r['amp_overflow_skipped_updates'] for r in ledger)}次，零新增Ridge、零真实数据调试更新。训练失败0、未启动0。旧20个EPO和8个Ridge网格均复用；24个原条件确认未触发，本轮没有补种子或续训旧ISU-B1。", '',
        'source选模为固定K100全未来点加权native MAPE；报告为每电池宏、每source等权、四context等权。source-validation为191次出现、56个不同提供ID，不能当191个独立电池；目标为337块不同提供ID、四个历史曝光困难来源，不能当十域平均或新盲测。', '',
        '## 八个新增训练单元', '',
        _table(ledger, [('fold', '留出context'), ('arm', '模型'), ('epochs_completed', '实际epoch'),
            ('selected_epoch', '选中epoch'), ('optimizer_updates', '成功更新'),
            ('amp_overflow_skipped_updates', '溢出跳过'), ('stop_reason', '停止原因'),
            ('source_selected_point_MAPE', '选中源点MAPE%')]), '',
        '到达epoch上限只表示预算结束，不表示收敛。两类模型有效batch/辅助监督/参数量与旧Mamba不同，不能称参数或优化预算匹配的因果消融。', '',
        '## 统一主表', '',
        '原Direct Head完整5000输出保留，但只取128个固定query后按旧协议插值评分；另外4871个无主损失梯度行不进入主表。原raw_dense另存。主未来损失沿用encoded MSE，公共起点按新任务书使用native MSE权重1，相当于旧encoded起点项的0.04；因此新旧目标并非完全一致。BatteryMFormer还保留原source-train专属100×dense recovery与10×memory alignment。', '']
    for role in ROLES:
        rows = [r for r in summary if r['role'] == role and r['window'] == 'full']
        lines += ['### ' + role, '', _table(rows, [('arm', '模型'), ('MAPE', 'MAPE%'),
            ('MAE', 'native MAE'), ('RMSE', 'native RMSE'), ('signed_bias', '有符号偏差'),
            ('level_MSE', '水平MSE'), ('centered_MSE', '去均值残余MSE')]), '']
    lines += ['### 四个目标来源逐域结果（历史曝光描述）', '',
        _table([r for r in metric_rows if r['role'] == ROLES[1] and r['window'] == 'full'
                and r['domain'] != '__EQUAL_SOURCE_MACRO__'],
            [('fold', '目标来源'), ('arm', '模型'), ('cells', '电池'), ('points', '评分点'),
             ('MAPE', 'MAPE%'), ('MAE', 'native MAE'), ('RMSE', 'native RMSE'), ('signed_bias', '偏差')]), '',
        '历史六baseline的信息/预处理不一致，仅在HISTORICAL_BASELINES_REFERENCE.csv独立保留身份，不混入同信息胜负计数。表中两个新适配版本不继承历史原权重或历史成绩。', '']
    for role in ROLES:
        lines += ['### ' + role + '：近远端与同电池风险', '',
            _table([r for r in summary if r['role'] == role and r['window'] in ('near', 'far1000')],
                [('arm', '模型'), ('window', '窗口'), ('sum_cells_appearances', '支持出现数'),
                 ('MAPE', 'MAPE%'), ('MAE', 'MAE'), ('RMSE', 'RMSE')]), '',
            'near为提供记录101–200，far1000为501–1000，均不是已核实的物理循环间隔。同电池比较只用两窗口支持交集，近端全部电池和远端较小队列不直接作配对。', '',
            _table([r for r in joint if r['role'] == role and r['domain'] == '__EQUAL_SOURCE_MACRO__'
                and r['far_window'] == 'far1000' and r['candidate'] in c.ARMS and r['control'] in ('B0', 'B1')],
                [('fold', 'context'), ('candidate', '候选'), ('control', '对照'), ('joint_cells_appearances', '同电池数'),
                 ('both_MAE_improved', '均改善'), ('near_improved_far_worse', '近好远差'),
                 ('near_worse_far_improved', '近差远好'), ('both_MAE_worse', '均恶化'),
                 ('near_MAE_gain_same_cells', '同电池近端MAE减小'), ('far_MAE_gain_same_cells', '同电池远端MAE减小')]), '']
    lines += _diagnostic_report_sections()
    lines += ['## 强基线之间的共存误差与可作出的结论', '',
        'COMMON_ERROR_PROFILE.csv在相同角色、context、来源和窗口中并列B0/B1与两个强基线的有符号偏差、水平MSE、去均值残余MSE。它报告实际共存模式；有符号全程偏差本身不能确定起点原因。PAIRED_CELL_GAINS.csv保留全部固定比较的逐来源、支持数和改善比例；不只列均值胜者。', '']
    for role in ROLES:
        lookup = {(r['fold'], r['arm']): r['scores']['full'] for r in records if r['role'] == role}
        for arm in c.ARMS:
            for baseline in ('B0', 'B1'):
                gains = [lookup[(fold, baseline)]['MAPE'] - lookup[(fold, arm)]['MAPE'] for fold in c.FOLDS]
                maes = [lookup[(fold, baseline)]['MAE'] - lookup[(fold, arm)]['MAE'] for fold in c.FOLDS]
                pp = [r for r in paired if r['role'] == role and r['candidate'] == arm and r['control'] == baseline
                      and r['window'] == 'full' and r['domain'] == '__EQUAL_SOURCE_MACRO__']
                improved, n = sum(r['MAPE_improved_cells'] for r in pp), sum(r['paired_cells_appearances'] for r in pp)
                lines.append(f"- {role}：{arm}相对{baseline}，四context平均MAPE减小{_format(_mean(gains))}个百分点，native MAE减小{_format(_mean(maes))}，{sum(g > TOL for g in gains)}/4个context宏MAPE改善；逐电池改善{improved}/{n}次出现（源验证重复ID不能当独立电池）。")
    lines += ['',
        '可以写：当前明确VIQ信息合同下两种成熟基线适配的实际效应、域间反例、近远端代价；冻结起点误差与增量误差恒等分解；实际EPO通路和冻结移除敏感性。不能写：真实物理退化状态已恢复、起点是唯一问题、oracle为可部署上界、普通Mamba内部递推必要性已经成立、独立盲测普遍泛化或已达到CCF B/A录用标准。', '',
        '优势是用有限8次新增训练补齐原本缺失的强对照，来源/信息/评分支持保持不变。风险是单seed、历史开发曝光、强基线额外source辅助与参数/优化预算不匹配，以及原大Direct Head仅固定query受主监督。数值和执行结论置信度高；一般机制归因与未见来源泛化的置信度有限，不给没有统计依据的成功概率。', '',
        '## 主要后续研究决定', '',
        '**本轮到此结束，保留原EPO不晋级并停止自动新架构搜索。** 下一研究立项只能由本轮源验证的具体共存误差支持：起点替换后仍有增量误差，应分别保留起点与未来映射两个解释；若强基线已解决某类Mamba错误，应优先审查其实际信息流，而不是追加EPO算子。当前结果不自动授权增加模型、种子或物理损失。', '',
        f"独立复算{proof['checks']}项通过，最大数值差{_format(proof['maximum_numeric_difference'])}。原始数据、checkpoint、逐电池预测/标签/mask和重算明细仅保存在本地；远端仅共享代码、配置、测试、聚合表和中文报告。", '']
    c.REPORT.mkdir(parents=True, exist_ok=True)
    report_path = c.REPORT / 'MAIN_REPORT.md'
    report_path.write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    files = [report_path, c.REPORT / 'HISTORICAL_BASELINES_REFERENCE.csv',
        *(c.PUBLIC / name for name in ('COMPARE.csv', 'PAIRED_CELL_GAINS.csv', 'SAME_CELL_NEAR_FAR.csv',
        'TRAINING_LEDGER.csv', 'MODEL_ARCHIVE_IDENTITIES.csv', 'COMMON_ERROR_PROFILE.csv',
        'FOUR_FOLD_SUMMARIES.csv', 'FOUR_FOLD_SUMMARIES.json', 'LEGACY_MASK_REPLAY.csv', 'DECISION.json'))]
    complete = {'status': 'COMPLETE_VERIFIED', 'new_neural_fits': 8, 'new_ridge_fits': 0,
        'failed_neural_fits': 0, 'unstarted_neural_fits': 0,
        'new_real_debug_optimizer_updates': 0,
        'new_successful_optimizer_updates': sum(r['optimizer_updates'] for r in ledger),
        'amp_overflow_skipped_updates': sum(r['amp_overflow_skipped_updates'] for r in ledger),
        'prior_models_reused': 24, 'prediction_archives_reused_or_scored': len(identities),
        'experiment_lock_sha256': c.sha(c.LOCK),
        'independent_replay_sha256': c.sha(c.PUBLIC / 'INDEPENDENT_REPLAY.json'),
        'source_selection_seal_sha256': c.sha(c.PUBLIC / 'SOURCE_SELECTION_SEAL.json'),
        'outputs': [{'path': p.relative_to(c.ROOT).as_posix(), 'sha256': c.sha(p)} for p in files],
        'old_negative_result_retained': True, 'no_additional_model_or_data_scope': True}
    c.write(c.PUBLIC / 'COMPLETE.json', complete)
    return decision
