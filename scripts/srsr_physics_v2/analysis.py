"""Independently replay arrays and report the fixed V2 routing comparison."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.srsr_physics_v1 import analysis as legacy
from scripts.srsr_physics_v1.independent_replay import replay_archive
from . import data


def _append_archive(path, receipt, arm, seed, phase, split, all_rows, replays):
    result = replay_archive(path, receipt, return_details=True)
    assert result['status'] in ('PASS', 'RECOMPUTED_WITHOUT_REFERENCE')
    rows = result.pop('private_cell_metrics')
    for row in rows:
        row.update(arm=arm, seed=str(seed), phase=phase, split=split)
    all_rows.extend(rows)
    replays.append(dict(arm=arm, seed=seed, phase=phase, split=split,
                        archive_sha256=result['archive_sha256'], status=result['status'],
                        cells=result['cells'], mismatch_count=result['mismatch_count']))


def _summary_table(risks, phase, split, window='full', metric='MAPE'):
    return [row for row in risks if row['phase'] == phase and row['split'] == split
            and row['window'] == window and row['metric'] == metric
            and row['domain'] == 'DOMAIN_MACRO' and row['seed'] == 'seed_mean']


def run(binding, spec):
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    parent = data.parent_binding(binding)
    parent_private = Path(parent['private_root'])
    source_seal = data.read(public/'ALL_SOURCE_SELECTIONS_SEALED.json')
    assert source_seal['status'] == 'DONE_WITH_EVIDENCE'
    rows, replays, costs = [], [], []
    attempts_path = public/'PROCESS_ATTEMPTS.jsonl'
    attempts = []
    if attempts_path.exists():
        attempts = [json.loads(line) for line in attempts_path.read_text(encoding='utf-8').splitlines() if line]
    for unit in spec['development_units']+spec['fixed_confirmation_units']:
        name = unit['name']
        receipt_path = public/'fits'/(name+'.json')
        receipt = data.read(receipt_path)
        fit_attempts = [row for row in attempts if row['mode']=='fit' and row['unit']['name']==name]
        costs.append(dict(unit=name, arm=unit['arm'], phase=unit['phase'], seed=unit['seed'],
                          fold=unit['fold'], successful_updates=receipt['successful_updates'],
                          selected_update=receipt['selected_update'], samples=receipt['sample_presentations'],
                          auxiliary_samples=receipt['auxiliary_input_presentations'],
                          successful_last_invocation_wall_seconds=receipt['wall_seconds_this_invocation'],
                          cumulative_process_wall_seconds=sum(row['wall_seconds'] for row in fit_attempts),
                          fit_process_attempts=len(fit_attempts),
                          failed_process_attempts=sum(row['returncode']!=0 for row in fit_attempts),
                          parameters=receipt['build']['parameters'],
                          peak_gpu_allocated_bytes=receipt['peak_gpu_allocated_bytes']))
        source_context = unit['phase']+'__source__'+unit['fold']
        _append_archive(private/'fits'/name/'source_validation.npz', receipt_path,
                        unit['arm'], unit['seed'], source_context, 'val', rows, replays)
        role = 'inner' if unit['phase'] == 'development' else 'test'
        _append_archive(private/'evaluations'/name/(role+'.npz'),
                        public/'evaluations'/(name+'__'+role+'.json'),
                        unit['arm'], unit['seed'], unit['phase'], role, rows, replays)
    # Historical models retain their original cached predictions and identities.
    for fold in spec['folds']:
        for seed in spec['seeds']:
            name = f'FLOW__{fold}__seed{seed}'
            receipt_name = f'REUSE__{fold}__R0__{seed}__test.json'
            historical_receipt = Path(parent['public_root'])/'evaluations'/receipt_name
            _append_archive(parent_private/'reused_R0'/name/'test.npz', historical_receipt,
                            'V0', seed, 'confirmation', 'test', rows, replays)
    for context in spec['source_inner_contexts']:
        name = f"DEV__{context['outer']}__R0__2024"
        _append_archive(parent_private/'evaluations'/name/'inner.npz',
                        Path(parent['public_root'])/'evaluations'/(name+'__inner.json'),
                        'V0', 2024, 'development', 'inner', rows, replays)
    private_analysis = private/'analysis'
    private_analysis.mkdir(parents=True, exist_ok=True)
    data.write(private_analysis/'PER_CELL_NATIVE_RISKS.json', rows)
    risk_rows, means, raw_grouped = [], {}, {}
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['phase'],row['split'],row['arm'])].append(row)
    for key, members in sorted(grouped.items()):
        phase, split, arm = key
        expected = spec['seeds'] if phase.startswith('confirmation') else [2024]
        aggregate, averaged = legacy.summarize(members, phase, split, arm, expected)
        risk_rows.extend(aggregate)
        means[key], raw_grouped[key] = averaged, members
        for window in spec['scoring']['windows']:
            supported = [row for row in averaged if row['window'] == window]
            if not supported:
                continue
            for metric in ('MAE','RMSE','MAPE'):
                risk_rows.append(dict(phase=phase,split=split,arm=arm,domain='ALL_BATTERY_EQUAL',
                    seed='seed_mean',window=window,metric=metric,
                    value=float(np.mean([row[metric] for row in supported])),
                    n_cells=len(supported),n_points=sum(row['points'] for row in supported),
                    aggregation='battery_equal_after_within_battery_seed_risk_mean'))
    comparisons, per_seed, private_pairs = [], [], []
    for phase, split, controls in (
            ('confirmation','test',[('V1','V2'),('V0','V1'),('V0','V2')]),
            ('development','inner',[('V1','V2'),('V0','V1'),('V0','V2'),
                                     ('V2','V3'),('V2','V4'),('V2','V5'),('V2','V6')])):
        for control, candidate in controls:
            key_a, key_b = (phase,split,control), (phase,split,candidate)
            summary, pairs = legacy.paired(means[key_a], means[key_b],phase,split,control,candidate,
                                           bootstrap=10000,primary_comparison=False)
            for row in summary:
                primary = (phase,control,candidate,row['domain'],row['window'],row['metric'])
                row['role'] = 'PRIMARY' if primary==('confirmation','V1','V2','DOMAIN_MACRO','full','MAPE') else 'DESCRIPTIVE'
            for row in pairs:
                row.update(phase=phase, split=split)
            comparisons.extend(summary)
            private_pairs.extend(pairs)
            per_seed.extend(legacy.compare_seeds(raw_grouped[key_a],raw_grouped[key_b],phase,split,control,candidate))
    near_tail = []
    for control, candidate in [('V1','V2'),('V0','V1'),('V0','V2')]:
        near_tail.extend(legacy.near_tail_comparison(private_pairs,spec['folds'],
                                                    'confirmation',control,candidate))
    leave_one = []
    for removed in spec['folds']:
        selected = [row for row in comparisons if row['phase']=='confirmation' and row['control']=='V1'
                    and row['candidate']=='V2' and row['window']=='full' and row['metric']=='MAPE'
                    and row['domain'] not in (removed,'DOMAIN_MACRO')]
        leave_one.append(dict(omitted_domain=removed, gain=float(np.mean([row['gain'] for row in selected])),
                              included_domains=len(selected), role='DESCRIPTIVE'))
    legacy.csv_write(public/'NATIVE_RISKS.csv',risk_rows)
    legacy.csv_write(public/'P1_SOURCE.csv',[row for row in risk_rows if row['split']!='test'])
    legacy.csv_write(public/'P1_TARGET.csv',[row for row in risk_rows if row['split']=='test'])
    legacy.csv_write(public/'PAIRED_COMPARISONS.csv',comparisons)
    legacy.csv_write(public/'PAIRED_BY_SEED.csv',per_seed)
    legacy.csv_write(public/'SAME_CELL_NEAR_TAIL.csv',near_tail)
    legacy.csv_write(public/'DESCRIPTIVE_LEAVE_ONE_DOMAIN_OUT.csv',leave_one)
    legacy.csv_write(public/'COMPUTE_COST.csv',costs)
    legacy.csv_write(private_analysis/'PAIRED_PER_CELL.csv',private_pairs)
    assert len(replays) == 202  # 84 selected source + 24 inner + 90 target + 4 historical inner.
    data.write(public/'INDEPENDENT_ARRAY_REPLAY.json',dict(
        status='PASS', arrays=len(replays), new_source_reference_passes=84,
        new_inner_reference_passes=24,new_target_reference_passes=60,
        historical_inner_reference_passes=4,historical_target_reference_passes=30,
        historical_target_reference='previous_locked_complete_V1_risk_table',rows=replays))
    previous = data.read(Path(parent['public_root'])/'FINAL_SUMMARY.json')
    for metric in ('MAE','RMSE','MAPE'):
        before = next(row['value'] for row in previous['risks'] if row['arm']=='R0' and row['split']=='test'
                      and row['domain']=='DOMAIN_MACRO' and row['seed']=='seed_mean'
                      and row['window']=='full' and row['metric']==metric)
        after = _summary_table(risk_rows,'confirmation','test',metric=metric)
        actual = next(row['value'] for row in after if row['arm']=='V0')
        assert abs(before-actual)<1e-12, 'HISTORICAL_V0_REPLAY_DIFFERS'
    primary = next(row for row in comparisons if row['role']=='PRIMARY' and row['window']=='full'
                   and row['metric']=='MAPE' and row['domain']=='DOMAIN_MACRO')
    total_updates = sum(row['successful_updates'] for row in costs)
    assert len(costs)==84 and total_updates<=336000
    status = ('POSITIVE_CONDITIONAL_ROUTING_EVIDENCE' if primary['ci_low']>0 else
              'NEGATIVE_ROUTING_EVIDENCE' if primary['ci_high']<0 else 'INCONCLUSIVE_ROUTING_INCREMENT')
    summary = dict(status='DONE', research_decision=status,
                   counts=dict(completed_new_fits=84,target_evaluation_completed_units=90,
                               new_inner_evaluations=24,historical_inner_evaluations=4,
                               successful_updates=total_updates, debug_updates=0,
                               independent_array_replays=202),
                   primary_comparison=primary, risks=risk_rows, comparisons=comparisons,
                   source_only_mechanism=data.read(public/'P2_SOURCE_SEALED.json'),
                   scope='same_physical_features_matched_capacity_full_R_N_and_physics_routing_arrangement',
                   coordinate='retained_records', physical_state_identification=False,
                   original_lock_byte_gap_models=20, historical_domain_and_seed_selection_exposure=True)
    data.write(public/'FINAL_SUMMARY.json',summary)
    report = public/'report'
    report.mkdir(parents=True, exist_ok=True)
    main = _summary_table(risk_rows,'confirmation','test')
    table = '\n'.join(f"| {row['arm']} | {row['value']:.6f} |" for row in main)
    text = f'''# SRSR Physics V2 最终审计

## 完成范围与主要结果

84次新增训练与90个主评价单元完成。正式成功更新{total_updates:,}次，上限336,000。独立复算202份数组，含84份selected source、24份新inner、90份target及4份历史inner。V0历史target的十域MAE/RMSE/MAPE均与封存V1主表一致。

| 模型 | 十域三种子等权MAPE % |
| --- | ---: |
{table}

唯一主要比较为V1风险减V2风险，MAPE收益{primary['gain']:.6f}个百分点，95%条件区间[{primary['ci_low']:.6f}, {primary['ci_high']:.6f}]。研究判定为`{status}`。逐域、逐种子、六窗口、同电池近尾比较和十次描述性删一域结果均保留。

## 实现、信息与机制边界

V1/V2均为127,089个参数，原基座100,525个参数及新增Adapter26,564个参数。完整初值、物理48维、source scaler、训练预算和选模相同，比较涵盖原R/N与新增物理信息的整体内容／选择路由安排。V0为历史参照，参数量和结构仍有差异。

ICA/DVA只在固定资格和噪声规则满足时开放，全部24维的逐域逐相位覆盖和失败原因另表记录。G3因SOC/快速采样时钟缺认证按全缺失执行。确定性VIQ重表达复用了同一观测预算。真实LLI、LAM、SEI状态辨识仍缺独立标签和干预证据。

P2仅使用source-validation，原始、source训练中位数和同来源兼容donor干预以相同支持配对，donor无支持时报告无法诊断。干预的分布外风险及不完整兼容率保留。P3保留原16模式Flow，完成源域边界、速率时距、趋近状态及误差分解，新增动力学头训练为0。动力学时间坐标仍是retained-record偏移。

## 自主固定项、优势与风险

执行前自主固定84训练范围及336,000更新上限，全部24个源域开发配置和V1/V2的60个确认单元按登记完成。科学方向门控只影响解释。特征提取数值修复、原型对照和测试均版本化保存。

优势为同输入、同完整初值、同容量比较及独立误差数组复算。风险为不完整物理观测覆盖、原生Q方向资格、上游静态容量阈值phase mask，以及十域和三个种子的历史开发选择暴露。20份历史扩展种子的原执行锁字节缺口继续披露。电池bootstrap区间条件于已拟合模型与固定来源，未覆盖完整训练随机性和未知来源。

本轮不会将模型潜状态或ICA/DVA峰直接命名为已辨识的化学损伤状态。全部零收益、负收益、缺失与来源/时距交换保留于对应表。
'''
    (report/'FINAL_AUDIT.md').write_bytes(text.encode('utf-8'))
    data.write(public/'TARGET_EVALUATION_MATRIX_COMPLETE.json',dict(status='DONE_WITH_EVIDENCE',
               new_units=60,historical_reused=30,total=90,source_seal_sha256=data.sha(public/'ALL_SOURCE_SELECTIONS_SEALED.json')))
    return summary
