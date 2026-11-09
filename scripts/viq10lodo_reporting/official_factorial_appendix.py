"""Frozen descriptive reference-support and execution-cost appendix."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from scripts.viq10lodo import common as c
from scripts.viq10lodo_factorial_extension import common as factor
from scripts.viq10lodo_official_mamba import common as official
from scripts.viq10lodo_joint_mamba_dispatch.main import PRIVATE, PUBLIC, REPORT
from scripts.signal_only_4lodo_epo.metrics import WINDOWS


def aggregate(values):
    return dict(cells=len(values), **{
        risk: float(np.mean([row[risk] for row in values])) if values else None
        for risk in ('MAPE', 'MAE', 'RMSE')})


def generate():
    assert c.read(PUBLIC / 'FINAL_SUMMARY.json')['status'] == 'COMPLETE'
    assert c.read(PUBLIC / 'FINAL_ACCEPTANCE.json')['status'] == 'PASS'
    factor.verify_source_seal()
    official.verify_source_seal()
    records = c.read(PRIVATE / 'PER_BATTERY_RISKS.json')
    by_battery = defaultdict(list)
    for row in records:
        by_battery[(row['arm'], row['fold'], row['window'], row['battery_id'])].append(row)
    flags = {}
    supports = {}
    for fold in c.FOLDS:
        pack = c.load_data(fold, 'test', include_reference=True)
        flags[fold] = dict(zip(map(str, pack['ids']), map(bool, pack['reference_valid'])))
        supports[fold] = dict(total=len(flags[fold]), reference_valid=sum(flags[fold].values()),
                              fallback=sum(not value for value in flags[fold].values()))
        del pack
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for (arm, fold, window, battery), rows in by_battery.items():
        assert {row['seed'] for row in rows} == {31415, 2024, 1234} and len(rows) == 3
        label = 'reference_valid' if flags[fold][str(battery)] else 'fallback'
        value = {risk: float(np.mean([row[risk] for row in rows])) for risk in ('MAPE', 'MAE', 'RMSE')}
        strata[arm][label][window].setdefault(fold, []).append(value)
    public_strata = {}
    for arm, labels in strata.items():
        public_strata[arm] = {}
        for label in ('reference_valid', 'fallback'):
            public_strata[arm][label] = {}
            for window in WINDOWS:
                domains = {fold: aggregate(labels.get(label, {}).get(window, {}).get(fold, []))
                           for fold in c.FOLDS}
                supported = [row for row in domains.values() if row['cells']]
                public_strata[arm][label][window] = dict(domains=domains,
                    supported_domains=len(supported), cells=sum(row['cells'] for row in supported),
                    equal_supported_domain_risk={risk: float(np.mean([row[risk] for row in supported]))
                                                if supported else None for risk in ('MAPE', 'MAE', 'RMSE')})
    units = []
    for context in (factor, official):
        for unit in context.units():
            fit = c.read(context.PUBLIC / 'fits' / (unit['name'] + '.json'))
            assert fit['status'] == 'COMPLETE'
            assert c.sha(context.PRIVATE / 'fits' / unit['name'] / 'selected.pt') == fit['selected_checkpoint_sha256']
            units.append(dict(unit=unit, fit_receipt_sha256=c.sha(context.PUBLIC / 'fits' / (unit['name'] + '.json')),
                successful_updates=fit['successful_updates'], attempts=fit['attempts'],
                nonfinite_skips=fit['amp_skips'], selected_update=fit['selected_update'],
                parameter_count=fit['build']['parameters'], training_seconds=fit['training_seconds'],
                validation_seconds=fit['validation_seconds'],
                peak_gpu_allocated_bytes=fit['peak_gpu_allocated_bytes'],
                peak_gpu_reserved_bytes=fit['peak_gpu_reserved_bytes'],
                sample_presentations=fit['sample_presentations'],
                recovery=fit.get('recovery_events', fit.get('recovery', []))))
    assert len(units) == 216
    costs = {}
    for arm in sorted({row['unit']['arm'] for row in units}):
        values = [row for row in units if row['unit']['arm'] == arm]
        costs[arm] = dict(fits=len(values), **{
            field: sum(row[field] for row in values)
            for field in ('successful_updates', 'attempts', 'nonfinite_skips', 'training_seconds',
                          'validation_seconds', 'sample_presentations')},
            maximum_peak_allocated_bytes=max(row['peak_gpu_allocated_bytes'] for row in values),
            maximum_peak_reserved_bytes=max(row['peak_gpu_reserved_bytes'] for row in values),
            parameters=sorted({row['parameter_count'] for row in values}))
    artifact = dict(status='COMPLETE', new_source_fits=216, formal_failed_final=0,
                    reference_support=supports, reference_strata=public_strata,
                    new_training_costs=costs, units=units,
                    source_selection_unchanged=True, additional_training_updates=0,
                    target_only_after_all_selected_and_main_evaluation=True,
                    stratification='existing_prefix_reference_validity_no_label_fitting_or_threshold_search',
                    strata_domain_aggregation='equal_nonempty_domains_with_support_counts',
                    timing_scope='summed_measured_training_validation_intervals_shared_GPU_contention;not_exclusive_GPU_hours')
    c.write(PUBLIC / 'REFERENCE_SUPPORT_AND_COSTS.json', artifact)
    lines = ['# 参考支持与执行成本补充验收', '',
             '本附录只汇总已固定参考有效性标记及训练收据，不进行训练、选模或阈值搜索。三种子先在同电池内平均，分层结果仅对有支持的域等权，同时保留域数与电池数。', '',
             '| 新训练配置 | 完成次数 | 成功更新 | 参数量 | 累计训练秒 | 累计验证秒 |',
             '|---|---:|---:|---|---:|---:|']
    for arm, row in costs.items():
        lines.append(f"| {arm} | {row['fits']} | {row['successful_updates']} | {row['parameters']} | {row['training_seconds']:.1f} | {row['validation_seconds']:.1f} |")
    lines += ['', '计时为共享GPU上的实际区间累加。MambaSL使用作者PyTorch参考扫描算子，Mamba3使用作者Triton算子且内部包含BF16计算，运行时间受算子后端和并发争用影响。该表不支持同内核精度条件下的效率排名。', '',
              'MambaSL采用作者公开PEMS-SF第一套配置，保留分类网络并将最终输出适配为anchor及128个未来SOH回归值。Mamba3采用作者SISO结构替换原PM16的局部与跨记录mixer，其余Flow接口继承原结构。', '',
              '完整参考有效和fallback的逐域、六窗口MAE、RMSE、MAPE与支持数保存于同名JSON。无支持的分层不生成风险数值。私有归档保留工程恢复和诊断失败记录。']
    (REPORT / 'REFERENCE_SUPPORT_AND_COSTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    path = Path(__file__)
    lock_path = REPORT / 'APPENDIX_LOCK.json'
    if not lock_path.exists():
        c.write(lock_path, dict(status='FROZEN_BEFORE_NEW_TARGET_RESULTS', code_sha256=c.sha(path),
                               scope='existing_reference_validity_and_actual_fit_costs', unix=time.time()))
    assert c.read(lock_path)['code_sha256'] == c.sha(path)
    while not (PUBLIC / 'FINAL_SUMMARY.json').exists():
        time.sleep(60)
    generate()
    print('REFERENCE_SUPPORT_AND_COST_APPENDIX_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
