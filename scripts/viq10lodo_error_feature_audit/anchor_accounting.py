"""Descriptive anchor-versus-increment accounting on existing predictions."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from scipy.stats import spearmanr
from scripts.viq10lodo import common as c
from scripts.viq10lodo_seed_extension import common as extension
from scripts.viq10lodo_error_feature_audit.main import STAGE, ARMS, SEEDS, PRIVATE, PUBLIC, REPORT
from scripts.signal_only_4lodo_epo.metrics import WINDOWS


def main():
    lock = REPORT / 'ANCHOR_ACCOUNTING_LOCK.json'
    spec = dict(code_sha256=c.sha(Path(__file__)), status='FIXED_AFTER_INITIAL_DESCRIPTIVE_AUDIT',
        scope='exact_anchor_increment_squared_error_decomposition_and_summary_distance_contributions',
        new_training_updates=0, new_model_target_access=False, new_hypothesis_test=False, unix=time.time())
    if not lock.exists():
        c.write(lock, spec)
    assert c.read(lock)['code_sha256'] == spec['code_sha256']
    records = []
    for context in (c, extension):
        for unit in context.units():
            if unit['arm'] not in ARMS:
                continue
            path = context.PRIVATE / 'evaluations' / unit['name'] / 'target.npz'
            receipt = c.read(context.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json'))
            assert c.sha(path) == receipt['outputs']['target']['archive_sha256']
            with np.load(path) as archive:
                native = lambda values: (np.float32(.8) + np.float32(.2) * values.astype(np.float32)).astype(np.float64)
                prediction = native(archive['prediction']);target = native(archive['target_encoded'])
                predicted_anchor = native(archive['learned_anchor']);true_anchor = native(archive['anchor_label_encoded'])
                for index, name in enumerate(archive['ids'].astype(str)):
                    if archive['anchor_capacity_state'][index] != 1:
                        continue
                    anchor_error = float(predicted_anchor[index] - true_anchor[index])
                    for window, (left, right) in WINDOWS.items():
                        mask = archive['score_mask'][index].copy() & (target[index] > .01)
                        mask[:left-1] = False;mask[right:] = False
                        if not mask.any():
                            continue
                        error = prediction[index, mask] - target[index, mask]
                        increment_error = error - anchor_error
                        terms = dict(anchor_square=anchor_error**2,
                                     cross_term=2*anchor_error*float(increment_error.mean()),
                                     increment_square=float(np.mean(increment_error**2)))
                        mse = float(np.mean(error**2))
                        assert abs(sum(terms.values()) - mse) < 1e-12
                        records.append(dict(arm=unit['arm'], fold=unit['fold'], seed=unit['seed'],
                            battery_id=name, window=window, points=int(mask.sum()),
                            anchor_error=anchor_error, anchor_absolute_error=abs(anchor_error),
                            predicted_anchor=float(predicted_anchor[index]), true_anchor=float(true_anchor[index]),
                            trajectory_bias=float(error.mean()), increment_bias=float(increment_error.mean()),
                            trajectory_MSE=mse, **terms))
    c.write(PRIVATE / 'ANCHOR_ACCOUNTING_PER_BATTERY.json', records)
    grouped = defaultdict(list)
    for row in records:
        grouped[(row['arm'], row['fold'], row['window'], row['battery_id'])].append(row)
    averaged = defaultdict(list)
    for (arm, fold, window, battery), rows in grouped.items():
        assert len(rows) == 10 and {row['seed'] for row in rows} == set(SEEDS)
        averaged[(arm, fold, window)].append({key: float(np.mean([row[key] for row in rows]))
            for key in ('anchor_error','anchor_absolute_error','predicted_anchor','true_anchor','trajectory_bias',
                        'increment_bias','trajectory_MSE','anchor_square','cross_term','increment_square')})
    output = {}
    for arm in ARMS:
        output[arm] = {}
        for fold in c.FOLDS:
            output[arm][fold] = {}
            for window in WINDOWS:
                rows = averaged[(arm, fold, window)]
                if not rows:
                    output[arm][fold][window] = dict(cells=0)
                    continue
                result = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
                if len(rows) >= 10 and np.ptp([row['anchor_error'] for row in rows]) > 0:
                    result['anchor_bias_spearman_across_seed_averaged_cells'] = float(spearmanr(
                        [row['anchor_error'] for row in rows], [row['trajectory_bias'] for row in rows]).statistic)
                result['cells'] = len(rows)
                output[arm][fold][window] = result
    feature_data = c.read(PRIVATE / 'PREFIX_FEATURES.json')
    scalers = c.read(PRIVATE / 'SOURCE_FEATURE_SCALERS.json')
    distance = {}
    for fold, specs in scalers.items():
        distance[fold] = {}
        names = [name for name, domain in feature_data['domains'].items() if domain == fold]
        for label, spec in specs.items():
            rows = np.array([[feature_data['features'][name][key] for key in spec['features']] for name in names])
            center, scale = np.asarray(spec['center']), np.asarray(spec['scale'])
            valid = np.isfinite(rows) & np.asarray(spec['active_columns'])[None, :]
            squares = np.where(valid, ((rows-center)/np.where(scale>1e-8,scale,1))**2, np.nan)
            median_square = np.nanmedian(squares, axis=0)
            total = np.nansum(median_square)
            distance[fold][label] = {key: dict(median_squared_standardized_deviation=float(value),
                fraction_of_sum_of_column_medians=float(value/total) if total>0 else None)
                for key, value in zip(spec['features'], median_square) if np.isfinite(value)}
    c.write(PUBLIC / 'ANCHOR_AND_DISTANCE_ACCOUNTING.json', dict(status='COMPLETE', anchor_decomposition=output,
        summary_distance_components=distance, new_training_updates=0, new_candidate_target_access=False,
        identity='MSE=anchor_square+cross_term+increment_square',
        anchor_truth_used_only_for_posthoc_error_accounting=True,
        negative_cross_term_and_component_ratios_above_one_are_allowed=True,
        causal_claim=False, additional_model_scores_or_routing_rules=False))
    lines = ['# 起点与轨迹增量误差核验', '',
             '仅在第100条真实anchor具有原合法容量观测支持的电池上，分解既有预测。未来评分主队列保持不变。', '',
             '| 域 | 有效电池 | 平均真实anchor | 平均预测anchor | anchor偏差 | 全轨迹偏差 | 增量偏差 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for fold in c.FOLDS:
        row = output['SR-111'][fold]['full']
        lines.append(f"| {fold} | {row['cells']} | {row['true_anchor']:.5f} | {row['predicted_anchor']:.5f} | {row['anchor_error']:+.5f} | {row['trajectory_bias']:+.5f} | {row['increment_bias']:+.5f} |")
    lines += ['', 'MSE分解保留交叉项。anchor误差和未来增量误差可以相互抵消，分项不能解释为彼此独立的因果贡献率。真实anchor仅用于事后误差核验，未送入模型，也未构造替换anchor的新评分榜单。', '',
              '摘要距离逐列贡献保存在JSON。掩码覆盖率的源训练方差很小时会放大距离，其数值不等于已证明的迁移难度。']
    (REPORT / 'ANCHOR_ACCOUNTING.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('ANCHOR_ACCOUNTING_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
