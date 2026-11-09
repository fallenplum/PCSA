"""Read-only historical ten-seed error attribution using observable VIQ prefixes."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from scipy.stats import rankdata, spearmanr
from scripts.viq10lodo import common as c, data
from scripts.viq10lodo_seed_extension import common as extension
from scripts.self_reference_selection.views import reference_scale
from scripts.signal_only_4lodo_epo import metrics

STAGE = 'viq_only_10lodo_domain_feature_audit_v1'
PRIVATE = c.ROOT / '.cache' / STAGE
PUBLIC = c.ROOT / 'results' / STAGE
REPORT = c.ROOT / 'report' / STAGE
ARMS = ('SR-111', 'Vanilla-Mamba2-Flow')
SEEDS = (42, 111, 555, 777, 1234, 2024, 2025, 2026, 3407, 31415)
FIELDS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
RAW_DISTANCE = ('log10_q_reference', 'log10_abs_current_median', 'voltage_median_p0',
                'voltage_median_p1', 'voltage_span_p0', 'voltage_span_p1',
                'point_fraction_p0', 'point_fraction_p1')
REF_DISTANCE = ('abs_current_over_reference', 'voltage_median_p0', 'voltage_median_p1',
                'voltage_span_p0', 'voltage_span_p1', 'point_fraction_p0',
                'point_fraction_p1', 'q_relative_change_p0', 'q_relative_change_p1')


def median(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float('nan')


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def features(physical, mask):
    assert physical.shape == (100, 2, 150, 3) and mask.shape == (100, 2, 150)
    assert np.isfinite(physical[mask]).all()
    reference = reference_scale(physical, mask)
    scale = reference['scale'] if reference['valid'] else float('nan')
    current = np.abs(physical[..., 1][mask]).astype(np.float64)
    current_median = median(current)
    result = dict(log10_q_reference=float(np.log10(scale)) if scale > 0 else float('nan'),
                  log10_abs_current_median=float(np.log10(current_median)) if current_median > 1e-8 else float('nan'),
                  abs_current_over_reference=current_median / scale,
                  record_fraction=float(mask.any(axis=(1, 2)).mean()),
                  reference_valid=float(reference['valid']))
    for phase in (0, 1):
        valid = mask[:, phase]
        values = physical[:, phase].astype(np.float64)
        voltage = values[..., 0][valid]
        result['point_fraction_p' + str(phase)] = float(valid.mean())
        result['voltage_median_p' + str(phase)] = median(voltage)
        result['voltage_span_p' + str(phase)] = float(np.ptp(np.quantile(voltage, [.05, .95]))) if len(voltage) else float('nan')
        spans, voltage_means, current_means, roughness = [], [], [], []
        for record in range(100):
            row = values[record][valid[record]]
            if len(row) < 10:
                spans.append(float('nan'));voltage_means.append(float('nan'));current_means.append(float('nan'))
                continue
            spans.append(float(np.ptp(np.quantile(row[:, 2], [.05, .95]))))
            voltage_means.append(float(row[:, 0].mean()))
            current_means.append(float(row[:, 1].mean()))
            pair = valid[record, 1:] & valid[record, :-1]
            roughness.extend(np.abs(np.diff(values[record, :, 0]))[pair])
        spans = np.asarray(spans)
        early_span, late_span = median(spans[:20]), median(spans[80:100])
        result['q_relative_change_p' + str(phase)] = late_span / early_span - 1 if early_span > 1e-8 else float('nan')
        result['voltage_late_change_p' + str(phase)] = median(voltage_means[80:100]) - median(voltage_means[:20])
        result['current_late_change_over_reference_p' + str(phase)] = (median(current_means[80:100]) - median(current_means[:20])) / scale
        result['voltage_storage_roughness_p' + str(phase)] = median(roughness)
    return result, reference


def source_distance(values, names, target_names, selected):
    matrix = np.array([[values[name][key] for key in selected] for name in names])
    center = np.nanmedian(matrix, axis=0)
    spread = np.nanquantile(matrix, .75, axis=0) - np.nanquantile(matrix, .25, axis=0)
    std = np.nanstd(matrix, axis=0)
    spread = np.where(spread > 1e-8, spread, std)
    usable = np.isfinite(center) & np.isfinite(spread) & (spread > 1e-8)
    output = {}
    for name in target_names:
        row = np.array([values[name][key] for key in selected])
        valid = usable & np.isfinite(row)
        output[name] = float(np.sqrt(np.mean(((row[valid] - center[valid]) / spread[valid]) ** 2))) if valid.any() else float('nan')
    return output, dict(features=list(selected), center=center.tolist(), scale=spread.tolist(), active_columns=usable.tolist())


def historical_predictions():
    records, authentication, label_info = [], [], {}
    for context in (c, extension):
        for unit in context.units():
            if unit['arm'] not in ARMS:
                continue
            path = context.PRIVATE / 'evaluations' / unit['name'] / 'target.npz'
            receipt_path = context.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
            receipt = c.read(receipt_path)
            assert receipt['status'] == 'COMPLETE'
            assert c.sha(path) == receipt['outputs']['target']['archive_sha256']
            with np.load(path, allow_pickle=False) as archive:
                scores, rows = metrics.score(archive['prediction'], archive['target_encoded'],
                                            archive['score_mask'], archive['domains'], archive['ids'])
                for window, row in scores.items():
                    for key in FIELDS:
                        old = receipt['outputs']['target']['scoring'][window].get(key)
                        if old is not None:
                            assert abs(row[key] - old) <= 1e-10
                if unit['arm'] == 'SR-111' and unit['seed'] == 2024:
                    native = (np.float32(.8) + np.float32(.2) * archive['target_encoded'].astype(np.float32)).astype(np.float64)
                    for index, name in enumerate(archive['ids'].astype(str)):
                        mask = archive['score_mask'][index] & (np.arange(5000) >= 100) & (native[index] > .01)
                        positions = np.flatnonzero(mask) + 1
                        label_info[name] = dict(points=int(mask.sum()), last_scored_record=int(positions.max()),
                            mean_scored_offset=float(np.mean(positions-100)),
                            tail_point_fraction=float((positions > 1000).mean()),
                            mean_native_label=float(native[index, mask].mean()),
                            minimum_native_label=float(native[index, mask].min()))
            records.extend(dict(row, arm=unit['arm'], fold=unit['fold'], seed=unit['seed']) for row in rows)
            authentication.append(dict(unit=unit, prediction_sha256=c.sha(path), receipt_sha256=c.sha(receipt_path)))
    assert len(authentication) == 200 and len(label_info) == 576
    grouped = defaultdict(list)
    for row in records:
        grouped[(row['arm'], row['fold'], row['window'], row['battery_id'])].append(row)
    averaged = {}
    for key, rows in grouped.items():
        assert len(rows) == 10 and {row['seed'] for row in rows} == set(SEEDS)
        averaged[key] = {field: float(np.mean([row[field] for row in rows])) for field in FIELDS}
    return records, averaged, authentication, label_info


def correlation(groups, permutation, generator):
    effects, details = [], {}
    null = np.zeros(permutation) if permutation else None
    for fold, (x, y) in groups.items():
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = np.asarray(x)[valid], np.asarray(y)[valid]
        if len(x) < 10 or np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        rx, ry = rankdata(x), rankdata(y)
        rx, ry = rx-rx.mean(), ry-ry.mean()
        rx, ry = rx/np.linalg.norm(rx), ry/np.linalg.norm(ry)
        effect = float(rx @ ry)
        details[fold] = dict(cells=len(x), spearman=effect)
        effects.append(effect)
        if permutation:
            indices = np.argsort(generator.random((permutation, len(y))), axis=1)
            null += ry[indices] @ rx
    if not effects:
        return dict(estimate=None, domains=details, nominal_permutation_p=None)
    estimate = float(np.mean(effects))
    result = dict(estimate=estimate, domains=details, supported_domains=len(effects),
                  positive_domains=sum(effect > 0 for effect in effects),
                  negative_domains=sum(effect < 0 for effect in effects))
    if permutation:
        null /= len(effects)
        result['nominal_permutation_p'] = float((1+np.sum(np.abs(null) >= abs(estimate)))/(permutation+1))
    return result


def generate():
    PUBLIC.mkdir(parents=True, exist_ok=True);REPORT.mkdir(parents=True, exist_ok=True);PRIVATE.mkdir(parents=True, exist_ok=True)
    lock = REPORT / 'AUDIT_LOCK.json'
    spec = dict(status='FIXED_BEFORE_AUDIT', historical_units=200, new_training_updates=0,
                feature_source='physical_VIQ_and_point_mask_first100_provided_records_only',
                no_new_candidate_target_access=True, main_outcomes=['SR111_MAE', 'MAE_gain'],
                sensitivity_outcomes=['SR111_MAPE', 'MAPE_gain'], minimum_domain_support=10,
                permutations=2000, permutation_seed=20261110, multiple_comparisons='BH_FDR_across_two_main_outcomes_and_all_features',
                interpretation='exploratory_observational_association_not_causal_or_independent_confirmation',
                code_sha256=c.sha(Path(__file__)), unix=time.time())
    if not lock.exists():
        c.write(lock, spec)
    assert c.read(lock)['code_sha256'] == spec['code_sha256']
    manifest = c.read(c.PRIVATE / 'data/DATA_MANIFEST.json')
    assert manifest['corpus_sha256'] == data.CORPUS_SHA
    assert manifest['original_signal_manifest_sha256'] == data.SIGNAL_MANIFEST_SHA
    assert manifest['cohort_batteries'] == 576 and manifest['domain_counts'] == data.DOMAIN_COUNTS
    values, references, domains = {}, {}, {}
    for name, info in manifest['cells'].items():
        assert data._cell_path(name).exists(), 'READ_ONLY_PHYSICAL_CACHE_REQUIRED'
        physical, mask = data._physical(name, manifest)
        values[name], references[name] = features(physical, mask)
        domains[name] = info['domain']
    scalers = {}
    for fold in c.FOLDS:
        role_record = manifest['folds'][fold]['roles']
        role_path = c.PRIVATE / role_record['path']
        assert c.sha(role_path) == role_record['sha256']
        assert manifest['folds'][fold]['split_sha256'] == data.SPLIT_SHAS[fold]
        roles = c.read(role_path)
        scalers[fold] = {}
        for label, selected in (('source_raw_summary_distance', RAW_DISTANCE), ('source_reference_summary_distance', REF_DISTANCE)):
            distances, scaler = source_distance(values, roles['train'], roles['test'], selected)
            scalers[fold][label] = scaler
            for name, distance in distances.items():
                values[name][label] = distance
    c.write(PRIVATE / 'PREFIX_FEATURES.json', dict(features=values, reference=references, domains=domains))
    c.write(PRIVATE / 'SOURCE_FEATURE_SCALERS.json', scalers)
    records, averaged, authentication, label_info = historical_predictions()
    c.write(PRIVATE / 'AUTHENTICATED_HISTORY.json', authentication)
    c.write(PRIVATE / 'PER_BATTERY_RISKS.json', records)
    outcome = {}
    for name, fold in domains.items():
        candidate = averaged[('SR-111', fold, 'full', name)]
        control = averaged[('Vanilla-Mamba2-Flow', fold, 'full', name)]
        outcome[name] = dict(SR111_MAE=candidate['MAE'], SR111_MAPE=candidate['MAPE'],
                             MAE_gain=control['MAE']-candidate['MAE'], MAPE_gain=control['MAPE']-candidate['MAPE'])
    domain_table = {}
    for fold in c.FOLDS:
        names = [name for name in values if domains[name] == fold]
        row = dict(cells=len(names), reference_valid=sum(references[name]['valid'] for name in names),
                   features={key: dict(median=median([values[name][key] for name in names]),
                                        q25=float(np.nanquantile([values[name][key] for name in names], .25)),
                                        q75=float(np.nanquantile([values[name][key] for name in names], .75)))
                             for key in values[names[0]]},
                   evaluation_only_label_profile={key: median([label_info[name][key] for name in names]) for key in label_info[names[0]]})
        row['models'] = {}
        for arm in ARMS:
            row['models'][arm] = {}
            for window in metrics.WINDOWS:
                cells = [averaged[(arm, fold, window, name)] for name in names if (arm, fold, window, name) in averaged]
                result = dict(cells=len(cells), **{key: float(np.mean([cell[key] for cell in cells])) if cells else None for key in FIELDS})
                mse = result['level_MSE'] + result['centered_MSE'] if cells else 0
                result['mean_level_share_of_MSE'] = result['level_MSE'] / mse if mse else None
                row['models'][arm][window] = result
        row['improved_cells_MAPE'] = sum(outcome[name]['MAPE_gain'] > 0 for name in names)
        row['improved_cells_MAE'] = sum(outcome[name]['MAE_gain'] > 0 for name in names)
        domain_table[fold] = row
    generator = np.random.default_rng(20261110)
    associations, tests, bins = {}, [], {}
    feature_names = sorted(next(iter(values.values())))
    for feature in feature_names:
        associations[feature] = {}
        for field in ('SR111_MAE', 'MAE_gain', 'SR111_MAPE', 'MAPE_gain'):
            groups = {}
            for fold in c.FOLDS:
                names = [name for name in values if domains[name] == fold]
                groups[fold] = (np.array([values[name][feature] for name in names]),
                                np.array([outcome[name][field] for name in names]))
            result = correlation(groups, 2000 if field in ('SR111_MAE', 'MAE_gain') else 0, generator)
            x = np.array([values[name][feature] for name in values]);y = np.array([outcome[name][field] for name in values])
            valid = np.isfinite(x) & np.isfinite(y)
            result['pooled_spearman'] = float(spearmanr(x[valid], y[valid]).statistic) if valid.sum()>2 and np.ptp(x[valid])>0 else None
            associations[feature][field] = result
            if field in ('SR111_MAE', 'MAE_gain') and result.get('nominal_permutation_p') is not None:
                tests.append((feature, field, result['nominal_permutation_p']))
        details = {}
        for fold in c.FOLDS:
            names = [name for name in values if domains[name] == fold and np.isfinite(values[name][feature])]
            if len(names) < 10:
                continue
            q25, q75 = np.quantile([values[name][feature] for name in names], [.25, .75])
            if q25 == q75:
                continue
            low = [name for name in names if values[name][feature] <= q25]
            high = [name for name in names if values[name][feature] >= q75]
            details[fold] = dict(low_cells=len(low), high_cells=len(high), low_threshold=float(q25), high_threshold=float(q75),
                low={field: float(np.mean([outcome[name][field] for name in low])) for field in outcome[low[0]]},
                high={field: float(np.mean([outcome[name][field] for name in high])) for field in outcome[high[0]]})
        bins[feature] = details
        print('FEATURE_ASSOCIATION_COMPLETE', feature, flush=True)
    ordered = sorted(tests, key=lambda item: item[2]);adjusted = 1.0
    for index in range(len(ordered)-1, -1, -1):
        feature, field, p = ordered[index]
        adjusted = min(adjusted, p*len(ordered)/(index+1))
        associations[feature][field]['BH_q'] = adjusted
    output = dict(status='COMPLETE', input_records=100, physical_cycles_certified=False, cells=576,
        historical_prediction_units=200, seeds=list(SEEDS), new_training_updates=0,
        domain_table=domain_table, within_domain_associations=associations, within_domain_quartile_profiles=bins,
        main_tests=len(tests), limitations=[
            'prefix_characteristics_observational_and_correlated;no_causal_identification',
            'small_CALCE_5_and_UL_PUR_2_retained_but_not_used_for_within_domain_rank_tests',
            'ten_domains_historically_exposed;no_new_model_target_scores_used',
            'phase_0_1_and_storage_coordinates_have_no_additional_electrochemical_mapping',
            'summary_feature_distance_is_not_full_distribution_or_latent_state_distance',
            'level_share_uses_squared_error_decomposition_only',
            'label_profile_is_evaluation_only_and_never_a_deployable_feature'])
    c.write(PUBLIC / 'FINAL_SUMMARY.json', json_safe(output))
    c.write(PUBLIC / 'ARRAY_AUTHENTICATION.json', dict(status='PASS', units=authentication,
            prediction_units=200, battery_features=576, labels_used_to_construct_prefix_features=False,
            deployment_fields_added=False, new_candidate_target_access=False))
    lines = ['# 十域前缀特征与预测误差诊断', '',
             '使用576块固定电池、SR-111与Mamba2-Flow全部十种子的200份既有预测。未启动新训练，也未读取正在训练候选的目标预测。输入特征仅来自前100条提供记录的物理VIQ和原point mask。', '',
             '| 域 | 电池数 | SR MAPE % | Mamba2 MAPE % | SR MAE | SR平均偏差 | 水平MSE占比 | MAPE改善电池 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for fold in sorted(c.FOLDS, key=lambda domain: domain_table[domain]['models']['SR-111']['full']['MAPE'], reverse=True):
        row=domain_table[fold];sr=row['models']['SR-111']['full'];base=row['models']['Vanilla-Mamba2-Flow']['full']
        lines.append(f"| {fold} | {row['cells']} | {sr['MAPE']:.4f} | {base['MAPE']:.4f} | {sr['MAE']:.5f} | {sr['signed_bias']:+.5f} | {sr['mean_level_share_of_MSE']:.3f} | {row['improved_cells_MAPE']} |")
    lines += ['', '## 域内特征关联', '',
              '先在各域内计算Spearman相关，再对有支持的域等权。正相关表示特征越大、相应误差或增益越大。MAE增益定义为Mamba2减SR，正值有利SR。保留pooled相关以识别域混杂。主表按绝对相关大小展示，并列全部BH校正结果。', '',
              '| 特征 | 域内SR-MAE相关 | q值 | 同向域/支持域 | 域内MAE增益相关 | q值 |',
              '|---|---:|---:|---:|---:|---:|']
    ordered_features = sorted(feature_names, key=lambda feature: abs(associations[feature]['SR111_MAE']['estimate'] or 0), reverse=True)
    for feature in ordered_features:
        error=associations[feature]['SR111_MAE'];gain=associations[feature]['MAE_gain']
        if error['estimate'] is None:
            continue
        same=error['positive_domains'] if error['estimate']>0 else error['negative_domains']
        gain_text=f"{gain['estimate']:+.3f}" if gain['estimate'] is not None else 'NA'
        lines.append(f"| {feature} | {error['estimate']:+.3f} | {error.get('BH_q',1):.4f} | {same}/{error['supported_domains']} | {gain_text} | {gain.get('BH_q',1):.4f} |")
    lines += ['', '相关分析为探索性证据。多个特征相关、域身份与未观测工况混杂、少数域样本较少，均限制原因判断。参考尺度是可观测Q跨度，不是额定容量。当前数据不支持将电压或电流摘要直接命名为化学体系、温度或真实C-rate。', '',
              'JSON保留前缀特征分布、源训练摘要距离、六窗口误差、逐域相关、域内四分位分组以及评分支持画像。标签支持和SOH分布放在evaluation_only字段，只解释评分差异。所有电池编号与逐电池记录保存在私有缓存。']
    (REPORT / 'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('DOMAIN_FEATURE_AUDIT_COMPLETE', flush=True)


if __name__ == '__main__':
    generate()
