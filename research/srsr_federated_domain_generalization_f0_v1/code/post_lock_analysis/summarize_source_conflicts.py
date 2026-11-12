"""Describe existing, authenticated source conflict records without model execution."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path


STAGE = 'srsr_federated_domain_generalization_f0_v1'
LOCK_SHA = '778302008d9de15648f1be27e44eec009a74440f57c6f658ca88f4ebcebad201'
FOLDS = ('UL_PUR', 'RWTH', 'ISU_ILCC')
ARMS = ('CENTRAL', 'LOCAL', 'FEDAVG', 'FEDPROX', 'SCAFFOLD')
POINTS = ('INITIAL', 'CENTRAL', 'FEDAVG', 'FEDPROX', 'SCAFFOLD')
GROUPS = ('content', 'selection', 'shared_local', 'history', 'state_condition', 'anchor', 'future')
GROUP_SIZES = dict(content=8512, selection=812, shared_local=15688, history=56560,
                   state_condition=15112, anchor=1089, future=2752)
STRATA = ('all_pairs', 'both_clients_n_gt8', 'at_least_one_client_n_le8')
SMALL_CLIENT_LIMIT = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    require(rows, 'NONEMPTY_REGISTERED_AGGREGATE_TABLE_REQUIRED')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def safe_unit(value):
    require(isinstance(value, str) and value not in ('.', '..')
            and '/' not in value and '\\' not in value, 'SAFE_REGISTERED_UNIT_REQUIRED')
    return value


def cosine(value):
    if value is None:
        return None
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and -1.000000000001 <= value <= 1.000000000001,
            'FINITE_OR_UNDEFINED_RECORDED_COSINE_REQUIRED')
    return float(value)


def in_stratum(first_n, second_n, stratum):
    require(stratum in STRATA, 'REGISTERED_PAIR_STRATUM_REQUIRED')
    if stratum == 'all_pairs':
        return True
    large = first_n > SMALL_CLIENT_LIMIT and second_n > SMALL_CLIENT_LIMIT
    return large if stratum == 'both_clients_n_gt8' else not large


def validate_pairs(pairs, counts):
    expected = set(itertools.combinations(sorted(counts), 2))
    actual = [tuple(sorted((row['first'], row['second']))) for row in pairs]
    require(len(pairs) == len(expected) and len(set(actual)) == len(actual)
            and set(actual) == expected, 'EXACT36_UNIQUE_SOURCE_CLIENT_PAIRS_REQUIRED')


def pair_summary(pairs, counts, group, stratum, field):
    """Conditional direction means. n/N weights never stand in for vector norms."""
    require(group in GROUPS, 'REGISTERED_PARAMETER_GROUP_REQUIRED')
    total = sum(counts.values())
    selected = [row for row in pairs if in_stratum(counts[row['first']], counts[row['second']], stratum)]
    values = []
    all_mass = 0.
    for row in selected:
        weight = counts[row['first']] * counts[row['second']] / (total * total)
        all_mass += weight
        value = cosine(row[field][group]['cosine'])
        if value is not None:
            values.append((value, weight))
    mass = sum(weight for _, weight in values)
    return dict(registered_pairs=len(selected), defined_pairs=len(values),
        undefined_pairs=len(selected) - len(values), all_pair_alpha_product_mass=all_mass,
        defined_pair_alpha_product_mass=mass,
        mean_cosine=sum(value for value, _ in values) / len(values) if values else None,
        negative_pairs=sum(value < 0 for value, _ in values),
        negative_pair_fraction=sum(value < 0 for value, _ in values) / len(values) if values else None,
        alpha_product_weighted_cosine=sum(value * weight for value, weight in values) / mass if mass else None,
        alpha_product_weighted_negative_fraction=sum(weight for value, weight in values if value < 0) / mass
                                                   if mass else None)


def paired_direction_contrast(pairs, counts, stratum, terms):
    """Use identical defined client pairs for every operand of a contrast."""
    total = sum(counts.values())
    values, registered = [], 0
    for row in pairs:
        if not in_stratum(counts[row['first']], counts[row['second']], stratum):
            continue
        registered += 1
        operands = [cosine(row[field][group]['cosine']) for _, field, group in terms]
        if any(value is None for value in operands):
            continue
        value = sum(coefficient * operand for (coefficient, _, _), operand in zip(terms, operands))
        weight = counts[row['first']] * counts[row['second']] / (total * total)
        values.append((value, weight))
    mass = sum(weight for _, weight in values)
    return dict(registered_pairs=registered, common_defined_pairs=len(values),
        common_pair_alpha_product_mass=mass,
        mean=sum(value for value, _ in values) / len(values) if values else None,
        weighted_mean=sum(value * weight for value, weight in values) / mass if mass else None)


def objective_tables(contexts, counts_by_fold):
    group_rows, comparison_rows, stability_rows = [], [], []
    for result in contexts:
        fold, arm = result['fold'], result['arm']
        counts = counts_by_fold[fold]
        validate_pairs(result['cross_client_pairs'], counts)
        require(set(result['supports']) == set(result['within_client_consistency']) == set(counts),
                'EXACT_SOURCE_CLIENT_SUPPORTS_REQUIRED')
        indexed = {}
        for stratum in STRATA:
            for group in GROUPS:
                semantic = pair_summary(result['cross_client_pairs'], counts, group, stratum, 'semantic')
                random = pair_summary(result['cross_client_pairs'], counts, group, stratum, 'matched_random')
                paired = paired_direction_contrast(result['cross_client_pairs'], counts, stratum,
                    [(1., 'semantic', group), (-1., 'matched_random', group)])
                row = dict(fold=fold, parameter_point=arm, stratum=stratum, group=group,
                           group_scalars=GROUP_SIZES[group],
                           **{'semantic_' + key: value for key, value in semantic.items()},
                           **{'matched_random_' + key: value for key, value in random.items()},
                           paired_semantic_random_defined_pairs=paired['common_defined_pairs'],
                           paired_semantic_random_alpha_product_mass=paired['common_pair_alpha_product_mass'],
                           semantic_minus_random_mean_cosine=paired['mean'],
                           semantic_minus_random_weighted_cosine=paired['weighted_mean'])
                group_rows.append(row)
                indexed[stratum, group] = row
            content, selection = indexed[stratum, 'content'], indexed[stratum, 'selection']
            semantic_difference = paired_direction_contrast(result['cross_client_pairs'], counts, stratum,
                [(1., 'semantic', 'selection'), (-1., 'semantic', 'content')])
            adjusted_difference = paired_direction_contrast(result['cross_client_pairs'], counts, stratum,
                [(1., 'semantic', 'selection'), (-1., 'matched_random', 'selection'),
                 (-1., 'semantic', 'content'), (1., 'matched_random', 'content')])
            comparison_rows.append(dict(fold=fold, parameter_point=arm, stratum=stratum,
                content_semantic_mean_cosine=content['semantic_mean_cosine'],
                selection_semantic_mean_cosine=selection['semantic_mean_cosine'],
                selection_content_common_defined_pairs=semantic_difference['common_defined_pairs'],
                selection_content_common_alpha_product_mass=semantic_difference['common_pair_alpha_product_mass'],
                selection_minus_content_mean_cosine=semantic_difference['mean'],
                content_semantic_minus_random_mean=content['semantic_minus_random_mean_cosine'],
                selection_semantic_minus_random_mean=selection['semantic_minus_random_mean_cosine'],
                four_operand_common_defined_pairs=adjusted_difference['common_defined_pairs'],
                four_operand_common_alpha_product_mass=adjusted_difference['common_pair_alpha_product_mass'],
                selection_minus_content_random_adjusted_mean=adjusted_difference['mean'],
                content_semantic_weighted_cosine=content['semantic_alpha_product_weighted_cosine'],
                selection_semantic_weighted_cosine=selection['semantic_alpha_product_weighted_cosine'],
                selection_minus_content_weighted_cosine=semantic_difference['weighted_mean'],
                content_semantic_minus_random_weighted=content['semantic_minus_random_weighted_cosine'],
                selection_semantic_minus_random_weighted=selection['semantic_minus_random_weighted_cosine'],
                selection_minus_content_random_adjusted_weighted=adjusted_difference['weighted_mean']))
        for client in sorted(counts):
            supports = result['supports'][client]
            require(supports['first']['auxiliary_cutoff'] == supports['second']['auxiliary_cutoff'] == 40,
                    'ONLY_REVISED_K40_OBJECTIVE_PROBES_ALLOWED')
            consistency = result['within_client_consistency'][client]
            require(consistency['unique_train_batteries'] == counts[client], 'FROZEN_CLIENT_COUNT_CHANGED')
            loo = consistency.get('leave_one_battery_out_cosines', [])
            expected_loo = counts[client] if 1 < counts[client] <= 8 else 0
            require(len(loo) == expected_loo, 'ALL_REGISTERED_SMALL_CLIENT_LOO_RECORDS_REQUIRED')
            comparisons = [('independent_batch_and_dropout', None, consistency['independent_batch_cosines'])]
            comparisons.extend(('leave_one_out_and_dropout', index, item) for index, item in enumerate(loo))
            for kind, case, values in comparisons:
                for group in GROUPS:
                    point = values[group]
                    stability_rows.append(dict(fold=fold, parameter_point=arm, client=client,
                        unique_train_batteries=counts[client], small_client=counts[client] <= 8,
                        comparison=kind, leave_one_out_case=case, group=group,
                        cosine=cosine(point['cosine']),
                        left_defined_source_scalars=point.get('left_defined_source_scalars'),
                        right_defined_source_scalars=point.get('right_defined_source_scalars'),
                        auxiliary_cutoff=40, includes_dropout_perturbation=True,
                        held_out_battery_identifier_saved=False))
    return group_rows, comparison_rows, stability_rows


def summarize_updates(records, histories, counts_by_fold):
    rows = []
    for fold, arm, round_index, record in records:
        require(record['component'] == 'actual_local_parameter_delta', 'ACTUAL_LOCAL_DELTA_RECORD_REQUIRED')
        counts = counts_by_fold[fold]
        require(set(record['client_weights']) == set(counts), 'REGISTERED_UPDATE_CLIENTS_REQUIRED')
        total = sum(counts.values())
        require(all(math.isclose(record['client_weights'][key], count / total, rel_tol=0., abs_tol=1e-12)
                    for key, count in counts.items()), 'SOURCE_N_OVER_N_UPDATE_WEIGHTS_CHANGED')
        validate_pairs(record['pairwise'], counts)
        risk = histories[fold, arm][round_index]
        for stratum in STRATA:
            for group in GROUPS:
                stats = pair_summary(record['pairwise'], counts, group, stratum, 'cosines')
                rows.append(dict(fold=fold, arm=arm, round=round_index, stratum=stratum, group=group,
                    component='actual_E20_client_parameter_delta',
                    source_point_weighted_MAPE=risk['source_point_MAPE'],
                    source_checkpoint_selected_at_this_round=risk['selected'],
                    gradient_equivalents=risk['gradient_equivalents'],
                    **stats))
    return rows


def authenticate(root):
    public, private, report = root / 'results' / STAGE, root / '.cache' / STAGE, root / 'report' / STAGE
    consumed = {}
    def metadata(path):
        relative = path.relative_to(root).as_posix()
        consumed[relative] = sha(path)
        return read(path)
    lock_path = report / 'EXPERIMENT_LOCK.json'
    require(sha(lock_path) == LOCK_SHA, 'REGISTERED_F0_LOCK_REQUIRED')
    lock = metadata(lock_path)
    require(len(lock['code_sha256']) == 191, 'ORIGINAL191_SCIENTIFIC_SOURCES_REQUIRED')
    counts_path = report / 'READONLY_CLIENT_COUNTS.json'
    require(sha(counts_path) == lock['artifact_sha256']['report/' + STAGE + '/READONLY_CLIENT_COUNTS.json'],
            'FROZEN_CLIENT_COUNTS_CHANGED')
    frozen_counts = metadata(counts_path)
    require(frozen_counts['source_only'] is True, 'SOURCE_ONLY_COUNTS_REQUIRED')
    counts = {fold: frozen_counts['contexts'][fold]['train'] for fold in FOLDS}
    require(all(len(value) == 9 and all(isinstance(n, int) and n > 0 for n in value.values())
                for value in counts.values()), 'NINE_POSITIVE_SOURCE_CLIENT_COUNTS_REQUIRED')
    seal_path = public / 'SOURCE_SELECTIONS_SEALED.json'
    seal = metadata(seal_path)
    require(seal['status'] == 'ALL15_FORMAL_SOURCE_SELECTIONS_SEALED'
            and seal['lock_sha256'] == LOCK_SHA and seal['target_used_for_selection'] is False,
            'ALL15_SOURCE_SELECTIONS_MUST_BE_SEALED')
    revision = metadata(public / 'SOURCE_DIAGNOSTIC_EXECUTION_REVISION.json')
    require(revision['status'] == 'COMPLETE_CORRECTED_SOURCE_K40_DIAGNOSTICS'
            and revision['scientific_lock_sha256'] == LOCK_SHA
            and revision['source_selection_seal_sha256'] == sha(seal_path)
            and revision['completed_contexts'] == 15 and revision['revised_auxiliary_cutoff'] == 40
            and revision['all_probe_calls_auxiliary_cutoff40'] is True
            and revision['new_optimizer_updates'] == revision['target_data_reads'] == revision['target_labels_read'] == 0,
            'COMPLETED_COMMON_K40_REVISION_REQUIRED')
    summary_path = public / 'SOURCE_GRADIENT_DIAGNOSTICS.json'
    analyses_path = public / 'SOURCE_ANALYSES_SEALED.json'
    require(sha(summary_path) == revision['public_summary_sha256']
            and sha(analyses_path) == revision['source_analysis_seal_sha256'],
            'REVISED_SOURCE_DIAGNOSTIC_SUMMARY_OR_SEAL_CHANGED')
    metadata(summary_path)
    metadata(analyses_path)
    contexts = []
    paths = sorted((private / 'source_diagnostics').glob('*.json'))
    require(len(paths) == 15, 'EXACT15_SOURCE_DIAGNOSTIC_CONTEXTS_REQUIRED')
    for path in paths:
        require(sha(path) == revision['private_context_output_sha256'][path.relative_to(private).as_posix()],
                'REVISED_CONTEXT_HASH_CHANGED')
        value = metadata(path)
        require(value['parameter_point'] == 'same_global_state_for_all_clients'
                and value['gradients_include_prox_or_control_terms'] is False
                and value['optimizer_updates'] == value['target_data_reads'] == 0,
                'RAW_OBJECTIVE_GRADIENT_IDENTITY_REQUIRED')
        contexts.append(value)
    require({(row['fold'], row['arm']) for row in contexts} == {(f, a) for f in FOLDS for a in POINTS},
            'EXACT_FROZEN_PARAMETER_POINTS_REQUIRED')
    receipts, histories, risk_rows, updates = {}, {}, [], []
    paths = sorted((public / 'fits').glob('*.json'))
    require(len(paths) == 15 and set(seal['receipts']) == {path.stem for path in paths},
            'EXACT15_FORMAL_SOURCE_FITS_REQUIRED')
    for path in paths:
        require(sha(path) == seal['receipts'][path.stem], 'SEALED_FIT_RECEIPT_CHANGED')
        row = metadata(path)
        fold, arm, unit = row['fold'], row['arm'], safe_unit(row['unit'])
        require((fold, arm) in {(f, a) for f in FOLDS for a in ARMS}
                and (fold, arm) not in receipts and path.stem == unit
                and row['status'] == 'COMPLETE' and row['phase'] == 'formal'
                and row['seed'] == 2024 and row['lock_sha256'] == LOCK_SHA
                and row['target_labels_read'] == 0, 'COMPLETE_SOURCE_FIT_IDENTITY_REQUIRED')
        require(row['client_training_batteries'] == counts[fold], 'SOURCE_FIT_POPULATION_CHANGED')
        receipts[fold, arm] = row
        folder = private / 'fits' / unit
        history = metadata(folder / 'history.json')
        require([item['round'] for item in history] == list(range(1, 23)), 'ALL22_SOURCE_ROUNDS_REQUIRED')
        indexed = {item['round']: item for item in history}
        require(row['best_round'] in indexed and math.isclose(indexed[row['best_round']]['source_point_MAPE'],
                row['selected_source_point_MAPE'], rel_tol=0., abs_tol=1e-12), 'SOURCE_SELECTION_HISTORY_CHANGED')
        histories[fold, arm] = indexed
        for item in history:
            require(math.isfinite(item['source_point_MAPE']), 'FINITE_SOURCE_RISK_REQUIRED')
            risk_rows.append(dict(fold=fold, arm=arm, round=item['round'],
                source_point_weighted_MAPE=item['source_point_MAPE'],
                checkpoint_improved_at_this_round=item['selected'],
                selected_final_checkpoint_round=row['best_round'],
                final_selected_source_point_MAPE=row['selected_source_point_MAPE'],
                gradient_equivalents=item['gradient_equivalents'], optimizer_updates=item['optimizer_updates']))
        conflicts = sorted((folder / 'update_conflicts').glob('*.json'))
        if arm in ('FEDAVG', 'FEDPROX', 'SCAFFOLD'):
            require([path.name for path in conflicts] == [f'round{i:03d}.json' for i in range(1, 23)],
                    'ALL22_REGISTERED_FL_DELTA_RECORDS_REQUIRED')
            updates.extend((fold, arm, int(path.stem[5:]), metadata(path)) for path in conflicts)
        else:
            require(not conflicts, 'UNREGISTERED_CENTRAL_OR_LOCAL_DELTA_RECORDS')
    return public, counts, contexts, receipts, histories, risk_rows, updates, consumed


def number(value):
    return 'NA' if value is None else f'{value:.5f}'


def chinese_report(group_rows, content_selection, risk_rows, counts, provenance):
    lines = ['# F0既有source记录的冲突机制证据', '',
        '本报告只读取已封存的源域JSON记录。新增标签读取、梯度计算、优化器更新、目标数据读取均为0。', '',
        '## 信息与比较边界', '',
        '原始任务梯度在每个INITIAL或source-selected全局参数点重新计算，所有probe均采用修订后的辅助K40。'
        '梯度不包含FedProx或SCAFFOLD校正项。实际E20更新另行报告，它们包含各训练策略实际发生的本地操作。', '',
        '15个参数点来自3个重叠source上下文，每折有5个相关参数点。'
        '它们没有被当作15个独立样本，不提供p值、独立重复置信区间或事后F1晋级门槛。', '',
        '## 客户端规模与分层', '',
        '| Outer fold | Source电池数 | 客户端数 | n≤8客户端 |', '|---|---:|---:|---|']
    for fold in FOLDS:
        small = '、'.join(f'{name}({n})' for name, n in sorted(counts[fold].items()) if n <= 8)
        lines.append(f'| {fold} | {sum(counts[fold].values())} | 9 | {small} |')
    lines.extend(['', '两端n>8和至少一端n≤8使用原诊断登记的阈值8。全部pair层同时保留。'
        '方向均值使用所有已定义cosine，零范数导致的未定义项保持NA并报告支持。', '',
        '固定αᵢ=nᵢ/N。加权方向均值为Σαᵢαⱼcosᵢⱼ/Σαᵢαⱼ，分子分母均只含当前分层内已定义pair。'
        '该权重提供样本量敏感性描述，不代表梯度范数或精确聚合贡献。', '',
        '## Content与Selection的逐点对照', '',
        '下表采用全部pair的αᵢαⱼ加权方向。ΔS和ΔC分别是语义分组减同维随机分组的加权cosine。'
        '所有分层、所有七组及未加权结果在CSV中保留。每个差值只使用其全部操作数共同已定义的pair，'
        '四项随机调整差使用四项共同支持，具体支持数与权重质量单列。', '',
        '| Fold | 参数点 | Content | Selection | ΔC | ΔS | ΔS−ΔC |',
        '|---|---|---:|---:|---:|---:|---:|'])
    for row in content_selection:
        if row['stratum'] == 'all_pairs':
            fields = ('content_semantic_weighted_cosine', 'selection_semantic_weighted_cosine',
                      'content_semantic_minus_random_weighted', 'selection_semantic_minus_random_weighted',
                      'selection_minus_content_random_adjusted_weighted')
            lines.append('| ' + ' | '.join([row['fold'], row['parameter_point'],
                                           *[number(row[key]) for key in fields]]) + ' |')
    lines.extend(['', 'Selection共812个标量，Content共8512个标量；各自随机控制与对应组维度相同。'
        '共享输入、归一化和后续参数没有被错误标成R/N互斥通路。正向差值仅描述记录中的方向一致性。', '',
        '## 两batch与小客户端LOO稳定性', '',
        'WITHIN_CLIENT_BATCH_AND_LOO.csv保留每个客户端、参数点、组的两batch比较，以及原记录全部小客户端LOO比较。'
        '两batch同时改变采样和dropout；LOO也包含dropout扰动，不能把差异全部归因于删除某块电池。'
        '原记录没有保存small-complete和LOO各项的完整合法query分母，报告没有补造这些支持或人口不确定性。', '',
        '## 实际更新方向与source风险', '',
        'UPDATE_GROUP_PAIR_SUMMARY.csv逐fold、策略、round、组与三类pair分层保存实际E20客户端参数delta的方向。'
        'CENTRAL没有九条独立本地E20轨迹，LOCAL没有聚合端点记录，这两类策略不制造替代方向统计。', '',
        '| Fold | 策略 | round1 source MAPE | round22 source MAPE | source选中轮 |',
        '|---|---|---:|---:|---:|'])
    for fold in FOLDS:
        for arm in ARMS:
            data = [row for row in risk_rows if row['fold'] == fold and row['arm'] == arm]
            lines.append(f"| {fold} | {arm} | {number(data[0]['source_point_weighted_MAPE'])} | "
                         f"{number(data[-1]['source_point_weighted_MAPE'])} | {data[0]['selected_final_checkpoint_round']} |")
    lines.extend(['', '风险为原source native point-weighted MAPE，表中单位为百分数。'
        '逐轮冲突与同期风险并列仅用于描述，选中的参数点、训练轨迹、样本支持和优化条件同时变化，不能据相关方向推断因果。', '',
        '## 可写结论与局限', '',
        '**原始pair记录没有保留各客户端完整L2范数。当前证据包含方向、已定义标量计数和固定样本量权重，'
        '无法从cosine精确重建聚合能量、梯度方差、抵消量或组间幅度贡献。**', '',
        '优势是能够核对语义分组与同维随机控制的差别、小客户端影响和方向稳定性，并完整保留source训练各轮。'
        '风险是仅3折单seed、上下文重叠、抽样/dropout扰动和范数缺失。方向证据的解释置信度为有限描述性；'
        '目标收益与下一阶段主决定由预登记统一评价共同决定。', '',
        '本工具没有根据结果删组、删客户端或改变阈值，也没有给F1设置新的事后硬门槛。', '',
        '## 身份与复算', '',
        f"原科学锁SHA为`{LOCK_SHA}`，输入JSON记录共{provenance['input_record_count']}份，"
        '全部输入与输出SHA保存在SOURCE_CONFLICT_EVIDENCE_SUMMARY.json。'] )
    return '\n'.join(lines) + '\n'


def run(root):
    root = Path(root).resolve()
    public, counts, contexts, receipts, histories, risk_rows, update_records, consumed = authenticate(root)
    group_rows, comparisons, stability = objective_tables(contexts, counts)
    update_rows = summarize_updates(update_records, histories, counts)
    destination = public / 'SOURCE_CONFLICT_EVIDENCE'
    tables = {
        'OBJECTIVE_GROUP_PAIR_SUMMARY.csv': group_rows,
        'OBJECTIVE_CONTENT_SELECTION_COMPARISON.csv': comparisons,
        'WITHIN_CLIENT_BATCH_AND_LOO.csv': stability,
        'UPDATE_GROUP_PAIR_SUMMARY.csv': update_rows,
        'SOURCE_ROUND_RISK.csv': risk_rows}
    for name, rows in tables.items():
        write_csv(destination / name, rows)
    provenance = dict(input_record_count=len(consumed), input_json_sha256=consumed)
    report = chinese_report(group_rows, comparisons, risk_rows, counts, provenance)
    (destination / 'MECHANISM_EVIDENCE_ZH.md').write_text(report, encoding='utf-8')
    summary = dict(status='COMPLETE_EXISTING_SOURCE_CONFLICT_EVIDENCE',
        scientific_lock_sha256=LOCK_SHA, tool_sha256=sha(Path(__file__)),
        source_parameter_points=15, source_folds=list(FOLDS), fitted_seed=2024,
        parameter_points_per_fold=list(POINTS), parameter_groups=GROUP_SIZES,
        fixed_small_client_limit=8, pair_strata=list(STRATA), client_train_counts=counts,
        actual_update_context_round_records=len(update_records),
        source_history_records=len(risk_rows), table_rows={name: len(rows) for name, rows in tables.items()},
        pair_weight_formula='alpha_i*alpha_j; alpha_i=n_i/N; conditional normalization over defined pairs in stratum',
        contrast_support='intersection of defined pairs across all operands; no missing cosine imputation',
        negative_fraction_definition='strictly cosine<0 among defined pairs',
        raw_gradient_objective='locked BOTH with common auxiliary K40; no proximal/control correction terms',
        actual_updates='recorded E20 local parameter endpoints; FedProx/control terms retained as actually trained',
        within_and_LOO_include_dropout_perturbation=True, original_small_LOO_cases_all_retained=True,
        missing_cosines_retained_as_undefined=True, L2_norms_in_pair_records=False,
        aggregate_energy_or_gradient_variance_reconstructed=False,
        contexts_are_not_independent_replicates=True, p_values_or_confirmatory_intervals_computed=False,
        target_based_group_or_threshold_selection=False, posthoc_F1_hard_gate_added=False,
        source_label_reads=0, source_gradient_calls=0, optimizer_updates=0, target_data_reads=0,
        input_provenance=provenance,
        output_sha256={path.name: sha(path) for path in sorted(destination.iterdir())
                       if path.is_file() and path.name in {*tables, 'MECHANISM_EVIDENCE_ZH.md'}})
    write(destination / 'SOURCE_CONFLICT_EVIDENCE_SUMMARY.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    summary = run(args.root)
    print(json.dumps({key: summary[key] for key in ('status', 'source_parameter_points',
        'actual_update_context_round_records', 'table_rows', 'source_gradient_calls', 'target_data_reads')}))
