"""Array-only formulas and source optimizer ledger replay for the 48-unit study."""
import hashlib

import numpy as np

from . import common as c
from .report import all_units, archive_identity, fit_receipt, read_archive
from scripts.frozen_clock_value.independent_review import Review
from scripts.mamba_flow_fair_confirmation.replay import Checks
from scripts.mamba_flow_fair_confirmation.train import epoch_order
from scripts.common_flow_state_encoder_factorial.evaluate import replay_history


WINDOWS = {
    'full': (101, 5000), 'near': (101, 200), 'mid': (201, 500),
    'far800': (501, 800), 'far1000': (501, 1000), 'tail': (1001, 5000),
}
FIELDS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
COMPARISONS = {'INDIVIDUAL_REFERENCE': 'SR-GlobalRef', 'CROSS_RECORD_STACK': 'SR-NoCross'}


def score_arrays(archive):
    """Independent NumPy interpolation, FP32-native conversion and risk formulas."""
    query = np.asarray(archive['queries'], dtype=np.float64)
    query_records = archive['query_records']
    dense = np.stack([np.interp(np.arange(1, 5001), query_records, row) for row in query])
    np.testing.assert_array_equal(dense, archive['prediction'])
    assert archive['score_mask'].dtype == bool
    original_mask = archive['score_mask']
    assert dense.shape == archive['target_encoded'].shape == original_mask.shape
    assert np.isfinite(dense).all()
    assert np.isfinite(archive['target_encoded'][original_mask]).all(), 'NONFINITE_CONFIRMED_TARGET'
    prediction = (np.float32(.8)+np.float32(.2)*dense.astype(np.float32)).astype(np.float64)
    target = (np.float32(.8)+np.float32(.2)*archive['target_encoded'].astype(np.float32)).astype(np.float64)
    assert np.isfinite(prediction).all() and np.isfinite(target[original_mask]).all()
    legal = original_mask & (target > .01)
    legal[:, :100] = False
    assert np.isfinite(prediction).all() and np.isfinite(target[legal]).all()
    scores, cells = {}, []
    for window, (first, last) in WINDOWS.items():
        current = []
        for index in range(len(prediction)):
            keep = legal[index, first-1:last]
            count = int(keep.sum())
            if not count:
                continue
            truth = target[index, first-1:last][keep]
            error = prediction[index, first-1:last][keep]-truth
            signed = float(error.sum()/count)
            row = dict(window=window, battery_id=str(archive['ids'][index]),
                domain=str(archive['domains'][index]), points=count,
                MAPE=float(100*np.sum(np.abs(error)/truth)/count),
                MAE=float(np.sum(np.abs(error))/count), RMSE=float(np.sqrt(np.dot(error, error)/count)),
                signed_bias=signed, level_MSE=signed*signed,
                centered_MSE=float(np.dot(error-signed, error-signed)/count))
            np.testing.assert_allclose(row['RMSE']**2, row['level_MSE']+row['centered_MSE'], atol=1e-13, rtol=1e-12)
            current.append(row)
            cells.append(row)
        sources = {}
        for domain in sorted({row['domain'] for row in current}):
            members = [row for row in current if row['domain'] == domain]
            sources[domain] = dict(cells=len(members), points=sum(row['points'] for row in members),
                **{field: float(sum(row[field] for row in members)/len(members)) for field in FIELDS})
        points = sum(row['points'] for row in current)
        scores[window] = dict(cells=len(current), points=points, sources=sources, source_count=len(sources),
            point_MAPE=float(sum(row['points']*row['MAPE'] for row in current)/points) if points else None,
            **{field: float(sum(row[field] for row in sources.values())/len(sources)) if sources else None
               for field in FIELDS})
    assert scores['full']['cells'] == len(prediction)
    return scores, cells


def independent_primary_intervals(rows_by_unit, units):
    """Resample paired per-battery risk differences, independently of risk draws."""
    registry = {(unit['arm'], unit['seed'], unit['fold']): unit['name'] for unit in units}
    rng = np.random.default_rng(20261108)
    risks, draws, support = {}, {}, {}
    for comparison in COMPARISONS:
        risks[comparison], draws[comparison] = [], []
    for fold in c.FOLDS:
        by_arm = {}
        for arm in c.ARMS:
            seeds = []
            for seed in c.SEEDS:
                table = {row['battery_id']: row for row in rows_by_unit[(registry[(arm, seed, fold)], 'target')]
                         if row['window'] == 'full'}
                seeds.append(table)
            assert set(seeds[0]) == set(seeds[1])
            by_arm[arm] = {name: np.mean([[run[name][metric] for metric in ('MAPE', 'MAE', 'RMSE')]
                                       for run in seeds], axis=0) for name in seeds[0]}
        names = sorted(by_arm['SR-111'])
        support[fold] = len(names)
        assert all(set(by_arm[arm]) == set(names) for arm in c.ARMS)
        indices = rng.integers(len(names), size=(10000, len(names)))
        for comparison, control in COMPARISONS.items():
            difference = np.asarray([by_arm[control][name]-by_arm['SR-111'][name] for name in names])
            risks[comparison].append(difference.mean(0))
            draws[comparison].append(difference[indices].mean(1))
    primary = {}
    for comparison in COMPARISONS:
        estimates, distribution = np.mean(risks[comparison], axis=0), np.mean(draws[comparison], axis=0)
        primary[comparison] = {}
        for index, metric in enumerate(('MAPE', 'MAE', 'RMSE')):
            item = dict(estimate=float(estimates[index]))
            for coverage, label in ((.95, 'conditional_95'), (.975, 'conditional_Bonferroni_97p5')):
                lower, upper = np.quantile(distribution[:, index], [(1-coverage)/2, (1+coverage)/2])
                item[label] = dict(lower=float(lower), upper=float(upper), coverage=coverage)
            primary[comparison][metric] = item
    return primary, support


def source_support(fold):
    c.verify_source_seal()
    path = c.original_data_path(fold, 'train')
    with np.load(path, allow_pickle=False) as archive:
        result = dict(n=len(archive['ids']), q=archive['loss_mask'][:, c.QUERY-1],
                      a=archive['anchor_capacity_state'] == 1)
    binding = c.read(c.PRIVATE/'INPUT_BINDINGS.json')['auxiliary'][fold]
    path = c.resolve(binding['path'])
    assert c.sha(path) == binding['sha256']
    with np.load(path, allow_pickle=False) as archive:
        result['capacity_state'] = archive['capacity_state'].copy()
    return result


def replay_steps(unit, receipt, support):
    root = c.PRIVATE/'fits'/unit['name']
    epoch, cursor, update, sample_count = 1, 0, 0, 0
    paths = sorted((root/'steps').glob('*.json'))
    assert len(paths) == receipt['attempts']
    for attempt, path in enumerate(paths, 1):
        row = c.read(path)
        batch = epoch_order(support['n'], unit['seed'], epoch)[cursor:cursor+32].astype(np.int64)
        assert hashlib.sha256(batch.tobytes()).hexdigest() == row['batch_indices_sha256']
        assert row['epoch'] == epoch and row['attempt'] == attempt
        assert row['auxiliary_cutoff'] == (40, 60, 80)[update % 3]
        assert row['query_denominator'] == int(support['q'][batch].sum())
        assert row['auxiliary_query_denominator'] == row['query_denominator']
        assert row['anchor_denominator'] == int(support['a'][batch].sum())
        assert row['auxiliary_anchor_denominator'] == int((support['capacity_state'][batch, row['auxiliary_cutoff']-1] == 1).sum())
        assert row['main_forward_microbatches'] == row['auxiliary_forward_microbatches'] == (len(batch)+7)//8
        update += int(row['gradient_finite'])
        cursor += len(batch)
        sample_count += len(batch)
        if cursor == support['n']:
            epoch, cursor = epoch+1, 0
        assert (row['next_epoch'], row['next_cursor'], row['update']) == (epoch, cursor, update)
    assert update == receipt['successful_updates'] and sample_count == receipt['sample_presentations']
    return len(paths)


def run():
    c.verify_source_seal()
    lock = c.verify_lock()
    review, history = Review(), Checks()
    rows_by_unit, core, supports = {}, {}, {}
    new_updates, step_count, snapshots = 0, 0, 0
    units = all_units()
    for unit in units:
        name = unit['name']
        for role in ('source', 'target'):
            archive = read_archive(unit, role)
            scores, cells = score_arrays(archive)
            rows_by_unit[(name, role)] = cells
            cell_path = c.PRIVATE/'analysis_cells'/name/(role+'.json')
            review.compare(cells, c.read(cell_path))
            if unit['action'] == 'new_train':
                evaluation = c.read(c.PUBLIC/'evaluation_receipts'/(name+'.json'))
                review.compare(scores, evaluation['outputs'][role]['scoring'])
            path, digest = archive_identity(unit, role)
            core[name+'/'+role] = dict(archive_sha256=digest, analysis_cells_sha256=c.sha(cell_path))
        fit, fit_path = fit_receipt(unit)
        if unit['action'] == 'reuse':
            binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[name]
            assert c.sha(c.resolve(binding['selected_path'])) == fit['selected_checkpoint_sha256']
            core[name+'/legacy_fit_receipt'] = c.sha(fit_path)
            continue
        assert fit['build']['initial_state_sha256'] == lock['initializations'][name]['initial_state_sha256']
        assert fit['build']['parameters'] == (44093 if unit['arm'] == 'SR-NoCross' else 100525)
        root = c.PRIVATE/'fits'/name
        for filename, field in (('selected.pt', 'selected_checkpoint_sha256'), ('last.pt', 'resume_checkpoint_sha256'),
                                ('source_validation.npz', 'validation_archive_sha256'), ('history.json', 'history_sha256')):
            assert c.sha(root/filename) == fit[field]
            core[name+'/'+filename] = fit[field]
        snapshots += replay_history(root, fit, history, name)
        if unit['fold'] not in supports:
            supports[unit['fold']] = source_support(unit['fold'])
        step_count += replay_steps(unit, fit, supports[unit['fold']])
        new_updates += fit['successful_updates']
        evaluation = c.read(c.PUBLIC/'evaluation_receipts'/(name+'.json'))
        assert set(evaluation['source_selected_replay_maximum_encoded_differences']) == {'queries', 'learned_anchor', 'prediction'}
    primary, support = independent_primary_intervals(rows_by_unit, units)
    recorded = c.read(c.PUBLIC/'PRIMARY_INTERVALS.json')
    review.compare(primary, recorded['primary'])
    assert recorded['bootstrap']['seed'] == 20261108 and recorded['bootstrap']['replicates'] == 10000
    assert recorded['bootstrap']['cells_by_domain'] == support
    assert new_updates == c.verify_source_seal()['new_successful_updates'] and new_updates <= 64000
    markers = []
    for path in sorted((c.PRIVATE/'verified_transfers').glob('*.json')):
        value = c.read(path)
        assert value['status'] == 'PASS'
        markers.append(dict(receipt_sha256=c.sha(path), phase=value['phase'], unit=value['unit']['name']))
    assert len(markers) == 32
    c.write(c.PRIVATE/'PRIVATE_ARTIFACT_INDEX.json', dict(core_sha256=core,
        verified_transfers=markers, replayed_all_new_optimizer_COMMIT_records=True,
        preserved_legacy_selected_models=32))
    result = dict(status='PASS', new_fits=16, reused_units=32, main_units=48,
        array_archives_recomputed=96, new_successful_updates=new_updates,
        optimizer_COMMIT_records_replayed=step_count, source_selection_snapshots_replayed=snapshots,
        numerical_comparisons=review.checks, maximum_array_difference=review.maximum,
        source_history_comparisons=history.count, maximum_source_history_difference=history.maximum_absolute_difference,
        paired_difference_bootstrap_independently_recomputed=True,
        native_FP32_transform_and_FP64_risk_accumulation_preserved=True,
        MSE_level_centered_identity_checked=True,
        source_selected_network_replay='performed_and_certified_by_evaluation_receipts',
        independent_review_new_neural_forwards=0, independent_review_optimizer_updates=0,
        record100_physical_cycle_limit_retained=True,
        private_artifact_index_sha256=c.sha(c.PRIVATE/'PRIVATE_ARTIFACT_INDEX.json'))
    c.write(c.PUBLIC/'INDEPENDENT_ARRAY_REVIEW.json', result)
    (c.REPORT/'INDEPENDENT_REVIEW.md').write_text(
        '# 独立数组复核\n\n'
        '复算48单元的96份source/target预测数组，使用单独NumPy公式恢复128节点插值、原FP32 native变换、MAPE、MAE、RMSE及水平/残余MSE。与主评分和逐电池分析表逐项比较。\n\n'
        f"复核新增{new_updates:,}次成功更新，重放{step_count:,}项optimizer COMMIT及{snapshots}份source选模快照。数组比较最大差异{review.maximum:.3g}。\n\n"
        '主要区间另从逐电池双种子平均后的风险差直接做固定域内配对bootstrap，复算95%及97.5%区间。selected网络source恢复前向由评价阶段完成，本次复核新增神经前向和优化更新均为0。\n\n'
        '执行与数组一致性检查通过。物理循环合同缺口、历史开发曝光、有限种子与NoCross的容量/随机性混杂继续保留。\n',
        encoding='utf-8', newline='\n')
    return result


if __name__ == '__main__':
    run()
