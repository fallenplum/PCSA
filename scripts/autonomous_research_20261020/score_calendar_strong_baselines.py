"""One-shot, published-barrier calendar scoring and independent saved-array checks."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.autonomous_research_20261020 import run_calendar_strong_baselines as runner
from scripts.autonomous_research_20261020 import calendar_baseline_metrics as metrics

data = runner.data
SELF = Path(__file__).resolve()
TEST = runner.ROOT / 'tests/test_score_calendar_strong_baselines.py'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
BRANCH = 'codex/autonomous-research-20261020'
WINDOWS = {'full': (0, 7305), 'near': (0, 90), 'middle': (90, 365),
           'long': (365, 1095), 'extended': (1095, 7305)}
RISKS = ('mae', 'rmse', 'mse', 'mape', 'bias', 'level_mse', 'residual_mse',
         'cross_mse', 'negative_prediction_fraction')
PAIRS = [('LINEAR', 'HOLD'), ('SQRT', 'HOLD'), ('POWER', 'HOLD'),
         ('POOLED_TREND', 'POWER'), ('BLOCK_GP', 'POOLED_TREND'),
         ('ET', 'POOLED_TREND'), ('MLP', 'POOLED_TREND'),
         ('BLOCK_GP', 'ET'), ('BLOCK_GP', 'MLP')]


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def identity():
    return {p.relative_to(runner.ROOT).as_posix(): runner.sha(p) for p in (SELF, TEST)}


def checked_barrier(lock_sha, private_root, public_root):
    """Opaque artifact verification only; no final target or grid decoding."""
    lock, private, source, prefixes, scaler = runner.verify_lock(lock_sha, private_root, public_root)
    path = Path(public_root) / 'PREDICTION_COMPLETION.json'
    require(path.is_file(), 'ALL_TEN_PREDICTIONS_BARRIER_REQUIRED_BEFORE_TARGETS')
    barrier = runner.read(path)
    expected = [u['unit_id'] for u in runner.units()]
    require(barrier.get('status') == 'ALL_TEN_BASELINE_UNITS_AND_FIXED_GRIDS_FROZEN'
            and barrier.get('scope') == runner.SCOPE and barrier.get('lock_sha256') == lock_sha
            and barrier.get('units') == 10
            and set(barrier.get('receipt_sha256', {})) == set(expected)
            and set(barrier.get('prediction_pack_sha256', {})) == set(expected),
            'EXACT_TEN_UNIT_BARRIER_REQUIRED')
    receipts = {}
    for uid in expected:
        receipt = runner.checked_receipt(uid, lock_sha, private_root, public_root)
        require(barrier['receipt_sha256'][uid] == runner.sha(Path(public_root) / uid / 'receipt.json')
                and barrier['prediction_pack_sha256'][uid] == receipt['prediction_pack_sha256'],
                'FROZEN_BARRIER_RECEIPT_OR_GRID_CHANGED')
        receipts[uid] = receipt
    require(barrier.get('test_or_pending_accesses') == 0
            and barrier.get('final_comparative_scoring_calls') == 0,
            'BASELINE_BARRIER_SCOPE_VIOLATION')
    return lock, private, source, prefixes, scaler, receipts, barrier


def verify_publication(commit, public_root):
    """Check actual bytes in the explicit PCSA remote branch; no push/fetch."""
    require(isinstance(commit, str) and re.fullmatch(r'[0-9a-f]{40}', commit) is not None,
            'FULL_PUBLISHED_BARRIER_COMMIT_REQUIRED')
    paths = [Path(public_root) / 'EXECUTION_LOCK.json', Path(public_root) / 'PREDICTION_COMPLETION.json']
    paths += [Path(public_root) / u['unit_id'] / 'receipt.json' for u in runner.units()]
    blobs = {}
    for path in paths:
        relative = path.resolve().relative_to(runner.ROOT.resolve()).as_posix()
        published = runner.git('show', f'{commit}:{relative}')
        digest = hashlib.sha256(published).hexdigest()
        require(digest == runner.sha(path), 'PUBLISHED_BARRIER_RAW_BYTES_CHANGED_LF_REQUIRED')
        blobs[relative] = digest
    ref = f'refs/heads/{BRANCH}'
    remote = runner.git('ls-remote', REMOTE, ref).decode('ascii').strip().splitlines()
    require(len(remote) == 1, 'EXPLICIT_PCSA_REMOTE_BRANCH_REQUIRED')
    fields = remote[0].split()
    require(len(fields) == 2 and fields[1] == ref and re.fullmatch(r'[0-9a-f]{40}', fields[0]),
            'EXPLICIT_PCSA_REMOTE_HEAD_REQUIRED')
    head = fields[0]
    if head != commit:
        try:
            runner.git('merge-base', '--is-ancestor', commit, head)
        except subprocess.CalledProcessError as error:
            raise RuntimeError('PUBLISHED_BARRIER_NOT_ANCESTOR_OF_PCSA_REMOTE_HEAD') from error
    return dict(status='PASS_EXPLICIT_PCSA_PUBLISHED_BYTES', repository=REMOTE, branch=BRANCH,
                published_commit=commit, observed_remote_head=head, published_files_sha256=blobs,
                raw_byte_checks=len(blobs), line_ending_policy='exact_bytes_no_newline_normalization')


def canonical_aliases(prefixes, private_lock):
    aliases, inverse = {}, {}
    registered = private_lock['canonical_condition_aliases']
    require(set(registered) == {p.uid for p in prefixes}, 'ALL_PREFIX_CANONICAL_ALIASES_REQUIRED')
    for prefix in prefixes:
        alias, condition = registered[prefix.uid], tuple(prefix.condition)
        require(re.fullmatch(r'G[0-9]{3,}', alias) is not None, 'REGISTERED_ANONYMOUS_ALIAS_REQUIRED')
        require(condition not in aliases or aliases[condition] == alias, 'CONDITION_ALIAS_DRIFT')
        require(alias not in inverse or inverse[alias] == condition, 'NONUNIQUE_CONDITION_ALIAS')
        aliases[condition], inverse[alias] = alias, condition
    return aliases


def load_grid(path, prefixes):
    with np.load(path, allow_pickle=False) as pack:
        require(set(pack.files) == {'prediction', 'uids', 'roles', 'grid_days', 'anchors'},
                'EXACT_PREFIX_GRID_PACK_KEYS_REQUIRED')
        require(np.array_equal(pack['uids'], np.asarray([p.uid for p in prefixes]))
                and np.array_equal(pack['roles'], np.asarray([p.role for p in prefixes])),
                'FIXED_PREDICTION_COHORT_OR_ROLE_ORDER_CHANGED')
        require(np.array_equal(pack['grid_days'], np.arange(7306, dtype=np.int64)), 'FIXED_DAY_GRID_CHANGED')
        anchor = np.asarray([p.q_ratio[-1] for p in prefixes], np.float64)
        require(np.array_equal(pack['anchors'], anchor), 'PREDICTION_ANCHOR_CHANGED')
        values = np.asarray(pack['prediction'], np.float64).copy()
    require(values.shape == (len(prefixes), 7306) and np.isfinite(values).all(),
            'ALL_FINITE_FIXED_GRIDS_REQUIRED')
    require(np.array_equal(values[:, 0], anchor), 'ANCHOR_MUST_BE_APPLIED_EXACTLY_ONCE')
    return values


def group_records(records, aliases, aggregate):
    """Metadata grouping shared by the two independent numeric implementations."""
    result = {}
    for role in ('train', 'val'):
        result[role] = dict(risk_scope='source_in_sample' if role == 'train' else 'source_validation_development', models={})
        for model, by_role in records.items():
            windows = by_role[role]
            overall = {w: aggregate(rows, aliases) for w, rows in windows.items()}
            strata = {}
            for label, index in (('cell_type', 0), ('nominal_soc', 1), ('nominal_temperature', 2)):
                keys = sorted({row['condition'][index] for row in windows['full']})
                strata[label] = {str(key): {w: aggregate([row for row in rows if row['condition'][index] == key], aliases)
                                           for w, rows in windows.items()} for key in keys}
            result[role]['models'][model] = dict(windows=overall, **strata)
    return result


def paired(new, baseline, aliases):
    output = {}
    for window in WINDOWS:
        left, right = new[window], baseline[window]
        require(len({r['uid'] for r in left}) == len(left) and len({r['uid'] for r in right}) == len(right),
                'DUPLICATE_COMPARISON_CELL')
        old = {row['uid']: row for row in right}
        require(set(old) == {r['uid'] for r in left}, 'COMPARISON_COHORT_CHANGED')
        supported = []
        for row in left:
            ref = old[row['uid']]
            require(all(row[k] == ref[k] for k in ('condition', 'support', 'mape_support', 'distinct_h', 'full_support')),
                    'PAIRED_SUPPORT_CHANGED')
            if row['support']:
                supported.append((row, ref))
        gains = defaultdict(list)
        for row, ref in supported:
            gains[tuple(row['condition'])].append(ref['mae'] - row['mae'])
        gain = math.fsum(math.fsum(values) / len(values) for values in gains.values()) / len(gains) if gains else None
        old_means = defaultdict(list)
        for row, ref in supported:
            old_means[tuple(row['condition'])].append(ref['mae'])
        old_risk = math.fsum(math.fsum(values) / len(values) for values in old_means.values()) / len(old_means) if old_means else None
        output[window] = dict(paired_registered_cells=len(left), paired_supported_cells=len(supported),
             paired_conditions=len(gains), observation_points=sum(r['support'] for r, _ in supported),
             absolute_mae_gain= gain,
             relative_mae_gain_percent=None if old_risk in (None, 0) else 100 * gain / old_risk,
             improved_cells=sum(r['mae'] < b['mae'] for r, b in supported),
             worsened_cells=sum(r['mae'] > b['mae'] for r, b in supported),
             unchanged_cells=sum(r['mae'] == b['mae'] for r, b in supported),
             improved_cell_fraction=None if not supported else sum(r['mae'] < b['mae'] for r, b in supported) / len(supported),
             by_anonymous_condition={aliases[c]: dict(paired_cells=len(values), mean_mae_gain=math.fsum(values)/len(values))
                                     for c, values in sorted(gains.items())},
             no_confidence_interval_or_promotion_gate=True)
    return output


def all_comparisons(records, aliases):
    return {role: {f'{new}_VS_{old}': paired(records[new][role], records[old][role], aliases)
                   for new, old in PAIRS} for role in ('train', 'val')}


def saved_arrays(prefixes, targets, grids):
    """Save the already provided targets; never interpolate/regenerate truth."""
    width = max((len(targets[p.uid].mask) for p in prefixes), default=0)
    n = len(prefixes)
    index = np.full((n, width), -1, np.int64)
    ratio = np.full((n, width), np.nan)
    mask = np.zeros((n, width), bool)
    lengths = np.asarray([len(targets[p.uid].mask) for p in prefixes], np.int64)
    out = dict(indices=index, target_ratio=ratio, mask=mask, row_lengths=lengths)
    for name in grids:
        out['prediction_' + name] = np.full((n, width), np.nan)
    for i, prefix in enumerate(prefixes):
        target, length = targets[prefix.uid], lengths[i]
        index[i, :length], ratio[i, :length], mask[i, :length] = target.indices, target.ratio, target.mask
        for name, values in grids.items():
            positions = np.flatnonzero(target.mask)
            out['prediction_' + name][i, positions] = values[i, target.indices[positions]]
    return out


def independent_cell(metadata, h, truth, mask, prediction):
    """Pure Python/math.fsum formulas; deliberately does not call metric helpers."""
    require(len(h) == len(truth) == len(mask) == len(prediction), 'INDEPENDENT_ARRAY_LENGTH')
    valid = [i for i, flag in enumerate(mask) if flag]
    for i in valid:
        require(math.isfinite(float(h[i])) and int(h[i]) == h[i] and 0 < h[i] <= 7305
                and math.isfinite(float(truth[i])) and truth[i] >= 0 and math.isfinite(float(prediction[i])),
                'INDEPENDENT_SUPPORTED_VALUE_INVALID')
    errors = {i: float(prediction[i]) - float(truth[i]) for i in valid}
    full_bias = math.fsum(errors.values()) / len(errors) if errors else None
    result = {}
    for window, (low, high) in WINDOWS.items():
        keep = [i for i in valid if low < h[i] <= high]
        row = dict(uid=metadata['uid'], condition=tuple(metadata['condition']), support=len(keep),
                   mape_support=0, distinct_h=len({int(h[i]) for i in keep}), full_support=len(valid),
                   **{risk: None for risk in RISKS})
        if keep:
            n = len(keep)
            mse = math.fsum(errors[i] ** 2 for i in keep) / n
            positive = [i for i in keep if truth[i] > 0]
            row.update(mae=math.fsum(abs(errors[i]) for i in keep) / n, mse=mse, rmse=math.sqrt(mse),
                       bias=math.fsum(errors[i] for i in keep) / n,
                       mape=100 * math.fsum(abs(errors[i]) / float(truth[i]) for i in positive) / len(positive) if positive else None,
                       mape_support=len(positive), level_mse=full_bias ** 2,
                       residual_mse=math.fsum((errors[i] - full_bias) ** 2 for i in keep) / n,
                       cross_mse=2 * full_bias * math.fsum(errors[i] - full_bias for i in keep) / n,
                       negative_prediction_fraction=sum(float(prediction[i]) < 0 for i in keep) / n)
            require(math.isclose(mse, row['level_mse'] + row['residual_mse'] + row['cross_mse'],
                                 rel_tol=1e-9, abs_tol=1e-10), 'INDEPENDENT_MSE_DECOMPOSITION_FAILED')
        result[window] = row
    return result


def independent_aggregate(records, aliases):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row['condition'])].append(row)

    def within(rows):
        out = dict(registered_cells=len(rows), supported_cells=sum(r['support'] > 0 for r in rows),
                   observation_points=sum(r['support'] for r in rows), positive_target_points=sum(r['mape_support'] for r in rows))
        for risk in RISKS:
            values = [r[risk] for r in rows if r[risk] is not None]
            out[risk] = math.fsum(values) / len(values) if values else None
        return out

    by = {aliases[condition]: within(rows) for condition, rows in sorted(groups.items())}
    overall = dict(registered_cells=len(records), supported_cells=sum(r['support'] > 0 for r in records),
                   registered_conditions=len(groups), supported_conditions=sum(x['supported_cells'] > 0 for x in by.values()),
                   observation_points=sum(r['support'] for r in records), positive_target_points=sum(r['mape_support'] for r in records))
    counts = {}
    for risk in RISKS:
        values = [r[risk] for r in by.values() if r[risk] is not None]
        overall[risk] = math.fsum(values) / len(values) if values else None
        counts[risk] = len(values)
    return dict(overall=overall, by_anonymous_condition=by, metric_supported_conditions=counts,
                weighting='mean_within_cell_then_equal_cells_within_condition_then_equal_supported_conditions',
                rmse_definition='mean_cell_RMSE_through_same_condition_weights_not_sqrt_macro_MSE',
                decomposition='full_cell_bias_reused_in_windows_MSE_equals_level_plus_residual_plus_cross',
                no_label_cells_retained=True, estimand='provided_discrete_diagnostic_points_not_uniform_daily_truth')


def independent_seed_mean(seeds):
    out = {w: [] for w in WINDOWS}
    for window in WINDOWS:
        maps = [{r['uid']: r for r in seed[window]} for seed in seeds]
        require(all(len(m) == len(seed[window]) for m, seed in zip(maps, seeds)), 'INDEPENDENT_DUPLICATE_SEED_CELL')
        require(all(set(m) == set(maps[0]) for m in maps), 'INDEPENDENT_SEED_COHORT')
        for first in seeds[0][window]:
            rows = [m[first['uid']] for m in maps]
            require(all(all(row[k] == first[k] for k in ('condition', 'support', 'mape_support', 'distinct_h', 'full_support')) for row in rows),
                    'INDEPENDENT_SEED_SUPPORT_DRIFT')
            row = dict(first)
            for risk in RISKS:
                values = [r[risk] for r in rows]
                require(all(v is None for v in values) or all(v is not None for v in values), 'INDEPENDENT_SEED_AVAILABILITY')
                row[risk] = None if values[0] is None else math.fsum(values) / len(values)
            out[window].append(row)
    return out


def independent_records(arrays, metadata, names):
    n = len(metadata)
    require(arrays['indices'].ndim == 2 and arrays['indices'].shape[0] == n
            and arrays['target_ratio'].shape == arrays['indices'].shape == arrays['mask'].shape
            and arrays['mask'].dtype == bool and arrays['row_lengths'].shape == (n,), 'INDEPENDENT_SAVED_PACK_SHAPE')
    result = {}
    for name in names:
        prediction = arrays['prediction_' + name]
        require(prediction.shape == arrays['indices'].shape, 'INDEPENDENT_SAVED_PREDICTION_SHAPE')
        by_role = {role: {w: [] for w in WINDOWS} for role in ('train', 'val')}
        for i, meta in enumerate(metadata):
            length = int(arrays['row_lengths'][i])
            require(0 <= length <= arrays['indices'].shape[1] and meta['role'] in by_role, 'INDEPENDENT_SAVED_ROLE_OR_LENGTH')
            require(not arrays['mask'][i, length:].any(), 'INDEPENDENT_PADDING_SUPPORT_DRIFT')
            rows = independent_cell(meta, arrays['indices'][i, :length], arrays['target_ratio'][i, :length],
                                    arrays['mask'][i, :length], prediction[i, :length])
            for w in WINDOWS:
                by_role[meta['role']][w].append(rows[w])
        result[name] = by_role
    for family in ('ET', 'MLP'):
        result[family] = {role: independent_seed_mean([result[f'{family}__seed{seed}'][role] for seed in (42, 3407)])
                          for role in ('train', 'val')}
    return result


def independent_comparisons(records, aliases):
    """Separate pair formulas, using independently aggregated arm risks."""
    output = {}
    for role in ('train', 'val'):
        output[role] = {}
        for new_name, old_name in PAIRS:
            windows = {}
            for window in WINDOWS:
                left, right = records[new_name][role][window], records[old_name][role][window]
                new_map, old_map = {r['uid']: r for r in left}, {r['uid']: r for r in right}
                require(len(new_map) == len(left) and len(old_map) == len(right)
                        and set(new_map) == set(old_map), 'INDEPENDENT_PAIRED_COHORT')
                grouped = {}
                improved = worsened = unchanged = points = 0
                for uid, row in new_map.items():
                    ref = old_map[uid]
                    require(all(row[k] == ref[k] for k in ('condition', 'support', 'mape_support', 'distinct_h', 'full_support')),
                            'INDEPENDENT_PAIRED_SUPPORT')
                    if not row['support']:
                        continue
                    condition = tuple(row['condition'])
                    grouped.setdefault(condition, []).append(ref['mae'] - row['mae'])
                    improved += row['mae'] < ref['mae']
                    worsened += row['mae'] > ref['mae']
                    unchanged += row['mae'] == ref['mae']
                    points += row['support']
                new_risk = independent_aggregate(left, aliases)['overall']['mae']
                old_risk = independent_aggregate(right, aliases)['overall']['mae']
                gain = None if old_risk is None else old_risk - new_risk
                count = improved + worsened + unchanged
                windows[window] = dict(paired_registered_cells=len(left), paired_supported_cells=count,
                    paired_conditions=len(grouped), observation_points=points, absolute_mae_gain=gain,
                    relative_mae_gain_percent=None if old_risk in (None, 0) else 100 * gain / old_risk,
                    improved_cells=improved, worsened_cells=worsened, unchanged_cells=unchanged,
                    improved_cell_fraction=improved / count if count else None,
                    by_anonymous_condition={aliases[c]: dict(paired_cells=len(values), mean_mae_gain=math.fsum(values)/len(values))
                                            for c, values in sorted(grouped.items())},
                    no_confidence_interval_or_promotion_gate=True)
            output[role][f'{new_name}_VS_{old_name}'] = windows
    return output


def compare_trees(actual, independent, *, atol=1e-10, rtol=1e-9):
    state = dict(compared_values=0, failed_comparisons=0, max_absolute_difference=0., failures=[])

    def visit(a, b, path):
        state['compared_values'] += 1
        ok = True
        if isinstance(a, dict) and isinstance(b, dict):
            ok = set(a) == set(b)
            if ok:
                for key in a:
                    visit(a[key], b[key], path + '/' + str(key))
                return
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            ok = len(a) == len(b)
            if ok:
                for i, (aa, bb) in enumerate(zip(a, b)):
                    visit(aa, bb, path + '/' + str(i))
                return
        elif isinstance(a, (int, float, np.number)) and not isinstance(a, (bool, np.bool_)) and isinstance(b, (int, float, np.number)) and not isinstance(b, (bool, np.bool_)):
            delta = abs(float(a) - float(b))
            state['max_absolute_difference'] = max(state['max_absolute_difference'], delta)
            ok = math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol)
        else:
            ok = a == b
        if not ok:
            state['failed_comparisons'] += 1
            state['failures'].append(dict(location=path))

    visit(actual, independent, '')
    state.update(status='PASS' if not state['failed_comparisons'] else 'FAIL', atol=atol, rtol=rtol)
    return state


def verify_saved_arrays(scoring_dir, public_root, *, write_report=True):
    """No model call; reads only the scorer's already saved predictions/labels."""
    scoring_dir, public_root = Path(scoring_dir), Path(public_root)
    metadata = runner.read(scoring_dir / 'CELL_METADATA.json')
    with np.load(scoring_dir / 'SCORED_ARRAYS.npz', allow_pickle=False) as pack:
        arrays = {key: pack[key].copy() for key in pack.files}
    production = runner.read(scoring_dir / 'ALL_CELL_METRICS.json')
    names = [u['unit_id'] for u in runner.units()]
    require(set(arrays) == {'indices', 'target_ratio', 'mask', 'row_lengths'} | {'prediction_' + name for name in names},
            'INDEPENDENT_SAVED_EXACT_KEYS')
    independent = independent_records(arrays, metadata, names)
    aliases = {tuple(m['condition']): m['canonical_condition_alias'] for m in metadata}
    stored = runner.read(public_root / 'RESULTS.json')
    public_independent = group_records(independent, aliases, independent_aggregate)
    comparisons = independent_comparisons(independent, aliases)
    checks = dict(cell_records=compare_trees(production, independent),
                  public_risks=compare_trees(stored['roles'], public_independent),
                  public_pairs=compare_trees(stored['comparisons'], comparisons))
    output = dict(status='PASS' if all(c['status'] == 'PASS' for c in checks.values()) else 'FAIL',
                  implementation='independent_python_math_fsum_saved_array_formulas_no_metric_cell_helpers',
                  checks=checks, compared_values=sum(c['compared_values'] for c in checks.values()),
                  failed_comparisons=sum(c['failed_comparisons'] for c in checks.values()),
                  source_arrays_sha256=runner.sha(scoring_dir / 'SCORED_ARRAYS.npz'),
                  private_metadata_sha256=runner.sha(scoring_dir / 'CELL_METADATA.json'),
                  no_model_forward_or_fit=True, regenerated_original_capacity_labels=False,
                  decomposition='each_full_cell_bias_reused_in_its_windows_with_cross_term',
                  rmse='mean_seed_cell_rmse_then_cell_within_condition_then_condition_mean',
                  unsupported_cells_retained=True)
    if write_report:
        runner.write(public_root / 'RECOMPUTATION.json', output)
    require(output['status'] == 'PASS', 'INDEPENDENT_SAVED_ARRAY_RECOMPUTATION_FAILED')
    return output


def score_all(expected_lock_sha, barrier_published_sha, private_root=runner.PRIVATE, public_root=runner.PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    lock, private, source, prefixes, _, receipts, barrier = checked_barrier(expected_lock_sha, private_root, public_root)
    publication = verify_publication(barrier_published_sha, public_root)
    require(all(lock['code_sha256'].get(name) == digest for name, digest in identity().items()),
            'SCORER_AND_TEST_MUST_BE_BOUND_IN_PUBLISHED_EXECUTION_LOCK')
    scoring = private_root / 'scoring'
    scoring.mkdir(exist_ok=False)
    runner.write(scoring / 'SCORING_CLAIM.json', dict(status='ONCE_NO_RETRY', expected_lock_sha256=expected_lock_sha,
                  prediction_barrier_sha256=runner.sha(public_root / 'PREDICTION_COMPLETION.json'),
                  publication=publication, fits=0, optimizer_updates=0))
    try:
        aliases = canonical_aliases(prefixes, private)
        train = [p for p in prefixes if p.role == 'train']
        val = [p for p in prefixes if p.role == 'val']
        # All final predictions and their publication are checked before these target APIs.
        targets = data.load_train_targets(source, train)
        targets.update(data.load_validation_targets(source, val, purpose='frozen_source_validation_reporting'))
        require(set(targets) == {p.uid for p in prefixes}, 'FINAL_TARGET_COHORT_CHANGED')
        records, grids = {}, {}
        for unit in runner.units():
            name = unit['unit_id']
            values = load_grid(private_root / name / 'prefix_grid_predictions.npz', prefixes)
            grids[name] = values
            records[name] = {}
            for role, subset in (('train', train), ('val', val)):
                lookup = {p.uid: values[i] for i, p in enumerate(prefixes) if p.role == role}
                records[name][role] = metrics.score_grids(subset, {p.uid: targets[p.uid] for p in subset}, lookup)
        for family in ('ET', 'MLP'):
            records[family] = {role: metrics.mean_seed_risks([records[f'{family}__seed{seed}'][role] for seed in (42, 3407)])
                               for role in ('train', 'val')}
        arrays = saved_arrays(prefixes, targets, grids)
        metadata = [dict(uid=p.uid, role=p.role, condition=p.condition, canonical_condition_alias=aliases[tuple(p.condition)]) for p in prefixes]
        np.savez_compressed(scoring / 'SCORED_ARRAYS.npz', **arrays)
        runner.write(scoring / 'CELL_METADATA.json', metadata)
        runner.write(scoring / 'ALL_CELL_METRICS.json', records)
        runner.write(scoring / 'TARGET_ACCESS_LOG.json', source.access_log)
        roles = group_records(records, aliases, metrics.aggregate_condition_equal)
        result = dict(status='PENDING_INDEPENDENT_RECOMPUTATION_NOT_COMPLETE',
                      scope=runner.SCOPE, lock_sha256=expected_lock_sha, scorer_identity=identity(),
                      prediction_barrier_sha256=runner.sha(public_root / 'PREDICTION_COMPLETION.json'),
                      publication=publication, roles=roles, comparisons=all_comparisons(records, aliases),
                      model_families=['HOLD', 'LINEAR', 'SQRT', 'POWER', 'POOLED_TREND', 'BLOCK_GP', 'ET', 'MLP'],
                      raw_execution_units=10, seed_risk_means=['ET', 'MLP'], no_prediction_ensemble=True,
                      execution_budget=lock['budget'], unit_consumption={k: v['consumption'] for k, v in receipts.items()},
                      source_qualification_support=dict(registered=259, short_fixed_prefix_retained=25,
                           sealed_test_not_decoded=46, pending_not_provided=27, eligible_train_prefixes=120,
                           eligible_validation_prefixes=41, unsupported_eligible_prefixes_retained=3),
                      final_scoring_fits=0, final_scoring_optimizer_updates=0, new_model_forward_calls=0,
                      no_confidence_interval_or_promotion_gate=True,
                      validation_labels_already_used_for_checkpoint_selection=True,
                      barrier_is_not_label_blinding=True, source_is_in_sample_not_oof=True,
                      target='provided_third_C5_discharge_capacity_ratio_not_independently_certified_intrinsic_SOH',
                      unsupported_output_tail_has_no_validity_claim=True)
        runner.write(public_root / 'RESULTS.json', result)
        verification = verify_saved_arrays(scoring, public_root)
        result['status'] = 'COMPLETE_FIXED_BASELINES_SOURCE_AND_DEVELOPMENT_RISKS_STOP'
        runner.write(public_root / 'RESULTS.json', result)
        note = ('# 日历提供容量强基线结果\n\n'
                '全部固定预测发布后完成统一评分与保存数组独立公式复核。训练集为拟合内风险；val用于神经checkpoint选择，属于开发风险。'
                '两seed先平均同电池风险，未平均预测；无CI、晋级门或新机制主张。\n\n'
                '各臂、各种子、固定窗口和条件的完整指标见RESULTS.json；未监督前缀、short-prefix、sealed及pending保留原资格状态。'
                '20年网格未评分尾部不构成外推验证。\n')
        (public_root / 'RESULTS_REPORT.md').write_text(note, encoding='utf-8', newline='\n')
        private_outputs = {p.name: runner.sha(p) for p in scoring.iterdir() if p.is_file()}
        done = dict(status='COMPLETE_FIXED_BASELINES_SOURCE_AND_DEVELOPMENT_RISKS_STOP',
                    lock_sha256=expected_lock_sha, private_outputs_sha256=private_outputs,
                    public_outputs_sha256={name: runner.sha(public_root / name) for name in ('RESULTS.json', 'RECOMPUTATION.json', 'RESULTS_REPORT.md')},
                    independent_recomputation_status=verification['status'], fit_calls=0, optimizer_updates=0,
                    prediction_calls=0, sealed_test_accesses=0, automatic_retries=0)
        runner.write(scoring / 'DONE.json', done)
        runner.write(public_root / 'SCORING_DONE.json', dict(done, private_done_sha256=runner.sha(scoring / 'DONE.json')))
        return done
    except BaseException as error:
        runner.write(scoring / 'FAILURE.json', dict(status='FAILED_NO_RETRY', error_type=type(error).__name__, message=str(error)))
        runner.write(public_root / 'SCORING_DONE.json', dict(status='FAILED_NO_RETRY', error_type=type(error).__name__,
                     fit_calls=0, optimizer_updates=0, prediction_calls=0, automatic_retries=0))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['score-all'])
    parser.add_argument('--expected-lock-sha', required=True)
    parser.add_argument('--barrier-published-sha', required=True)
    args = parser.parse_args()
    print(json.dumps(runner.clean(score_all(args.expected_lock_sha, args.barrier_published_sha)),
                     ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
