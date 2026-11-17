"""Bounded source-only P0 execution for the registered record100 study."""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from . import common as c
from . import io, views


def units():
    return c.units()


def _summary(values):
    value = np.asarray(values, dtype=np.float64)
    value = value[np.isfinite(value)]
    return None if not len(value) else dict(count=len(value), minimum=float(value.min()),
        q25=float(np.quantile(value, .25)), median=float(np.median(value)),
        q75=float(np.quantile(value, .75)), maximum=float(value.max()))


def _qualifies(view):
    reference = bool(view['reference']['valid'].any())
    supported_records = int(view['bin_valid'][20:].any((1, 2)).sum())
    return reference and supported_records >= 10


def _role_summary(names, constructed):
    chosen = [constructed[name] for name in names]
    return dict(cells=len(names), qualifying_cells=sum(_qualifies(view) for view in chosen),
        qualifying_fraction=sum(_qualifies(view) for view in chosen) / len(names),
        reference_valid_cells=sum(bool(view['reference']['valid'].any()) for view in chosen),
        valid_reference_phases=sum(int(view['reference']['valid'].sum()) for view in chosen),
        phase_fallbacks=2 * len(names) - sum(int(view['reference']['valid'].sum()) for view in chosen),
        later_record_support=_summary([view['bin_valid'][20:].any((1, 2)).sum() for view in chosen]),
        reference_window_bins=_summary([view['reference']['window'][phase].sum()
            for view in chosen for phase in range(2) if view['reference']['valid'][phase]]),
        q_star_Ah=_summary([view['reference']['q_star'][phase]
            for view in chosen for phase in range(2) if view['reference']['valid'][phase]]),
        I_ref_A=_summary([view['reference']['I_ref'][phase]
            for view in chosen for phase in range(2) if view['reference']['valid'][phase]]),
        record_phase_reasons=dict(Counter(str(reason) for view in chosen for reason in view['record_reasons'].flat)),
        reference_phase_reasons=dict(Counter(str(reason) for view in chosen for reason in view['reference']['reasons'])))


def p0():
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        raise RuntimeError('P0_MUST_NOT_REWRITE_FROZEN_FORMAL_SPECIFICATION')
    began = time.perf_counter()
    registered = c.bindings()
    lock_path = c.REPORT / 'P0_INPUT_LOCK.json'
    lock = dict(stage='P0_SOURCE_OBSERVABLE_SUPPORT', input_coordinate='provided_record100',
        base_commit=c.BASE_COMMIT, branch=c.BRANCH, physical_config=views.CONFIG,
        physical_coverage_minimum_fraction=.5, minimum_supported_later_records=10,
        source_only_scalers=True, primary_arm='R_D', new_training_units=72,
        max_new_successful_updates=288000, target_SOH_label_array_decodes=0,
        views_code_sha256=c.sha(Path(views.__file__)),
        source_split_sha256={fold: row['split_sha256'] for fold, row in registered['folds'].items()},
        physical_binding_sha256=registered['physical_binding_sha256'],
        signal_manifest_sha256=registered['signal_manifest_sha256'])
    if lock_path.exists():
        assert c.read(lock_path) == lock, 'P0_IDENTITY_CHANGED_REQUIRE_RECORDED_REVISION'
    else:
        c.write(lock_path, lock)
    c.write(c.CONFIG / 'SPEC.json', dict(lock, seeds=c.SEEDS, arms=c.ARMS, outer_folds=c.FOLDS,
        domain_counts=c.DOMAIN_COUNTS, units=units(), query_records=c.QUERY,
        deployment_inputs=['VIQ', 'point_mask'], diagnostic_weight=.05,
        diagnostic_loss='Huber_delta1_bin_phase_lag_anchor_cell',
        optimization=dict(optimizer='AdamW', learning_rate=.0003, weight_decay=.01,
            betas=[.9,.999], eps=1e-8, precision='FP32', effective_batch=32, microbatch=8,
            maximum_successful_updates=4000, validation_every=100, patience=10,
            patience_reset_at=1500, earliest_stop=2500, update0_eligible=False),
        status='P0_IN_PROGRESS'))
    source_union = set.union(*(set(row['source_train_ids'] + row['source_validation_ids'])
                              for row in registered['folds'].values()))
    assert source_union == set(registered['cells'])
    constructed, cache_rows = {}, {}
    for index, name in enumerate(sorted(source_union)):
        value, created = io.load_observable(name, registered)
        constructed[name] = value
        cache_rows[name] = dict(path=str(io.observable_path(name)), sha256=c.sha(io.observable_path(name)))
        if (index + 1) % 24 == 0:
            c.write(c.REPORT / 'P0_PROGRESS.json', dict(completed=index + 1, total=len(source_union),
                elapsed_seconds=time.perf_counter() - began, training_updates=0,
                target_SOH_label_array_decodes=0))
            print(f'P0 observable cells {index + 1}/{len(source_union)}', flush=True)
    c.write(c.PRIVATE / 'OBSERVABLE_CACHE_BINDINGS.json', cache_rows)
    folds = {}
    for fold in c.FOLDS:
        row = registered['folds'][fold]
        train_names = row['source_train_ids']
        train_views = [constructed[name] for name in train_names]
        diagnostics = [views.diagnostic_targets(view) for view in train_views]
        targets = np.stack([item[0] for item in diagnostics])
        masks = np.stack([item[1] for item in diagnostics])
        diagnostic_scaler = views.fit_diagnostic_scaler(targets, masks)
        if any(view['bin_valid'].any() for view in train_views):
            physical_scaler = views.fit_physical_scaler(train_views)
        else:
            physical_scaler = None
        c.write(c.PRIVATE / 'scalers' / fold / 'physical_scaler.json', physical_scaler)
        c.write(c.PRIVATE / 'scalers' / fold / 'diagnostic_scaler.json', diagnostic_scaler)
        train = _role_summary(train_names, constructed)
        val = _role_summary(row['source_validation_ids'], constructed)
        active = int(np.asarray(diagnostic_scaler['active']).sum())
        folds[fold] = dict(source_train=train, source_validation=val,
            active_diagnostic_outputs=active,
            active_nonzero_diagnostic_targets=diagnostic_scaler['has_nonzero_active_target'],
            physical_scaler=physical_scaler,
            physical_coverage_pass=train['qualifying_fraction'] >= .5,
            diagnostic_support_pass=active > 0 and diagnostic_scaler['has_nonzero_active_target'])
        print(f'P0 {fold}: qualifying {train["qualifying_cells"]}/{train["cells"]}; active outputs {active}', flush=True)
    failure_codes = []
    if not all(row['physical_coverage_pass'] for row in folds.values()):
        failure_codes.append('INSUFFICIENT_SOURCE_PHYSICAL_COVERAGE')
    if not all(row['diagnostic_support_pass'] for row in folds.values()):
        failure_codes.append('INSUFFICIENT_DIAGNOSTIC_SUPPORT')
    result = dict(status=failure_codes[0] if failure_codes else 'P0_SOURCE_SUPPORT_PASS',
        failure_codes=failure_codes, folds=folds,
        per_domain={domain: _role_summary([name for name, entry in registered['cells'].items()
                     if entry['domain'] == domain], constructed) for domain in c.DOMAIN_COUNTS},
        unique_observable_cells=len(constructed),
        source_contexts_overlap=True, source_union_is_full_fixed_cohort=True,
        source_role_use='Each cell is a source in at least one registered fold; per-fold scalers use only its source-train IDs.',
        target_SOH_label_array_decodes=0, raw_PKL_decodes=0,
        successful_optimizer_updates=0, formal_trainings_completed=0,
        formal_trainings_not_started=72, elapsed_seconds=time.perf_counter() - began,
        p0_input_lock_sha256=c.sha(lock_path), views_code_sha256=c.sha(Path(views.__file__)))
    c.write(c.REPORT / 'P0_SOURCE_SUPPORT.json', result)
    spec = c.read(c.CONFIG / 'SPEC.json')
    spec['status'] = result['status']
    c.write(c.CONFIG / 'SPEC.json', spec)
    print(result['status'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('p0', 'source', 'seal', 'evaluate', 'all'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    options = parser.parse_args()
    if options.stage == 'p0':
        p0()
        return
    if options.stage == 'all' and not (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        from .prepare import freeze
        freeze()
    c.verify_lock()
    if options.stage in ('source', 'all'):
        source_worker(options.device, options.shard_index, options.shard_count)
    if options.stage in ('seal', 'all'):
        seal_source()
    if options.stage in ('evaluate', 'all'):
        evaluate_all(options.device)


def source_worker(device, shard_index=0, shard_count=1):
    from .train import fit
    if not 0 <= shard_index < shard_count:
        raise ValueError('VALID_FIXED_EXECUTION_SHARD_REQUIRED')
    registered = c.read(c.CONFIG / 'UNITS.json')
    worker_units = registered[shard_index::shard_count]
    for unit in worker_units:
        print('SOURCE_UNIT_BEGIN', unit['name'], flush=True)
        fit(unit, device=device)
        completed = [row for row in registered if (c.PUBLIC / 'fits' / (row['name'] + '.json')).exists()]
        total_updates = sum(c.read(c.PUBLIC / 'fits' / (row['name'] + '.json'))['successful_updates']
                            for row in completed)
        assert total_updates <= 288000
        c.write(c.PUBLIC / 'RUN_STATUS.json', dict(status='SOURCE_TRAINING',
            completed_units=len(completed), total_units=72,
            completed_unit_successful_updates=total_updates,
            target_SOH_label_array_decodes=0))
        print('SOURCE_UNIT_COMPLETE', unit['name'], len(completed), '/72', flush=True)


def seal_source():
    registered = c.read(c.CONFIG / 'UNITS.json')
    receipts = {}
    total_updates = 0
    for unit in registered:
        path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
        receipt = c.read(path)
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
        assert receipt['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
        assert c.sha(c.PRIVATE / 'fits' / unit['name'] / 'selected.pt') == receipt['selected_checkpoint_sha256']
        assert 2500 <= receipt['successful_updates'] <= 4000
        receipts[unit['name']] = c.sha(path)
        total_updates += receipt['successful_updates']
    assert len(receipts) == 72 and total_updates <= 288000
    seal = dict(status='ALL_72_SOURCE_SELECTIONS_SEALED',
        lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
        fit_receipt_sha256=receipts, successful_updates=total_updates,
        target_SOH_label_array_decodes_before_seal=0)
    c.write(c.REPORT / 'SOURCE_SELECTIONS_SEALED.json', seal)
    c.verify_source_seal()
    print('ALL_72_SOURCE_SELECTIONS_SEALED', flush=True)


def evaluate_all(device='cuda'):
    from . import evaluate
    c.verify_source_seal()
    for unit in c.read(c.CONFIG / 'UNITS.json'):
        evaluate.evaluate_unit(unit, device=device, microbatch=8)
        print('TARGET_UNIT_EVALUATED', unit['name'], flush=True)
    evaluate.finalize()


if __name__ == '__main__':
    main()
