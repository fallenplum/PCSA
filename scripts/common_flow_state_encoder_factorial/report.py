"""State estimator by condition backbone under a common future Flow."""
import csv
from itertools import product
import numpy as np
from . import common as c

ARMS = ('OM16', 'PM16', 'OA16', 'PA16')
SEEDS = (3407, 2024)
GROUPS = {'MATCHED_TWO': SEEDS, 'SEED3407': (3407,), 'SEED2024': (2024,)}
WINDOWS = ('full', 'near', 'mid', 'far800', 'far1000', 'tail')
METRICS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
PRIMARY_COVERAGE = .975
BOOTSTRAP_SEED = 20261104
COMPARISONS = (
    ('D_M', 'OM16', 'PM16', True),
    ('D_A', 'OA16', 'PA16', True),
    ('BACKBONE_O', 'OM16', 'OA16', False),
    ('BACKBONE_P', 'PM16', 'PA16', False))


def csv_write(name, rows):
    assert rows, 'EMPTY_REQUIRED_REPORT_'+name
    path = c.PUBLIC/(name+'.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def relative_gain(control, candidate):
    return (control-candidate)/control if control not in (None, 0) and candidate is not None else None


class Tables:
    def __init__(self, units):
        self.units = {(u['arm'], u['seed'], u['fold']): u for u in units}
        assert len(self.units) == len(units) == 32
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
                assert len(table) == len(selected), 'DUPLICATE_CELL_IN_EVALUATION'
                runs.append(table)
            assert all(set(runs[0]) == set(run) for run in runs), 'SEED_SUPPORT_DIFFERENCE'
            result[fold] = {}
            for name in sorted(runs[0]):
                assert len({run[name]['points'] for run in runs}) == 1
                assert len({run[name]['domain'] for run in runs}) == 1
                result[fold][name] = dict(points=runs[0][name]['points'], domain=runs[0][name]['domain'],
                    **{key: mean([run[name][key] for run in runs]) for key in METRICS})
        return result


def paired_bootstrap(groups, coverage):
    """Fixed-domain paired resampling after seed risk averaging, never ensembling."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    points, samples = [], []
    for fold in c.FOLDS:
        values = np.asarray(groups[fold], np.float64)
        if not len(values):
            return dict(status='INSUFFICIENT_SUPPORT', coverage=coverage)
        assert np.isfinite(values).all()
        points.append(float(values.mean()))
        samples.append(values[rng.integers(len(values), size=(10000, len(values)))].mean(1))
    distribution = np.mean(samples, axis=0)
    alpha = (1-coverage)/2
    return dict(status='COMPLETE', estimate=float(np.mean(points)),
        lower=float(np.quantile(distribution, alpha)), upper=float(np.quantile(distribution, 1-alpha)),
        coverage=coverage, replicates=10000, bootstrap_seed=BOOTSTRAP_SEED,
        sampling_unit='paired_provided_battery_within_fixed_domain;seed_risks_averaged_first',
        historical_development_exposure_retained=True, includes_training_randomness_uncertainty=False)


def assert_matched(a, b):
    for fold in c.FOLDS:
        assert set(a[fold]) == set(b[fold]), 'METHOD_SUPPORT_DIFFERENCE'
        for name in a[fold]:
            assert (a[fold][name]['points'], a[fold][name]['domain']) == (b[fold][name]['points'], b[fold][name]['domain'])


def differences(table, candidate, control, seeds, window='full', role='target'):
    a, b = table.cells(candidate, seeds, role, window), table.cells(control, seeds, role, window)
    assert_matched(a, b)
    rows = []
    for fold in c.FOLDS:
        names = sorted(a[fold])
        row = dict(fold=fold, cells=len(names), points=sum(a[fold][name]['points'] for name in names))
        for key in METRICS:
            row['candidate_'+key] = mean([a[fold][name][key] for name in names])
            row['control_'+key] = mean([b[fold][name][key] for name in names])
        for key in ('MAPE', 'MAE', 'RMSE'):
            row[key+'_gain'] = mean([b[fold][name][key]-a[fold][name][key] for name in names])
            row[key+'_improved_cells'] = sum(b[fold][name][key] > a[fold][name][key] for name in names)
            row[key+'_tied_cells'] = sum(b[fold][name][key] == a[fold][name][key] for name in names)
            row[key+'_improved_proportion'] = row[key+'_improved_cells']/len(names) if names else None
        row['relative_MAPE_gain'] = relative_gain(row['control_MAPE'], row['candidate_MAPE'])
        rows.append(row)
    return rows


def joint_windows(table, candidate, control, seeds):
    sn, sf = table.cells(candidate, seeds, window='near'), table.cells(candidate, seeds, window='far1000')
    un, uf = table.cells(control, seeds, window='near'), table.cells(control, seeds, window='far1000')
    assert_matched(sn, un)
    assert_matched(sf, uf)
    rows = []
    for fold in c.FOLDS:
        names = sorted(set(sn[fold]) & set(sf[fold]))
        dn = np.asarray([un[fold][name]['MAE']-sn[fold][name]['MAE'] for name in names])
        df = np.asarray([uf[fold][name]['MAE']-sf[fold][name]['MAE'] for name in names])
        row = dict(fold=fold, cells=len(names), both_improved=int(((dn > 0) & (df > 0)).sum()),
            both_worse=int(((dn < 0) & (df < 0)).sum()),
            near_good_far_bad=int(((dn > 0) & (df < 0)).sum()),
            near_bad_far_good=int(((dn < 0) & (df > 0)).sum()),
            includes_tie=int(((dn == 0) | (df == 0)).sum()),
            near_MAE_gain=float(dn.mean()) if len(dn) else None,
            far_MAE_gain=float(df.mean()) if len(df) else None)
        for label, a, b in (('near', sn, un), ('far1000', sf, uf)):
            row[label+'_points'] = sum(a[fold][name]['points'] for name in names)
            for metric in ('MAPE', 'MAE', 'RMSE'):
                ca = mean([a[fold][name][metric] for name in names])
                co = mean([b[fold][name][metric] for name in names])
                row[label+'_candidate_'+metric] = ca
                row[label+'_control_'+metric] = co
                row[label+'_'+metric+'_absolute_increase'] = ca-co if ca is not None else None
                gain = relative_gain(co, ca)
                row[label+'_'+metric+'_relative_degradation'] = -gain if gain is not None else None
                row[label+'_'+metric+'_over5pct_warning'] = bool(ca is not None and ca > 1.05*co)
        assert sum(row[key] for key in ('both_improved', 'both_worse', 'near_good_far_bad', 'near_bad_far_good', 'includes_tie')) == len(names)
        rows.append(row)
    return rows


def interval_direction(value):
    if value['status'] != 'COMPLETE':
        return 'INSUFFICIENT_SUPPORT'
    if value['lower'] > 0:
        return 'POSITIVE_CONDITIONAL_INTERVAL'
    if value['upper'] < 0:
        return 'NEGATIVE_CONDITIONAL_INTERVAL'
    return 'INTERVAL_INCLUDES_ZERO_NOT_EQUIVALENCE'


def summary(label, candidate, control, primary_comparison, primary, per_seed, table, intervals):
    risk = lambda arm, role: next(row for row in primary
        if row['group'] == 'MATCHED_TWO' and row['arm'] == arm and row['role'] == role)
    a, b = risk(candidate, 'target'), risk(control, 'target')
    directions = {}
    for role, public_role in (('source', 'source'), ('target', 'heldout')):
        directions[public_role] = []
        for seed in SEEDS:
            select = lambda arm: next(row for row in per_seed if row['arm'] == arm
                and row['seed'] == seed and row['role'] == role and row['window'] == 'full')
            x, y = select(candidate), select(control)
            directions[public_role].append(dict(seed=seed, MAPE_gain=y['MAPE']-x['MAPE'], MAE_gain=y['MAE']-x['MAE']))
    domains = differences(table, candidate, control, SEEDS)
    joint = joint_windows(table, candidate, control, SEEDS)
    standards = dict(relative_MAPE_gain_at_least2pct=relative_gain(b['MAPE'], a['MAPE']) >= .02,
        native_MAE_gain_at_least0005=b['MAE']-a['MAE'] >= .0005,
        two_seed_macro_MAPE_MAE_gains_positive=all(row['MAPE_gain'] > 0 and row['MAE_gain'] > 0 for row in directions['heldout']),
        at_least_three_of_four_domains_MAPE_gain_positive=sum(row['MAPE_gain'] > 0 for row in domains) >= 3)
    return dict(comparison=label, candidate=candidate, control=control,
        primary_MAPE_family_member=primary_comparison,
        MAPE_interval_direction=interval_direction(intervals['MAPE']),
        MAE_interval_direction=interval_direction(intervals['MAE']),
        MAPE_gain=b['MAPE']-a['MAPE'], MAE_gain=b['MAE']-a['MAE'],
        relative_MAPE_gain=relative_gain(b['MAPE'], a['MAPE']),
        resource_standards=standards, resource_standards_met=all(standards.values()),
        per_domain_window_limits_separate_not_total_STOP=True,
        window_over5pct_warning_present=any(row[window+'_MAE_over5pct_warning']
            for row in joint for window in ('near', 'far1000')),
        registered_window_warning_metric='native_MAE',
        two_target_seed_directions_MAPE_MAE_positive=all(row['MAPE_gain'] > 0 and row['MAE_gain'] > 0 for row in directions['heldout']),
        seed_directions=directions, per_domain=domains, same_cell_window_risks=joint,
        source_interval_not_reported_due_to_repeated_ID_contexts=True,
        intervals=intervals, non_detection_is_not_equivalence=True,
        mechanism_or_unique_physical_information_causality_not_proven=True)


def aggregate_cost(unit, receipt):
    """Retain component accounting from committed steps; never infer unique labels."""
    groups = {}
    steps = sorted((c.PRIVATE/'fits'/unit['name']/'steps').glob('*.json'))
    assert len(steps) == receipt['attempts']
    for path in steps:
        row = c.read(path)
        for phase, cutoff, future, anchor in (
            ('main', 100, row['query_denominator'], row['anchor_denominator']),
            ('auxiliary', row['auxiliary_cutoff'], row.get('auxiliary_query_denominator', 0), row.get('auxiliary_anchor_denominator', 0))):
            if phase == 'auxiliary':
                assert unit['arm'] in ('PM16', 'OA16', 'PA16') and cutoff in (40, 60, 80)
            key = (phase, cutoff)
            g = groups.setdefault(key, dict(phase=phase, cutoff=cutoff, attempts=0,
                successful_updates=0, sample_presentations=0, forward_microbatches=0,
                future_query_label_visits=0, anchor_label_visits=0))
            g['attempts'] += 1
            g['successful_updates'] += int(row['gradient_finite'])
            g['sample_presentations'] += row['samples']
            g['forward_microbatches'] += row[phase+'_forward_microbatches']
            g['future_query_label_visits'] += future
            g['anchor_label_visits'] += anchor
    for phase, prefix in (('main', 'main'), ('auxiliary', 'auxiliary')):
        assert sum(row['future_query_label_visits'] for row in groups.values() if row['phase'] == phase) == receipt[prefix+'_future_label_presentations']
        assert sum(row['anchor_label_visits'] for row in groups.values() if row['phase'] == phase) == receipt[prefix+'_anchor_label_presentations']
        assert sum(row['forward_microbatches'] for row in groups.values() if row['phase'] == phase) == receipt['training_'+prefix+'_forward_microbatches']
    for cutoff, recorded in receipt['per_cutoff_supervision'].items():
        group = groups.get(('auxiliary', int(cutoff)), {})
        for actual_key, receipt_key in (('attempts', 'attempts'), ('sample_presentations', 'samples'),
            ('future_query_label_visits', 'future_label_visits'), ('anchor_label_visits', 'anchor_label_visits')):
            assert group.get(actual_key, 0) == recorded[receipt_key]
    return [dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'], **row)
        for row in groups.values()]


def historical_results():
    """Keep coordinate results and original three-seed, old-head models separate."""
    old = c.anchor_root()/'results/anchor_change_coordinates_v1'
    names = ('PRIMARY_RESULTS', 'PER_SEED', 'PER_DOMAIN', 'WINDOW_RESULTS',
        'NEAR_FAR_SAME_CELL', 'DOMAIN_REMOVAL_SENSITIVITY')
    identities = []
    primary = []
    for name in names:
        path = old/(name+'.csv')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        csv_write('HISTORICAL_COORDINATE_'+name, rows)
        identities.append(dict(source=name+'.csv', source_sha256=c.sha(path),
            copy='HISTORICAL_COORDINATE_'+name+'.csv', copied_aggregate_rows=len(rows)))
        if name == 'PRIMARY_RESULTS':
            primary = [row for row in rows if row['group'] == 'MATCHED_TWO']
    path = old/'HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        previous_three = list(csv.DictReader(stream))
    csv_write('HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS', previous_three)
    identities.append(dict(source=path.name, source_sha256=c.sha(path),
        copy='HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS.csv', copied_aggregate_rows=len(previous_three)))
    assert len(primary) == 8
    primary = [row for row in previous_three if row['group'] == 'ALL_THREE']
    assert len(primary) == 8
    c.write(c.PUBLIC/'HISTORICAL_RESULT_IDENTITY.json', dict(status='AGGREGATE_HISTORY_ONLY',
        new_core_seeds=list(SEEDS), historical_seeds=[42, 3407, 2024], identities=identities,
        history_not_mixed_into_core_comparisons=True, previous_hard_sharing_NO_GO_unchanged=True,
        old_P_MULTI_is_r64_old_readout_not_PM16=True))
    return primary


def generate(units=None):
    units = c.units() if units is None else units
    lock = c.verify_lock()
    assert lock['statistics']['bootstrap_seed'] == BOOTSTRAP_SEED
    assert lock['statistics']['primary_comparison_coverage'] == PRIMARY_COVERAGE
    assert lock['statistics']['replicates'] == 10000
    c.verify_source_seal()
    assert len(units) == 32 and sum(unit['action'] == 'new_train' for unit in units) == 24
    seal_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    receipts = {unit['name']: c.read(c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')) for unit in units}
    for unit in units:
        row = receipts[unit['name']]
        assert row['status'] == 'COMPLETE' and row['unit'] == unit
        assert row['source_selection_seal_sha256'] == seal_sha and row['new_optimizer_updates'] == 0
        assert not row['target_used_for_selection'] and row['source_analysis_forward_calls'] == 0
        assert row['validation_snapshot_model_forward_calls'] == 0
        for role in ('source', 'target'):
            assert c.sha(c.PRIVATE/'evaluations'/unit['name']/(role+'.npz')) == row['outputs'][role]['archive_sha256']
    table = Tables(units)
    ledger, costs, per_domain, source_details = [], [], [], []
    for unit in units:
        reused = unit['action'] == 'reuse'
        row = dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'],
            reused=reused, new_successful_updates=0,
            state_estimator='observer' if unit['arm'].startswith('O') else 'pooled_mapping',
            cross_record_backbone='Mamba2' if unit['arm'][1] == 'M' else 'AttentionBlock')
        initial = lock['initializations'][unit['arm']+'/'+str(unit['seed'])]
        row.update(parameters=initial['parameters'], active_parameters=initial['active_parameters'],
            initial_state_sha256=initial['initial_state_sha256'])
        if not reused:
            r = c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
            assert r['successful_updates'] <= 4000
            fields = ('attempts', 'amp_skips', 'selected_update', 'sample_presentations',
                'successful_sample_presentations', 'auxiliary_input_presentations', 'cap_reached',
                'patience_reached', 'training_seconds', 'validation_seconds', 'cuda_event_seconds',
                'cuda_event_scope', 'main_future_label_presentations', 'main_anchor_label_presentations',
                'auxiliary_future_label_presentations', 'auxiliary_anchor_label_presentations',
                'training_main_forward_microbatches', 'training_auxiliary_forward_microbatches', 'peak_gpu_allocated_bytes',
                'peak_gpu_reserved_bytes', 'auxiliary_future_supervision', 'auxiliary_anchor_supervision',
                'auxiliary_anchor_support_loaded', 'independent_second_forward',
                'parameter_difference_from_same_backbone_observer', 'scaler_sha256')
            row.update({key: r.get(key) for key in fields})
            row.update(new_successful_updates=r['successful_updates'], parameters=r['build']['parameters'],
                active_parameters=r['build'].get('active_parameters'), recovery_materializations=r['recovery']['materialized'])
            costs += aggregate_cost(unit, r)
        ledger.append(row)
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
        rows = [row for row in per_domain if (row['arm'], row['seed'], row['role'], row['window']) == (arm, seed, role, window)]
        assert len(rows) == 4
        per_seed.append(dict(arm=arm, seed=seed, role=role, window=window,
            supported_contexts=sum(row['MAPE'] is not None for row in rows),
            **{key: mean([row[key] for row in rows]) for key in METRICS}))
    primary, windows = [], []
    for group, seeds in GROUPS.items():
        for arm, role, window in product(ARMS, ('source', 'target'), WINDOWS):
            risks = [row for row in per_seed if row['arm'] == arm and row['seed'] in seeds and row['role'] == role and row['window'] == window]
            cells = table.cells(arm, seeds, role, window)
            row = dict(group=group, seeds='/'.join(map(str, seeds)), arm=arm, role=role, window=window,
                cell_appearances=sum(len(values) for values in cells.values()),
                supported_contexts=sum(bool(values) for values in cells.values()),
                **{key: mean([row[key] for row in risks]) for key in METRICS},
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
                use = [row for row in domains if row['fold'] != omitted]
                removals.append(dict(comparison=label, group=group, descriptively_omitted_domain=omitted,
                    MAPE_gain=mean([row['MAPE_gain'] for row in use]), MAE_gain=mean([row['MAE_gain'] for row in use])))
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
                        native_MAE_absolute_increase=row[window+'_MAE_absolute_increase'],
                        warning_scope='new_registered_per_domain_same_cell_window_not_old_macro_safety'))
        a, b = table.cells(candidate, SEEDS), table.cells(control, SEEDS)
        assert_matched(a, b)
        intervals[label] = {key: paired_bootstrap({fold: [b[fold][name][key]-a[fold][name][key]
            for name in sorted(a[fold])] for fold in c.FOLDS}, PRIMARY_COVERAGE if is_primary and key == 'MAPE' else .95)
            for key in ('MAPE', 'MAE', 'RMSE')}
    t = {arm: table.cells(arm, SEEDS) for arm in ARMS}
    for arm in ARMS:
        assert_matched(t['OM16'], t[arm])
    interaction = {key: paired_bootstrap({fold: [(t['PM16'][fold][name][key]-t['OM16'][fold][name][key])
        -(t['PA16'][fold][name][key]-t['OA16'][fold][name][key])
        for name in sorted(t['OM16'][fold])] for fold in c.FOLDS}, .95) for key in ('MAPE', 'MAE', 'RMSE')}
    summaries = {label: summary(label, candidate, control, is_primary, primary, per_seed, table, intervals[label])
        for label, candidate, control, is_primary in COMPARISONS}
    historical = historical_results()
    for name, rows in (('TRAINING_LEDGER', ledger), ('SUPERVISION_AND_CUTOFF_COST', costs),
        ('PER_DOMAIN', per_domain), ('SOURCE_DOMAIN_DETAILS', source_details), ('PER_SEED', per_seed),
        ('PRIMARY_RESULTS', primary), ('WINDOW_RESULTS', windows), ('PAIRED_CELL_GAINS', paired),
        ('DOMAIN_REMOVAL_SENSITIVITY', removals), ('NEAR_FAR_SAME_CELL', near_far), ('DOMAIN_WINDOW_RISKS', warnings)):
        csv_write(name, rows)
    c.write(c.PUBLIC/'PAIRED_INTERVALS.json', dict(comparisons=intervals,
        primary_MAPE_family=[row[0] for row in COMPARISONS if row[3]],
        primary_MAPE_coverage=PRIMARY_COVERAGE, nominal_familywise_coverage=.95,
        correction='Bonferroni_two_MAPE_contrasts_only;percentile_bootstrap_nominal',
        MAE_coverage=.95, RMSE_coverage=.95, MAE_familywise_claim=False,
        specification_name_mapping=dict(D_M='observer_increment_M', D_A='observer_increment_A',
            BACKBONE_O='backbone_under_observer', BACKBONE_P='backbone_under_pooling'),
        other_contrasts_exploratory=True))
    c.write(c.PUBLIC/'INTERACTION.json', dict(I=interaction, formula='D_M-D_A',
        exploratory=True, four_absolute_risks_required_for_interpretation=True))
    c.write(c.PUBLIC/'FACTORIAL_CONTRASTS.json', summaries)
    c.write(c.PUBLIC/'DOMAIN_RISK_SCOPE.json', dict(
        unfavorable_full_domain_comparisons=[row for row in paired if row['MAPE_gain'] is not None and (row['MAPE_gain'] <= 0 or row['MAE_gain'] <= 0)],
        domain_window_over5pct_warnings=[row for row in warnings if row['over5pct_warning']],
        same_cell_support_and_conflicts=near_far, all_four_omitted_domain_sensitivities=removals,
        weighting='fixed_equal_domain_equal_battery_within_domain',
        no_retroactive_change_to_previous_macro_window_rule=True, no_domain_routing=True))
    c.write(c.PUBLIC/'SHARING_CLAIM.json', dict(status='PREVIOUS_HARD_SHARING_NO_GO_UNCHANGED',
        this_round_compares_state_estimator_and_cross_record_encoder=True,
        previous_three_seed_positive_signal_retained=True, coordinate_loss_not_promoted=True))
    _write_final(primary, summaries, interaction, warnings, historical, ledger)
    new = [row for row in ledger if not row['reused']]
    assert len(new) == 24 and sum(row['new_successful_updates'] for row in new) <= 96000
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json', dict(status='PASS', evaluation_units=32,
        expected_private_prediction_archives=64,
        independent_checks=sum(row['independent_checks'] for row in receipts.values()),
        validation_snapshots_replayed=sum(row['validation_snapshots_replayed'] for row in receipts.values()),
        validation_snapshot_model_forward_calls=0, source_analysis_forward_calls=0,
        maximum_scoring_difference=max(row['maximum_scoring_difference'] for row in receipts.values()),
        new_selected_restore_max_encoded_difference=max(row['maximum_restored_all_prediction_encoded_difference']
            for row in receipts.values() if not row['reused_archives']),
        reused_archives_checked_by_SHA_not_cross_environment_prediction_identity=True, new_optimizer_updates=0))
    status = dict(status='COMPLETE_VERIFIED', new_training_completed=24, reused_units=8,
        core_evaluation_units=32, failed_training=0, unstarted_authorized_training=0,
        successful_updates=sum(row['new_successful_updates'] for row in new),
        target_used_for_selection=False, additional_seeds_or_rescue_modules=False)
    c.write(c.PUBLIC/'EXECUTION_STATUS.json', status)
    files = [path for path in c.PUBLIC.glob('*') if path.is_file() and path.name not in ('COMPLETE.json', 'RUN_STATUS.json')]
    files.append(c.REPORT/'FINAL_RESEARCH_ANSWER.md')
    c.write(c.PUBLIC/'COMPLETE.json', dict(**status,
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'), source_selection_seal_sha256=seal_sha,
        outputs=[dict(path=path.relative_to(c.ROOT).as_posix(), sha256=c.sha(path)) for path in files]))
    print('COMMON_FLOW_STATE_ENCODER_FACTORIAL_COMPLETE_VERIFIED 24 NEW 8 REUSED 32 EVALUATED', flush=True)
    return summaries


def _write_final(primary, summaries, interaction, warnings, historical, ledger):
    text = ['# 固定未来Flow的状态推断与条件骨干对照', '',
        '**24条新增训练、8个认证复用单元、32个核心评价单元完成。**', '',
        '四臂共享r16未来状态、未来Flow函数、decoder、anchor接口与原BOTH多前缀监督。条件骨干比较发生在跨记录路径，局部循环内Mamba前端在四臂保留。', '',
        '## 四臂绝对风险', '',
        '|方法|队列|四域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|电池等权MAE|',
        '|---|---|---:|---:|---:|---:|---:|']
    text += [f"|{row['arm']}|{row['role']}|{row['MAPE']:.6f}|{row['MAE']:.6f}|{row['RMSE']:.6f}|{row['battery_equal_MAPE']:.6f}|{row['battery_equal_MAE']:.6f}|"
        for row in primary if row['group'] == 'MATCHED_TWO']
    text += ['', '所有主比较使用seeds3407/2024。同电池风险先按seed平均，再按域内电池与四个目标域等权。source在各context内先按来源等权，再平均四context。电池等权列保留source的重复context出现。', '',
        '## 共同未来端下的观察器增量', '']
    for label in ('D_M', 'D_A'):
        result = summaries[label]
        m, a = result['intervals']['MAPE'], result['intervals']['MAE']
        text += [f"### {label}", '',
            f"比较为R({result['control']})−R({result['candidate']})。MAPE增益{m['estimate']:+.6f}个百分点，97.5%区间[{m['lower']:+.6f}, {m['upper']:+.6f}]，方向分类为{result['MAPE_interval_direction']}。",
            f"native MAE增益{a['estimate']:+.6f}，探索性95%区间[{a['lower']:+.6f}, {a['upper']:+.6f}]。",
            'target两seed的MAPE/MAE增益分别为'+'，'.join(f"{row['seed']} {row['MAPE_gain']:+.6f}/{row['MAE_gain']:+.6f}" for row in result['seed_directions']['heldout'])+'。',
            'source两seed的MAPE/MAE增益分别为'+'，'.join(f"{row['seed']} {row['MAPE_gain']:+.6f}/{row['MAE_gain']:+.6f}" for row in result['seed_directions']['source'])+'。',
            '逐域MAPE/MAE增益和MAPE改善电池数为'+'，'.join(f"{row['fold']} {row['MAPE_gain']:+.6f}/{row['MAE_gain']:+.6f}，{row['MAPE_improved_cells']}/{row['cells']}" for row in result['per_domain'])+'。',
            f"四项实用性参考全部满足的结果为{result['resource_standards_met']}。逐项结果为{result['resource_standards']}。",
            f"各域同电池近远端native MAE超过5%的警示存在性为{result['window_over5pct_warning_present']}。", '']
    text += ['D_M在共同未来接口下比较Mamba条件路径的整套状态推断模块，D_A比较Attention条件路径的同一差异。观察器的历史生成器、measurement及gain共5824个专用参数，pooled状态映射为5816个活跃参数。函数类、非线性和优化路径的差别与这套模块替换一同存在。D_M还伴随旧OM16与新PM16训练平台的差异，平台范围在下文单列。', '',
        '两项主MAPE各97.5%配对区间用于名义95%的两比较家族控制。MAE、RMSE及次比较均使用探索性95%区间。实用性参考分别为相对MAPE至少2%、native MAE增益至少0.0005、两个seed宏MAPE/MAE均正、至少3/4域主MAPE改善。窗口代价单独限制稳健性表述，各项正向子结果完整保留。', '',
        '## 条件骨干差异与结构交互', '',
        '|对比|候选/对照|MAPE增益 pp|探索性95%区间|native MAE增益|',
        '|---|---|---:|---|---:|']
    for label in ('BACKBONE_O', 'BACKBONE_P'):
        result = summaries[label]
        m = result['intervals']['MAPE']
        text.append(f"|{label}|{result['candidate']}/{result['control']}|{m['estimate']:+.6f}|[{m['lower']:+.6f}, {m['upper']:+.6f}]|{result['MAE_gain']:+.6f}|")
    text.extend(['', 'BACKBONE_O使用R(OA16)−R(OM16)，BACKBONE_P使用R(PA16)−R(PM16)，正值表示相应状态推断下的Mamba条件路径风险较低。每域、每seed、胜率和窗口代价与两项主比较一并保存在配套表。', '',
        'I=D_M−D_A，其探索性区间为'])
    for metric, interval in interaction.items():
        text.append(f"- {metric}点估计{interval['estimate']:+.6f}，95%区间[{interval['lower']:+.6f}, {interval['upper']:+.6f}]。")
    text += ['', 'I描述状态推断增量随条件骨干变化的差值，其解释结合四臂绝对风险、两个D和source方向。某个控制较弱也可能放大I。OM16的8条历史训练来自Linux/A6000，其余24条来自本轮Windows/4060。D_M、观察器下M/A比较BACKBONE_O及I同时包含这一平台路径差异，D_A及pooling下M/A比较BACKBONE_P的双方均在本轮本机训练。跨记录M/A比较的范围限于固定局部Mamba前端和共同未来Flow的本矩阵。', '',
        '## 四个研究问题的直接答复', '',
        f"1. 相同未来Flow和监督下，观察器的target宏MAPE增量在M条件为{summaries['D_M']['MAPE_gain']:+.6f}个百分点，在A条件为{summaries['D_A']['MAPE_gain']:+.6f}个百分点。该增量比较整套预测—校正状态推断与同容量量级池化初态映射，D_M同时保留历史训练平台的混杂范围。",
        f"2. 骨干依赖由I={interaction['MAPE']['estimate']:+.6f}及其95%区间[{interaction['MAPE']['lower']:+.6f}, {interaction['MAPE']['upper']:+.6f}]描述，同时核对两种状态推断下的BACKBONE_O/BACKBONE_P。source方向与target方向均在上文分列。",
        f"3. D_M在{sum(row['MAPE_gain'] > 0 for row in summaries['D_M']['per_domain'])}/4域主MAPE有利，D_A在{sum(row['MAPE_gain'] > 0 for row in summaries['D_A']['per_domain'])}/4域有利。逐域时距代价、基数及同电池支持见下表。",
        f"4. D_M满足全部实用性参考的结果为{summaries['D_M']['resource_standards_met']}，D_A为{summaries['D_A']['resource_standards_met']}。本矩阵提供固定接口下的结构贡献证据，方法原创性与物理状态解释需结合已有研究及独立机制证据。", '',
        '## 各seed的完整结果', '',
        '|方法|seed|队列|MAPE %|native MAE|native RMSE|', '|---|---|---|---:|---:|---:|']
    for row in primary:
        if row['group'] == 'MATCHED_TWO':
            continue
        text.append(f"|{row['arm']}|{row['seeds']}|{row['role']}|{row['MAPE']:.6f}|{row['MAE']:.6f}|{row['RMSE']:.6f}|")
    text += ['', '## 时距与来源代价', '',
        'near101–200、mid201–500、far501–1000、tail1001–5000沿provided record坐标评分。主队列保留原337块电池，近远比较使用两端均有合法支持的同电池交集。各域支持、点数、改善/恶化组合及tie见NEAR_FAR_SAME_CELL。', '',
        '|对比|组别|域|窗口|交集电池数|对照native MAE|候选native MAE|绝对增加|相对恶化|',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    notable = [row for row in warnings if row['metric'] == 'MAE' and row['over5pct_warning']]
    for row in notable:
        relative = f"{100*row['relative_degradation']:.2f}%" if row['relative_degradation'] is not None else 'control=0'
        text.append(f"|{row['comparison']}|{row['group']}|{row['fold']}|{row['window']}|{row['cells']}|{row['control']:.6f}|{row['candidate']:.6f}|{row['native_MAE_absolute_increase']:+.6f}|{relative}|")
    if not notable:
        text.append('|所有比较|所有组别|—|—|—|—|—|—|未触发>5% MAE警示|')
    text += ['', 'DOMAIN_WINDOW_RISKS同时保留未触发警示的行、MAPE/RMSE变化及绝对基数。DOMAIN_REMOVAL_SENSITIVITY完整报告四次描述性删域。逐电池改善比例与域均值同时给出，空窗口使用N/A。水平与centered MSE沿原评分定义，完整数据保存在PER_DOMAIN和WINDOW_RESULTS。', '',
        '## 历史工件与参数身份', '',
        '|方法|seed|活跃参数|总参数|动作|', '|---|---|---:|---:|---|']
    displayed = set()
    for row in ledger:
        key = (row['arm'], row['seed'])
        if key in displayed:
            continue
        displayed.add(key)
        text.append(f"|{row['arm']}|{row['seed']}|{row['active_parameters']}|{row['parameters']}|{'认证复用' if row['reused'] else '本轮从原初值训练'}|")
    text += ['', '公共模块初值匹配由初始化认证与合成验收记录提供。同骨干的P比O少8个活跃参数，OA比OM多192个参数，对应原Attention的FF88配置。OM16复用原O-BOTH/O-MULTI的8个单元。旧P-MULTI使用r64及旧未来读出，单列为历史参考。PM16使用本轮共同r16未来端及5816参数的初态映射。', '',
        '预检中，Windows Torch2.9.1+cu126的原始constructor与Linux Torch2.9.1+cu128存在21–24个state item差异，最大绝对差约3.81e-6。LOCAL_CONSTRUCTOR_INITIALIZATION_DIFFERENCE保留原FAIL，INITIALIZER_PLATFORM_DIFFERENCES保留逐项平台记录。',
        'canonical初值来自服务器CPU导出的四份原始M/A未训练构造，覆盖两个seed。导出记录为0次模型forward、0次optimizer更新、0次服务器GPU训练，且未使用selected参数。M两seed的完整初始化hash与历史工件匹配。本机build恢复canonical state，P初态映射继续使用固定独立key的本机初始化。CANONICAL_INITIALIZER_PROVENANCE和CANONICAL_INITIALIZER_AUTHENTICATION提供来源与认证记录。',
        'canonical恢复支持公共初值逐位匹配。8条旧OM16训练与24条新增训练仍分别来自Linux/A6000/cu128和Windows/4060/cu126，初始化认证与训练环境范围分别保留。', '',
        '|旧三seed方法|队列|MAPE %|native MAE|电池等权MAPE %|', '|---|---|---:|---:|---:|']
    text += [f"|{row['arm']}|{row['role']}|{float(row['MAPE']):.6f}|{float(row['MAE']):.6f}|{float(row['battery_equal_MAPE']):.6f}|" for row in historical]
    text += ['', 'HISTORICAL_COORDINATE_*保留上一轮坐标对照，HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS保留原多前缀历史与seed42发现结果。COORD未晋级的记录、原BOTH正结果及硬共享NO-GO均作为历史证据保存。', '',
        '## 研究解释边界与成本', '']
    new = [row for row in ledger if not row['reused']]
    text += [f"新增成功更新共{sum(row['new_successful_updates'] for row in new)}，上限96000。24条source训练均按K100全程点加权native MAPE选模，全部source选择封存后统一评价target。32单元保存64份私有source/target预测、标签及mask档案。",
        '新selected的同环境预测独立复算容差沿用1e-10，复用归档以原SHA认证并直接复算已保存风险。初始化平台差异和跨平台source选做复算的差异分别保留，沿用各自原容差。实际环境与复算状态见执行锁、平台报告和验收收据。',
        'TRAINING_LEDGER和SUPERVISION_AND_CUTOFF_COST提供更新、尝试、主辅样本呈现、标签访问、前向微批、所选update、显存及时间。相同更新上限对应的实际计算随状态推断路径变化。CUDA event跨度包含主机队列和GPU争用，按原记录解释。',
        '本轮沿原F100+A100+0.25(FK+AK)监督。先前COORD改变了风险度量，独立零均值起点与未来标签噪声还可使变化标签噪声和起点噪声产生−Var(epsilon_K)协方差。该代数反例限定负交叉项的解释，本数据的实际噪声结构仍待证据。',
        'source191次context出现只有56个提供ID，source区间没有独立电池抽样。target区间先平均两个已拟合seed的风险，再固定域内配对重采样10000次，保留历史开发曝光及训练随机性边界。',
        '输入合同为最早100条VIQ与point_mask，继承静态容量阈值影响相位mask的上游限制。provided record坐标及合法标签支持沿原定义。',
        '本轮可形成的贡献证据由两个观察器增量、两个骨干次比较、I及来源/时距反例共同决定。已有潜在状态预测—校正和结构化SSM方法提供文献背景，方法原创性及物理可识别性仍需独立论证。',
        '该有界实验的交付到本报告为止。后续立项依据本轮完整source证据、绝对风险和反例重新评审。', '']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(text), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    generate()

