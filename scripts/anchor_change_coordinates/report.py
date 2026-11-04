"""Two-architecture auxiliary coordinate controls with fixed-domain paired risks."""
import csv
from itertools import product
import numpy as np
from . import common as c

ARMS = ('O-BOTH', 'O-COORD', 'P-BOTH', 'P-COORD')
SEEDS = (3407, 2024)
GROUPS = {'MATCHED_TWO': SEEDS, 'SEED3407': (3407,), 'SEED2024': (2024,)}
WINDOWS = ('full', 'near', 'mid', 'far800', 'far1000', 'tail')
METRICS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
PRIMARY_COVERAGE = .975
BOOTSTRAP_SEED = 20261103
COMPARISONS = (
    ('G_O_COORD', 'O-COORD', 'O-BOTH', True),
    ('G_P_COORD', 'P-COORD', 'P-BOTH', True))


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
        window_over5pct_warning_present=any(row[window+'_'+metric+'_over5pct_warning']
            for row in joint for window in ('near', 'far1000') for metric in ('MAPE', 'MAE', 'RMSE')),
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
                assert unit['arm'] in ('O-COORD', 'P-COORD') and cutoff in (40, 60, 80)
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
    """Keep the preceding loss audit and original three-seed signal separately."""
    old = c.loss_root()/'results/multiprefix_loss_attribution_v1'
    names = ('PRIMARY_RESULTS', 'PER_SEED', 'PER_DOMAIN', 'WINDOW_RESULTS',
        'NEAR_FAR_SAME_CELL', 'DOMAIN_REMOVAL_SENSITIVITY')
    identities = []
    primary = []
    for name in names:
        path = old/(name+'.csv')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        csv_write('HISTORICAL_LOSS_'+name, rows)
        identities.append(dict(source=name+'.csv', source_sha256=c.sha(path),
            copy='HISTORICAL_LOSS_'+name+'.csv', copied_aggregate_rows=len(rows)))
        if name == 'PRIMARY_RESULTS':
            primary = [row for row in rows if row['group'] == 'MATCHED_TWO']
    path = old/'HISTORICAL_PREVIOUS_PRIMARY_RESULTS.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        previous_three = list(csv.DictReader(stream))
    csv_write('HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS', previous_three)
    identities.append(dict(source=path.name, source_sha256=c.sha(path),
        copy='HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS.csv', copied_aggregate_rows=len(previous_three)))
    assert len(primary) == 10
    primary = [row for row in previous_three if row['group'] == 'ALL_THREE']
    assert len(primary) == 8
    c.write(c.PUBLIC/'HISTORICAL_RESULT_IDENTITY.json', dict(status='AGGREGATE_HISTORY_ONLY',
        new_core_seeds=list(SEEDS), historical_seeds=[42, 3407, 2024], identities=identities,
        history_not_mixed_into_core_comparisons=True, previous_hard_sharing_NO_GO_unchanged=True))
    return primary


def coordinate_diagnostics():
    """Read only root's registered diagnostics; no new model or label access."""
    path = c.PUBLIC/'COORDINATE_DIAGNOSTICS.json'
    diagnostics = c.read(path)
    assert diagnostics['status'] in ('COMPLETE', 'COMPLETE_WITH_EXPLICIT_NA')
    assert isinstance(diagnostics['rows'], list) and diagnostics['rows']
    if 'optimizer_updates' in diagnostics:
        assert diagnostics['optimizer_updates'] == 0
    rows = diagnostics['rows']
    summaries = []
    for architecture, role, cutoff, level in product(('O', 'P'), ('source', 'heldout'), (40, 60, 80, 100), ('query_weighted', 'cell_macro')):
        matched = {}
        for row in rows:
            if (row.get('architecture'), row.get('role'), row.get('cutoff'), row.get('level')) != (architecture, role, cutoff, level):
                continue
            if row.get('arm') not in (architecture+'-BOTH', architecture+'-COORD'):
                continue
            if row.get('status', '').startswith('NA') or row.get('cross_term') is None:
                continue
            key = (row['fold'], int(row['seed']))
            arm_rows = matched.setdefault(key, {})
            assert row['arm'] not in arm_rows, 'DUPLICATE_COORDINATE_DIAGNOSTIC_ROW'
            arm_rows[row['arm']] = row
        pairs = [pair for pair in matched.values() if len(pair) == 2]
        summary_row = dict(architecture=architecture, role=role, cutoff=cutoff, level=level,
            matched_units=len(pairs), expected_units=8,
            aggregation='equal_already_aggregated_fold_seed_units;not_global_point_reweighting',
            status='MATCHED_SELECTED_DIAGNOSTICS' if pairs else 'NA_NO_MATCHED_DIAGNOSTICS')
        for side, arm in (('control', architecture+'-BOTH'), ('candidate', architecture+'-COORD')):
            summary_row[side+'_mean_negative_cross_magnitude'] = mean([max(-pair[arm]['cross_term'], 0.) for pair in pairs])
            for metric in ('cross_term', 'anchor_MSE', 'residual_MSE', 'future_MSE'):
                summary_row[side+'_mean_'+metric] = mean([pair[arm].get(metric) for pair in pairs])
        summaries.append(summary_row)
    c.write(c.PUBLIC/'COORDINATE_DIAGNOSTIC_PAIR_SUMMARIES.json', dict(status='READ_REGISTERED_DIAGNOSTICS',
        diagnostic_file_sha256=c.sha(path), rows=summaries,
        no_new_model_forward_or_optimizer_updates=True,
        selected_point_not_entire_optimization_history=True,
        unavailable_rows_not_treated_as_zero=True))
    return diagnostics, summaries


def generate(units=None):
    units = c.units() if units is None else units
    lock = c.verify_lock()
    assert lock['statistics']['bootstrap_seed'] == BOOTSTRAP_SEED
    assert lock['statistics']['primary_comparison_coverage'] == PRIMARY_COVERAGE
    assert lock['statistics']['replicates'] == 10000
    c.verify_source_seal()
    assert len(units) == 32 and sum(unit['action'] == 'new_train' for unit in units) == 16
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
            reused=reused, new_successful_updates=0)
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
                'auxiliary_anchor_support_loaded', 'independent_second_forward', 'additional_model_parameters', 'scaler_sha256')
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
            for key in ('MAPE', 'MAE')}
    t = {arm: table.cells(arm, SEEDS) for arm in ARMS}
    for arm in ARMS:
        assert_matched(t['O-BOTH'], t[arm])
    interaction = {key: paired_bootstrap({fold: [(t['O-BOTH'][fold][name][key]-t['O-COORD'][fold][name][key])
        -(t['P-BOTH'][fold][name][key]-t['P-COORD'][fold][name][key])
        for name in sorted(t['O-BOTH'][fold])] for fold in c.FOLDS}, .95) for key in ('MAPE', 'MAE')}
    summaries = {label: summary(label, candidate, control, is_primary, primary, per_seed, table, intervals[label])
        for label, candidate, control, is_primary in COMPARISONS}
    historical = historical_results()
    diagnostics, diagnostic_summaries = coordinate_diagnostics()
    for name, rows in (('TRAINING_LEDGER', ledger), ('SUPERVISION_AND_CUTOFF_COST', costs),
        ('PER_DOMAIN', per_domain), ('SOURCE_DOMAIN_DETAILS', source_details), ('PER_SEED', per_seed),
        ('PRIMARY_RESULTS', primary), ('WINDOW_RESULTS', windows), ('PAIRED_CELL_GAINS', paired),
        ('DOMAIN_REMOVAL_SENSITIVITY', removals), ('NEAR_FAR_SAME_CELL', near_far), ('DOMAIN_WINDOW_RISKS', warnings)):
        csv_write(name, rows)
    c.write(c.PUBLIC/'PAIRED_INTERVALS.json', dict(comparisons=intervals,
        primary_MAPE_family=[row[0] for row in COMPARISONS if row[3]],
        primary_MAPE_coverage=PRIMARY_COVERAGE, nominal_familywise_coverage=.95,
        correction='Bonferroni_two_MAPE_contrasts_only;percentile_bootstrap_nominal',
        MAE_coverage=.95, MAE_familywise_claim=False, other_contrasts_exploratory=True))
    c.write(c.PUBLIC/'INTERACTION.json', dict(I_COORD=interaction, formula='G_O_COORD-G_P_COORD',
        exploratory=True, ordinary_weighted_loss_not_originality_or_physical_causality_proof=True))
    c.write(c.PUBLIC/'COORDINATE_GAINS.json', summaries)
    c.write(c.PUBLIC/'DOMAIN_RISK_SCOPE.json', dict(
        unfavorable_full_domain_comparisons=[row for row in paired if row['MAPE_gain'] is not None and (row['MAPE_gain'] <= 0 or row['MAE_gain'] <= 0)],
        domain_window_over5pct_warnings=[row for row in warnings if row['over5pct_warning']],
        same_cell_support_and_conflicts=near_far, all_four_omitted_domain_sensitivities=removals,
        weighting='fixed_equal_domain_equal_battery_within_domain',
        no_retroactive_change_to_previous_macro_window_rule=True, no_domain_routing=True))
    c.write(c.PUBLIC/'SHARING_CLAIM.json', dict(status='PREVIOUS_HARD_SHARING_NO_GO_UNCHANGED',
        this_round_changes_only_registered_losses=True, previous_three_seed_positive_signal_retained=True))
    _write_final(primary, summaries, interaction, warnings, historical, ledger, diagnostics, diagnostic_summaries)
    new = [row for row in ledger if not row['reused']]
    assert len(new) == 16 and sum(row['new_successful_updates'] for row in new) <= 64000
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json', dict(status='PASS', evaluation_units=32,
        expected_private_prediction_archives=64,
        independent_checks=sum(row['independent_checks'] for row in receipts.values()),
        validation_snapshots_replayed=sum(row['validation_snapshots_replayed'] for row in receipts.values()),
        validation_snapshot_model_forward_calls=0, source_analysis_forward_calls=0,
        maximum_scoring_difference=max(row['maximum_scoring_difference'] for row in receipts.values()),
        new_selected_restore_max_encoded_difference=max(row['maximum_restored_all_prediction_encoded_difference']
            for row in receipts.values() if not row['reused_archives']),
        reused_archives_checked_by_SHA_not_cross_environment_prediction_identity=True, new_optimizer_updates=0))
    status = dict(status='COMPLETE_VERIFIED', new_training_completed=16, reused_units=16,
        core_evaluation_units=32, failed_training=0, unstarted_authorized_training=0,
        successful_updates=sum(row['new_successful_updates'] for row in new),
        target_used_for_selection=False, additional_seeds_or_rescue_modules=False)
    c.write(c.PUBLIC/'EXECUTION_STATUS.json', status)
    files = [path for path in c.PUBLIC.glob('*') if path.is_file() and path.name not in ('COMPLETE.json', 'RUN_STATUS.json')]
    files.append(c.REPORT/'FINAL_RESEARCH_ANSWER.md')
    c.write(c.PUBLIC/'COMPLETE.json', dict(**status,
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'), source_selection_seal_sha256=seal_sha,
        outputs=[dict(path=path.relative_to(c.ROOT).as_posix(), sha256=c.sha(path)) for path in files]))
    print('ANCHOR_CHANGE_COORDINATES_COMPLETE_VERIFIED 16 NEW 16 REUSED 32 EVALUATED', flush=True)
    return summaries


def _write_final(primary, summaries, interaction, warnings, historical, ledger, diagnostics, diagnostic_summaries):
    text = ['# 多前缀起点—变化坐标：双架构匹配对照', '',
        '**执行状态：16条新增训练、16个复用单元、32个核心评价单元完成。**', '',
        '本轮只改变K40/60/80辅助监督坐标，K100主目标、0.25权重、标签、scaler、输入和同架构初始化保持原合同。分别呈现两项主结果、资源标准和窗口限制，不用总STOP掩盖局部正结果；不根据target自动替换模型或重新调权重。', '',
        '## 本轮双种子主结果', '',
        '|方法|队列|四域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|电池等权MAE|',
        '|---|---|---:|---:|---:|---:|---:|']
    text += [f"|{row['arm']}|{row['role']}|{row['MAPE']:.6f}|{row['MAE']:.6f}|{row['RMSE']:.6f}|{row['battery_equal_MAPE']:.6f}|{row['battery_equal_MAE']:.6f}|"
        for row in primary if row['group'] == 'MATCHED_TWO']
    text += ['', '仅seeds3407/2024。先平均同电池种子风险，再固定四域等权；不是预测集成。source先在每个context按来源等权，再平均四context；其电池等权敏感性保留重复context出现，不能当独立样本量。', '',
        '## 两项主要坐标对照', '']
    for label in ('G_O_COORD', 'G_P_COORD'):
        result = summaries[label]
        m, a = result['intervals']['MAPE'], result['intervals']['MAE']
        text += [f"### {label}：{result['control']}→{result['candidate']}", '',
            f"MAPE增益{m['estimate']:+.6f}个百分点，97.5%区间[{m['lower']:+.6f}, {m['upper']:+.6f}]；判断：{result['MAPE_interval_direction']}。",
            f"native MAE增益{a['estimate']:+.6f}，探索性95%区间[{a['lower']:+.6f}, {a['upper']:+.6f}]。",
            'target各seed：'+'；'.join(f"{row['seed']}：MAPE {row['MAPE_gain']:+.6f}，MAE {row['MAE_gain']:+.6f}" for row in result['seed_directions']['heldout'])+'。',
            'source各seed：'+'；'.join(f"{row['seed']}：MAPE {row['MAPE_gain']:+.6f}，MAE {row['MAE_gain']:+.6f}" for row in result['seed_directions']['source'])+'。',
            '逐域：'+'；'.join(f"{row['fold']}：MAPE {row['MAPE_gain']:+.6f}，MAE {row['MAE_gain']:+.6f}，MAPE改善{row['MAPE_improved_cells']}/{row['cells']}" for row in result['per_domain'])+'。',
            f"资源标准是否全部满足：{result['resource_standards_met']}；分别为{result['resource_standards']}。",
            f"逐域同电池窗口>5%警示是否存在：{result['window_over5pct_warning_present']}。窗口限制与资源标准分开，不抹去已观察到的子结果。", '']
    text += ['两项主要MAPE比较各97.5%域内配对bootstrap区间，构成两项MAPE家族的名义95% Bonferroni控制；native MAE及结构交互95%为探索性。区间包含零不等于无效或等价，未预登记等价检验。', '',
        '资源标准预登记为相对MAPE≥2%、native MAE增益≥0.0005、两seed宏MAPE/MAE增益均正、至少3/4域主MAPE改善。它们是继续投入的标准，不是自然定律、录用标准或未见域安全证明。逐域时距反例始终单列。', '',
        '## 结构与坐标目标的探索性交互', '',
        'I_COORD = [R(O-BOTH)−R(O-COORD)]−[R(P-BOTH)−R(P-COORD)]。']
    for key, value in interaction.items():
        text.append(f"I_COORD({key})={value['estimate']:+.6f}，探索性95%区间[{value['lower']:+.6f}, {value['upper']:+.6f}]。")
    text += ['', '正值只说明坐标改动在观察器上的平均增量大于pooled；不能证明观察器不可替代或Mamba专属物理机制。两架构都改善且相近时，应保留通用监督优化解释；只pooled改善时不能强称观察器必要。', '',
        '## 逐域近远端与水平/形状代价', '',
        '近101–200、远501–1000均为provided record坐标；仅在两端均有合法支持的同一块电池上配对。交集数、点数、四种改善/恶化组合及tie均保留。', '',
        '|比较|组别|域|窗口|同电池数|MAE相对恶化|native MAE绝对增加|', '|---|---|---|---|---:|---:|---:|']
    notable = [row for row in warnings if row['metric'] == 'MAE' and row['over5pct_warning']]
    for row in notable:
        relative = f"{100*row['relative_degradation']:.2f}%" if row['relative_degradation'] is not None else 'control=0;无定义'
        text.append(f"|{row['comparison']}|{row['group']}|{row['fold']}|{row['window']}|{row['cells']}|{relative}|{row['native_MAE_absolute_increase']:+.6f}|")
    if not notable:
        text.append('|登记比较|所有组别|—|—|—|未出现>5% MAE警示|小幅代价见完整表|')
    text += ['', 'DOMAIN_WINDOW_RISKS同时给MAPE/RMSE、绝对变化及未触发警示的行。全部四次删域敏感性只作描述，不授权删域、换权或路由。水平MSE是整条合法轨迹平均有符号误差的平方，centered MSE为去均值残余；两者不是anchor监督的因果归因，也不能从宏RMSE平方倒推。', '',
        '## source误差坐标机制诊断', '',
        f"注册诊断状态：{diagnostics['status']}。完整逐unit/cutoff/role/aggregation行见COORDINATE_DIAGNOSTICS；缺权重或不支持的诊断保留NA，不填0或自动重训。",
        '以下仅对相同架构/fold/seed/cutoff/聚合层级的selected配对结果求等权描述均值；query_weighted行本身按unit完整Nq归一，再在unit之间平均，不冒称全源点合并统计。负交叉项幅度为max(−cross_term,0)，其减小不自动证明性能改善。诊断误差平方沿原encoded定义；正式MAE/RMSE为native单位。', '',
        '|架构|source cutoff|可配对unit数/8|旧负交叉幅度|新负交叉幅度|旧future MSE|新future MSE|', '|---|---:|---:|---:|---:|---:|---:|']
    for row in diagnostic_summaries:
        if row['role'] != 'source' or row['level'] != 'query_weighted':
            continue
        fmt = lambda value: 'NA' if value is None else f'{value:.6g}'
        text.append(f"|{row['architecture']}|{row['cutoff']}|{row['matched_units']}|{fmt(row['control_mean_negative_cross_magnitude'])}|{fmt(row['candidate_mean_negative_cross_magnitude'])}|{fmt(row['control_mean_future_MSE'])}|{fmt(row['candidate_mean_future_MSE'])}|")
    text += ['', '恒等式只在约定支持与分母成立：old−coord=2Σpaired(e_a e_d)/Nq；没有合法起点但未来合法的点继续原future回退，Nq不改成paired计数。只有source结果支持时才讨论source误差抵消减少；target诊断只能作为封存后的反例或范围，不能回写动机。',
        '负交叉项表示当前误差抵消，不能称故意作弊。selected处的统计不是完整训练史。本轮未进行可选参数块梯度测量；合成梯度路径验收不等于已观察训练中的梯度冲突消失。输出(a,d)坐标混合Hessian为零，不等于网络参数梯度正交或整体Hessian改善。', '',
        '## 旧结果完整分离', '',
        '|旧三seed方法|队列|MAPE %|native MAE|电池等权MAPE %|', '|---|---|---:|---:|---:|']
    text += [f"|{row['arm']}|{row['role']}|{float(row['MAPE']):.6f}|{float(row['MAE']):.6f}|{float(row['battery_equal_MAPE']):.6f}|" for row in historical]
    text += ['', 'HISTORICAL_LOSS_*保存前一轮双种子损失归因，HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS保存原三种子结果及发现/补种子分组，均不混进本轮32单元主比较。旧BOTH正结果及硬共享NO-GO不会被本轮新目标反向改写。', '',
        '## 成本、优势与解释限制', '']
    new = [row for row in ledger if not row['reused']]
    text += [f"实际新增成功更新{sum(row['new_successful_updates'] for row in new)}，上限64000；全部16条均按K100 source全程点加权native MAPE选模后封存，才统一评价target。32单元保存source/target共64份私有预测/标签/mask档案。新档案附scaler/query身份；复用旧NPZ保持字节、以认证身份绑定scaler。旧selected缺失只限制诊断，不自动增加训练。",
        'TRAINING_LEDGER、SUPERVISION_AND_CUTOFF_COST与诊断meta/diagnostic_costs分别记录训练和诊断计算。标签访问不是独立新标签，坐标形式改变的运算不冒称等FLOPs；CUDA event跨度含主机队列空隙与共享GPU争用，不是独占SM运行时间。',
        '优势：模型和标签固定、辅助权重固定、误差交叉项可精确核验、包含普通pooled同改动控制。风险：起点标签噪声会传播进未来残差，去掉有益抵消可能让绝对预测变差；共享参数仍有耦合；局部输出曲率不能保证神经网络全局收敛或跨域泛化。',
        '两个种子不是新测试电池；四target域已研发曝光。所有区间条件于固定四域与已训练权重，不覆盖未知域及全部训练随机性。source191次出现仅56个提供ID，不独立bootstrap。输入仍VIQ/point_mask；上游静态容量阈值mask限制保留，不宣称整个加工链无元数据。',
        '固定队列的数值结论以独立复算为依据；物理可识别性、论文原创性和新来源推广仍需额外证据。原old损失在自由输出空间已能确定正确anchor/change，不存在本轮已证明修复的必然不可辨识性。',
        '本轮报告后停止，不按target调辅助权重、不加seed或r64/fixedgain、共享生成器、EPO/Carry/QSR/PCGrad。候选未受益时保留旧BOTH；候选只有范围内受益时保留反例，重新立项仍须source机制与匹配比较支持。', '']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(text), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    generate()

