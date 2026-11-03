"""Fixed-model loss attribution, paired batteries and explicit domain-window costs."""
import csv
from itertools import product
import numpy as np
from . import common as c

ARMS = ('O-NONE', 'O-AUX-FUTURE', 'O-AUX-ANCHOR', 'O-BOTH', 'O-REPEAT100')
SEEDS = (3407, 2024)
GROUPS = {'MATCHED_TWO': SEEDS, 'SEED3407': (3407,), 'SEED2024': (2024,)}
WINDOWS = ('full', 'near', 'mid', 'far800', 'far1000', 'tail')
METRICS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
PRIMARY_COVERAGE = 1.-.05/3
BOOTSTRAP_SEED = 20261103
COMPARISONS = (
    ('G_F_given_A', 'O-BOTH', 'O-AUX-ANCHOR', True),
    ('G_A_given_F', 'O-BOTH', 'O-AUX-FUTURE', True),
    ('G_vs_repeat', 'O-BOTH', 'O-REPEAT100', True),
    ('G_F_vs_NONE', 'O-AUX-FUTURE', 'O-NONE', False),
    ('G_A_vs_NONE', 'O-AUX-ANCHOR', 'O-NONE', False),
    ('G_repeat_vs_NONE', 'O-REPEAT100', 'O-NONE', False),
    ('G_BOTH_vs_NONE', 'O-BOTH', 'O-NONE', False))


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
        assert len(self.units) == len(units) == 40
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
    return dict(comparison=label, candidate=candidate, control=control,
        primary_MAPE_family_member=primary_comparison,
        MAPE_interval_direction=interval_direction(intervals['MAPE']),
        MAE_interval_direction=interval_direction(intervals['MAE']),
        MAPE_gain=b['MAPE']-a['MAPE'], MAE_gain=b['MAE']-a['MAE'],
        relative_MAPE_gain=relative_gain(b['MAPE'], a['MAPE']),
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
            # F-only must not count an unused auxiliary anchor; vice versa for A-only.
            if phase == 'auxiliary':
                if unit['arm'] == 'O-AUX-FUTURE':
                    assert anchor == 0 and row['auxiliary_future_supervision'] and not row['auxiliary_anchor_supervision']
                elif unit['arm'] == 'O-AUX-ANCHOR':
                    assert future == 0 and row['auxiliary_anchor_supervision'] and not row['auxiliary_future_supervision']
                else:
                    assert unit['arm'] == 'O-REPEAT100' and cutoff == 100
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
    """Preserve the previous full three-seed result; never mix into this main table."""
    old = c.previous_root()/'results/multiprefix_signal_confirmation_v1'
    names = ('PRIMARY_RESULTS', 'PER_SEED', 'PER_DOMAIN', 'WINDOW_RESULTS',
        'NEAR_FAR_SAME_CELL', 'DOMAIN_REMOVAL_SENSITIVITY', 'COMPETITIVE_REFERENCES', 'COMPETITIVE_REFERENCE_PER_DOMAIN')
    identities = []
    primary = []
    for name in names:
        path = old/(name+'.csv')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        csv_write('HISTORICAL_PREVIOUS_'+name, rows)
        identities.append(dict(source=name+'.csv', source_sha256=c.sha(path),
            copy='HISTORICAL_PREVIOUS_'+name+'.csv', copied_aggregate_rows=len(rows)))
        if name == 'PRIMARY_RESULTS':
            primary = [row for row in rows if row['group'] == 'ALL_THREE']
    assert len(primary) == 8
    c.write(c.PUBLIC/'HISTORICAL_RESULT_IDENTITY.json', dict(status='AGGREGATE_HISTORY_ONLY',
        new_core_seeds=list(SEEDS), historical_seeds=[42, 3407, 2024], identities=identities,
        history_not_mixed_into_core_comparisons=True, previous_hard_sharing_NO_GO_unchanged=True))
    return primary


def generate(units=None):
    units = c.units() if units is None else units
    lock = c.verify_lock()
    assert lock['statistics']['bootstrap_seed'] == BOOTSTRAP_SEED
    assert lock['statistics']['primary_comparison_coverage'] == PRIMARY_COVERAGE
    assert lock['statistics']['replicates'] == 10000
    c.verify_source_seal()
    assert len(units) == 40 and sum(unit['action'] == 'new_train' for unit in units) == 24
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
        assert_matched(t['O-NONE'], t[arm])
    interaction = {key: paired_bootstrap({fold: [t['O-AUX-FUTURE'][fold][name][key]+t['O-AUX-ANCHOR'][fold][name][key]
        -t['O-NONE'][fold][name][key]-t['O-BOTH'][fold][name][key]
        for name in sorted(t['O-NONE'][fold])] for fold in c.FOLDS}, .95) for key in ('MAPE', 'MAE')}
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
        correction='Bonferroni_three_MAPE_contrasts_only;percentile_bootstrap_nominal',
        MAE_coverage=.95, MAE_familywise_claim=False, other_contrasts_exploratory=True))
    c.write(c.PUBLIC/'INTERACTION.json', dict(I_FA=interaction, formula='F+A-NONE-BOTH',
        exploratory=True, ordinary_weighted_loss_not_originality_or_physical_causality_proof=True))
    c.write(c.PUBLIC/'LOSS_COMPONENT_CONTRIBUTIONS.json', summaries)
    c.write(c.PUBLIC/'DOMAIN_RISK_SCOPE.json', dict(
        unfavorable_full_domain_comparisons=[row for row in paired if row['MAPE_gain'] is not None and (row['MAPE_gain'] <= 0 or row['MAE_gain'] <= 0)],
        domain_window_over5pct_warnings=[row for row in warnings if row['over5pct_warning']],
        same_cell_support_and_conflicts=near_far, all_four_omitted_domain_sensitivities=removals,
        weighting='fixed_equal_domain_equal_battery_within_domain',
        no_retroactive_change_to_previous_macro_window_rule=True, no_domain_routing=True))
    c.write(c.PUBLIC/'SHARING_CLAIM.json', dict(status='PREVIOUS_HARD_SHARING_NO_GO_UNCHANGED',
        this_round_changes_only_registered_losses=True, previous_three_seed_positive_signal_retained=True))
    _write_final(primary, summaries, interaction, warnings, historical, ledger)
    new = [row for row in ledger if not row['reused']]
    assert len(new) == 24 and sum(row['new_successful_updates'] for row in new) <= 96000
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json', dict(status='PASS', evaluation_units=40,
        expected_private_prediction_archives=80,
        independent_checks=sum(row['independent_checks'] for row in receipts.values()),
        validation_snapshots_replayed=sum(row['validation_snapshots_replayed'] for row in receipts.values()),
        validation_snapshot_model_forward_calls=0, source_analysis_forward_calls=0,
        maximum_scoring_difference=max(row['maximum_scoring_difference'] for row in receipts.values()),
        new_selected_restore_max_encoded_difference=max(row['maximum_restored_all_prediction_encoded_difference']
            for row in receipts.values() if not row['reused_archives']),
        reused_archives_checked_by_SHA_not_cross_environment_prediction_identity=True, new_optimizer_updates=0))
    status = dict(status='COMPLETE_VERIFIED', new_training_completed=24, reused_units=16,
        core_evaluation_units=40, failed_training=0, unstarted_authorized_training=0,
        successful_updates=sum(row['new_successful_updates'] for row in new),
        target_used_for_selection=False, additional_seeds_or_rescue_modules=False)
    c.write(c.PUBLIC/'EXECUTION_STATUS.json', status)
    files = [path for path in c.PUBLIC.glob('*') if path.is_file() and path.name not in ('COMPLETE.json', 'RUN_STATUS.json')]
    files.append(c.REPORT/'FINAL_RESEARCH_ANSWER.md')
    c.write(c.PUBLIC/'COMPLETE.json', dict(**status,
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'), source_selection_seal_sha256=seal_sha,
        outputs=[dict(path=path.relative_to(c.ROOT).as_posix(), sha256=c.sha(path)) for path in files]))
    print('LOSS_ATTRIBUTION_COMPLETE_VERIFIED 24 NEW 16 REUSED 40 EVALUATED', flush=True)
    return summaries


def _write_final(primary, summaries, interaction, warnings, historical, ledger):
    text = ['# 多前缀学习信号归因：固定网络双种子匹配结果', '',
        '**执行状态：24条新增训练、16个复用单元、40个核心评价单元完成。**', '',
        '本轮只改变同一非共享r16观测器的训练目标；模型、信息预算、标签、query、scaler、更新上限与source选模规则不变。结论逐项呈现，不用总STOP覆盖子结果；不依据target自动删loss或选择最终模型。', '',
        '## 本轮双种子主结果', '',
        '|方法|队列|四域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|电池等权MAE|',
        '|---|---|---:|---:|---:|---:|---:|']
    text += [f"|{row['arm']}|{row['role']}|{row['MAPE']:.6f}|{row['MAE']:.6f}|{row['RMSE']:.6f}|{row['battery_equal_MAPE']:.6f}|{row['battery_equal_MAE']:.6f}|"
        for row in primary if row['group'] == 'MATCHED_TWO']
    text += ['', '仅seeds3407/2024；先平均同电池各seed风险，再固定域等权，不是预测集成。source先在每个context内按来源等权，再在四context平均；其电池等权列含重复context出现，不能当独立样本量。', '',
        '## 三项主要条件增量', '']
    descriptions = {'G_F_given_A': '已有短起点监督后，再加入短前缀未来预测',
        'G_A_given_F': '已有短前缀未来预测后，再加入合法历史起点监督',
        'G_vs_repeat': '完整短前缀方案相对完整K100重复/再加权控制'}
    for label, description in descriptions.items():
        result = summaries[label]
        m, a = result['intervals']['MAPE'], result['intervals']['MAE']
        text += [f"### {label}：{description}", '',
            f"MAPE增益{m['estimate']:+.6f}个百分点，98.333333%区间[{m['lower']:+.6f}, {m['upper']:+.6f}]；判断：{result['MAPE_interval_direction']}。",
            f"native MAE增益{a['estimate']:+.6f}，点对点95%区间[{a['lower']:+.6f}, {a['upper']:+.6f}]。",
            'target各seed：'+'；'.join(f"{row['seed']}：MAPE {row['MAPE_gain']:+.6f}，MAE {row['MAE_gain']:+.6f}" for row in result['seed_directions']['heldout'])+'。',
            'source各seed：'+'；'.join(f"{row['seed']}：MAPE {row['MAPE_gain']:+.6f}，MAE {row['MAE_gain']:+.6f}" for row in result['seed_directions']['source'])+'。',
            '逐域：'+'；'.join(f"{row['fold']}：MAPE {row['MAPE_gain']:+.6f}，MAE {row['MAE_gain']:+.6f}，MAPE改善{row['MAPE_improved_cells']}/{row['cells']}" for row in result['per_domain'])+'。', '']
    text += ['区间包含零时，只能说没有检出明确方向，不能说目标等价或没有作用。三个主要MAPE对比各98.333333%区间对应三项MAPE家族的Bonferroni名义95%控制；MAE95%及其余比较为点对点/探索性，不具备全部指标共同覆盖。', '',
        '## 单项、重复控制与联合交互', '',
        '|比较|MAPE增益 pp|探索性95%区间|native MAE增益|', '|---|---:|---|---:|']
    for label in ('G_F_vs_NONE', 'G_A_vs_NONE', 'G_repeat_vs_NONE', 'G_BOTH_vs_NONE'):
        result = summaries[label]
        m = result['intervals']['MAPE']
        text.append(f"|{label}|{m['estimate']:+.6f}|[{m['lower']:+.6f}, {m['upper']:+.6f}]|{result['MAE_gain']:+.6f}|")
    text += ['', 'I_FA = R(F-only)+R(A-only)−R(NONE)−R(BOTH)，使用同电池四臂配对。']
    for key, value in interaction.items():
        text.append(f"I_FA({key}) = {value['estimate']:+.6f}，探索性95%区间[{value['lower']:+.6f}, {value['upper']:+.6f}]。")
    text += ['', '正I只能支持固定模型、优化与队列条件下联合改善超过两个单项之和；不能等同电化学机理或Mamba专属协同。REPEAT匹配第二次随机前向、重复标签访问和目标再加权的部分作用，不是纯FLOPs或训练时长控制。F/A改变损失分量及梯度尺度，不能将全部差异归结为唯一物理信息。', '',
        '## 逐域、同电池近远端的明确代价', '',
        '近端101–200，远端501–1000，坐标均为provided records；交集仅含两端有合法容量支持的同一块电池。每域支持、绝对native MAE变化和相对变化均保留；含tie的样本单列，不强归为改善或恶化。', '',
        '|比较|组别|域|窗口|同电池数|MAE相对恶化|native MAE绝对增加|', '|---|---|---|---|---:|---:|---:|']
    notable = [row for row in warnings if row['metric'] == 'MAE' and row['over5pct_warning']]
    for row in notable:
        degradation = row['relative_degradation']
        relative = f"{100*degradation:.2f}%" if degradation is not None else 'control=0;无定义'
        text.append(f"|{row['comparison']}|{row['group']}|{row['fold']}|{row['window']}|{row['cells']}|{relative}|{row['native_MAE_absolute_increase']:+.6f}|")
    if not notable:
        text.append('|全部登记比较|所有组别|—|—|—|未出现>5% MAE警示|小幅代价仍见完整表|')
    text += ['', 'DOMAIN_WINDOW_RISKS另列MAPE/RMSE及无警示行。这里的逐域>5%检查是本轮新登记的主张限制，没有追溯改写上一轮域等权窗口安全标准。四次删域只是描述性敏感性，不据此删域或路由。水平MSE是整条合法轨迹平均有符号误差的平方，centered MSE为去均值残余，不能称为anchor因果分解。', '',
        '## 上一轮三种子完整历史单列', '',
        '|历史方法|队列|三seed四域MAPE %|native MAE|电池等权MAPE %|', '|---|---|---:|---:|---:|']
    text += [f"|{row['arm']}|{row['role']}|{float(row['MAPE']):.6f}|{float(row['MAE']):.6f}|{float(row['battery_equal_MAPE']):.6f}|" for row in historical]
    text += ['', 'HISTORICAL_PREVIOUS_*保留上轮完整聚合表及强参考，并记录源文件SHA。历史seed42仍属于发现证据，未拼入本轮双种子比较；旧正结果及硬共享NO-GO均不被这轮loss归因反向改写。', '',
        '## 证据边界与执行成本', '']
    new = [row for row in ledger if not row['reused']]
    text += [f"新增成功更新{sum(row['new_successful_updates'] for row in new)}，上限96000；24条训练全部按source K100全程点加权native MAPE选模，全部source选模封存后才统一评分target。40个单元均保存source/target预测、标签和mask，共80份私有NPZ；新档案含scaler/query身份，复用旧档案保持字节并由认证收据绑定scaler。",
        'TRAINING_LEDGER与SUPERVISION_AND_CUTOFF_COST记录主/辅前向、cutoff、有效标签访问、样本呈现、成功/尝试更新、所选update、早停或预算边界、显存与时间。标签访问是重复呈现而非独立新标签；同更新上限不等于同FLOPs。CUDA event跨度含主机队列空隙及共享GPU争用，不冒称独占SM时间。A-only的较短反传路径如实保留。',
        '所有bootstrap固定四个历史曝光域，域内配对电池10000次，先平均seed风险；不覆盖训练随机性或未知域。source191次出现只有56个不同提供ID，不独立bootstrap。本轮不增加source区间。',
        '部署只使用前100条VIQ/point_mask；不恢复真实SOH100或域metadata。源训练SOH为监督而非输入。上游mask静态容量阈值的既有限制保留，provided records不冒称已核实物理循环。', '',
        '优势：网络和信息合同固定，分别隔离两项辅助目标，并加入完整前缀重复/再加权控制；保留全部seed、来源与时距反例。风险：目标开发曝光、仅两seed及四域、损失尺度与随机前向/计算差异尚未完全拆开；区间不消除这些风险。',
        '研究判断置信度分开：实际固定队列的数值结论依赖独立复算，置信度高；对未见来源、唯一物理退化状态或论文创新性的推广没有充分证据，置信度低。',
        '本轮完成后停止。下一研究决定须依据source证据、三项条件增量、重复控制和域/时距风险共同评审；不根据已暴露target自动删loss、加seed、调权重或设计救援模块。普通加权loss本身不作为原创网络贡献。', '']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(text), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    generate()
