"""Fixed four-domain, paired-cell reporting of the registered 2x2 matrix."""
import csv
from itertools import product
from pathlib import Path
import numpy as np
from . import common as c

ARMS = ('P-SINGLE', 'O-SINGLE', 'O-MULTI', 'P-MULTI')
SEEDS = (42, 3407, 2024)
GROUPS = {'ALL_THREE': SEEDS, 'DISCOVERY_42': (42,), 'NEW_CONFIRMATION': (3407, 2024)}
WINDOWS = ('full', 'near', 'mid', 'far800', 'far1000', 'tail')
METRICS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
COMPARISONS = (('G_O', 'O-MULTI', 'O-SINGLE', .975),
    ('G_P', 'P-MULTI', 'P-SINGLE', .975),
    ('OBSERVER_INCREMENT', 'O-MULTI', 'P-MULTI', .95))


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
        assert len(self.units) == len(units) == 48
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
                selected = [r for r in self.cache[key] if r['window'] == window]
                table = {r['battery_id']: r for r in selected}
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
    """Resample batteries within each fixed domain after averaging seed risks."""
    rng = np.random.default_rng(20261103)
    points, samples = [], []
    for fold in c.FOLDS:
        x = np.asarray(groups[fold], np.float64)
        if not len(x):
            return dict(status='INSUFFICIENT_SUPPORT', coverage=coverage)
        points.append(float(x.mean()))
        samples.append(x[rng.integers(len(x), size=(10000, len(x)))].mean(1))
    values = np.mean(samples, axis=0)
    alpha = (1-coverage)/2
    return dict(status='COMPLETE', estimate=float(np.mean(points)),
        lower=float(np.quantile(values, alpha)), upper=float(np.quantile(values, 1-alpha)),
        coverage=coverage, replicates=10000, bootstrap_seed=20261103,
        sampling_unit='paired_provided_battery_within_fixed_domain;seed_risks_averaged_first',
        historical_development_exposure_retained=True, includes_training_randomness_uncertainty=False)


def differences(table, candidate, control, seeds, window='full', role='target'):
    a, b = table.cells(candidate, seeds, role, window), table.cells(control, seeds, role, window)
    rows = []
    for fold in c.FOLDS:
        assert set(a[fold]) == set(b[fold]), 'METHOD_SUPPORT_DIFFERENCE'
        names = sorted(a[fold])
        row = dict(fold=fold, cells=len(names), points=sum(a[fold][i]['points'] for i in names))
        for key in METRICS:
            row['candidate_'+key] = mean([a[fold][i][key] for i in names])
            row['control_'+key] = mean([b[fold][i][key] for i in names])
        for key in ('MAPE', 'MAE', 'RMSE'):
            row[key+'_gain'] = mean([b[fold][i][key]-a[fold][i][key] for i in names])
            row[key+'_improved_cells'] = sum(b[fold][i][key] > a[fold][i][key] for i in names)
            row[key+'_tied_cells'] = sum(b[fold][i][key] == a[fold][i][key] for i in names)
        row['relative_MAPE_gain'] = relative_gain(row['control_MAPE'], row['candidate_MAPE'])
        rows.append(row)
    return rows


def joint_windows(table, candidate, control, seeds):
    sn, sf = table.cells(candidate, seeds, window='near'), table.cells(candidate, seeds, window='far1000')
    un, uf = table.cells(control, seeds, window='near'), table.cells(control, seeds, window='far1000')
    rows = []
    for fold in c.FOLDS:
        names = sorted(set(sn[fold]) & set(sf[fold]) & set(un[fold]) & set(uf[fold]))
        dn = np.asarray([un[fold][i]['MAE']-sn[fold][i]['MAE'] for i in names])
        df = np.asarray([uf[fold][i]['MAE']-sf[fold][i]['MAE'] for i in names])
        row = dict(fold=fold, cells=len(names), both_improved=int(((dn > 0) & (df > 0)).sum()),
            both_worse=int(((dn < 0) & (df < 0)).sum()),
            near_good_far_bad=int(((dn > 0) & (df < 0)).sum()),
            near_bad_far_good=int(((dn < 0) & (df > 0)).sum()),
            near_MAE_gain=float(dn.mean()) if len(dn) else None,
            far_MAE_gain=float(df.mean()) if len(df) else None)
        for label, a, b in [('near', sn, un), ('far1000', sf, uf)]:
            row[label+'_candidate_MAE'] = mean([a[fold][i]['MAE'] for i in names])
            row[label+'_control_MAE'] = mean([b[fold][i]['MAE'] for i in names])
        rows.append(row)
    return rows


def aggregate_cost(unit, receipt):
    """One pass over already committed records; label visits are not unique labels."""
    groups = {k: dict(cutoff=k, attempts=0, successful_updates=0, sample_presentations=0,
        future_query_label_visits=0, anchor_label_visits=0) for k in (100, 40, 60, 80)}
    steps = sorted((c.PRIVATE/'fits'/unit['name']/'steps').glob('*.json'))
    assert len(steps) == receipt['attempts']
    for path in steps:
        row = c.read(path)
        for cutoff, anchor in [(100, row['anchor_denominator']),
                               (row['auxiliary_cutoff'], row['auxiliary_anchor_denominator'])]:
            g = groups[cutoff]
            g['attempts'] += 1
            g['successful_updates'] += int(row['gradient_finite'])
            g['sample_presentations'] += row['samples']
            if cutoff != 100:
                assert row.get('auxiliary_query_denominator',row['query_denominator']) == row['query_denominator']
            g['future_query_label_visits'] += row['query_denominator'] if cutoff == 100 else row.get('auxiliary_query_denominator',row['query_denominator'])
            g['anchor_label_visits'] += anchor
    return [dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'], **g)
        for g in groups.values()]


def practical_classification(label, candidate, control, primary, per_seed, table, intervals):
    def risk(arm):
        return next(r for r in primary if r['group']=='ALL_THREE' and r['arm']==arm and r['role']=='target')
    a, b = risk(candidate), risk(control)
    domains = differences(table, candidate, control, SEEDS)
    joint = joint_windows(table, candidate, control, SEEDS)
    directions = []
    for seed in SEEDS:
        x = next(r for r in per_seed if r['arm']==candidate and r['seed']==seed and r['role']=='target' and r['window']=='full')
        y = next(r for r in per_seed if r['arm']==control and r['seed']==seed and r['role']=='target' and r['window']=='full')
        directions.append(dict(seed=seed, MAPE_gain=y['MAPE']-x['MAPE'], MAE_gain=y['MAE']-x['MAE']))
    source_directions = []
    for seed in SEEDS:
        x = next(r for r in per_seed if r['arm']==candidate and r['seed']==seed and r['role']=='source' and r['window']=='full')
        y = next(r for r in per_seed if r['arm']==control and r['seed']==seed and r['role']=='source' and r['window']=='full')
        source_directions.append(dict(seed=seed, MAPE_gain=y['MAPE']-x['MAPE'], MAE_gain=y['MAE']-x['MAE']))
    supported_joint = [r for r in joint if r['cells']]
    joint_macro = {w:dict(candidate=mean([r[w+'_candidate_MAE'] for r in supported_joint]),
        control=mean([r[w+'_control_MAE'] for r in supported_joint])) for w in ('near','far1000')}
    criteria = dict(relative_MAPE_at_least2pct=relative_gain(b['MAPE'], a['MAPE']) >= .02,
        native_MAE_gain_at_least0005=b['MAE']-a['MAE'] >= .0005,
        all_three_seed_directions_positive=all(r['MAPE_gain'] > 0 and r['MAE_gain'] > 0 for r in directions),
        at_least_three_domains_MAPE_positive=sum(r['MAPE_gain'] > 0 for r in domains) >= 3,
        no_domain_MAPE_degradation_over5pct=all(r['relative_MAPE_gain'] >= -.05 for r in domains),
        same_cell_domain_equal_window_safety=bool(supported_joint) and all(
            r['candidate'] <= 1.05*r['control'] for r in joint_macro.values()))
    new_positive = all(r['MAPE_gain'] > 0 and r['MAE_gain'] > 0 for r in directions if r['seed'] != 42)
    average_positive = a['MAPE'] < b['MAPE'] and a['MAE'] < b['MAE']
    status = ('REGISTERED_PRACTICAL_CRITERIA_MET' if all(criteria.values()) else
        'AVERAGE_GAIN_WITH_RISK_OR_REPRODUCIBILITY_LIMITS' if average_positive else
        'NO_SIMULTANEOUS_AVERAGE_MAPE_MAE_ADVANTAGE')
    return dict(comparison=label, status=status, criteria=criteria,
        average_MAPE_gain=b['MAPE']-a['MAPE'], relative_MAPE_gain=relative_gain(b['MAPE'], a['MAPE']),
        average_native_MAE_gain=b['MAE']-a['MAE'], all_new_seed_directions_positive=new_positive,
        exposed_cohort_seed_directions=directions, source_seed_directions=source_directions,
        per_domain=domains, same_cell_window_risks=joint, same_cell_window_macro=joint_macro, intervals=intervals,
        criteria_are_research_standards_not_physical_laws=True,
        physical_identification_or_new_algorithm_originality_proven=False)


def competitive_references():
    """Read archived aggregate references only; no additional models are evaluated."""
    old = c.legacy_root()/'results/state_dynamics_shared_flow_v1'
    path = old/'PRIMARY_RESULTS.csv'
    with path.open(encoding='utf-8', newline='') as stream:
        rows = [dict(r, evidence='historical_same_contract_reference;no_new_training')
            for r in csv.DictReader(stream) if r['group']=='P3_CONFIRMATION'
            and r['arm'] in ('C-MS', 'CPTransformer-VIQ-FAIR', 'BatteryMFormer-VIQ-FAIR')]
    assert len(rows) == 6
    csv_write('COMPETITIVE_REFERENCES', rows)
    c.write(c.PUBLIC/'COMPETITIVE_REFERENCE_IDENTITY.json', dict(
        status='AGGREGATE_REFERENCE_ONLY', original_primary_results_sha256=c.sha(path),
        no_new_training_or_forward_calls=True, old_sharing_NO_GO_unchanged=True,
        legacy_seed42_training_environment_limit_retained=True))
    with (old/'PER_DOMAIN.csv').open(encoding='utf-8',newline='') as stream:
        domains=[r for r in csv.DictReader(stream)
            if r['arm'] in ('C-MS','CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR')]
    assert len(domains)==3*3*4*2*6
    csv_write('COMPETITIVE_REFERENCE_PER_DOMAIN',domains)
    return rows


def generate(units=None):
    units = c.units() if units is None else units
    c.verify_lock()
    assert (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
    assert len(units) == 48 and sum(u['action']=='new_train' for u in units) == 20
    receipts = {u['name']: c.read(c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')) for u in units}
    assert all(r['status']=='COMPLETE' and r['new_optimizer_updates']==0 and not r['target_used_for_selection'] for r in receipts.values())
    table = Tables(units)
    ledger, costs, per_domain, source_details = [], [], [], []
    for unit in units:
        reused = unit['action']=='reuse'
        row = dict(unit=unit['name'], arm=unit['arm'], fold=unit['fold'], seed=unit['seed'], reused=reused,
            new_successful_updates=0)
        if not reused:
            r = c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
            assert r['successful_updates'] <= 4000
            row.update(new_successful_updates=r['successful_updates'], attempts=r['attempts'], amp_skips=r['amp_skips'],
                selected_update=r['selected_update'], sample_presentations=r['sample_presentations'],
                successful_sample_presentations=r['successful_sample_presentations'],
                auxiliary_input_presentations=r['auxiliary_input_presentations'],
                cap_reached=r['cap_reached'], patience_reached=r['patience_reached'],
                recorded_training_seconds=r['training_seconds'], validation_seconds=r['validation_seconds'],
                worker_loop_seconds=r['seconds_this_invocation'], parameters=r['build']['parameters'],
                active_parameters=r['build'].get('active_parameters'), peak_gpu_allocated_bytes=r['peak_gpu_allocated_bytes'],
                recovery_materializations=r['recovery']['materialized'])
            for key in ('cuda_event_seconds','cuda_event_scope','main_future_label_presentations',
                'main_anchor_label_presentations','auxiliary_future_label_presentations',
                'auxiliary_anchor_label_presentations','training_main_forward_microbatches',
                'training_auxiliary_forward_microbatches'):
                row[key]=r.get(key)
            costs += aggregate_cost(unit, r)
        ledger.append(row)
        for role, block in receipts[unit['name']]['outputs'].items():
            for window, score in block['scoring'].items():
                per_domain.append(dict(arm=unit['arm'], seed=unit['seed'], fold=unit['fold'], role=role,
                    window=window, cells=score['cells'], points=score['points'], **{k:score[k] for k in METRICS}))
                if role=='source':
                    for domain, value in score['sources'].items():
                        source_details.append(dict(arm=unit['arm'],seed=unit['seed'],context=unit['fold'],
                            source_domain=domain,window=window,**value))
    per_seed = []
    for arm, seed, role, window in product(ARMS, SEEDS, ('source','target'), WINDOWS):
        rows = [r for r in per_domain if (r['arm'],r['seed'],r['role'],r['window'])==(arm,seed,role,window)]
        assert len(rows)==4
        per_seed.append(dict(arm=arm,seed=seed,role=role,window=window,
            supported_contexts=sum(r['MAPE'] is not None for r in rows),
            **{k:mean([r[k] for r in rows]) for k in METRICS}))
    primary, windows = [], []
    for group, seeds in GROUPS.items():
        for arm, role, window in product(ARMS, ('source','target'), WINDOWS):
            risks=[r for r in per_seed if r['arm']==arm and r['seed'] in seeds and r['role']==role and r['window']==window]
            cells=table.cells(arm,seeds,role,window)
            row=dict(group=group,seeds='/'.join(map(str,seeds)),arm=arm,role=role,window=window,
                cell_appearances=sum(len(v) for v in cells.values()),
                supported_contexts=sum(bool(v) for v in cells.values()),
                **{k:mean([r[k] for r in risks]) for k in METRICS},
                **{'battery_equal_'+k:mean([v[k] for d in cells.values() for v in d.values()]) for k in ('MAPE','MAE','RMSE')})
            windows.append(row)
            if window=='full':primary.append(row)
    paired, removals, near_far, intervals = [], [], [], {}
    for label, candidate, control, coverage in COMPARISONS:
        for group, seeds in GROUPS.items():
            domain = differences(table,candidate,control,seeds)
            paired += [dict(comparison=label,group=group,seeds='/'.join(map(str,seeds)),candidate=candidate,control=control,**r) for r in domain]
            for omitted in c.FOLDS:
                use=[r for r in domain if r['fold']!=omitted]
                removals.append(dict(comparison=label,group=group,descriptively_omitted_domain=omitted,
                    MAPE_gain=mean([r['MAPE_gain'] for r in use]),MAE_gain=mean([r['MAE_gain'] for r in use])))
            near_far += [dict(comparison=label,group=group,seeds='/'.join(map(str,seeds)),**r) for r in joint_windows(table,candidate,control,seeds)]
        # Every individual seed remains visible; no favorable-seed selection.
        for seed in SEEDS:
            near_far += [dict(comparison=label,group='INDIVIDUAL_SEED',seeds=str(seed),**r)
                for r in joint_windows(table,candidate,control,(seed,))]
        a,b=table.cells(candidate,SEEDS),table.cells(control,SEEDS)
        intervals[label]={key:paired_bootstrap({f:[b[f][i][key]-a[f][i][key] for i in sorted(a[f])] for f in c.FOLDS},coverage)
            for key in ('MAPE','MAE')}
    t={arm:table.cells(arm,SEEDS) for arm in ARMS}
    for fold in c.FOLDS:assert len({tuple(sorted(t[arm][fold])) for arm in ARMS})==1
    interaction={key:paired_bootstrap({f:[(t['O-SINGLE'][f][i][key]-t['O-MULTI'][f][i][key])-
        (t['P-SINGLE'][f][i][key]-t['P-MULTI'][f][i][key]) for i in sorted(t['O-SINGLE'][f])]
        for f in c.FOLDS},.95) for key in ('MAPE','MAE')}
    classifications={label:practical_classification(label,a,b,primary,per_seed,table,intervals[label])
        for label,a,b,_ in COMPARISONS}
    references=competitive_references()
    omulti=next(r for r in primary if r['group']=='ALL_THREE' and r['arm']=='O-MULTI' and r['role']=='target')
    classifications['OBSERVER_INCREMENT']['historical_reference_comparisons']=[dict(
        reference=r['arm'],MAPE_gain=float(r['MAPE'])-omulti['MAPE'],
        MAE_gain=float(r['MAE'])-omulti['MAE'],
        both_average_metrics_favorable=float(r['MAPE'])>omulti['MAPE'] and float(r['MAE'])>omulti['MAE'],
        historical_reference_not_retrained=True)
        for r in references if r['role']=='target']
    for name,rows in [('TRAINING_LEDGER',ledger),('SUPERVISION_AND_CUTOFF_COST',costs),('PER_DOMAIN',per_domain),
        ('SOURCE_DOMAIN_DETAILS',source_details),('PER_SEED',per_seed),('PRIMARY_RESULTS',primary),
        ('WINDOW_RESULTS',windows),('PAIRED_CELL_GAINS',paired),('DOMAIN_REMOVAL_SENSITIVITY',removals),
        ('NEAR_FAR_SAME_CELL',near_far)]:csv_write(name,rows)
    c.write(c.PUBLIC/'PAIRED_INTERVALS.json',dict(comparisons=intervals,
        primary_family=('G_O','G_P'),secondary_observer_interval_exploratory=True))
    c.write(c.PUBLIC/'INTERACTION.json',dict(G_O_minus_G_P=interaction,exploratory=True,
        positive_interaction_alone_does_not_prove_observer_necessity=True))
    c.write(c.PUBLIC/'MULTIPREFIX_REPRODUCIBILITY.json',classifications['G_O'])
    c.write(c.PUBLIC/'POOLED_MULTIPREFIX_GAIN.json',classifications['G_P'])
    c.write(c.PUBLIC/'OBSERVER_INCREMENT_OVER_POOLED.json',classifications['OBSERVER_INCREMENT'])
    risk_rows=[r for r in paired if r['group']=='ALL_THREE' and (r['MAPE_gain']<=0 or r['MAE_gain']<=0 or r['relative_MAPE_gain']<-.05)]
    c.write(c.PUBLIC/'DOMAIN_RISK_SCOPE.json',dict(unfavorable_domain_comparisons=risk_rows,
        same_cell_window_rows=near_far,all_four_omitted_domain_sensitivities=removals,
        fixed_primary_weighting='equal_domain_equal_battery_within_domain',source_ID_cluster_interval_not_reported=True))
    c.write(c.PUBLIC/'SHARING_CLAIM.json',dict(status='PREVIOUS_HARD_SHARING_NO_GO_UNCHANGED',
        this_round_has_no_shared_generator_training=True,multiprefix_signal_is_not_sharing_confirmation=True))
    _write_final(primary,classifications,intervals,references,ledger)
    new=[r for r in ledger if not r['reused']]
    assert len(new)==20 and sum(r['new_successful_updates'] for r in new)<=80000
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json',dict(status='PASS',evaluation_units=48,
        independent_checks=sum(r['independent_checks'] for r in receipts.values()),
        validation_snapshots_replayed=sum(r['validation_snapshots_replayed'] for r in receipts.values()),
        maximum_scoring_difference=max(r['maximum_scoring_difference'] for r in receipts.values()),
        new_selected_restore_max_encoded_difference=max(r['maximum_restored_query_encoded_difference'] for r in receipts.values() if not r['reused_archives']),
        reused_archives_checked_by_SHA_not_cross_environment_prediction_identity=True,new_optimizer_updates=0))
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',dict(status='COMPLETE_VERIFIED',new_training_completed=20,
        reused_units=28,core_evaluation_units=48,failed_training=0,unstarted_authorized_training=0,
        successful_updates=sum(r['new_successful_updates'] for r in new),target_used_for_selection=False,
        additional_seeds_or_rescue_modules=False))
    files=[p for p in c.PUBLIC.glob('*') if p.is_file() and p.name not in ('COMPLETE.json','RUN_STATUS.json')]
    files.append(c.REPORT/'FINAL_RESEARCH_ANSWER.md')
    c.write(c.PUBLIC/'COMPLETE.json',dict(status='COMPLETE_VERIFIED',new_training_completed=20,
        reused_units=28,evaluation_units=48,successful_updates=sum(r['new_successful_updates'] for r in new),
        failed_training=0,unstarted_authorized_training=0,
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        outputs=[dict(path=p.relative_to(c.ROOT).as_posix(),sha256=c.sha(p)) for p in files]))
    print('MULTIPREFIX_COMPLETE_VERIFIED 20 NEW 28 REUSED 48 EVALUATED',flush=True)
    return classifications


def _write_final(primary,classes,intervals,references,ledger):
    go,gp,increment=(classes[k] for k in ('G_O','G_P','OBSERVER_INCREMENT'))
    def positive(value):return value['average_MAPE_gain']>0 and value['average_native_MAE_gain']>0
    if not positive(increment):
        decision='保留更简单的pooled候选路径；同训练下尚无观测器的同时MAPE/MAE平均优势，不为复杂结构强造必要性。'
    elif not go['all_new_seed_directions_positive']:
        decision='原开发线索在两个新增种子中没有全部同向复现；保留有限平均信号与反例，不加种子或叠模块救援。'
    elif all(go['criteria'].values()) and all(increment['criteria'].values()) and all(
            r['both_average_metrics_favorable'] for r in increment['historical_reference_comparisons']):
        decision='出现值得单独评审的观测器—训练交互证据；继续立项仍需同时核对强参考、域风险与信息预算，不在本轮自动训练新网络。'
    else:
        decision='保留有范围的多前缀信号；注册实用性条件尚未全部满足，先保留风险与适用范围，不宣称普遍机制。'
    new=[r for r in ledger if not r['reused']]
    text=['# 多前缀正信号：完整复验与普通pooled匹配确认','',
        '**执行状态：20次新增训练、28个复用单元、48个核心评价单元完整交付。**','',
        '## 主要决定','',decision,'',
        '本轮仅检验注册多前缀训练方案的总效应，不能单独归因于mask增强、更多计算或历史起点标签。硬共享NO-GO原结论保留；没有新共享、fixedgain/r64组合、EPO/Carry/QSR或新增seed。','',
        '## 三种子主结果','',
        '|方法|队列|域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|',
        '|---|---|---:|---:|---:|---:|']
    text += [f"|{r['arm']}|{r['role']}|{r['MAPE']:.6f}|{r['MAE']:.6f}|{r['RMSE']:.6f}|{r['battery_equal_MAPE']:.6f}|"
        for r in primary if r['group']=='ALL_THREE']
    text += ['','MAPE为四域等权的逐电池误差，RMSE先逐电池计算再平均。source先在context内按来源等权。电池等权是并列敏感性，没有替换主权重。所有结果为同电池种子风险平均，不是预测集成。','',
        '## 多前缀收益是否复现','',f"G_O分类：**{go['status']}**。两个新增seed均MAPE/MAE正向：{go['all_new_seed_directions_positive']}。",
        f"G_P分类：**{gp['status']}**。两个新增seed均MAPE/MAE正向：{gp['all_new_seed_directions_positive']}。",'']
    for label in ('G_O','G_P','OBSERVER_INCREMENT'):
        result=classes[label];a,b=intervals[label]['MAPE'],intervals[label]['MAE']
        text += [f"{label}：MAPE增益{a['estimate']:.6f}个百分点，{100*a['coverage']:.1f}%区间[{a['lower']:.6f},{a['upper']:.6f}]；native MAE增益{b['estimate']:.6f}，区间[{b['lower']:.6f},{b['upper']:.6f}]。",
            '各seed：'+'；'.join(f"{r['seed']}：MAPE {r['MAPE_gain']:+.6f}，MAE {r['MAE_gain']:+.6f}" for r in result['exposed_cohort_seed_directions'])+'。',
            '各域：'+'；'.join(f"{r['fold']}：MAPE {r['MAPE_gain']:+.6f}，MAE {r['MAE_gain']:+.6f}，MAPE改善{r['MAPE_improved_cells']}/{r['cells']}" for r in result['per_domain'])+'。',
            '注册实用性条件：'+str(result['criteria'])+'。','']
    text += ['## 发现seed与新增seed分列','',
        '|组别|方法|队列|MAPE %|native MAE|', '|---|---|---|---:|---:|']
    text += [f"|{r['group']}|{r['arm']}|{r['role']}|{r['MAPE']:.6f}|{r['MAE']:.6f}|" for r in primary if r['group']!='ALL_THREE']
    text += ['','seed42是已用于发现的开发信号；3407/2024是新增训练随机种子，仍使用原历史曝光电池。P-SINGLE seed42历史训练环境与本轮不同，即使已核验初始化/权重/存档，也不能声称跨环境训练逐位一致。新增两seed单独列出，但不挑掉不利的seed42来替换三种子主表。','',
        '## 同训练的普通pooled与强参考','',
        f"观测器同训练增量分类：**{increment['status']}**。P-MULTI仅增加无参数cutoff接口；实际n映射到旧模型内部n+100−K，标签索引、128个实际query及评分支持未移动。",
        '既有C-MS/CP/BMF仅为同合同历史竞争力参考，没有新增其训练或重新挑选其checkpoint。BMF有dense recovery/alignment额外源监督，强方法比较不是等标签访问或等容量结构消融。','',
        '|历史参考|队列|MAPE %|native MAE|电池等权MAPE %|','|---|---|---:|---:|---:|']
    text += [f"|{r['arm']}|{r['role']}|{float(r['MAPE']):.6f}|{float(r['MAE']):.6f}|{float(r['battery_equal_MAPE']):.6f}|" for r in references]
    text += ['','## 域风险、窗口与必要分析','',
        '所有每域/每seed、逐电池改善、四次删域、近101–200/中201–500/远501–1000/尾段与支持数均并列保留在PER_DOMAIN、PER_SEED、PAIRED_CELL_GAINS、DOMAIN_REMOVAL_SENSITIVITY、NEAR_FAR_SAME_CELL和WINDOW_RESULTS。没有按来源路由、删电池或选更有利的主权重。空窗口记N/A。',
        '同电池近远交集只比较两端均有真实支持的电池，其支持数不冒充全队列。5%窗口安全标准沿用先在每域交集计算、再域等权的近远端汇总，同时逐域窗口风险全部保留。水平MSE是整条合法轨迹平均有符号误差的平方，不是起点误差的独立归因；去均值残余与水平的分解见PER_DOMAIN/WINDOW_RESULTS，不能从宏RMSE平方倒推。',
        '新增selected仅在source-validation记录K40/60/80相对K100的预测变化及O-MULTI的theta_h/theta_f来源内变化。原始预测与theta保存在私有cutoff_analysis；公开仅汇总。不强制两生成器相等，不追加theta置换、mask搜索或按target选图。','',
        '## 统计、合同和成本边界','',
        '两个主要对比各97.5%配对bootstrap区间，固定四域内重采样提供电池10000次、先平均种子风险；次要观测器增量及交互95%区间为探索性。source未将191次出现当独立样本做区间；其来源仅56个提供ID。区间条件于这四个历史曝光域与训练方案，不代表全部未知来源或训练随机性。',
        '输入仍为最早100条provided records的VIQ与point_mask；无真实SOH100或其它部署元数据。已知上游静态额定容量mask限制保留。latent theta不具有已识别的化学机制标签，多前缀训练和观测器均有文献先例，不能以本轮结果宣称原创算法或物理辨识。',
        f"实际成功更新{sum(r['new_successful_updates'] for r in new)}，上限80000；尝试{sum(r['attempts'] for r in new)}，AMP跳过{sum(r['amp_skips'] for r in new)}。20条均按source K100点加权native MAPE选模，全部选模封存后才统一评分target。",
        'TRAINING_LEDGER与SUPERVISION_AND_CUTOFF_COST分别记录成功/尝试更新、输入呈现、各cutoff调用与合法label访问次数。重复标签访问次数不是新独立标签数。多前缀增加一次前后向，同更新上限不是同FLOPs；training_seconds为含CPU工作的训练段墙时，cuda_event_seconds为前后向与clip区间的CUDA event跨度，含主机队列空隙及共享GPU争用，两者均不冒充独占SM运行时间或算法速度基准。',
        '完整selected/resume/optimizer/RNG、训练记录、预测/标签/mask、scaler及身份索引保存在本地私有工件；公开只有代码、配置、哈希与聚合。复用存档以SHA核验并独立复算，不把跨环境近似输出当逐位一致。','',
        '优势：同输入、同监督的pooled多前缀对照；全部三seed与不利来源保留；执行与科学判断分开。风险：旧开发曝光、有限四域、seed42发现偏差、历史环境限制，以及额外监督/计算与增强尚未拆分。',
        '本轮完成后停止，不自动新增seed、替换骨干、恢复硬共享或组合模块。下一步只能依据完整结果重新评审，不承诺无论结果如何发明新网络。','']
    (c.REPORT/'FINAL_RESEARCH_ANSWER.md').write_text('\n'.join(text),encoding='utf-8',newline='\n')


if __name__=='__main__':
    generate()
