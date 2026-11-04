"""Registered P-COORD minus O-COORD comparison from existing scored risks."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.anchor_change_coordinates import common as c
from scripts.anchor_change_coordinates.report import Tables, assert_matched, mean

STEM = 'SECONDARY_ARCHITECTURE'
CANDIDATE = 'O-COORD'
CONTROL = 'P-COORD'
SEEDS = (3407, 2024)
GROUPS = {'MATCHED_TWO': SEEDS, 'SEED3407': (3407,), 'SEED2024': (2024,)}
METRICS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
BOOTSTRAP_SEED = 20261103
REPLICATES = 10000


def aggregate(values):
    """Equal source domains within a context, with equal batteries per source."""
    rows = list(values)
    domains = sorted({row['domain'] for row in rows})
    return {metric: mean([mean([row[metric] for row in rows if row['domain'] == domain])
        for domain in domains]) for metric in METRICS}


def compare_contexts(table, seeds, role, window='full'):
    candidate = table.cells(CANDIDATE, seeds, role, window)
    control = table.cells(CONTROL, seeds, role, window)
    assert_matched(candidate, control)
    rows = []
    for fold in c.FOLDS:
        a, b = aggregate(candidate[fold].values()), aggregate(control[fold].values())
        names = sorted(candidate[fold])
        row = dict(context=fold, role=role, window=window, cells=len(names),
            points=sum(candidate[fold][name]['points'] for name in names),
            source_domains=len({candidate[fold][name]['domain'] for name in names}))
        for metric in METRICS:
            row['candidate_'+metric] = a[metric]
            row['control_'+metric] = b[metric]
            row[metric+'_gain'] = b[metric]-a[metric] if a[metric] is not None else None
        for metric in ('MAPE', 'MAE', 'RMSE'):
            row[metric+'_improved_cells'] = sum(control[fold][name][metric] > candidate[fold][name][metric] for name in names)
            row[metric+'_tied_cells'] = sum(control[fold][name][metric] == candidate[fold][name][metric] for name in names)
            row[metric+'_improved_proportion'] = row[metric+'_improved_cells']/len(names) if names else None
        rows.append(row)
    return rows, candidate, control


def near_far(table, seeds, role):
    candidate_near = table.cells(CANDIDATE, seeds, role, 'near')
    candidate_far = table.cells(CANDIDATE, seeds, role, 'far1000')
    control_near = table.cells(CONTROL, seeds, role, 'near')
    control_far = table.cells(CONTROL, seeds, role, 'far1000')
    assert_matched(candidate_near, control_near)
    assert_matched(candidate_far, control_far)
    result = []
    for fold in c.FOLDS:
        names = sorted(set(candidate_near[fold]) & set(candidate_far[fold]))
        near_gain = np.array([control_near[fold][name]['MAE']-candidate_near[fold][name]['MAE'] for name in names])
        far_gain = np.array([control_far[fold][name]['MAE']-candidate_far[fold][name]['MAE'] for name in names])
        row = dict(context=fold, role=role, cells=len(names),
            both_improved=int(((near_gain > 0) & (far_gain > 0)).sum()),
            both_worse=int(((near_gain < 0) & (far_gain < 0)).sum()),
            near_good_far_bad=int(((near_gain > 0) & (far_gain < 0)).sum()),
            near_bad_far_good=int(((near_gain < 0) & (far_gain > 0)).sum()),
            includes_tie=int(((near_gain == 0) | (far_gain == 0)).sum()))
        for window, candidate, control in (
            ('near', candidate_near, control_near), ('far1000', candidate_far, control_far)):
            a = aggregate([candidate[fold][name] for name in names])
            b = aggregate([control[fold][name] for name in names])
            row[window+'_points'] = sum(candidate[fold][name]['points'] for name in names)
            for metric in ('MAPE', 'MAE', 'RMSE'):
                value, baseline = a[metric], b[metric]
                row[window+'_candidate_'+metric] = value
                row[window+'_control_'+metric] = baseline
                row[window+'_'+metric+'_absolute_increase'] = value-baseline if value is not None else None
                row[window+'_'+metric+'_relative_degradation'] = value/baseline-1 if value is not None and baseline else None
                row[window+'_'+metric+'_over5pct_warning'] = bool(value is not None and value > 1.05*baseline)
        result.append(row)
    return result


def bootstrap(groups):
    """Exploratory, pointwise 95% intervals conditional on the four fitted domains."""
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    means, draws = [], []
    for fold in c.FOLDS:
        values = np.asarray(groups[fold], np.float64)
        assert values.size and np.isfinite(values).all()
        means.append(values.mean())
        draws.append(generator.choice(values, size=(REPLICATES, len(values)), replace=True).mean(1))
    sample = np.mean(draws, axis=0)
    lower, upper = np.quantile(sample, [.025, .975])
    return dict(estimate=float(np.mean(means)), lower=float(lower), upper=float(upper),
        coverage=.95, replicates=REPLICATES, bootstrap_seed=BOOTSTRAP_SEED,
        sampling_unit='paired_battery_within_fixed_domain;seed_risks_averaged_first',
        exploratory=True, familywise_claim=False, includes_training_randomness_uncertainty=False)


def analyse(table):
    contexts, windows, removals, primary = [], [], [], []
    intervals = {}
    for group, seeds in GROUPS.items():
        for role in ('source', 'target'):
            for window in ('full', 'near', 'far1000'):
                rows, candidate, control = compare_contexts(table, seeds, role, window)
                contexts.extend([dict(group=group, seeds='/'.join(map(str, seeds)), **row) for row in rows])
                if window != 'full':
                    continue
                summary = dict(group=group, seeds='/'.join(map(str, seeds)), role=role,
                    cell_appearances=sum(len(values) for values in candidate.values()),
                    unique_provided_IDs=len({name for values in candidate.values() for name in values}),
                    aggregation='equal_source_domains_within_context;equal_four_contexts',
                    improved_cells_population='context_appearances_for_source;provided_batteries_for_target')
                for metric in METRICS:
                    summary['candidate_'+metric] = mean([row['candidate_'+metric] for row in rows])
                    summary['control_'+metric] = mean([row['control_'+metric] for row in rows])
                    summary[metric+'_gain'] = summary['control_'+metric]-summary['candidate_'+metric]
                for metric in ('MAPE', 'MAE', 'RMSE'):
                    summary['candidate_battery_equal_'+metric] = mean([row[metric] for values in candidate.values() for row in values.values()])
                    summary['control_battery_equal_'+metric] = mean([row[metric] for values in control.values() for row in values.values()])
                    summary[metric+'_improved_cells'] = sum(row[metric+'_improved_cells'] for row in rows)
                    summary[metric+'_tied_cells'] = sum(row[metric+'_tied_cells'] for row in rows)
                primary.append(summary)
                for omitted in c.FOLDS:
                    use = [row for row in rows if row['context'] != omitted]
                    removals.append(dict(group=group, role=role, descriptively_omitted_context=omitted,
                        MAPE_gain=mean([row['MAPE_gain'] for row in use]),
                        MAE_gain=mean([row['MAE_gain'] for row in use]),
                        RMSE_gain=mean([row['RMSE_gain'] for row in use])))
                if group == 'MATCHED_TWO' and role == 'target':
                    for metric in ('MAPE', 'MAE', 'RMSE'):
                        paired = {fold: [control[fold][name][metric]-candidate[fold][name][metric]
                            for name in sorted(candidate[fold])] for fold in c.FOLDS}
                        intervals[metric] = bootstrap(paired)
            windows.extend([dict(group=group, seeds='/'.join(map(str, seeds)), **row) for row in near_far(table, seeds, role)])
    return dict(primary=primary, per_context=contexts, near_far=windows, domain_removal=removals,
        heldout_intervals=intervals, source_intervals='not_reported;repeated_source_ID_contexts')


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_summary(result):
    text = ['# 坐标目标下的显式架构配对比较', '',
        '固定候选O-COORD、对照P-COORD，增益为P−O，正值表示观察器误差较低。', '',
        '|组别|队列|O MAPE %|P MAPE %|MAPE增益 pp|native MAE增益|O电池等权MAPE %|P电池等权MAPE %|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in result['primary']:
        text.append(f"|{row['group']}|{row['role']}|{row['candidate_MAPE']:.6f}|{row['control_MAPE']:.6f}|{row['MAPE_gain']:+.6f}|{row['MAE_gain']:+.6f}|{row['candidate_battery_equal_MAPE']:.6f}|{row['control_battery_equal_MAPE']:.6f}|")
    text.append('')
    for metric, interval in result['heldout_intervals'].items():
        text.append(f"双种子target {metric}增益为{interval['estimate']:+.6f}，探索性95%区间[{interval['lower']:+.6f}, {interval['upper']:+.6f}]。")
    text.extend(['', '区间条件于固定四域、已拟合种子和既有电池。source只给点估计，保留重复context出现和独立提供ID数量。MAPE/MAE/RMSE区间分别作为探索性描述，来源与时距风险见配套聚合表。', '',
        '|组别|域|窗口|交集电池数|MAE相对恶化|native MAE绝对增加|', '|---|---|---|---:|---:|---:|'])
    warnings = []
    for row in result['near_far']:
        if row['role'] != 'target':
            continue
        for window in ('near', 'far1000'):
            if row[window+'_MAE_over5pct_warning']:
                warnings.append((row, window))
    for row, window in warnings:
        relative = row[window+'_MAE_relative_degradation']
        formatted = 'control=0' if relative is None else f'{relative*100:.2f}%'
        text.append(f"|{row['group']}|{row['context']}|{window}|{row['cells']}|{formatted}|{row[window+'_MAE_absolute_increase']:+.6f}|")
    if not warnings:
        text.append('|全部组别|—|—|—|未触发>5% MAE警示|完整绝对差见表|')
    text.extend(['', 'source在每个context内先按来源等权，再按四context等权。电池等权列对source的重复context出现保留原计数。近远窗只配对两端均有合法支持的同一电池。',
        '本项secondary使用相同坐标目标回答指定两种架构的预测差异，机制解释还需结合原主比较和I_COORD。单个平均优势不能替代逐域、各seed和时距比较。', ''])
    path = c.REPORT/(STEM+'_SUMMARY.md')
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text('\n'.join(text), encoding='utf-8', newline='\n')
    temporary.replace(path)
    return path


def run():
    registration_path = c.REPORT/'REGISTRATION.json'
    registration = c.read(registration_path)
    assert registration['script_sha256'] == c.sha(Path(__file__))
    assert registration['candidate'] == CANDIDATE and registration['control'] == CONTROL
    assert registration['core_lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    complete_path = c.PUBLIC/'COMPLETE.json'
    if not complete_path.exists():
        raise RuntimeError('CORE_COMPLETE_REQUIRED_BEFORE_SECONDARY_ARCHITECTURE_COMPARISON')
    complete = c.read(complete_path)
    assert complete['status'] == 'COMPLETE_VERIFIED'
    assert complete['core_evaluation_units'] == 32 and complete['new_training_completed'] == 16
    c.verify_lock()
    c.verify_source_seal()
    seal_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert complete['source_selection_seal_sha256'] == seal_sha
    inputs = []
    units = c.units()
    for unit in units:
        receipt_path = c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')
        receipt = c.read(receipt_path)
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
        assert receipt['source_selection_seal_sha256'] == seal_sha
        inputs.append(dict(unit=unit['name'], kind='evaluation_receipt', sha256=c.sha(receipt_path)))
        if unit['arm'] in (CANDIDATE, CONTROL):
            for role in ('source', 'target'):
                path = c.PRIVATE/'evaluations'/unit['name']/(role+'_cells.json')
                inputs.append(dict(unit=unit['name'], kind=role+'_scored_cell_risks', sha256=c.sha(path)))
    result = analyse(Tables(units))
    paths = []
    for suffix, key in (('PRIMARY', 'primary'), ('PER_DOMAIN', 'per_context'),
        ('NEAR_FAR', 'near_far'), ('DOMAIN_REMOVAL', 'domain_removal')):
        path = c.PUBLIC/(STEM+'_'+suffix+'.csv')
        csv_write(path, result[key])
        paths.append(path)
    paths.append(write_summary(result))
    output = dict(status='COMPLETE', candidate=CANDIDATE, control=CONTROL,
        gain_direction='P_COORD_risk_minus_O_COORD_risk', result=result,
        registration_sha256=c.sha(registration_path), core_complete_sha256=c.sha(complete_path),
        source_selection_seal_sha256=seal_sha, input_risk_and_receipt_identities=inputs,
        outputs=[dict(path=path.relative_to(c.ROOT).as_posix(), sha256=c.sha(path)) for path in paths],
        added_model_forward_calls=0, added_optimizer_updates=0, prediction_scores_recomputed=False)
    c.write(c.PUBLIC/(STEM+'_COMPARISON.json'), output)
    print('SECONDARY_ARCHITECTURE_COMPARISON_COMPLETE P_MINUS_O', flush=True)
    return output


def self_test():
    units = [dict(arm=arm, seed=seed, fold=fold, name=f'{fold}_{arm}_seed{seed}')
        for arm in ('O-BOTH', 'O-COORD', 'P-BOTH', 'P-COORD') for seed in SEEDS for fold in c.FOLDS]
    table = Tables(units)
    for unit in units:
        count = c.FOLDS.index(unit['fold'])+2
        rows = []
        for window in ('full', 'near', 'far1000'):
            for index in range(count):
                if window == 'far1000' and index == count-1:
                    continue
                value = 10.+index+c.FOLDS.index(unit['fold'])
                if unit['arm'] == CANDIDATE:
                    value += 2. if window == 'far1000' else -.5
                value += .1 if unit['seed'] == 3407 else -.1
                rows.append(dict(window=window, battery_id=f'SYNTHETIC_{index}',
                    domain='synthetic_source_'+str(index % 2), points=20+index,
                    **{metric: value/100 if metric != 'MAPE' else value for metric in METRICS}))
        for role in ('source', 'target'):
            saved = [dict(row, domain=unit['fold']) if role == 'target' else row for row in rows]
            table.cache[unit['name'], role] = list(reversed(saved)) if unit['seed'] == 3407 else saved
    result = analyse(table)
    assert len(result['primary']) == 6 and len(result['per_context']) == 72
    assert len(result['near_far']) == len(result['domain_removal']) == 24
    for interval in result['heldout_intervals'].values():
        assert interval['coverage'] == .95 and interval['lower'] > 0
    assert abs(result['heldout_intervals']['MAPE']['estimate']-.5) < 1e-12
    for row in result['near_far']:
        assert row['cells'] == c.FOLDS.index(row['context'])+1
        assert row['far1000_MAE_over5pct_warning']
    unequal = {fold: np.full(index+1, 1. if index == 0 else 0.) for index, fold in enumerate(c.FOLDS)}
    assert bootstrap(unequal)['estimate'] == .25
    print('SECONDARY_SYNTHETIC_SELF_TEST_PASS 0_REAL_DATA_READS 0_FORWARD_CALLS 0_UPDATES')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run()
