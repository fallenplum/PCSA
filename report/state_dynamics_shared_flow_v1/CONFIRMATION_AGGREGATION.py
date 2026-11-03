"""Descriptive matched risk summaries; no fitting, inference or new selection."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow.report import csv_write

WINDOWS = ['full', 'near', 'mid', 'far1000', 'tail']
METRICS = ['MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE']


def run():
    assert c.read(c.PUBLIC / 'COMPLETE.json')['new_training_completed'] == 88
    plan = c.read(c.PUBLIC / 'CONFIRMATION_AGGREGATION_PLAN.json')
    seal = c.read(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    units = list(seal['all_units'])
    for arm in ['CPTransformer-VIQ-FAIR', 'BatteryMFormer-VIQ-FAIR']:
        for fold in c.FOLDS:
            units.append(dict(arm=arm, fold=fold, seed=42, name=f'P3_{fold}_{arm}_seed42'))
    cache = {}

    def cells(arm, fold, seeds, window):
        runs = []
        for seed in seeds:
            u = next(u for u in units if (u['arm'], u['fold'], u['seed']) == (arm, fold, seed))
            if u['name'] not in cache:
                cache[u['name']] = c.read(c.PRIVATE / 'evaluations' / u['name'] / 'target_cells.json')
            runs.append({r['battery_id']: r for r in cache[u['name']] if r['window'] == window})
        assert all(set(runs[0]) == set(r) for r in runs)
        result = {}
        for name in sorted(runs[0]):
            assert len({r[name]['points'] for r in runs}) == 1
            result[name] = dict(points=runs[0][name]['points'],
                **{k: float(np.mean([r[name][k] for r in runs])) for k in METRICS})
        return result

    rows = []
    joint = []
    for group, seeds in plan['seed_groups'].items():
        for candidate, control in plan['pairs']:
            for fold in c.FOLDS:
                for w in WINDOWS:
                    s, u = cells(candidate, fold, seeds, w), cells(control, fold, seeds, w)
                    assert set(s) == set(u)
                    names = sorted(s)
                    row = dict(group=group, seeds='/'.join(map(str, seeds)), candidate=candidate,
                        control=control, fold=fold, window=w, cells=len(names),
                        points=sum(s[i]['points'] for i in names))
                    for k in METRICS:
                        row['candidate_' + k] = float(np.mean([s[i][k] for i in names])) if names else None
                        row['control_' + k] = float(np.mean([u[i][k] for i in names])) if names else None
                    for k in ['MAPE', 'MAE', 'RMSE']:
                        row[k + '_gain'] = float(np.mean([u[i][k]-s[i][k] for i in names])) if names else None
                        row[k + '_improved_cells'] = sum(u[i][k] > s[i][k] for i in names)
                        row[k + '_tied_cells'] = sum(u[i][k] == s[i][k] for i in names)
                    rows.append(row)
                sn, un = cells(candidate, fold, seeds, 'near'), cells(control, fold, seeds, 'near')
                sf, uf = cells(candidate, fold, seeds, 'far1000'), cells(control, fold, seeds, 'far1000')
                names = sorted(set(sn) & set(un) & set(sf) & set(uf))
                dn = np.asarray([un[i]['MAE']-sn[i]['MAE'] for i in names])
                df = np.asarray([uf[i]['MAE']-sf[i]['MAE'] for i in names])
                joint.append(dict(group=group, seeds='/'.join(map(str, seeds)), candidate=candidate,
                    control=control, fold=fold, cells=len(names),
                    both_improved=int(((dn > 0) & (df > 0)).sum()),
                    both_worse=int(((dn < 0) & (df < 0)).sum()),
                    near_good_far_bad=int(((dn > 0) & (df < 0)).sum()),
                    near_bad_far_good=int(((dn < 0) & (df > 0)).sum()),
                    near_MAE_gain=float(dn.mean()) if names else None,
                    far_MAE_gain=float(df.mean()) if names else None))
    csv_write('CONFIRMATION_MATCHED_COMPARISONS', rows)
    csv_write('CONFIRMATION_NEAR_FAR_SAME_CELL', joint)
    c.write(c.PUBLIC / 'CONFIRMATION_AGGREGATION_COMPLETION.json', dict(
        status='DESCRIPTIVE_REPORTING_ONLY', plan_sha256=c.sha(c.PUBLIC / 'CONFIRMATION_AGGREGATION_PLAN.json'),
        script_sha256=c.sha(Path(__file__)), new_optimizer_updates=0, new_model_forward_calls=0,
        new_model_selections=0, primary_tables_replaced=False, new_confidence_intervals=0,
        seeds_averaged_as_paired_cell_risks_not_ensemble_predictions=True))
    print('CONFIRMATION_MATCHED_AGGREGATION_COMPLETE', len(rows), len(joint), flush=True)


if __name__ == '__main__':
    run()
