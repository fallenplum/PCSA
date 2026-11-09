"""Offline component oracles over the existing SR-111 ten-seed predictions."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from scripts.viq10lodo import common as c
from scripts.viq10lodo_seed_extension import common as extension
from scripts.signal_only_4lodo_epo import metrics

STAGE = 'viq_only_10lodo_anchor_delta_oracle_v1'
PRIVATE = c.ROOT / '.cache' / STAGE
PUBLIC = c.ROOT / 'results' / STAGE
REPORT = c.ROOT / 'report' / STAGE
SEEDS = (42, 111, 555, 777, 1234, 2024, 2025, 2026, 3407, 31415)
VARIANTS = ('original_paired', 'true_anchor_fixed_predicted_change', 'predicted_anchor_true_change')
RISKS = ('MAPE', 'MAE', 'RMSE', 'signed_bias')


def native(values):
    return (np.float32(.8) + np.float32(.2) * values.astype(np.float32)).astype(np.float64)


def metric(error, truth):
    return dict(MAE=float(np.mean(np.abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
                MAPE=float(100*np.mean(np.abs(error)/truth)), signed_bias=float(np.mean(error)))


def historical_units():
    return [(context, unit) for context in (c, extension) for unit in context.units()
            if unit['arm'] == 'SR-111']


def generate():
    started = time.time()
    for path in (PRIVATE, PUBLIC, REPORT):
        path.mkdir(parents=True, exist_ok=True)
    lock_path = REPORT / 'DIAGNOSTIC_LOCK.json'
    specification = dict(status='FROZEN_BEFORE_COMPONENT_ORACLE_ANALYSIS',
        code_sha256=c.sha(Path(__file__)), model='existing_SR111', seeds=list(SEEDS),
        main_cohort=576, prefix_coordinates='provided_record_not_certified_physical_cycle',
        anchor_support='original_anchor_capacity_state_equals_1_at_record100',
        variants=list(VARIANTS), windows=metrics.WINDOWS,
        arithmetic='native_FP64_after_original_FP32_encoded_to_native_transform',
        aggregation='battery_mean_of_ten_seed_risks_then_domain_mean_then_equal_domains',
        original_main_scores_modified=False, deployment_model=False, new_optimizer_updates=0,
        source_or_target_model_selection=False, target_truth_only_in_offline_diagnostics=True,
        unix=time.time())
    if not lock_path.exists():
        c.write(lock_path, specification)
    assert c.read(lock_path)['code_sha256'] == specification['code_sha256']
    units = historical_units()
    assert len(units) == 100
    rows, components, authentication = [], [], []
    support, maximum_identity_difference = {}, 0.0
    for fold in c.FOLDS:
        predictions, anchors, ids, truth, mask, true_anchor, anchor_valid = {}, {}, None, None, None, None, None
        for context, unit in units:
            if unit['fold'] != fold:
                continue
            path = context.PRIVATE / 'evaluations' / unit['name'] / 'target.npz'
            receipt_path = context.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
            receipt = c.read(receipt_path)
            assert c.sha(path) == receipt['outputs']['target']['archive_sha256']
            with np.load(path, allow_pickle=False) as archive:
                scored, old_rows = metrics.score(archive['prediction'], archive['target_encoded'],
                    archive['score_mask'], archive['domains'], archive['ids'])
                for window in metrics.WINDOWS:
                    for risk in ('MAPE', 'MAE', 'RMSE'):
                        old = receipt['outputs']['target']['scoring'][window][risk]
                        if old is not None:
                            assert abs(scored[window][risk] - old) < 1e-10
                actual_truth = native(archive['target_encoded'])
                actual_mask = archive['score_mask'] & (np.arange(5000)[None, :] >= 100) & (actual_truth > .01)
                actual_ids = archive['ids'].astype(str)
                actual_anchor = native(archive['anchor_label_encoded'])
                actual_valid = archive['anchor_capacity_state'] == 1
                if ids is None:
                    ids, truth, mask = actual_ids, actual_truth, actual_mask
                    true_anchor, anchor_valid = actual_anchor, actual_valid
                else:
                    for a, b in ((ids, actual_ids),(truth,actual_truth),(mask,actual_mask),
                                 (true_anchor,actual_anchor),(anchor_valid,actual_valid)):
                        np.testing.assert_array_equal(a,b)
                predictions[unit['seed']] = native(archive['prediction'])
                anchors[unit['seed']] = native(archive['learned_anchor'])
                rows.extend(dict(row, seed=unit['seed'], fold=fold, variant='original_all576') for row in old_rows)
                authentication.append(dict(unit=unit, archive_sha256=c.sha(path), receipt_sha256=c.sha(receipt_path)))
        assert set(predictions) == set(anchors) == set(SEEDS)
        directory = PRIVATE / 'arrays'
        directory.mkdir(parents=True, exist_ok=True)
        c.save_npz(directory / (fold+'.npz'), ids=ids, truth=truth, mask=mask,
            true_anchor=true_anchor, anchor_valid=anchor_valid, seeds=np.array(SEEDS),
            prediction=np.stack([predictions[seed] for seed in SEEDS]),
            anchor=np.stack([anchors[seed] for seed in SEEDS]))
        support[fold] = dict(main_cells=len(ids), oracle_eligible=int(anchor_valid.sum()),
                             unavailable_true_anchor=int((~anchor_valid).sum()))
        for seed in SEEDS:
            for index, name in enumerate(ids):
                if not anchor_valid[index]:
                    continue
                prediction, actual = predictions[seed][index], truth[index]
                anchor_error = float(anchors[seed][index] - true_anchor[index])
                predicted_change = prediction - anchors[seed][index]
                actual_change = actual - true_anchor[index]
                change_error = predicted_change - actual_change
                original_error = prediction - actual
                anchor_oracle_error = (true_anchor[index] + predicted_change) - actual
                change_oracle_error = (anchors[seed][index] + actual_change) - actual
                for window,(left,right) in metrics.WINDOWS.items():
                    valid = mask[index].copy();valid[:left-1]=False;valid[right:]=False
                    if not valid.any():
                        continue
                    maximum_identity_difference = max(maximum_identity_difference,
                        float(np.max(np.abs(anchor_oracle_error[valid]-change_error[valid]))),
                        float(np.max(np.abs(change_oracle_error[valid]-anchor_error))),
                        float(np.max(np.abs(original_error[valid]-anchor_error-change_error[valid]))))
                    errors = (original_error, anchor_oracle_error, change_oracle_error)
                    for variant,error in zip(VARIANTS,errors):
                        rows.append(dict(variant=variant,fold=fold,battery_id=str(name),seed=seed,
                                         window=window,points=int(valid.sum()),**metric(error[valid],actual[valid])))
                    comp = dict(fold=fold,battery_id=str(name),seed=seed,window=window,
                        true_anchor=float(true_anchor[index]), predicted_anchor=float(anchors[seed][index]),
                        anchor_error=anchor_error, change_bias=float(change_error[valid].mean()),
                        change_MAE=float(np.abs(change_error[valid]).mean()),
                        change_MSE=float(np.mean(change_error[valid]**2)),anchor_MSE=anchor_error**2,
                        cross_term=2*anchor_error*float(change_error[valid].mean()),
                        original_MSE=float(np.mean(original_error[valid]**2)))
                    assert abs(comp['original_MSE']-comp['anchor_MSE']-comp['cross_term']-comp['change_MSE'])<1e-12
                    components.append(comp)
        print('ORACLE_FOLD_COMPLETE',fold,support[fold],flush=True)
    assert sum(row['main_cells'] for row in support.values()) == 576
    assert maximum_identity_difference < 1e-12
    c.write(PRIVATE / 'PER_BATTERY_SEED_WINDOW_RISKS.json', rows)
    c.write(PRIVATE / 'PER_BATTERY_SEED_COMPONENTS.json', components)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['variant'],row['fold'],row['window'],row['battery_id'])].append(row)
    averaged = {}
    for key,values in grouped.items():
        assert len(values)==10 and {value['seed'] for value in values}==set(SEEDS)
        averaged[key] = dict(points=values[0]['points'],**{risk:float(np.mean([value[risk] for value in values])) for risk in RISKS})
    c.write(PRIVATE / 'PER_BATTERY_MEAN10.json', [dict(variant=k[0],fold=k[1],window=k[2],battery_id=k[3],**v) for k,v in averaged.items()])
    variants = ('original_all576',*VARIANTS)
    domains, overall, comparisons = {}, {}, {}
    for variant in variants:
        domains[variant] = {}
        for fold in c.FOLDS:
            domains[variant][fold] = {}
            for window in metrics.WINDOWS:
                values=[value for key,value in averaged.items() if key[:3]==(variant,fold,window)]
                domains[variant][fold][window] = dict(cells=len(values),points=sum(value['points'] for value in values),
                    **{risk:float(np.mean([value[risk] for value in values])) if values else None for risk in RISKS})
        overall[variant] = {window:{risk:float(np.mean([domains[variant][fold][window][risk] for fold in c.FOLDS
                                         if domains[variant][fold][window]['cells']])) for risk in RISKS} for window in metrics.WINDOWS}
    for variant in VARIANTS[1:]:
        comparisons[variant] = {}
        for fold in c.FOLDS:
            comparisons[variant][fold] = {}
            for window in metrics.WINDOWS:
                names=[key[3] for key in averaged if key[:3]==('original_paired',fold,window)]
                gains={risk:[averaged[('original_paired',fold,window,name)][risk]-averaged[(variant,fold,window,name)][risk]
                             for name in names] for risk in ('MAPE','MAE','RMSE')}
                comparisons[variant][fold][window] = dict(cells=len(names),
                    risk_reduction={risk:float(np.mean(values)) if values else None for risk,values in gains.items()},
                    improved_MAE=sum(value>0 for value in gains['MAE']),worsened_MAE=sum(value<0 for value in gains['MAE']),
                    equal_MAE=sum(value==0 for value in gains['MAE']))
    summary = dict(status='COMPLETE',existing_prediction_units=100,main_cells=576,
        oracle_cells=sum(row['oracle_eligible'] for row in support.values()),support=support,
        seeds=list(SEEDS),domains=domains,overall=overall,comparisons=comparisons,
        maximum_component_identity_difference=maximum_identity_difference,new_optimizer_updates=0,
        deployment_model=False,formal_baseline_ranking=False,original_main_table_modified=False,
        oracle_guaranteed_improvement=False,seconds=time.time()-started)
    c.write(PUBLIC / 'FINAL_SUMMARY.json',summary)
    c.write(PUBLIC / 'ARRAY_AUTHENTICATION.json',dict(status='PASS',units=authentication,
        source='existing_100_SR111_prediction_archives',score_and_cohort_replayed=True,
        maximum_component_identity_difference=maximum_identity_difference))
    lines=['# 逐电池anchor与未来增量oracle诊断','','两项oracle均为离线分量替换，真实信息仅用于诊断。原主评分保留576块，oracle配对队列只使用第100条anchor具有原合法支持的电池。每电池先平均十种子风险，再域内平均。','',
           '| 域 | 配对电池 | 原始MAPE % | 真anchor固定预测增量 | 预测anchor真实增量 | 真anchor后MAE改善/变差电池 |',
           '|---|---:|---:|---:|---:|---:|']
    for fold in c.FOLDS:
        original=domains[VARIANTS[0]][fold]['full'];a=domains[VARIANTS[1]][fold]['full'];d=domains[VARIANTS[2]][fold]['full'];comp=comparisons[VARIANTS[1]][fold]['full']
        lines.append(f"| {fold} | {original['cells']} | {original['MAPE']:.5f} | {a['MAPE']:.5f} | {d['MAPE']:.5f} | {comp['improved_MAE']}/{comp['worsened_MAE']} |")
    lines+=['','单独替换真实分量可能解除原有误差抵消，因此oracle结果可以恶化。它刻画特定分量修正的剩余误差，不提供误差必然下降的数学保证。双方同时置真只作为零误差恒等式核验。','',
            'JSON保留六窗口、逐域支持与改善计数。逐电池真实anchor、预测anchor、变化量、误差分解、预测及mask留在私有工件。不同窗口的电池支持数单列，所有oracle与原始预测均在相同配对子集内比较。']
    (REPORT / 'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('ALL100_SR111_COMPONENT_ORACLES_COMPLETE',flush=True)


if __name__ == '__main__':
    generate()
