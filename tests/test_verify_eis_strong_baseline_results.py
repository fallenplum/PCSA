"""Only artificial NumPy arrays / JSON receipts; zero fits or model calls."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest


PATH = Path(__file__).resolve().parents[1] / 'scripts/autonomous_research_20261020/verify_eis_strong_baseline_results.py'
spec = importlib.util.spec_from_file_location('independent_eis_verifier_test', PATH)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def artificial_folds():
    result = np.empty(24, int); random = np.random.default_rng(2024)
    for channel in range(8):
        result[random.permutation(np.arange(3 * channel, 3 * channel + 3))] = [0, 1, 2]
    return result


def artificial_product():
    p = dict(prefix_q=np.full((24, 21), 30.), prefix_q_mask=np.ones((24, 21), bool),
             targets=np.full((24, 96), 30.), target_mask=np.ones((24, 96), bool),
             future_actions=np.full((24, 96, 3), 35.), future_actions_mask=np.ones((24, 96, 3), bool),
             cell_qualification=np.ones(24, bool))
    p['prefix_q_mask'][0, 1:5] = False
    p['future_actions'][:, :, 2] = np.tile([35., 87.5, 140.], 32)
    p['conditional_query_mask'] = p['target_mask'].copy()
    meta = [dict(index=i, channel=f'ARTIFICIAL_{i // 3}') for i in range(24)]
    folds = artificial_folds()
    return p, meta, folds


def artificial_pack(p):
    pack = dict(targets=p['targets'].copy(), mask=p['conditional_query_mask'].copy(),
                input_support=np.minimum.accumulate(p['future_actions_mask'].all(axis=2), axis=1))
    for key in v.RAW_KEYS:
        if key.startswith('RIDGE'):
            error = 4 if '_HEIS_' in key else 3
        elif key.startswith('ET'):
            error = 1 if '_HEIS_' in key else 2
        else:
            error = (1.5 if '_HEIS_' in key else 2) * (1 if key.endswith('42') else -1)
        pack[key] = p['targets'] + error
        pack[key][~pack['input_support']] = np.nan
    pack.update(v.direct_forecasts(p))
    return pack


def test_error_units_zero_target_and_window_specific_shape():
    y = np.full((24, 96), 10.); mask = np.ones((24, 96), bool)
    e = np.broadcast_to(np.r_[np.tile([-2., 2.], 16), np.repeat(3., 32), np.repeat(-1., 32)], (24, 96)).copy()
    y[0, 0] = 0
    near = v.cell_errors(y + e, y, mask, 'near')[0]
    middle = v.cell_errors(y + e, y, mask, 'middle')[0]
    assert near['mae'] == 2 and near['mse'] == 4 and near['level_mse'] == 0 and near['residual_mse'] == 4
    assert near['support'] == 32 and near['positive_target_support'] == 31 and near['mape'] == pytest.approx(20)
    assert middle['level_mse'] == 9 and middle['residual_mse'] == 0
    for window in v.WINDOWS:
        for row in v.cell_errors(y + e, y, mask, window):
            assert row['mse'] == pytest.approx(row['level_mse'] + row['residual_mse'], abs=1e-12)


def test_invalid_supported_values_fail_while_masked_values_are_not_scored():
    y = np.ones((24, 96)); mask = np.ones((24, 96), bool); p = y.copy()
    y[0, 0] = np.nan; mask[0, 0] = False; p[0, 0] = np.nan
    assert v.cell_errors(p, y, mask, 'full')[0]['support'] == 95
    mask[0, 0] = True
    with pytest.raises(ValueError, match='NONFINITE'):
        v.cell_errors(p, y, mask, 'full')


def test_seed_risk_average_keeps_level_error_without_prediction_ensemble():
    y = np.ones((24, 96)); mask = np.ones((24, 96), bool)
    result = v.merge_seed_risks([v.cell_errors(y + 2, y, mask, 'full'), v.cell_errors(y - 2, y, mask, 'full')])
    assert result[0]['bias'] == 0 and result[0]['mse'] == 4 and result[0]['level_mse'] == 4
    assert v.summarize(result)['rmse'] == 2


def test_channel_cluster_pairing_and_missing_far_support():
    y = np.ones((24, 96)); mask = np.ones((24, 96), bool); channels = [str(i // 3) for i in range(24)]
    a = v.cell_errors(y + 2, y, mask, 'far'); b = v.cell_errors(y + 1, y, mask, 'far')
    pair = v.paired_uncertainty(a, b, channels)
    assert pair['ci95_mAh'] == [1., 1.] and pair['improved_cells'] == 24 and pair['bootstrap_replicates'] == 20_000
    a[0]['support'] = b[0]['support'] = 0
    assert v.paired_uncertainty(a, b, channels)['status'] == 'INCONCLUSIVE_FIXED_CELL_SUPPORT'
    b[1]['support'] -= 1
    with pytest.raises(ValueError, match='PAIR_SUPPORT'):
        v.paired_uncertainty(a, b, channels)


def test_fixed_rate_gate_does_not_omit_layers_or_rescue_failed_primary():
    p, meta, folds = artificial_product(); expected, detail = v.reconstruct(p, artificial_pack(p), meta, folds)
    assert expected['gate']['status'] == 'RETAIN_CONDITIONAL_INFORMATION_CANDIDATE'
    rates = deepcopy(detail['rate_records'])
    rates.pop('ge3')
    with pytest.raises(ValueError, match='ALL_RATE'):
        v.retention_gate(detail['mean_seed_risks'], [r['channel'] for r in meta], rates)
    rates = deepcopy(detail['rate_records'])
    for rows in rates['ge3'].values():
        for row in rows[7:]:
            row['support'] = 0
    gate = v.retention_gate(detail['mean_seed_risks'], [r['channel'] for r in meta], rates)
    assert gate['status'] == 'INCONCLUSIVE_FIXED_SUPPORT' and gate['rate_strata']['ge3']['cells'] == 7
    risks = deepcopy(detail['mean_seed_risks']); risks['ET_HEIS']['far'] = deepcopy(risks['ET_H']['far'])
    assert v.retention_gate(risks, [r['channel'] for r in meta], detail['rate_records'])['status'] == 'STOP_EIS_QUALIFICATION'


def test_direct_ols_uses_actual_stale_anchor_coordinate():
    p, _, _ = artificial_product(); p['prefix_q'][0] = np.arange(21, dtype=float)
    p['prefix_q_mask'][0] = True; p['prefix_q_mask'][0, 20] = False
    prediction = v.direct_forecasts(p)
    assert prediction['persistence'][0, 0] == 19 and prediction['prefix_OLS'][0, 0] == 21


def test_all_models_windows_and_no_input_tail_with_missing_targets():
    p, meta, folds = artificial_product()
    p['targets'][0, 0] = 0
    p['target_mask'][:, 90:] = False
    p['future_actions_mask'][:, 94:] = False
    p['conditional_query_mask'] = p['target_mask'] & np.minimum.accumulate(p['future_actions_mask'].all(axis=2), axis=1)
    pack = artificial_pack(p)
    expected, detail = v.reconstruct(p, pack, meta, folds)
    assert len(detail['by_seed']) == 10 and len(detail['mean_seed_risks']) == 6
    assert expected['per_h']['ET_H_S2024'][90]['support'] == 0
    assert expected['per_h']['ET_H_S2024'][90]['mae_mAh'] is None
    assert expected['aggregates']['MLP_H']['full']['level_mse'] == 4
    bad = deepcopy(pack); bad['ET_H_S2024'][:, 90:94] = np.nan
    with pytest.raises(ValueError, match='INPUT_SUPPORTED'):
        v.reconstruct(p, bad, meta, folds)
    bad = deepcopy(pack); bad['mask'][0, 0] = False
    with pytest.raises(ValueError, match='PACK_SUPPORT'):
        v.reconstruct(p, bad, meta, folds)


def test_difference_table_rejects_key_type_and_numeric_drift():
    audit = v.Comparisons()
    audit.compare({'value': 1., 'count': 2, 'none': None}, {'value': 1. + 1e-12, 'count': 2, 'none': None})
    assert audit.checked == 3 and not audit.failures
    audit.compare({'value': 1.}, {'value': 2.})
    audit.compare({'count': 2}, {'count': 2.})
    audit.compare({'required': None}, {})
    assert len(audit.failures) == 3


def artificial_ledger(root):
    private, public = root / 'private', root / 'public'
    private.mkdir(); public.mkdir(); (private / 'LOCK.json').write_text('{}')
    units, manifest = v.registered_units(); v.write_json(private / 'UNITS.json', units); v.write_json(private / 'FIT_MANIFEST.json', manifest)
    folds = artificial_folds()
    lock = dict(initial_MLP_sha256={'42': 'ARTIFICIAL_SEED42', '3407': 'ARTIFICIAL_SEED3407'})
    for unit in units:
        directory = private / unit['uid']; directory.mkdir(); fits = []
        outer = np.flatnonzero(folds != unit['fold']).tolist(); inner_folds = sorted(set(folds[outer].tolist()))
        for candidate, parameter in enumerate(unit['parameters']):
            for inner, fold in enumerate(inner_folds):
                spec_value = dict(family=unit['family'], seed=unit['seed'])
                metadata = dict(validation_mae_mAh=float(candidate + 1), selected_epoch=inner + 2,
                                logical_model_fits=1, spec=spec_value, optimizer_updates=0,
                                initial_state_sha256=lock['initial_MLP_sha256'].get(str(unit['seed'])))
                fit = dict(tag=f'C{candidate}_I{inner}', status='COMPLETE', parameter=parameter,
                           fit_cells=[i for i in outer if folds[i] != fold], val_cells=[i for i in outer if folds[i] == fold],
                           spec=spec_value, metadata=metadata, restoration_max_abs_mAh=0.)
                fits.append(fit)
        epochs = 3 if unit['family'] == 'MLP' else None
        spec_value = dict(family=unit['family'], seed=unit['seed'])
        metadata = dict(logical_model_fits=1, spec=spec_value, optimizer_updates=0, epochs_run=epochs,
                        selected_epoch=epochs, initial_state_sha256=lock['initial_MLP_sha256'].get(str(unit['seed'])))
        fits.append(dict(tag='FINAL', status='COMPLETE', parameter=unit['parameters'][0], fit_cells=outer,
                         val_cells=None, spec=spec_value, metadata=metadata, restoration_max_abs_mAh=0.))
        for fit in fits:
            (directory / fit['tag']).mkdir(); v.write_json(directory / fit['tag'] / 'DONE.json', fit)
        receipt = dict(status='COMPLETE', unit=unit, fits=fits, completed_fits=len(fits), selected_candidate=0,
                       final_epochs=epochs, inner_candidate_macro_mae_mAh=[float(i + 1) for i in range(len(unit['parameters']))])
        v.write_json(directory / 'DONE.json', receipt)
        v.write_json(public / f"UNIT_{unit['index']:02d}.json", dict(
            status='COMPLETE_SOURCE_TRAINING_UNIT', unit_id=unit['uid'], unit_index=unit['index'],
            completed_fits=len(fits), inner_fits=len(fits) - 1, final_fits=1, OOF_predictions=0, optimizer_updates=0,
            private_unit_receipt_sha256=v.sha(directory / 'DONE.json'), private_lock_sha256=v.sha(private / 'LOCK.json')))
    return private, public, lock, folds


def test_108_ledger_recount_and_wrong_inner_role_are_detected(tmp_path):
    private, public, lock, folds = artificial_ledger(tmp_path)
    count, inference = v.ledger_audit(private, public, lock, folds)
    assert count['formal_fits_completed'] == 108 and count['source_units_completed'] == 24 and len(inference) == 24
    unit = v.registered_units()[0][0]; directory = private / unit['uid']
    receipt = v.read_json(directory / 'DONE.json'); receipt['fits'][0]['fit_cells'].append(0)
    v.write_json(directory / 'DONE.json', receipt)
    public_receipt = v.read_json(public / 'UNIT_00.json'); public_receipt['private_unit_receipt_sha256'] = v.sha(directory / 'DONE.json')
    v.write_json(public / 'UNIT_00.json', public_receipt)
    with pytest.raises(ValueError, match='INNER_FIT_ROLE'):
        v.ledger_audit(private, public, lock, folds)


def test_verifier_imports_only_standard_library_and_numpy():
    import ast
    tree = ast.parse(PATH.read_text(encoding='utf-8'))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.module or '').split('.')[0])
    assert set(imports) <= {'__future__', 'argparse', 'hashlib', 'json', 'math', 'pathlib', 'numpy'}


def test_balanced_but_unregistered_split_and_extra_fit_directory_fail(tmp_path):
    p, meta, folds = artificial_product()
    shifted = (folds + 1) % 3
    with pytest.raises(ValueError, match='REGISTERED_FOLD_SEED'):
        v.reconstruct(p, artificial_pack(p), meta, shifted)
    private, public, lock, folds = artificial_ledger(tmp_path)
    (private / v.registered_units()[0][0]['uid'] / 'UNREGISTERED_EXTRA_FIT').mkdir()
    with pytest.raises(ValueError, match='UNREGISTERED_FIT'):
        v.ledger_audit(private, public, lock, folds)
