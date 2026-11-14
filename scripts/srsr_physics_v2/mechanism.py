"""Fixed-weight, source-only physical routing and original-Flow diagnostics."""
from __future__ import annotations

from collections import defaultdict
import csv
import gc
import hashlib
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.stats import rankdata
import torch

from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.model import parameter_hash

from . import data, runtime
from .model import build_for_runtime


RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
INTERVENTIONS = ('ORIGINAL', 'PHYSICS_TRAIN_MEDIAN_VALUES_RECIPIENT_MASK',
                 'PHYSICS_SAME_SOURCE_COMPATIBLE_DONOR_VALUES_RECIPIENT_MASK')
INPUTS = ('raw', 'point_mask', 'reference', 'features')
OPERATORS = ('delta', 'B', 'C', 'content', 'gate', 'valid', 'kernel', 'write', 'decay', 'state_readout')
BEHAVIORS = ('delta_mean', 'retention_mean', 'kernel_frobenius', 'write_norm_mean', 'readout_norm_mean')


def _mean(values):
    values = np.asarray([np.nan if value is None else value for value in values], dtype=np.float64)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else None


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _subset(pack, positions):
    count = len(pack['ids'])
    return {key: np.array(value[positions], copy=True)
            if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == count
            and key != 'query_records' else value for key, value in pack.items()}


def _tensor_inputs(pack, positions, device):
    return {key: torch.as_tensor(np.array(pack[key][positions], copy=True), device=device) for key in INPUTS}


def _conditions(features):
    # Matching uses the fully observed K100 prefix, including early G0 geometry.
    group = features[:, :20, :12]
    observed = group[..., 6:] == 1
    denominator = observed.sum(axis=1)
    return np.divide(np.where(observed, group[..., :6], 0.).sum(axis=1, dtype=np.float64),
                     denominator, out=np.full(denominator.shape, np.nan), where=denominator > 0)


def intervention_inputs(pack, train, intervention):
    changed = {key: np.array(pack[key], copy=True) for key in INPUTS}
    eligible = np.ones(len(pack['ids']), dtype=bool)
    reasons = np.full(len(eligible), 'DIAGNOSABLE', dtype=object)
    donors = np.full(len(eligible), '', dtype=object)
    values = changed['features'].reshape(-1, 100, 4, 12)
    if intervention == 'PHYSICS_TRAIN_MEDIAN_VALUES_RECIPIENT_MASK':
        # The registered robust scaler maps each source-train median to zero.
        values[..., :6] = 0.
        eligible = (values[..., 6:] == 1).any(axis=(1, 2, 3))
        reasons[~eligible] = 'NO_OBSERVED_PHYSICAL_VALUES'
    elif intervention == 'PHYSICS_SAME_SOURCE_COMPATIBLE_DONOR_VALUES_RECIPIENT_MASK':
        source = np.asarray(train['features']).reshape(-1, 100, 4, 12)
        conditions = _conditions(pack['features'])
        donor_conditions = _conditions(train['features'])
        for index, cell_id in enumerate(pack['ids']):
            needed = values[index, ..., 6:] == 1
            ranked = []
            for donor in np.flatnonzero(np.asarray(train['domains']).astype(str) == str(pack['domains'][index])):
                donor_id = str(train['ids'][donor])
                if donor_id == str(cell_id) or np.any(needed & (source[donor, ..., 6:] != 1)):
                    continue
                common = np.isfinite(conditions[index]) & np.isfinite(donor_conditions[donor])
                distance = float(np.mean((conditions[index, common] - donor_conditions[donor, common]) ** 2)) if common.any() else 0.
                ranked.append((distance, hashlib.sha256(donor_id.encode()).hexdigest(), int(donor)))
            if not ranked or not needed.any():
                eligible[index] = False
                reasons[index] = 'NO_COMPATIBLE_SAME_SOURCE_DONOR' if needed.any() else 'NO_OBSERVED_PHYSICAL_VALUES'
                continue
            donor = min(ranked)[2]
            values[index, ..., :6] = np.where(needed, source[donor, ..., :6], 0.)
            donors[index] = str(train['ids'][donor])
    elif intervention != 'ORIGINAL':
        raise ValueError('UNREGISTERED_PHYSICAL_INTERVENTION')
    assert np.array_equal(changed['features'].reshape(-1, 100, 4, 12)[..., 6:],
                          np.asarray(pack['features']).reshape(-1, 100, 4, 12)[..., 6:])
    for key in ('raw', 'reference', 'point_mask'):
        assert np.array_equal(changed[key], pack[key]), 'INTERVENTION_CHANGED_RECIPIENT_VIQ_OR_SUPPORT'
    return changed, eligible, reasons.astype(str), donors.astype(str)


def _independent_kernel(details):
    delta, a, b, c = (details[key].double() for key in ('delta', 'A', 'B', 'C'))
    valid = details['valid']
    delta = torch.where(valid[..., None], delta, 0.)
    cumulative = delta.transpose(1, 2).cumsum(dim=-1)
    duration = cumulative[..., :, None] - cumulative[..., None, :]
    causal = torch.ones((15, 15), device=delta.device, dtype=torch.bool).tril()
    duration = torch.where(causal, duration, 0.)
    inner = torch.einsum('btn,bjn->btj', c, b)[:, None]
    result = delta.transpose(1, 2)[..., None, :] * inner * torch.exp(a[None, :, None, None] * duration)
    support = causal[None, None] & valid[:, None, :, None] & valid[:, None, None, :]
    return torch.where(support, result, 0.)


def captured_forward(model, pack, device, microbatch=4):
    model.eval()
    model.capture_selection, model.capture_operator_grad = True, False
    pieces = defaultdict(list)
    maximum_kernel_error, maximum_reconstruction_error = 0., 0.
    with torch.no_grad():
        for start in range(0, len(pack['raw']), microbatch):
            inputs = _tensor_inputs(pack, slice(start, start + microbatch), device)
            output = model(**inputs, return_context=True)
            count = len(inputs['raw'])
            details = model.selection_details
            assert details['valid'].shape == (count * len(RECORDS) * 2, 15)
            independent = _independent_kernel(details)
            difference = float((independent - details['kernel'].double()).abs().max())
            maximum_kernel_error = max(maximum_kernel_error, difference)
            if not torch.allclose(independent, details['kernel'].double(), atol=2e-6, rtol=1e-5):
                raise RuntimeError('INDEPENDENT_KERNEL_RECONSTRUCTION_FAILED')
            maximum_reconstruction_error = max(maximum_reconstruction_error, float(details['reconstruction_error']))
            for name in OPERATORS:
                array = details[name].detach().cpu().numpy()
                pieces[name].append(array.reshape(count, len(RECORDS), 2, *array.shape[1:]))
            context = output['context']
            for name, value in (('queries', output['queries']), ('anchor', output['anchor']),
                                ('state', context['state']), ('future', context['future']),
                                ('rate', context['theta_f'][0]), ('mean', context['theta_f'][1])):
                pieces[name].append(value.detach().cpu().numpy())
    result = {name: np.concatenate(arrays) for name, arrays in pieces.items()}
    for name, array in result.items():
        if not np.isfinite(array).all():
            raise RuntimeError('NONFINITE_SOURCE_DIAGNOSTIC_' + name)
    result['maximum_kernel_replay_abs_error'] = np.asarray(maximum_kernel_error)
    result['maximum_state_reconstruction_error'] = np.asarray(maximum_reconstruction_error)
    model.capture_selection = False
    return result


def _cell_behaviors(operators, cell):
    # Only capture slots and legal patches contribute to each descriptive mean.
    observed = operators['valid'][cell].astype(bool)
    result = {name: None for name in BEHAVIORS}
    if not observed.any():
        return result
    result['delta_mean'] = float(operators['delta'][cell][observed].mean())
    result['retention_mean'] = float(operators['decay'][cell][observed].mean())
    kernels = operators['kernel'][cell]
    sequence_valid = observed.any(axis=-1)
    result['kernel_frobenius'] = float(np.linalg.norm(kernels, axis=(-2, -1))[sequence_valid].mean())
    result['write_norm_mean'] = float(np.linalg.norm(operators['write'][cell][observed].reshape(int(observed.sum()), 4, -1), axis=-1).mean())
    result['readout_norm_mean'] = float(np.linalg.norm(operators['state_readout'][cell][observed], axis=-1).mean())
    return result


def _operator_rows(operators, pack, unit, intervention, eligible):
    rows = []
    for cell, cell_id in enumerate(pack['ids']):
        for position, record in enumerate(RECORDS):
            for phase in range(2):
                valid = operators['valid'][cell, position, phase].astype(bool)
                for head in range(4):
                    row = dict(unit=unit['name'], fold=unit['fold'], arm=unit['arm'], seed=unit['seed'],
                               battery_id=str(cell_id), domain=str(pack['domains'][cell]), record=record,
                               phase=phase, head=head, intervention=intervention,
                               valid_patches=int(valid.sum()), diagnosable=bool(eligible[cell]))
                    if valid.any():
                        kernel = operators['kernel'][cell, position, phase, head]
                        pairs = np.tril(valid[:, None] & valid[None, :])
                        row.update(
                            delta_mean=float(operators['delta'][cell, position, phase, valid, head].mean()),
                            retention_mean=float(operators['decay'][cell, position, phase, valid, head].mean()),
                            B_norm_mean=float(np.linalg.norm(operators['B'][cell, position, phase, valid], axis=-1).mean()),
                            C_norm_mean=float(np.linalg.norm(operators['C'][cell, position, phase, valid], axis=-1).mean()),
                            kernel_frobenius=float(np.linalg.norm(kernel)),
                            negative_kernel_fraction=float((kernel[pairs] < 0).mean()),
                            write_norm_mean=float(np.linalg.norm(operators['write'][cell, position, phase, valid, head].reshape(int(valid.sum()), -1), axis=-1).mean()),
                            readout_norm_mean=float(np.linalg.norm(operators['state_readout'][cell, position, phase, valid, head], axis=-1).mean()))
                    rows.append(row)
    return rows


def gradient_diagnostics(model, pack, device):
    rows = []
    for batch_number, start in enumerate(range(0, min(len(pack['ids']), 12), 4)):
        stop = min(start + 4, len(pack['ids']))
        model.zero_grad(set_to_none=True)
        model.capture_selection = model.capture_operator_grad = True
        inputs = _tensor_inputs(pack, slice(start, stop), device)
        inputs['features'].requires_grad_(True)
        output = model(**inputs)
        positions = data.original.QUERY - 1
        truth = torch.as_tensor(np.array(pack['target_encoded'][start:stop, positions], copy=True), device=device)
        observed = torch.as_tensor(np.array(pack['loss_mask'][start:stop, positions], copy=True), device=device)
        anchor = torch.as_tensor(np.array(pack['anchor_label_encoded'][start:stop], copy=True), device=device)
        anchor_mask = torch.as_tensor(np.array(pack['anchor_capacity_state'][start:stop] == 1, copy=True), device=device)
        objective = runtime.loss(output, truth, observed, anchor, anchor_mask,
                                 int(observed.sum()), int(anchor_mask.sum()))
        if not bool(torch.isfinite(objective)):
            raise RuntimeError('NONFINITE_SOURCE_GRADIENT_OBJECTIVE')
        objective.backward()
        for name in ('delta', 'B', 'C'):
            tensor = model.selection_full[name]
            gradient = tensor.grad
            if gradient is None or not bool(torch.isfinite(gradient).all()):
                raise RuntimeError('DISCONNECTED_OR_NONFINITE_ACTUAL_OPERATOR_GRADIENT_' + name)
            rows.append(dict(batch=batch_number, scope='actual_forward_operator', group=name,
                             status='ACTIVE_NONZERO' if bool((gradient != 0).any()) else 'CONNECTED_ZERO',
                             norm=float(gradient.detach().double().norm()), nonzero_elements=int((gradient != 0).sum()),
                             source_cells=stop - start, legal_query_points=int(observed.sum())))
        packed = inputs['features'].detach().reshape(stop - start, 100, 4, 12)
        gradient = inputs['features'].grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise RuntimeError('PHYSICAL_FEATURE_INPUT_GRADIENT_DISCONNECTED_OR_NONFINITE')
        feature_gradient = gradient.reshape(stop - start, 100, 4, 12)
        adapter = model.physical_v2_adapter
        for group, label in enumerate(('observed_curve', 'ICA', 'DVA', 'voltage_response_proxy')):
            availability = packed[:, :, group, 6:] == 1
            supported_gradient = feature_gradient[:, :, group, :6][availability]
            parameter_gradients = [parameter.grad for family in
                (adapter.absolute_encoder, adapter.reference_encoder, adapter.innovation_encoder)
                for parameter in family[group].parameters() if parameter.grad is not None]
            if any(not bool(torch.isfinite(value).all()) for value in parameter_gradients):
                raise RuntimeError('NONFINITE_PHYSICAL_ENCODER_GRADIENT')
            norm = float(supported_gradient.double().norm())
            rows.append(dict(batch=batch_number, scope='physical_feature_group', group=label,
                             status='EXPECTED_UNAVAILABLE' if not availability.any() else ('ACTIVE_NONZERO' if norm > 0 else 'CONNECTED_ZERO'),
                             observed_values=int(availability.sum()), norm=norm,
                             nonzero_elements=int((supported_gradient != 0).sum()),
                             encoder_gradient_norm=float(sum(float(value.detach().double().square().sum()) for value in parameter_gradients) ** .5),
                             source_cells=stop - start, legal_query_points=int(observed.sum())))
        if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()):
            raise RuntimeError('NONFINITE_MODEL_GRADIENT')
        model.capture_selection = model.capture_operator_grad = False
        del output, inputs, objective
    model.zero_grad(set_to_none=True)
    return dict(records=rows, batches=max([row['batch'] for row in rows], default=-1) + 1,
                optimizer_updates=0, missing_gradient_is_zero=False,
                objective='original_K100_encoded_query_and_anchor_MSE_full_batch_denominators',
                auxiliary_objective_not_used_for_this_diagnostic=True)


def _native(value):
    return (np.float32(.8) + np.float32(.2) * np.asarray(value, dtype=np.float32)).astype(np.float64)


def flow_diagnostics(model, original, pack, device):
    dense = metrics.dense_from_queries(original['queries'])
    predicted, truth = _native(dense), _native(pack['target_encoded'])
    predicted_anchor, true_anchor = _native(original['anchor']), _native(pack['anchor_label_encoded'])
    legal = np.asarray(pack['score_mask'], dtype=bool) & (np.arange(5000)[None] >= 100) & (truth > .01)
    queries = np.asarray(data.original.QUERY)
    tau = (queries - 100) / 1000.
    query_observed = legal[:, queries - 1]
    oracle_values = np.where(query_observed, np.asarray(pack['target_encoded'])[:, queries - 1], 0.)
    interpolation_oracle = metrics.dense_from_queries(oracle_values)
    interpolation_oracle = _native(interpolation_oracle)
    model.capture_selection = False
    with torch.no_grad():
        zero = model(**_tensor_inputs(pack, slice(0, min(4, len(pack['ids']))), device), query_records=[100])
        initial = torch.as_tensor(original['state'], device=device)
        equilibrium = torch.as_tensor(original['mean'], device=device)
        encoded_anchor = torch.as_tensor(original['anchor'], device=device)
        asymptote = encoded_anchor + model.decoder(equilibrium).squeeze(-1) - model.decoder(initial).squeeze(-1)
        native_asymptote = _native(asymptote.cpu().numpy())
    zero_error = float((zero['queries'][:, 0] - zero['anchor']).abs().max())
    rows = []
    for cell, cell_id in enumerate(pack['ids']):
        distance0 = float(np.linalg.norm(original['state'][cell] - original['mean'][cell]))
        distance = np.linalg.norm(original['future'][cell] - original['mean'][cell][None], axis=-1)
        saturation = distance / distance0 if distance0 > 0 else np.full_like(distance, np.nan)
        anchor_valid = bool(pack['anchor_capacity_state'][cell] == 1)
        oracle_support = np.zeros(5000, dtype=bool)
        for left in range(len(queries) - 1):
            if query_observed[cell, left] and query_observed[cell, left + 1]:
                oracle_support[queries[left] - 1:queries[left + 1]] = True
        oracle_support &= legal[cell]
        consecutive = legal[cell, :-2] & legal[cell, 1:-1] & legal[cell, 2:]
        adjacent = legal[cell, :-1] & legal[cell, 1:]
        truth_curvature_full = np.diff(truth[cell], n=2)
        prediction_curvature_full = np.diff(predicted[cell], n=2)
        truth_curvature = truth_curvature_full[consecutive]
        prediction_curvature = prediction_curvature_full[consecutive]
        curvature_pair = consecutive[:-1] & consecutive[1:]
        truth_sign = np.where(np.abs(truth_curvature_full) > 1e-6, np.sign(truth_curvature_full), 0.)
        prediction_sign = np.where(np.abs(prediction_curvature_full) > 1e-6, np.sign(prediction_curvature_full), 0.)
        for window, (left, right) in metrics.WINDOWS.items():
            support = legal[cell].copy()
            support[:left - 1] = False
            support[right:] = False
            row = dict(battery_id=str(cell_id), domain=str(pack['domains'][cell]), window=window,
                       points=int(support.sum()), anchor_observed=anchor_valid,
                       predicted_native_anchor=float(predicted_anchor[cell]),
                       true_native_anchor=float(true_anchor[cell]) if anchor_valid else None,
                       anchor_error=float(predicted_anchor[cell] - true_anchor[cell]) if anchor_valid else None)
            if support.any():
                error = predicted[cell, support] - truth[cell, support]
                row.update(MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.square(error).mean())),
                           signed_bias=float(error.mean()), level_MSE=float(error.mean() ** 2),
                           centered_MSE=float(np.square(error - error.mean()).mean()))
                if anchor_valid:
                    change_error = error - (predicted_anchor[cell] - true_anchor[cell])
                    row.update(change_MAE=float(np.abs(change_error).mean()), change_bias=float(change_error.mean()))
            rows.append(row)
        rows.append(dict(battery_id=str(cell_id), domain=str(pack['domains'][cell]), window='FUNCTION_SUPPORT',
                         lambda_min=float(original['rate'][cell].min()), lambda_max=float(original['rate'][cell].max()),
                         lambda_tau_max=float((original['rate'][cell, :, None] * tau[None]).max()),
                         latent_initial_distance=distance0,
                         latent_remaining_fraction_last_query=float(saturation[-1]) if distance0 > 0 else None,
                         predicted_native_asymptote=float(native_asymptote[cell]),
                         observed_adjacent_pairs=int(adjacent.sum()),
                         observed_increase_fraction=float((np.diff(truth[cell])[adjacent] > 1e-6).mean()) if adjacent.any() else None,
                         predicted_increase_fraction=float((np.diff(predicted[cell])[adjacent] > 1e-6).mean()) if adjacent.any() else None,
                         observed_curvature_triplets=int(consecutive.sum()),
                         observed_positive_curvature_fraction=float((truth_curvature > 1e-6).mean()) if consecutive.any() else None,
                         predicted_positive_curvature_fraction=float((prediction_curvature > 1e-6).mean()) if consecutive.any() else None,
                         observed_negative_curvature_fraction=float((truth_curvature < -1e-6).mean()) if consecutive.any() else None,
                         predicted_negative_curvature_fraction=float((prediction_curvature < -1e-6).mean()) if consecutive.any() else None,
                         adjacent_curvature_sign_comparisons=int(curvature_pair.sum()),
                         observed_curvature_sign_changes=int(((truth_sign[:-1] * truth_sign[1:] < 0) & curvature_pair).sum()),
                         predicted_curvature_sign_changes=int(((prediction_sign[:-1] * prediction_sign[1:] < 0) & curvature_pair).sum()),
                         oracle_points=int(oracle_support.sum()), legal_points=int(legal[cell].sum()),
                         oracle_native_MAE=float(np.abs(interpolation_oracle[cell, oracle_support] - truth[cell, oracle_support]).mean()) if oracle_support.any() else None))
    return rows, dict(tau0_anchor_maximum_encoded_error=zero_error,
                      tau0_source_cells_checked=min(4, len(pack['ids'])),
                      original_16dim_analytical_flow_unchanged=True, new_heads=0, optimizer_updates=0,
                      latent_rate_is_chemical_rate=False,
                      oracle_support='only_legal_dense_points_between_consecutive_fully_observed_fixed_query_nodes',
                      oracle_is_deployment_prediction=False, curvature_threshold_native=1e-6,
                      curve_coordinate='retained_record')


def _aggregate(rows, group_keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key) for key in group_keys)].append(row)
    excluded = set(group_keys) | {'battery_id', 'donor_id', 'unit', 'true_native_anchor',
                                  'predicted_native_anchor', 'predicted_native_asymptote'}
    result = []
    for key, values in grouped.items():
        row = dict(zip(group_keys, key))
        row['rows'] = len(values)
        row['unique_cells'] = len({value['battery_id'] for value in values if 'battery_id' in value})
        for name in set().union(*(value.keys() for value in values)) - excluded:
            numeric = [value.get(name) for value in values]
            if any(isinstance(value, (int, float, np.number)) and not isinstance(value, bool) for value in numeric if value is not None):
                row[name] = _mean([value for value in numeric if isinstance(value, (int, float, np.number))])
        result.append(row)
    return result


def _unit(binding, unit, device):
    private, public = Path(binding['private_root']), Path(binding['public_root'])
    selected_path = private / 'fits' / unit['name'] / 'selected.pt'
    receipt = data.read(public / 'fits' / (unit['name'] + '.json'))
    lock_sha, selected_sha = data.sha(binding['execution_lock']), data.sha(selected_path)
    assert receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['lock_sha256'] == lock_sha
    assert receipt['selected_checkpoint_sha256'] == selected_sha and not receipt['target_used_for_selection']
    root = private / 'P2' / unit['name']
    complete_path = root / 'COMPLETE.json'
    if complete_path.exists():
        completed = data.read(complete_path)
        assert completed['implementation_sha256'] == data.sha(__file__)
        assert completed['selected_checkpoint_sha256'] == selected_sha and completed['lock_sha256'] == lock_sha
        for filename, digest in completed['private_artifacts_sha256'].items():
            assert data.sha(root / filename) == digest
        return completed
    train = data.load(binding, unit['context'], unit['fold'], 'train')
    validation = data.load(binding, unit['context'], unit['fold'], 'val')
    positions = sorted(range(len(validation['ids'])), key=lambda index: hashlib.sha256(str(validation['ids'][index]).encode()).hexdigest())[:32]
    pack = _subset(validation, positions)
    subset_hash = hashlib.sha256('\n'.join(str(value) for value in pack['ids']).encode()).hexdigest()
    model, constructor_metadata = build_for_runtime(unit['arm'], unit['seed'], runtime.initializer(binding, unit['seed']))
    selected = torch.load(selected_path, map_location='cpu', weights_only=False)
    assert selected['unit'] == unit and selected['lock_sha256'] == lock_sha
    model.load_state_dict(selected['model'], strict=True)
    model.to(device).eval()
    before = parameter_hash(model)
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    private_cells, operator_rows, interventions = [], [], []
    baseline = None
    for intervention in INTERVENTIONS:
        changed, eligible, reasons, donors = intervention_inputs(pack, train, intervention)
        result = captured_forward(model, changed, device)
        dense = metrics.dense_from_queries(result['queries'])
        _, cell_scores = metrics.score(dense, pack['target_encoded'], pack['score_mask'], pack['domains'], pack['ids'])
        scores = {str(row['battery_id']): row for row in cell_scores if row['window'] == 'full'}
        if baseline is None:
            baseline, original_scores = result, scores
        runtime.save_array(root / (intervention + '.npz'), **result, ids=pack['ids'], domains=pack['domains'],
                           diagnosable=eligible, reasons=reasons, donor_ids=donors,
                           capture_records=np.asarray(RECORDS), physical_features=changed['features'])
        operator_rows.extend(_operator_rows(result, pack, unit, intervention, eligible))
        pair_rows = []
        for cell, cell_id in enumerate(pack['ids']):
            cell_id = str(cell_id)
            base_kernel, changed_kernel = baseline['kernel'][cell], result['kernel'][cell]
            kernel_change = float(np.linalg.norm(changed_kernel - base_kernel))
            behavior = _cell_behaviors(result, cell)
            row = dict(unit=unit['name'], fold=unit['fold'], arm=unit['arm'], seed=unit['seed'],
                       battery_id=cell_id, domain=str(pack['domains'][cell]), intervention=intervention,
                       diagnosable=bool(eligible[cell]), reason=str(reasons[cell]), donor_id=str(donors[cell]),
                       original_MAPE=original_scores[cell_id]['MAPE'], intervened_MAPE=scores[cell_id]['MAPE'],
                       MAPE_gain=original_scores[cell_id]['MAPE'] - scores[cell_id]['MAPE'],
                       original_MAE=original_scores[cell_id]['MAE'], intervened_MAE=scores[cell_id]['MAE'],
                       MAE_gain=original_scores[cell_id]['MAE'] - scores[cell_id]['MAE'],
                       original_RMSE=original_scores[cell_id]['RMSE'], intervened_RMSE=scores[cell_id]['RMSE'],
                       kernel_absolute_change=kernel_change,
                       kernel_relative_change=kernel_change / (float(np.linalg.norm(base_kernel)) + 1e-12),
                       native_prediction_absolute_change=float(np.abs(_native(result['queries'][cell]) - _native(baseline['queries'][cell])).mean()),
                       **behavior)
            private_cells.append(row)
            if eligible[cell]:
                pair_rows.append(row)
        interventions.append(dict(intervention=intervention, requested_cells=len(pack['ids']),
                                   diagnosable_cells=int(eligible.sum()), unavailable_cells=int((~eligible).sum()),
                                   same_support_paired=True, recipient_availability_unchanged=True,
                                   donor_matching_uses_K100_prefix=True, donor_labels_used=False,
                                   paired_by_source=_aggregate(pair_rows, ['domain', 'intervention'])))
    gradients = gradient_diagnostics(model, pack, device)
    flow_rows, flow_summary = flow_diagnostics(model, baseline, pack, device)
    after = parameter_hash(model)
    assert before == after, 'SOURCE_DIAGNOSTIC_CHANGED_MODEL_OR_BUFFER'
    _csv(root / 'PER_CELL_INTERVENTIONS.csv', private_cells)
    _csv(root / 'PER_RECORD_PHASE_HEAD_OPERATORS.csv', operator_rows)
    _csv(root / 'FLOW_PER_CELL.csv', flow_rows)
    data.write(root / 'GRADIENTS.json', gradients)
    operator_aggregates = _aggregate(operator_rows, ['fold', 'arm', 'seed', 'domain', 'intervention', 'record', 'phase', 'head'])
    _csv(public / 'P2' / (unit['name'] + '__OPERATORS.csv'), operator_aggregates)
    completed = dict(status='DONE_WITH_EVIDENCE', unit=unit, source_only=True, source_role='source_validation',
                     selected_checkpoint_sha256=selected_sha, fit_receipt_sha256=data.sha(public / 'fits' / (unit['name'] + '.json')),
                     implementation_sha256=data.sha(__file__), lock_sha256=lock_sha,
                     source_subset_sha256=subset_hash, selected_source_cells=len(pack['ids']), records=list(RECORDS),
                     source_feature_archive_sha256=binding['prefix_features_sha256'],
                     model_state_before=before, model_state_after=after, model_unchanged=before == after,
                     metadata=receipt['build'],
                     runtime_constructor_initial_state_sha256=constructor_metadata['initial_state_sha256'],
                     interventions=interventions, gradients=gradients,
                     flow_summary=flow_summary,
                     flow_by_source_window=_aggregate(flow_rows, ['domain', 'window']),
                     target_array_reads=0, optimizer_updates=0, seconds=time.perf_counter() - started,
                     private_artifacts_sha256={path.name: data.sha(path) for path in root.iterdir() if path.is_file() and path.name != 'COMPLETE.json'},
                     limitations=['Descriptor replacement may be out of distribution.',
                                  'K100 donor matching does not describe online record1 matching.',
                                  'Kernel and latent coordinate norms do not identify chemical states.',
                                  'Source-only diagnostics do not establish independent unseen-domain accuracy.'])
    data.write(complete_path, completed)
    data.write(public / 'P2' / (unit['name'] + '.json'), completed)
    del model, train, validation, pack, baseline
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return completed


def _association(behavior, gain, domains, cell_ids):
    x, y = np.asarray(behavior, dtype=np.float64), np.asarray(gain, dtype=np.float64)
    sources = np.asarray(domains, dtype=str)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y, sources = x[valid], y[valid], sources[valid]
    result = dict(status='UNDEFINED', coefficient=None, rows=int(len(x)),
                  unique_cells=len(set(np.asarray(cell_ids, dtype=str)[valid])), p_value=None)
    if len(x) < 3:
        return dict(result, reason='INSUFFICIENT_SUPPORT')
    labels = sorted(set(sources))
    design = np.column_stack([np.ones(len(x)), *[(sources == label).astype(float) for label in labels[1:]]])
    ranked = np.column_stack((rankdata(x), rankdata(y)))
    residual = ranked - design @ np.linalg.lstsq(design, ranked, rcond=None)[0]
    norms = np.linalg.norm(residual, axis=0)
    tolerance = np.finfo(np.float64).eps * max(design.shape) * np.linalg.norm(ranked, axis=0)
    if len(x) - np.linalg.matrix_rank(design) < 2 or np.any(norms <= tolerance):
        return dict(result, reason='INSUFFICIENT_WITHIN_SOURCE_VARIATION')
    return dict(result, status='DEFINED', coefficient=float(np.clip(np.dot(residual[:, 0], residual[:, 1]) / np.prod(norms), -1, 1)),
                adjustment='source_fixed_effect_on_ranked_values', reason=None)


def _behavior_gain(binding, completed):
    rows = []
    for record in completed:
        path = Path(binding['private_root']) / 'P2' / record['unit']['name'] / 'PER_CELL_INTERVENTIONS.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows.extend(row for row in csv.DictReader(stream) if row['intervention'] == 'ORIGINAL')
    lookup = {(row['fold'], row['seed'], row['battery_id'], row['arm']): row for row in rows}
    paired_rows = []
    for key, control in lookup.items():
        fold, seed, cell_id, arm = key
        if arm != 'V1':
            continue
        candidate = lookup[(fold, seed, cell_id, 'V2')]
        paired = dict(fold=fold, seed=int(seed), domain=control['domain'], battery_id=cell_id,
                      MAPE_gain=float(control['original_MAPE']) - float(candidate['original_MAPE']))
        for behavior in BEHAVIORS:
            paired[behavior] = float(candidate[behavior]) - float(control[behavior]) if candidate[behavior] and control[behavior] else np.nan
        paired_rows.append(paired)
    _csv(Path(binding['private_root']) / 'P2' / 'PAIRED_BEHAVIOR_GAIN.csv', paired_rows)
    results = []
    for fold in sorted(set(row['fold'] for row in paired_rows)):
        scoped = [row for row in paired_rows if row['fold'] == fold]
        for seed in sorted(set(row['seed'] for row in scoped)) + ['seed_mean']:
            if seed == 'seed_mean':
                grouped = defaultdict(list)
                for row in scoped:
                    grouped[row['battery_id']].append(row)
                selected = []
                for cell_id, records in grouped.items():
                    assert len(records) == 3 and len({row['seed'] for row in records}) == 3
                    selected.append(dict(battery_id=cell_id, domain=records[0]['domain'],
                                         **{key: _mean([row[key] for row in records]) for key in (*BEHAVIORS, 'MAPE_gain')}))
            else:
                selected = [row for row in scoped if row['seed'] == seed]
            for behavior in BEHAVIORS:
                association = _association([np.nan if row[behavior] is None else row[behavior] for row in selected],
                                           [row['MAPE_gain'] for row in selected], [row['domain'] for row in selected],
                                           [row['battery_id'] for row in selected])
                results.append(dict(fold=fold, seed=seed, behavior=behavior,
                                    behavior_definition='V2_minus_V1', gain_definition='V1_MAPE_minus_V2_MAPE', **association))
    _csv(Path(binding['public_root']) / 'P2_BEHAVIOR_GAIN_ASSOCIATIONS.csv', results)
    repeatability = []
    for fold in sorted(set(row['fold'] for row in results)):
        for behavior in BEHAVIORS:
            by_seed = [row for row in results if row['fold'] == fold and row['behavior'] == behavior
                       and row['seed'] != 'seed_mean' and row['status'] == 'DEFINED']
            averaged = next(row for row in results if row['fold'] == fold and row['behavior'] == behavior
                            and row['seed'] == 'seed_mean')
            repeatability.append(dict(fold=fold, behavior=behavior, expected_seeds=3,
                                      defined_seed_associations=len(by_seed),
                                      positive_seeds=sum(row['coefficient'] > 0 for row in by_seed),
                                      negative_seeds=sum(row['coefficient'] < 0 for row in by_seed),
                                      zero_seeds=sum(row['coefficient'] == 0 for row in by_seed),
                                      seed_mean_status=averaged['status'], seed_mean_coefficient=averaged['coefficient'],
                                      inference='descriptive_fixed_models_no_pvalue'))
    repeatability_path = Path(binding['public_root']) / 'P2_BEHAVIOR_GAIN_REPEATABILITY.csv'
    _csv(repeatability_path, repeatability)
    return dict(status='DONE_WITH_EVIDENCE', comparisons=len(results), source_only=True,
                no_inferential_pvalues=True, repeated_fold_cells_not_independent=True,
                defined_comparisons=sum(row['status'] == 'DEFINED' for row in results),
                repeatability_csv_sha256=data.sha(repeatability_path))


def run(binding, spec, confirmation_units, device='cuda'):
    units = list(confirmation_units)
    expected = {(fold, int(seed), arm) for fold in spec['folds'] for seed in spec['seeds'] for arm in ('V1', 'V2')}
    actual = {(unit['fold'], int(unit['seed']), unit['arm']) for unit in units}
    assert len(units) == len(expected) == 60 and actual == expected, 'COMPLETE_60_SOURCE_MODELS_REQUIRED'
    assert all(unit['context'] == unit['fold'] for unit in units)
    runtime.initialize_environment()
    completed, failures = [], []
    for unit in units:
        try:
            record = _unit(binding, unit, device)
            completed.append(record)
        except Exception as error:
            failure = dict(unit=unit, status='FAILED_ENGINEERING', error_type=type(error).__name__,
                           error=str(error), traceback=traceback.format_exc(), target_array_reads=0, optimizer_updates=0)
            data.write(Path(binding['private_root']) / 'P2' / unit['name'] / 'FAILURE.json', failure)
            failures.append(dict(unit=unit, status=failure['status'], error_type=failure['error_type'],
                                 error_sha256=hashlib.sha256(failure['error'].encode()).hexdigest()))
    # Every arm and seed for the same fold must use the same source subset.
    subsets = defaultdict(set)
    for row in completed:
        subsets[row['unit']['fold']].add(row['source_subset_sha256'])
    assert all(len(value) == 1 for value in subsets.values()), 'UNMATCHED_SOURCE_DIAGNOSTIC_BATTERIES'
    status = 'DONE_WITH_EVIDENCE' if len(completed) == 60 and not failures else 'FAILED_ENGINEERING'
    summary = dict(status=status, source_only=True, expected_models=60, completed_models=len(completed),
                   failed_models=len(failures), expected=60, completed=len(completed), failed=len(failures),
                   lock_sha256=data.sha(binding['execution_lock']), implementation_sha256=data.sha(__file__),
                   frozenunitidentities=[dict(unit=row['unit'], selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
                                              fit_receipt_sha256=row['fit_receipt_sha256'],
                                              source_subset_sha256=row['source_subset_sha256']) for row in completed],
                   failures=failures, target_array_reads=0, optimizer_updates=0,
                   scientific_negative_results_do_not_gate_target_scoring=True,
                   P3=dict(status=status, model='original_16dim_analytical_Flow', new_heads=0,
                           new_training_updates=0, completed_source_models=len(completed)))
    if status == 'DONE_WITH_EVIDENCE':
        summary['behavior_gain_associations'] = _behavior_gain(binding, completed)
        flow_rows = [dict(unit=row['unit']['name'], arm=row['unit']['arm'], seed=row['unit']['seed'], fold=row['unit']['fold'], **value)
                     for row in completed for value in row['flow_by_source_window']]
        _csv(Path(binding['public_root']) / 'P3_DYNAMICS.csv', flow_rows)
        summary['P3']['aggregate_csv_sha256'] = data.sha(Path(binding['public_root']) / 'P3_DYNAMICS.csv')
        data.write(Path(binding['public_root']) / 'P2_SOURCE_SEALED.json', summary)
    data.write(Path(binding['public_root']) / 'P2_COMPLETE.json', summary)
    return summary
