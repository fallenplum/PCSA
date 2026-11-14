"""Fixed selected-source response diagnostics across the staged model family."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gc
import hashlib
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.srsr_physics_v2 import mechanism as previous_helpers

from . import data, runtime
from .model import build_for_runtime
from .protocol import config_sha256


RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
INTERVENTIONS = ('ORIGINAL', 'FEATURE_VALUES_SOURCE_MEDIAN_0_MASK_RETAINED',
                 'SAME_SOURCE_COMPATIBLE_DONOR_FEATURES')
INPUTS = ('raw', 'point_mask', 'reference', 'shape_viq', 'shape_mask', 'features', 'feature_mask')
GROUPS = dict(core=tuple(range(12)), signature=(12, 13), ICA=tuple(range(14, 20)), DVA=tuple(range(20, 26)))
OPERATORS = ('delta', 'B', 'C', 'content', 'gate', 'valid', 'kernel', 'write', 'decay', 'state_readout')
REGISTERED_ATOL, REGISTERED_RTOL = 2e-6, 1e-5


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _subset(pack, positions):
    count = len(pack['ids'])
    return {name: np.array(value[positions], copy=True)
            if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == count and name != 'query_records'
            else value for name, value in pack.items()}


def _tensors(pack, positions, device):
    return {name: torch.as_tensor(np.array(pack[name][positions], copy=True), device=device) for name in INPUTS}


def _public_unit(unit):
    fields = ('name', 'phase', 'stage', 'context', 'fold', 'arm', 'seed', 'config', 'config_sha256', 'candidate_id')
    return {name: unit[name] for name in fields if name in unit}


def _array_sha(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _compare(restored, saved, limit=None):
    restored, saved = np.asarray(restored), np.asarray(saved)
    assert restored.shape == saved.shape and np.isfinite(restored).all() and np.isfinite(saved).all()
    difference = np.abs(restored.astype(np.float64) - saved.astype(np.float64))
    if limit is None:
        limit = REGISTERED_ATOL + REGISTERED_RTOL * np.abs(saved.astype(np.float64))
    return dict(registered_tolerance_passed=bool((difference <= limit).all()),
                maximum_absolute_difference=float(difference.max(initial=0.)),
                tight_1e10_passed=bool((difference <= 1e-10).all()),
                bitwise_equal=restored.dtype == saved.dtype and restored.tobytes() == saved.tobytes(),
                compared_values=int(difference.size))


def restore_validation_arrays(path, receipt, validation, chosen):
    assert data.sha(path) == receipt['validation_archive_sha256'], 'SELECTED_VALIDATION_ARCHIVE_SHA_CHANGED'
    identities = {}
    with np.load(path, allow_pickle=False) as archive:
        for name in ('ids', 'domains', 'target_encoded', 'score_mask'):
            current, saved = np.asarray(validation[name]), np.asarray(archive[name])
            equal = (np.array_equal(current.astype(str), saved.astype(str)) if name in ('ids', 'domains')
                     else np.array_equal(current, saved, equal_nan=True))
            assert equal, 'SELECTED_VALIDATION_ARRAY_IDENTITY_' + name.upper()
            identities[name] = dict(exactly_equal=True, sha256=_array_sha(current))
        stored = {name: np.array(archive[name][chosen], copy=True)
                  for name in ('queries', 'learned_anchor', 'prediction')}
    assert stored['queries'].shape == (len(chosen), len(data.QUERY))
    identities['query_records'] = dict(sha256=_array_sha(data.QUERY), queries=len(data.QUERY))
    return stored, identities


def compare_selected_predictions(original, stored):
    queries = original['queries'].astype(np.float64)
    dense = metrics.dense_from_queries(queries)
    dense_limit = metrics.dense_from_queries(REGISTERED_ATOL + REGISTERED_RTOL * np.abs(stored['queries']))
    scale = metrics.dense_from_queries(np.abs(queries) + np.abs(stored['queries']))
    dense_limit += 8 * np.finfo(np.float64).eps * np.maximum(scale, 1.)
    comparisons = dict(queries=_compare(queries, stored['queries']),
                       learned_anchor=_compare(original['anchor'].astype(np.float64), stored['learned_anchor']),
                       dense_prediction=_compare(dense, stored['prediction'], dense_limit))
    assert all(row['registered_tolerance_passed'] for row in comparisons.values()), 'SELECTED_SOURCE_FORWARD_REPLAY_FAILED'
    return dict(status='PASS', registered_atol=REGISTERED_ATOL, registered_rtol=REGISTERED_RTOL,
                comparisons=comparisons, dense_limit='linear_interpolation_of_original_query_tolerance',
                array_restoration_scope='fixed_ID_hash_source_validation_subset_at_most_8',
                capture_microbatch=4, original_saved_microbatch=8)


def _prefix_conditions(pack):
    observed = np.asarray(pack['feature_mask'][:, :20, :12], dtype=bool)
    values = np.asarray(pack['features'][:, :20, :12])
    count = observed.sum(axis=1)
    return np.divide(np.where(observed, values, 0.).sum(axis=1, dtype=np.float64), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def intervention_inputs(pack, train, name):
    changed = {key: np.array(pack[key], copy=True) for key in INPUTS}
    available = np.asarray(pack['feature_mask'], dtype=bool)
    eligible = np.ones(len(pack['ids']), dtype=bool)
    reasons = np.full(len(eligible), 'DIAGNOSABLE', dtype=object)
    donors = np.full(len(eligible), '', dtype=object)
    if name == INTERVENTIONS[1]:
        changed['features'][:] = 0.
        eligible = available.any(axis=(1, 2))
        reasons[~eligible] = 'NO_OBSERVED_RESPONSE_FEATURE'
    elif name == INTERVENTIONS[2]:
        source_available = np.asarray(train['feature_mask'], dtype=bool)
        receiver_conditions, donor_conditions = _prefix_conditions(pack), _prefix_conditions(train)
        for receiver, receiver_id in enumerate(pack['ids']):
            needed = available[receiver]
            ranked = []
            for donor in np.flatnonzero(np.asarray(train['domains']).astype(str) == str(pack['domains'][receiver])):
                donor_id = str(train['ids'][donor])
                if donor_id == str(receiver_id) or np.any(needed & ~source_available[donor]):
                    continue
                common = np.isfinite(receiver_conditions[receiver]) & np.isfinite(donor_conditions[donor])
                distance = float(np.mean((receiver_conditions[receiver, common] - donor_conditions[donor, common]) ** 2)) if common.any() else 0.
                ranked.append((distance, hashlib.sha256(donor_id.encode()).hexdigest(), int(donor)))
            if not needed.any() or not ranked:
                eligible[receiver] = False
                reasons[receiver] = 'NO_OBSERVED_RESPONSE_FEATURE' if not needed.any() else 'NO_COMPATIBLE_SAME_SOURCE_DONOR'
                continue
            donor = min(ranked)[2]
            changed['features'][receiver] = np.where(needed, train['features'][donor], 0.)
            donors[receiver] = str(train['ids'][donor])
    elif name != 'ORIGINAL':
        raise ValueError('UNREGISTERED_SOURCE_RESPONSE_INTERVENTION')
    for key in INPUTS:
        if key != 'features':
            assert np.array_equal(changed[key], pack[key]), 'SOURCE_INTERVENTION_CHANGED_RECEIVER_VIEW_OR_SUPPORT'
    return changed, eligible, reasons.astype(str), donors.astype(str)


def captured_forward(model, pack, device, microbatch=4):
    model.eval()
    model.capture_selection, model.capture_operator_grad = True, False
    local_ssm = hasattr(model, 'local')
    pieces = defaultdict(list)
    kernel_error, reconstruction_error = 0., 0.
    for start in range(0, len(pack['raw']), microbatch):
        tensors = _tensors(pack, slice(start, start + microbatch), device)
        with torch.no_grad():
            output = model(**tensors, return_context=True)
        count = len(tensors['raw'])
        pieces['queries'].append(output['queries'].detach().cpu().numpy())
        pieces['anchor'].append(output['anchor'].detach().cpu().numpy())
        context = output['context']
        response = context['response']
        for name, value in (('record_valid', context['valid']),
                            ('previous_valid_record_gap', response['previous_valid_record_gap']),
                            ('innovation_mask', response['innovation_mask']),
                            ('second_difference_mask', response['second_difference_mask'])):
            pieces[name].append(value.detach().cpu().numpy())
        fallback = response['shape_selector_fallback_patches']
        if fallback is None:
            fallback = torch.zeros((count, 100, 2, 15), dtype=torch.bool, device=tensors['raw'].device)
        pieces['shape_missing_selector_patches'].append(fallback.detach().cpu().numpy())
        if local_ssm:
            details = model.selection_details
            assert details['valid'].shape == (count * len(RECORDS) * 2, 15)
            independent = previous_helpers._independent_kernel(details)
            kernel_error = max(kernel_error, float((independent - details['kernel'].double()).abs().max()))
            if not torch.allclose(independent, details['kernel'].double(), atol=2e-6, rtol=1e-5):
                raise RuntimeError('SOURCE_LOCAL_KERNEL_RECONSTRUCTION_FAILED')
            reconstruction_error = max(reconstruction_error, float(details['reconstruction_error']))
            for name in OPERATORS:
                value = details[name].detach().cpu().numpy()
                pieces[name].append(value.reshape(count, len(RECORDS), 2, *value.shape[1:]))
    result = {name: np.concatenate(values) for name, values in pieces.items()}
    if not all(np.isfinite(value).all() for value in result.values()):
        raise RuntimeError('NONFINITE_SOURCE_RESPONSE_DIAGNOSTIC')
    if local_ssm:
        result['maximum_kernel_replay_abs_error'] = np.asarray(kernel_error)
        result['maximum_state_reconstruction_error'] = np.asarray(reconstruction_error)
    result['local_ssm_present'] = np.asarray(local_ssm)
    result['selected_feature_indices'] = model.response_feature_indices.detach().cpu().numpy()
    model.capture_selection = False
    return result


def _context_rows(result, pack, unit, intervention, eligible):
    rows = []
    selected = np.asarray(result['selected_feature_indices'], dtype=np.int64)
    routed = unit['config']['view'] == 'ROUTE' and bool(result['local_ssm_present'])
    routed_bits = unit['config']['route_bits'].count('1') if routed else 0
    for index, cell_id in enumerate(pack['ids']):
        valid = result['record_valid'][index].astype(bool)
        row = dict(unit=unit['name'], stage=unit.get('stage', unit['phase']), context=unit['context'],
                   fold=unit['fold'], arm=unit['arm'], seed=unit['seed'], battery_id=str(cell_id),
                   domain=str(pack['domains'][index]), intervention=intervention, diagnosable=bool(eligible[index]),
                   valid_prefix_records=int(valid.sum()), local_ssm_status='PRESENT' if bool(result['local_ssm_present']) else 'NO_LOCAL_SSM',
                   routing_enabled_parameters=routed_bits)
        innovation = result['innovation_mask'][index].astype(bool)
        gaps = result['previous_valid_record_gap'][index][innovation]
        row.update(previous_valid_difference_observations=int(innovation.sum()),
                   previous_valid_record_gap_mean=float(gaps.mean()) if len(gaps) else None,
                   previous_valid_record_gap_max=int(gaps.max()) if len(gaps) else None,
                   strict_second_difference_observations=int(result['second_difference_mask'][index].sum()))
        for name, columns in GROUPS.items():
            chosen = [column for column in columns if column in selected]
            observed = np.asarray(pack['feature_mask'][index][:, chosen], dtype=bool)
            row[name + '_selected_columns'] = len(chosen)
            row[name + '_available_values'] = int(observed.sum()) if chosen else 0
            row[name + '_available_records'] = int(observed.any(axis=-1).sum()) if chosen else 0
            row[name + '_model_supported_values'] = int((observed & valid[:, None]).sum()) if chosen else 0
        missing = int(result['shape_missing_selector_patches'][index].sum())
        support = np.asarray(pack['point_mask'][index], dtype=bool).reshape(100, 2, 15, 10).any(axis=-1)
        row.update(shape_missing_selector_patches=missing,
                   routed_shape_fallback_fraction=missing / int(support.sum()) if routed_bits and support.any() else None)
        rows.append(row)
    return rows


def gradient_diagnostics(model, pack, device):
    records = []
    indices = set(model.response_feature_indices.detach().cpu().tolist())
    local_ssm = hasattr(model, 'local')
    for batch, start in enumerate(range(0, min(len(pack['ids']), 8), 4)):
        stop = min(start + 4, len(pack['ids']))
        model.eval()
        model.zero_grad(set_to_none=True)
        model.capture_selection, model.capture_operator_grad = local_ssm, local_ssm
        tensors = _tensors(pack, slice(start, stop), device)
        tensors['features'].requires_grad_(True)
        output = model(**tensors, return_context=True)
        positions = data.QUERY - 1
        target = torch.as_tensor(np.array(pack['target_encoded'][start:stop, positions], copy=True), device=device)
        mask = torch.as_tensor(np.array(pack['loss_mask'][start:stop, positions], copy=True), device=device)
        anchor = torch.as_tensor(np.array(pack['anchor_label_encoded'][start:stop], copy=True), device=device)
        anchor_mask = torch.as_tensor(np.array(pack['anchor_capacity_state'][start:stop] == 1, copy=True), device=device)
        objective = runtime.loss(output, target, mask, anchor, anchor_mask, int(mask.sum()), int(anchor_mask.sum()))
        if not bool(torch.isfinite(objective)):
            raise RuntimeError('NONFINITE_SOURCE_RESPONSE_GRADIENT_OBJECTIVE')
        objective.backward()
        if local_ssm:
            observed_patches = int(model.selection_full['valid'].sum())
            for name in ('delta', 'B', 'C'):
                gradient = model.selection_full[name].grad
                if observed_patches and gradient is None:
                    raise RuntimeError('DISCONNECTED_SOURCE_OPERATOR_GRADIENT_' + name)
                if gradient is not None and not bool(torch.isfinite(gradient).all()):
                    raise RuntimeError('NONFINITE_SOURCE_OPERATOR_GRADIENT_' + name)
                records.append(dict(batch=batch, scope='actual_forward_operator', group=name,
                                    status='EXPECTED_UNOBSERVED' if not observed_patches else ('ACTIVE_NONZERO' if bool((gradient != 0).any()) else 'CONNECTED_ZERO'),
                                    observed_patches=observed_patches,
                                    norm=float(gradient.detach().double().norm()) if gradient is not None else None))
        else:
            records.append(dict(batch=batch, scope='actual_forward_operator', group='local_SSM',
                                status='NO_LOCAL_SSM', norm=None))
        feature_gradient = tensors['features'].grad
        if feature_gradient is not None and not bool(torch.isfinite(feature_gradient).all()):
            raise RuntimeError('NONFINITE_RESPONSE_INPUT_GRADIENT')
        valid_records = output['context']['valid']
        for name, columns in GROUPS.items():
            chosen = [column for column in columns if column in indices]
            observed = tensors['feature_mask'][..., chosen].bool() & valid_records[..., None]
            gradient = feature_gradient[..., chosen][observed] if feature_gradient is not None else None
            if chosen and observed.any() and gradient is None:
                raise RuntimeError('DISCONNECTED_OBSERVED_RESPONSE_FEATURE_GRADIENT')
            norm = float(gradient.detach().double().norm()) if gradient is not None else None
            status = ('NOT_SELECTED' if not chosen else 'EXPECTED_UNAVAILABLE' if not observed.any()
                      else 'ACTIVE_NONZERO' if norm > 0 else 'CONNECTED_ZERO')
            records.append(dict(batch=batch, scope='feature_bank_group', group=name, status=status,
                                selected_columns=len(chosen), observed_values=int(observed.sum()), norm=norm))
        for name, module in model.response_adapter.encoders.items():
            gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
            if any(not bool(torch.isfinite(value).all()) for value in gradients):
                raise RuntimeError('NONFINITE_RESPONSE_ENCODER_GRADIENT')
            norm = sum(float(value.detach().double().square().sum()) for value in gradients) ** .5
            records.append(dict(batch=batch, scope='response_encoder', group=name,
                                status='ACTIVE_NONZERO' if norm > 0 else 'CONNECTED_ZERO', norm=norm))
        model.capture_selection = model.capture_operator_grad = False
        del output, tensors, objective
    model.zero_grad(set_to_none=True)
    return dict(records=records, batches=len(set(row['batch'] for row in records)), optimizer_updates=0,
                objective='original_K100_query_and_anchor_terms_of_BOTH_with_legal_batch_denominators',
                auxiliary_cutoff_gradient_probe=False, target_or_inner_labels_used=False)


def _unit(final_binding, entry, device):
    unit_began = time.perf_counter()
    unit = entry['unit']
    binding, spec = data.read(entry['binding_path']), data.read(entry['spec_path'])
    stage_lock = runtime.authenticate(binding, entry['spec_path'])
    runtime.assert_registered_unit(binding, spec, unit)
    assert config_sha256(unit['config']) == unit['config_sha256']
    receipt_path = Path(binding['public_root']) / 'fits' / (unit['name'] + '.json')
    receipt = data.read(receipt_path)
    selected_path = Path(binding['private_root']) / 'fits' / unit['name'] / 'selected.pt'
    archive_path = selected_path.with_name('source_validation.npz')
    selected_sha = data.sha(selected_path)
    assert receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['lock_sha256'] == stage_lock
    assert receipt['selected_checkpoint_sha256'] == selected_sha and not receipt['target_used_for_selection']
    identity = hashlib.sha256((stage_lock + '/' + unit['name']).encode()).hexdigest()[:20]
    root = Path(final_binding['private_root']) / 'P2' / ('SOURCE__' + identity)
    public = Path(final_binding['public_root'])
    complete_path = root / 'COMPLETE.json'
    if complete_path.exists():
        completed = data.read(complete_path)
        assert completed['implementation_sha256'] == data.sha(__file__)
        assert completed['selected_checkpoint_sha256'] == selected_sha and completed['original_stage_lock_sha256'] == stage_lock
        assert completed['selected_source_archive_sha256'] == data.sha(archive_path)
        for filename, digest in completed['private_artifacts_sha256'].items():
            assert data.sha(root / filename) == digest
        return completed
    train = data.load(binding, unit['context'], unit['fold'], 'train')
    validation = data.load(binding, unit['context'], unit['fold'], 'val')
    chosen = sorted(range(len(validation['ids'])), key=lambda index: hashlib.sha256(str(validation['ids'][index]).encode()).hexdigest())[:8]
    pack = _subset(validation, chosen)
    assert len(pack['ids']) > 0
    subset_sha = hashlib.sha256('\n'.join(str(value) for value in pack['ids']).encode()).hexdigest()
    stored, validation_identities = restore_validation_arrays(archive_path, receipt, validation, chosen)
    model, _ = build_for_runtime(unit['config'], unit['seed'], runtime.initializer(binding, unit['seed']))
    saved = torch.load(selected_path, map_location='cpu', weights_only=False)
    assert saved['unit'] == unit and saved['lock_sha256'] == stage_lock
    model.load_state_dict(saved['model'], strict=True)
    assert np.array_equal(model.query_records.detach().cpu().numpy(), data.QUERY), 'SELECTED_MODEL_QUERY_GRID_CHANGED'
    model.to(device).eval()
    before = parameter_hash(model)
    root.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    per_cell, per_operator, context_rows, intervention_summaries = [], [], [], []
    baseline = None
    for intervention in INTERVENTIONS:
        changed, eligible, reasons, donors = intervention_inputs(pack, train, intervention)
        result = captured_forward(model, changed, device)
        dense = metrics.dense_from_queries(result['queries'])
        _, risk_rows = metrics.score(dense, pack['target_encoded'], pack['score_mask'], pack['domains'], pack['ids'])
        risks = {str(row['battery_id']): row for row in risk_rows if row['window'] == 'full'}
        if baseline is None:
            baseline, baseline_risks = result, risks
            restored_predictions = compare_selected_predictions(result, stored)
        runtime.save_array(root / (intervention + '.npz'), **result, ids=pack['ids'], domains=pack['domains'],
                           feature_mask=pack['feature_mask'], diagnosed=eligible, reasons=reasons, donor_ids=donors)
        context_rows.extend(_context_rows(result, pack, unit, intervention, eligible))
        if bool(result['local_ssm_present']):
            per_operator.extend(previous_helpers._operator_rows(result, pack, unit, intervention, eligible))
        pairs = []
        for cell, cell_id in enumerate(pack['ids']):
            row = dict(unit=unit['name'], stage=unit.get('stage', unit['phase']), context=unit['context'], fold=unit['fold'],
                       arm=unit['arm'], seed=unit['seed'], battery_id=str(cell_id), domain=str(pack['domains'][cell]),
                       intervention=intervention, diagnosable=bool(eligible[cell]), reason=str(reasons[cell]), donor_id=str(donors[cell]))
            for metric in ('MAPE', 'MAE', 'RMSE'):
                row['original_' + metric] = baseline_risks[str(cell_id)][metric]
                row['intervened_' + metric] = risks[str(cell_id)][metric]
                row[metric + '_gain'] = baseline_risks[str(cell_id)][metric] - risks[str(cell_id)][metric]
            if bool(result['local_ssm_present']):
                difference = float(np.linalg.norm(result['kernel'][cell] - baseline['kernel'][cell]))
                row.update(kernel_absolute_change=difference,
                           kernel_relative_change=difference / (float(np.linalg.norm(baseline['kernel'][cell])) + 1e-12),
                           **previous_helpers._cell_behaviors(result, cell))
            row['native_prediction_absolute_change'] = float(np.abs(result['queries'][cell] - baseline['queries'][cell]).mean() * .2)
            per_cell.append(row)
            if eligible[cell]:
                pairs.append(row)
        intervention_summaries.append(dict(intervention=intervention, requested_cells=len(eligible),
            diagnosed_cells=int(eligible.sum()), missing_cells=int((~eligible).sum()),
            missing_reason_counts=dict(Counter(reasons[~eligible].tolist())), receiver_inputs_and_masks_preserved=True,
            donor_uses_source_only_K100_features=True, donor_uses_future_labels=False,
            paired_by_source=previous_helpers._aggregate(pairs, ['domain', 'intervention'])))
    gradients = gradient_diagnostics(model, pack, device)
    after = parameter_hash(model)
    assert after == before, 'SOURCE_RESPONSE_DIAGNOSTICS_CHANGED_SELECTED_MODEL'
    assert data.sha(selected_path) == selected_sha and data.sha(archive_path) == receipt['validation_archive_sha256']
    _csv(root / 'PER_CELL_INTERVENTIONS.csv', per_cell)
    _csv(root / 'PER_RECORD_PHASE_HEAD_OPERATORS.csv', per_operator)
    _csv(root / 'PER_CELL_RESPONSE_CONTEXT.csv', context_rows)
    data.write(root / 'GRADIENTS.json', gradients)
    operator_aggregates = previous_helpers._aggregate(per_operator, ['arm', 'seed', 'domain', 'intervention', 'record', 'phase', 'head']) if per_operator else []
    context_aggregates = previous_helpers._aggregate(context_rows, ['stage', 'context', 'fold', 'arm', 'seed', 'domain', 'intervention'])
    for row in operator_aggregates:
        row['local_ssm_status'] = 'PRESENT'
    if not operator_aggregates:
        operator_aggregates = [dict(arm=row['arm'], seed=row['seed'], domain=row['domain'],
                                    intervention=row['intervention'], local_ssm_status='NO_LOCAL_SSM',
                                    rows=row['rows'], unique_cells=row['unique_cells']) for row in context_aggregates]
    _csv(public / 'P2' / ('SOURCE__' + identity + '__OPERATORS.csv'), operator_aggregates)
    completed = dict(status='DONE_WITH_EVIDENCE', source_only=True, unit=_public_unit(unit),
                     diagnostic_identity=identity, original_stage_lock_sha256=stage_lock,
                     selected_checkpoint_sha256=selected_sha, fit_receipt_sha256=data.sha(receipt_path),
                     selected_source_archive_sha256=data.sha(archive_path),
                     selected_source_array_identity=validation_identities, selected_forward_restoration=restored_predictions,
                     source_subset_sha256=subset_sha, source_cells=len(pack['ids']), source_role='source_validation',
                     config_sha256=unit['config_sha256'], model_state_before=before, model_state_after=after,
                     implementation_sha256=data.sha(__file__), reused_capture_helpers_sha256=data.sha(previous_helpers.__file__),
                     local_ssm_status='PRESENT' if hasattr(model, 'local') else 'NO_LOCAL_SSM',
                     intervention_summaries=intervention_summaries, response_context_by_source=context_aggregates,
                     gradient_diagnostics=gradients, records=list(RECORDS),
                     kernel_replay_maximum_absolute_error=float(baseline['maximum_kernel_replay_abs_error']) if 'maximum_kernel_replay_abs_error' in baseline else None,
                     state_reconstruction_maximum_absolute_error=float(baseline['maximum_state_reconstruction_error']) if 'maximum_state_reconstruction_error' in baseline else None,
                     target_array_reads=0, inner_array_reads=0, optimizer_updates=0,
                     stage_choices_modified=False, elapsed_seconds=time.perf_counter() - unit_began,
                     diagnostic_forward_backward_and_export_seconds=time.perf_counter() - began,
                     device=str(device), gpu=torch.cuda.get_device_name(torch.device(device)) if str(device).startswith('cuda') else None,
                     private_artifacts_sha256={path.name: data.sha(path) for path in root.iterdir() if path.is_file() and path.name != 'COMPLETE.json'},
                     limits=['Fixed-weight feature replacement can be out of distribution.',
                             'K100 matching does not describe an online record1 donor decision.',
                             'The local kernel is signed and excludes skip, gate, normalization and residual.',
                             'Response conditioning does not inherit the original N-only scale invariance.',
                             'Signature and response descriptors do not identify microscopic damage states.',
                             'Overlapping source contexts and fitted seeds are not independent batteries.'])
    data.write(complete_path, completed)
    data.write(public / 'P2' / ('SOURCE__' + identity + '.json'), completed)
    del model, train, validation, pack, baseline
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return completed


def behavior_gain_associations(binding, completed):
    """Describe registered intervention sensitivity within each source context."""
    grouped = defaultdict(list)
    for record in completed:
        path = Path(binding['private_root']) / 'P2' / ('SOURCE__' + record['diagnostic_identity']) / 'PER_CELL_INTERVENTIONS.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['intervention'] != 'ORIGINAL' and row['diagnosable'] == 'True':
                    key = (row['context'], record['config_sha256'], row['intervention'])
                    grouped[key].append(row)
    associations, repeatability = [], []
    behaviors = ('kernel_absolute_change', 'kernel_relative_change', 'native_prediction_absolute_change')
    for (context, config_sha, intervention), rows in sorted(grouped.items()):
        seeds = sorted({int(row['seed']) for row in rows})
        assert len({(row['battery_id'], int(row['seed'])) for row in rows}) == len(rows)
        seed_groups = [(seed, [row for row in rows if int(row['seed']) == seed]) for seed in seeds]
        if len(seeds) > 1:
            cells = defaultdict(list)
            for row in rows:
                cells[row['battery_id']].append(row)
            mean_rows = []
            for cell_id, fitted in cells.items():
                assert {int(row['seed']) for row in fitted} == set(seeds), 'UNMATCHED_DIAGNOSED_SEED_SUPPORT'
                combined = dict(battery_id=cell_id, domain=fitted[0]['domain'])
                for name in (*behaviors, 'MAPE_gain'):
                    values = [float(row[name]) for row in fitted if row.get(name) not in ('', None)]
                    combined[name] = float(np.mean(values)) if len(values) == len(fitted) else None
                mean_rows.append(combined)
            seed_groups.append(('seed_mean_within_battery', mean_rows))
        domains = sorted({row['domain'] for row in rows})
        start = len(associations)
        for seed, selected in seed_groups:
            for domain in [None, *domains]:
                subset = selected if domain is None else [row for row in selected if row['domain'] == domain]
                for behavior in behaviors:
                    values = [float(row[behavior]) if row.get(behavior) not in ('', None) else np.nan for row in subset]
                    association = previous_helpers._association(values, [float(row['MAPE_gain']) for row in subset],
                                                               [row['domain'] for row in subset], [row['battery_id'] for row in subset])
                    associations.append(dict(context=context, config_sha256=config_sha, intervention=intervention,
                                             seed=seed, scope='source_adjusted_context' if domain is None else 'within_source',
                                             domain=domain, behavior=behavior, gain_definition='original_MAPE_minus_intervened_MAPE',
                                             **association))
        current = associations[start:]
        for domain in [None, *domains]:
            for behavior in behaviors:
                fitted = [row for row in current if row['domain'] == domain and row['behavior'] == behavior
                          and row['seed'] in seeds and row['status'] == 'DEFINED']
                averaged = [row for row in current if row['domain'] == domain and row['behavior'] == behavior
                            and row['seed'] == 'seed_mean_within_battery']
                repeatability.append(dict(context=context, config_sha256=config_sha, intervention=intervention,
                    scope='source_adjusted_context' if domain is None else 'within_source', domain=domain, behavior=behavior,
                    available_fitted_seeds=len(seeds), defined_seed_associations=len(fitted),
                    positive_seed_associations=sum(row['coefficient'] > 0 for row in fitted),
                    negative_seed_associations=sum(row['coefficient'] < 0 for row in fitted),
                    seed_mean_status=averaged[0]['status'] if averaged else 'NOT_AVAILABLE_SINGLE_FITTED_SEED',
                    seed_mean_coefficient=averaged[0]['coefficient'] if averaged else None,
                    repeated_seed_evidence_available=len(seeds) > 1))
    public = Path(binding['public_root'])
    _csv(public / 'P2_BEHAVIOR_GAIN_ASSOCIATIONS.csv', associations)
    _csv(public / 'P2_BEHAVIOR_GAIN_REPEATABILITY.csv', repeatability)
    return dict(status='DONE_WITH_EVIDENCE', association_rows=len(associations),
                defined_associations=sum(row['status'] == 'DEFINED' for row in associations),
                association_csv_sha256=data.sha(public / 'P2_BEHAVIOR_GAIN_ASSOCIATIONS.csv'),
                repeatability_csv_sha256=data.sha(public / 'P2_BEHAVIOR_GAIN_REPEATABILITY.csv'),
                definition='fixed_weight_registered_feature_intervention_sensitivity_versus_same_support_risk_change',
                no_inferential_pvalues=True, target_labels_used=False,
                repeated_source_contexts_kept_separate=True, seeds_averaged_within_battery_before_association=True,
                limitation='Intervention associations are descriptive and do not establish causal mechanisms or model superiority.')


def run(binding, spec, entries, device='cuda'):
    entries = list(entries)
    assert 0 < len(entries) <= 178, 'REGISTERED_SOURCE_DIAGNOSTIC_UNIT_BUDGET'
    keys = {(str(Path(entry['binding_path']).resolve()), entry['unit']['name']) for entry in entries}
    assert len(keys) == len(entries), 'SOURCE_REUSE_ALIASES_MUST_BE_DEDUPLICATED'
    runtime.initialize_environment()
    completed, failures = [], []
    for entry in entries:
        try:
            completed.append(_unit(binding, entry, device))
        except Exception as error:
            identity = hashlib.sha256(str(entry['unit']['name']).encode()).hexdigest()[:20]
            failure = dict(unit=entry['unit'], status='FAILED_ENGINEERING', error_type=type(error).__name__,
                           error=str(error), traceback=traceback.format_exc())
            data.write(Path(binding['private_root']) / 'P2' / ('FAILURE__' + identity + '.json'), failure)
            failures.append(dict(unit=_public_unit(entry['unit']), error_type=type(error).__name__,
                                 error_sha256=hashlib.sha256(str(error).encode()).hexdigest()))
    subsets = defaultdict(set)
    for record in completed:
        subsets[record['unit']['context']].add(record['source_subset_sha256'])
    assert all(len(values) == 1 for values in subsets.values()), 'UNMATCHED_SOURCE_RESPONSE_DIAGNOSTIC_SUBSETS'
    assert len({record['diagnostic_identity'] for record in completed}) == len(completed), 'DUPLICATE_SOURCE_STAGE_MODEL_IDENTITY'
    status = 'DONE_WITH_EVIDENCE' if len(completed) == len(entries) and not failures else 'FAILED_ENGINEERING'
    summary = dict(status=status, source_only=True, lock_sha256=data.sha(binding['execution_lock']),
                   device=str(device),
                   expected=len(entries), completed=len(completed), failed=len(failures),
                   expected_models=len(entries), completed_models=len(completed), failed_models=len(failures),
                   implementation_sha256=data.sha(__file__),
                   frozenunitidentities=[dict(unit=row['unit'], original_stage_lock_sha256=row['original_stage_lock_sha256'],
                       selected_checkpoint_sha256=row['selected_checkpoint_sha256'], fit_receipt_sha256=row['fit_receipt_sha256'],
                       source_subset_sha256=row['source_subset_sha256'], diagnostic_identity=row['diagnostic_identity']) for row in completed],
                   local_ssm_models=sum(row['local_ssm_status'] == 'PRESENT' for row in completed),
                   TCN_NO_LOCAL_SSM_models=sum(row['local_ssm_status'] == 'NO_LOCAL_SSM' for row in completed),
                   failures=failures, target_array_reads=0, inner_array_reads=0, optimizer_updates=0,
                   stage_choices_modified=False, scientific_negative_results_do_not_gate_evaluation=True)
    if status == 'DONE_WITH_EVIDENCE':
        contexts = [dict(diagnostic_identity=record['diagnostic_identity'], **row)
                    for record in completed for row in record['response_context_by_source']]
        _csv(Path(binding['public_root']) / 'P2_RESPONSE_CONTEXT.csv', contexts)
        summary['response_context_csv_sha256'] = data.sha(Path(binding['public_root']) / 'P2_RESPONSE_CONTEXT.csv')
        summary['behavior_gain_associations'] = behavior_gain_associations(binding, completed)
        data.write(Path(binding['public_root']) / 'P2_SOURCE_SEALED.json', summary)
    data.write(Path(binding['public_root']) / 'P2_COMPLETE.json', summary)
    return summary
