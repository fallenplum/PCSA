"""Authenticated frozen summary caches and selected-model reference outputs.

The summary is captured at the unique 128-dimensional condition-pool input.
Representation archives contain model outputs and provenance only. Labels and
future masks are written exclusively to separate canonical reference archives.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import common as c
from . import io


MICROBATCH = 8
PARAMETERS = {'FLOW': 100525, 'DIRECT': 114285, 'QUERY': 100517}
INPUT_FIELDS = ('raw', 'point_mask', 'reference')
REPRESENTATION_FIELDS = frozenset(('summary_by_cutoff', 'anchor_by_cutoff', 'ids', 'domains',
    'cutoff_values', 'available_cutoffs', 'input_identity_by_cutoff',
    'selected_checkpoint_sha256', 'selected_model_state_sha256', 'scaler_sha256'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_hash(state):
    """Use the original tensor-state identity implementation."""
    from scripts.signal_only_4lodo_epo.train import state_hash as original
    return original(state)


def array_hash(value):
    array = np.ascontiguousarray(value)
    hasher = hashlib.sha256()
    hasher.update(str(array.dtype).encode())
    hasher.update(str(array.shape).encode())
    hasher.update(array.tobytes())
    return hasher.hexdigest()


def authenticated_path(binding, path_key, sha_key):
    relative = Path(binding[path_key])
    require(not relative.is_absolute(), 'ROOT_RELATIVE_HISTORICAL_PATH_REQUIRED')
    path = c.ROOT / relative
    # SOURCE_BINDINGS is the private identity authority. A relative historical
    # path may legitimately resolve through a prior-run directory or symlink.
    require(path.is_file(), 'HISTORICAL_ARTIFACT_MISSING')
    require(c.sha(path) == binding[sha_key], 'HISTORICAL_ARTIFACT_SHA_CHANGED_' + path_key)
    return path


def authenticated_binding(encoder, fold, seed, *, require_source=False):
    require(encoder in c.ENCODERS and fold in c.FOLDS and int(seed) in c.SEEDS,
            'REGISTERED_FROZEN_ENCODER_COORDINATES_REQUIRED')
    binding = dict(c.binding(encoder, fold, int(seed)))
    require(binding['encoder'] == encoder and binding['fold'] == fold
            and int(binding['seed']) == int(seed), 'HISTORICAL_BINDING_COORDINATES_CHANGED')
    checkpoint = authenticated_path(binding, 'selected_checkpoint_path', 'selected_checkpoint_sha256')
    fit_path = authenticated_path(binding, 'source_fit_receipt_path', 'source_fit_receipt_sha256')
    fit = c.read(fit_path)
    require(fit.get('status') == 'COMPLETE', 'COMPLETE_SOURCE_SELECTED_FIT_REQUIRED')
    require(fit['selected_checkpoint_sha256'] == binding['selected_checkpoint_sha256'],
            'FIT_SELECTED_CHECKPOINT_BINDING_CHANGED')
    identity = fit.get('unit', {})
    if identity:
        require(identity.get('fold') == fold and int(identity.get('seed', -1)) == int(seed),
                'SOURCE_FIT_COORDINATES_CHANGED')
    require(fit.get('target_used_for_selection', False) is False, 'HISTORICAL_SOURCE_ONLY_SELECTION_REQUIRED')
    source = None
    if require_source:
        source = authenticated_path(binding, 'source_archive_path', 'source_archive_sha256')
    return binding, checkpoint, fit_path, fit, source


def build_original(encoder, seed):
    if encoder == 'FLOW':
        from scripts.viq10lodo_factorial_extension.model import build
        return build('SR-111', int(seed), require_canonical=True)
    if encoder == 'DIRECT':
        from scripts.viq10lodo_srsr_head_anchor_v1.head_model import build
        return build('SR111-DIRECT', int(seed), require_canonical=True)
    if encoder == 'QUERY':
        from scripts.viq10lodo_sr_flow_query.model import build
        return build('SR111-QUERY', int(seed), require_canonical=True)
    raise ValueError('REGISTERED_FROZEN_ENCODER_REQUIRED')


def restore_encoder(encoder, fold, seed):
    """Return the CPU eval model and restoration proof for its selected state."""
    c.math_flags()
    binding, path, fit_path, fit, _ = authenticated_binding(encoder, fold, seed)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    require(isinstance(saved, dict) and isinstance(saved.get('model'), dict),
            'SELECTED_MODEL_STATE_MAPPING_REQUIRED')
    if 'unit' in saved:
        require(saved['unit'].get('fold') == fold and int(saved['unit'].get('seed', -1)) == int(seed),
                'SELECTED_CHECKPOINT_COORDINATES_CHANGED')
    if 'state' in saved and 'selected_update' in fit:
        require(saved['state']['update'] == fit['selected_update'], 'SOURCE_SELECTED_UPDATE_CHANGED')
    model, metadata = build_original(encoder, seed)
    initialized_sha = state_hash(model.state_dict())
    require(metadata['initial_state_sha256'] == initialized_sha,
            'CANONICAL_UNTRAINED_BUILDER_STATE_MISMATCH')
    if 'initial_state_sha256' in saved:
        require(saved['initial_state_sha256'] == initialized_sha,
                'ORIGINAL_SELECTED_INITIALIZER_IDENTITY_CHANGED')
    if 'build' in fit and 'initial_state_sha256' in fit['build']:
        require(fit['build']['initial_state_sha256'] == initialized_sha,
                'SOURCE_FIT_INITIALIZER_IDENTITY_CHANGED')
    selected_sha = state_hash(saved['model'])
    model.load_state_dict(saved['model'], strict=True)
    require(state_hash(model.state_dict()) == selected_sha, 'RESTORED_SELECTED_STATE_MISMATCH')
    require(sum(parameter.numel() for parameter in model.parameters()) == PARAMETERS[encoder],
            'ORIGINAL_ENCODER_PARAMETER_IDENTITY_CHANGED')
    model.requires_grad_(False)
    model.eval()
    require(not any(parameter.requires_grad for parameter in model.parameters())
            and not any(module.training for module in model.modules()), 'FROZEN_EVAL_SELECTED_MODEL_REQUIRED')
    proof = dict(encoder=encoder, fold=fold, seed=int(seed), parameters=PARAMETERS[encoder],
        selected_checkpoint_sha256=binding['selected_checkpoint_sha256'],
        source_fit_receipt_sha256=c.sha(fit_path), selected_model_state_sha256=selected_sha,
        untrained_initializer_state_sha256=initialized_sha, selected_update=fit.get('selected_update'),
        restored_class=model.__class__.__module__ + '.' + model.__class__.__qualname__,
        trainable_parameters=0, original_model_eval=True, optimizer_states_used=0,
        model_weights_restored_from_source_selected_checkpoint=True)
    del saved
    return model, proof


def encoder_name(unit):
    return f"{unit['encoder']}__{unit['fold']}__seed{int(unit['seed'])}"


def reference_paths(unit, role):
    require(role in ('val', 'test'), 'ONLY_VALIDATION_OR_TARGET_REFERENCE_ALLOWED')
    label = 'source' if role == 'val' else 'target'
    path = c.PRIVATE / 'references' / encoder_name(unit) / (label + '.npz')
    return path, path.with_suffix('.json')


def flow_cache_paths(unit, role):
    require(unit['encoder'] == 'FLOW' and role in ('val', 'test'), 'FLOW_K100_DIAGNOSTIC_ROLE_REQUIRED')
    label = 'source' if role == 'val' else 'target'
    path = c.PRIVATE / 'flow_diagnostics' / encoder_name(unit) / (label + '.npz')
    return path, path.with_suffix('.json')


def cache_input_identity(pack, cutoffs):
    require(all(name in pack for name in INPUT_FIELDS), 'ORIGINAL_TWO_VIEWS_AND_POINT_MASK_REQUIRED')
    raw = np.asarray(pack['raw'])
    reference = np.asarray(pack['reference'])
    mask = np.asarray(pack['point_mask'])
    require(raw.dtype == reference.dtype == np.float32 and mask.dtype == np.bool_,
            'ORIGINAL_FP32_VIEWS_AND_BOOLEAN_MASK_REQUIRED')
    require(raw.shape == reference.shape and raw.ndim == 5 and raw.shape[1:] == (100, 2, 150, 3)
            and mask.shape == raw.shape[:-1], 'FROZEN_VIQ_INPUT_GEOMETRY_REQUIRED')
    np.testing.assert_array_equal(pack['query_records'], c.QUERY)
    signatures = []
    for cutoff in c.CUTOFFS:
        if cutoff not in cutoffs:
            signatures.append('')
            continue
        prefix_mask = mask[:, :cutoff]
        hasher = hashlib.sha256(str(cutoff).encode())
        for value in (np.where(prefix_mask[..., None], raw[:, :cutoff], np.float32(0)),
                      prefix_mask, np.where(prefix_mask[..., None], reference[:, :cutoff], np.float32(0))):
            require(np.isfinite(value).all(), 'NONFINITE_ALLOWED_PREFIX_VALUE')
            hasher.update(array_hash(value).encode())
        signatures.append(hasher.hexdigest())
    metadata = dict(input_fields=list(INPUT_FIELDS),
        full_role_input_array_sha256={name: array_hash(pack[name]) for name in INPUT_FIELDS},
        ids_array_sha256=array_hash(pack['ids']), domains_array_sha256=array_hash(pack['domains']),
        scaler_sha256=str(np.asarray(pack['scaler_sha256']).item()),
        available_cutoffs=list(cutoffs), cutoff_values=list(c.CUTOFFS),
        masked_prefix_input_identity_by_cutoff=dict(zip(map(str, c.CUTOFFS), signatures)),
        future_labels_or_future_support_used_in_forward=False)
    return np.asarray(signatures, dtype='U64'), metadata


def deployment_inputs(pack, index, device):
    return dict(raw=torch.as_tensor(np.ascontiguousarray(pack['raw'][index]),
                                    dtype=torch.float32, device=device),
        point_mask=torch.as_tensor(np.ascontiguousarray(pack['point_mask'][index]),
                                   dtype=torch.bool, device=device),
        reference=torch.as_tensor(np.ascontiguousarray(pack['reference'][index]),
                                  dtype=torch.float32, device=device))


def forward_summary(model, arguments, cutoff, *, predict):
    captured = []

    def capture(module, args):
        require(len(args) == 1 and args[0].ndim == 2 and args[0].shape[1] == 128,
                'UNIQUE_CONDITION_POOL_SUMMARY128_INPUT_REQUIRED')
        captured.append(args[0].detach().clone())

    handle = model.condition_pool.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            if predict:
                result = model(**arguments, cutoff=cutoff)
                anchor = result['anchor']
            else:
                _, anchor, _, _ = model.infer(**arguments, cutoff=cutoff)
                result = None
    finally:
        handle.remove()
    require(len(captured) == 1, 'EXACTLY_ONE_SUMMARY_CAPTURE_PER_ENCODING_REQUIRED')
    summary = captured[0]
    require(summary.dtype == anchor.dtype == torch.float32 and anchor.shape == (len(summary),),
            'FP32_SUMMARY_AND_ANCHOR_REQUIRED')
    require(bool(torch.isfinite(summary).all() and torch.isfinite(anchor).all()),
            'NONFINITE_FROZEN_REPRESENTATION')
    if predict:
        require(result['queries'].shape == (len(summary), 128)
                and result['queries'].dtype == torch.float32
                and bool(torch.isfinite(result['queries']).all()), 'FINITE_FP32_QUERY128_REQUIRED')
    return summary.cpu().numpy(), anchor.cpu().numpy(), result


def capture_flow(model, arguments):
    path = c.ROOT / 'analysis' / c.STAGE / 'flow_state_capture.py'
    spec = importlib.util.spec_from_file_location('_registered_flow_state_capture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.capture_flow_cache(model, arguments, cutoff=100)


def concatenate_flow_batches(batches):
    constant = {'query_records', 'probe_records', 'cutoff', 'time_scale'}
    require(bool(batches), 'NONEMPTY_FLOW_DIAGNOSTIC_BATCHES_REQUIRED')
    result = {}
    for field in batches[0]:
        require(all(field in batch for batch in batches), 'FLOW_CACHE_BATCH_SCHEMA_CHANGED')
        if field in constant:
            for batch in batches[1:]:
                np.testing.assert_array_equal(batch[field], batches[0][field])
            result[field] = batches[0][field]
        else:
            result[field] = np.concatenate([batch[field] for batch in batches])
    return result


def validate_representation_arrays(arrays, count, cutoffs):
    require(set(arrays) == REPRESENTATION_FIELDS, 'REPRESENTATION_CACHE_FIELD_SET_CHANGED')
    require(arrays['summary_by_cutoff'].dtype == arrays['anchor_by_cutoff'].dtype == np.float32,
            'FP32_FROZEN_REPRESENTATION_CACHE_REQUIRED')
    require(arrays['summary_by_cutoff'].shape == (count, 4, 128)
            and arrays['anchor_by_cutoff'].shape == (count, 4), 'FROZEN_REPRESENTATION_GEOMETRY_CHANGED')
    np.testing.assert_array_equal(arrays['cutoff_values'], np.asarray(c.CUTOFFS))
    np.testing.assert_array_equal(arrays['available_cutoffs'], np.asarray(cutoffs))
    for slot, cutoff in enumerate(c.CUTOFFS):
        summary, anchor = arrays['summary_by_cutoff'][:, slot], arrays['anchor_by_cutoff'][:, slot]
        if cutoff in cutoffs:
            require(np.isfinite(summary).all() and np.isfinite(anchor).all(), 'NONFINITE_COMPUTED_CUTOFF_SLOT')
        else:
            require(np.isnan(summary).all() and np.isnan(anchor).all(), 'UNCOMPUTED_CUTOFF_MUST_BE_EXPLICIT_NAN')


def arrays_exact(reference, actual):
    require(set(reference) == set(actual), 'IMMUTABLE_CACHE_FIELD_SET_CHANGED')
    for name in reference:
        left, right = np.asarray(reference[name]), np.asarray(actual[name])
        require(left.shape == right.shape and left.dtype == right.dtype
                and np.ascontiguousarray(left).tobytes() == np.ascontiguousarray(right).tobytes(),
                'IMMUTABLE_CACHE_ARRAY_CHANGED_' + name)


def save_immutable_arrays(path, arrays):
    if path.exists():
        arrays_exact(c.arrays(path), arrays)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    c.save_npz(path, **arrays)
    arrays_exact(c.arrays(path), arrays)
    return True


def prior_restore_tolerance(binding):
    tolerance = binding.get('restore_tolerance', dict(rtol=0.0, atol=1e-10))
    require(isinstance(tolerance, dict), 'PREEXISTING_RESTORE_TOLERANCE_MAPPING_REQUIRED')
    rtol, atol = float(tolerance['rtol']), float(tolerance['atol'])
    require(np.isfinite(rtol) and np.isfinite(atol) and rtol >= 0 and atol >= 0,
            'FINITE_NONNEGATIVE_PREEXISTING_RESTORE_TOLERANCE_REQUIRED')
    return dict(rtol=rtol, atol=atol,
                origin=tolerance.get('origin', 'declared_historical_restore_rule_or_default'))


def compare_old_source(old, output, supervision, binding):
    tolerance = prior_restore_tolerance(binding)
    dense = old.get('prediction')
    queries = old.get('queries')
    if queries is None:
        require(dense is not None, 'HISTORICAL_SOURCE_QUERY_OR_DENSE_PREDICTION_REQUIRED')
        queries = np.asarray(dense)[:, c.QUERY - 1]
    if dense is None:
        from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
        dense = dense_from_queries(queries)
    expected = dict(queries=queries, prediction=dense)
    anchor_field = next((name for name in ('learned_anchor', 'anchor', 'anchors') if name in old), None)
    if anchor_field is not None:
        expected['learned_anchor'] = old[anchor_field]
    comparisons = {}
    for name, reference in expected.items():
        actual = np.asarray(output[name])
        reference = np.asarray(reference)
        require(reference.shape == actual.shape and np.isfinite(reference).all(),
                'HISTORICAL_SOURCE_PREDICTION_GEOMETRY_OR_FINITE_VALUES_CHANGED')
        np.testing.assert_allclose(actual, reference, rtol=tolerance['rtol'], atol=tolerance['atol'])
        comparisons[name] = dict(maximum_absolute_difference=float(np.max(np.abs(actual - reference), initial=0)),
            bitwise_equal=reference.dtype == actual.dtype and reference.tobytes() == actual.tobytes(),
            exact_values_equal=bool(np.array_equal(reference, actual)), within_original_restore_tolerance=True)
    support_fields = [name for name in (*io.ARCHIVE_FIELDS, *io.OPTIONAL_SUPERVISION_FIELDS) if name in old]
    for name in support_fields:
        require(name in supervision, 'PREVIOUS_SOURCE_SUPPORT_FIELD_MISSING_FROM_CURRENT_SUPERVISION')
        np.testing.assert_array_equal(old[name], supervision[name])
    return dict(status='PASS_HISTORICAL_SELECTED_SOURCE_RESTORE', tolerance=tolerance,
        prediction_comparisons=comparisons, source_support_fields_compared=support_fields,
        historical_anchor_prediction_present=anchor_field is not None,
        original_source_archive_overwritten=False, current_cache_replay_rule='bitwise_exact')


def canonical_reference(path, output, supervision):
    io.validate_output(output, len(supervision['ids']))
    expected = dict(output)
    expected.update({name: supervision[name] for name in io.ARCHIVE_FIELDS})
    expected.update({name: supervision[name] for name in io.OPTIONAL_SUPERVISION_FIELDS if name in supervision})
    if path.exists():
        arrays_exact(c.arrays(path), expected)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        io.archive_prediction(path, output, supervision)
        arrays_exact(c.arrays(path), expected)
    return c.sha(path)


def collect(unit, role, *, device='cuda', replay=False):
    """Cache one frozen encoder role; replay mode recomputes exact new arrays."""
    require(role in ('train', 'val', 'test'), 'REGISTERED_SOURCE_OR_TARGET_ROLE_REQUIRED')
    if role == 'test':
        c.verify_source_seal()
    c.math_flags()
    encoder, fold, seed = unit['encoder'], unit['fold'], int(unit['seed'])
    binding, _, _, _, old_source_path = authenticated_binding(encoder, fold, seed, require_source=role == 'val')
    cutoffs = c.CUTOFFS if role == 'train' else (100,)
    began = time.perf_counter()
    pack = c.base.load_data(fold, role, include_reference=True,
                            include_capacity_state=False, include_aux_life=False)
    input_signatures, input_identity = cache_input_identity(pack, cutoffs)
    count = len(pack['ids'])
    require(count > 0 and len(set(pack['ids'].astype(str))) == count, 'NONEMPTY_UNIQUE_ENCODER_COHORT_REQUIRED')
    domains = set(pack['domains'].astype(str))
    require(domains.issubset(c.FOLDS), 'UNKNOWN_DOMAIN_IN_ENCODER_ROLE')
    if role == 'test':
        require(domains == {fold}, 'FROZEN_ENCODER_TARGET_ROLE_DOMAIN_CHANGED')
    else:
        require(fold not in domains, 'SOURCE_ENCODER_ROLE_CONTAINS_OUTER_TARGET')
    path, receipt_path = c.cache_paths(encoder, fold, seed, role)
    path.parent.mkdir(parents=True, exist_ok=True)
    with c.process_lock(path.with_name(role + '.lock')):
        previous = c.read(receipt_path) if receipt_path.exists() else None
        if previous is not None:
            require(previous['status'] == 'COMPLETE_FROZEN_REPRESENTATION_CACHE'
                    and previous['archive_sha256'] == c.sha(path)
                    and previous['collector_code_sha256'] == c.sha(__file__)
                    and previous['restoration']['selected_checkpoint_sha256'] == binding['selected_checkpoint_sha256']
                    and previous['input_identity'] == input_identity, 'EXISTING_REPRESENTATION_CACHE_IDENTITY_CHANGED')
            existing = c.arrays(path)
            validate_representation_arrays(existing, count, cutoffs)
            np.testing.assert_array_equal(existing['ids'], pack['ids'])
            np.testing.assert_array_equal(existing['domains'], pack['domains'])
            for name in ('reference_prediction', 'flow_diagnostic_cache'):
                if name in previous:
                    artifact = previous[name]
                    require(c.sha(c.ROOT / artifact['path']) == artifact['sha256'], 'DERIVED_REFERENCE_ARTIFACT_CHANGED')
            if not replay:
                return previous
        restore_started = time.perf_counter()
        model, restoration = restore_encoder(encoder, fold, seed)
        model = model.to(device).eval()
        before = state_hash(model.state_dict())
        require(before == restoration['selected_model_state_sha256'], 'DEVICE_TRANSFER_CHANGED_SELECTED_STATE')
        restore_seconds = time.perf_counter() - restore_started
        summaries = np.full((count, 4, 128), np.nan, dtype=np.float32)
        anchors = np.full((count, 4), np.nan, dtype=np.float32)
        queries, prediction_anchors, flow_batches = [], [], []
        gpu = torch.device(device).type == 'cuda'
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_event.record(torch.cuda.current_stream(device))
        forward_started = time.perf_counter()
        forward_calls, history_encodings = 0, 0
        for start in range(0, count, MICROBATCH):
            index = slice(start, min(start + MICROBATCH, count))
            arguments = deployment_inputs(pack, index, device)
            for cutoff in cutoffs:
                summary, anchor, output = forward_summary(model, arguments, cutoff, predict=role != 'train')
                slot = c.CUTOFFS.index(cutoff)
                summaries[index, slot] = summary
                anchors[index, slot] = anchor
                history_encodings += 1
                if role != 'train':
                    queries.append(output['queries'].detach().cpu().numpy().astype(np.float64))
                    prediction_anchors.append(anchor.astype(np.float64))
                    forward_calls += 1
                    if encoder == 'FLOW':
                        diagnostic = capture_flow(model, arguments)
                        np.testing.assert_array_equal(diagnostic['queries'], output['queries'].detach().cpu().numpy())
                        np.testing.assert_array_equal(diagnostic['learned_anchor'], anchor)
                        flow_batches.append(diagnostic)
                        history_encodings += 1
        if gpu:
            end_event.record(torch.cuda.current_stream(device))
            end_event.synchronize()
        forward_seconds = time.perf_counter() - forward_started
        after = state_hash(model.state_dict())
        require(before == after and not any(parameter.requires_grad for parameter in model.parameters())
                and not any(module.training for module in model.modules()), 'SELECTED_ENCODER_PARAMETERS_OR_BUFFERS_CHANGED')
        arrays = dict(summary_by_cutoff=summaries, anchor_by_cutoff=anchors,
            ids=pack['ids'], domains=pack['domains'], cutoff_values=np.asarray(c.CUTOFFS, dtype=np.int64),
            available_cutoffs=np.asarray(cutoffs, dtype=np.int64), input_identity_by_cutoff=input_signatures,
            selected_checkpoint_sha256=np.asarray(binding['selected_checkpoint_sha256']),
            selected_model_state_sha256=np.asarray(before), scaler_sha256=pack['scaler_sha256'])
        validate_representation_arrays(arrays, count, cutoffs)
        created = save_immutable_arrays(path, arrays)
        receipt = dict(status='COMPLETE_FROZEN_REPRESENTATION_CACHE', unit=unit, role=role,
            cells=count, available_cutoffs=list(cutoffs), stored_cutoff_slots=list(c.CUTOFFS),
            uncomputed_slots='explicit_FP32_NaN', selected_slots_finite=True,
            summary_geometry=list(summaries.shape), anchor_geometry=list(anchors.shape),
            archive_sha256=c.sha(path), collector_code_sha256=c.sha(__file__),
            restoration=restoration, input_identity=input_identity,
            selected_state_before=before, selected_state_after=after,
            representation_cache_contains_future_labels=False,
            representation_cache_contains_future_support=False,
            model_input_fields=list(INPUT_FIELDS), summary_source='unique_condition_pool_prehook_input_128',
            restoration_wall_seconds=restore_seconds, cache_forward_wall_seconds=forward_seconds,
            history_encoding_calls=history_encodings, original_query_forward_calls=forward_calls,
            cuda_event_seconds=start_event.elapsed_time(end_event) / 1000 if gpu else None,
            cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if gpu else None,
            cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)) if gpu else None,
            inference_microbatch=MICROBATCH, model_frozen_eval=True, optimizer_updates=0,
            new_cache_created=created, cache_replay_rule='bitwise_exact_including_unavailable_slot_NaN_bytes')
        if role != 'train':
            from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
            output = dict(queries=np.concatenate(queries), learned_anchor=np.concatenate(prediction_anchors))
            output['prediction'] = dense_from_queries(output['queries'])
            supervision = c.load_supervision(fold, role)
            for name in io.ARCHIVE_FIELDS:
                require(name in pack, 'ORIGINAL_SUPERVISION_FIELD_MISSING_' + name)
                np.testing.assert_array_equal(pack[name], supervision[name])
            old_comparison = compare_old_source(c.arrays(old_source_path), output, supervision, binding) if role == 'val' else None
            reference_path, reference_receipt_path = reference_paths(unit, role)
            reference_sha = canonical_reference(reference_path, output, supervision)
            reference_receipt = dict(status='COMPLETE_FROZEN_SELECTED_REFERENCE', encoder=encoder,
                fold=fold, seed=seed, role=role, archive_sha256=reference_sha,
                selected_checkpoint_sha256=binding['selected_checkpoint_sha256'],
                selected_model_state_sha256=before, current_frozen_encoder_predictions=True,
                old_source_archive_sha256=binding['source_archive_sha256'] if role == 'val' else None,
                historical_source_restore=old_comparison, original_source_archive_overwritten=False,
                source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json') if role == 'test' else None,
                optimizer_updates=0)
            c.write(reference_receipt_path, reference_receipt)
            receipt['reference_prediction'] = dict(path=reference_path.relative_to(c.ROOT).as_posix(), sha256=reference_sha)
            receipt['historical_source_restore'] = old_comparison
            if encoder == 'FLOW':
                diagnostic_arrays = concatenate_flow_batches(flow_batches)
                diagnostic_arrays.update(ids=pack['ids'], domains=pack['domains'],
                    selected_checkpoint_sha256=np.asarray(binding['selected_checkpoint_sha256']),
                    selected_model_state_sha256=np.asarray(before), scaler_sha256=pack['scaler_sha256'])
                diagnostic_path, diagnostic_receipt_path = flow_cache_paths(unit, role)
                save_immutable_arrays(diagnostic_path, diagnostic_arrays)
                diagnostic_receipt = dict(status='COMPLETE_LABEL_FREE_FLOW_STATE_CACHE', role=role,
                    archive_sha256=c.sha(diagnostic_path), reference_prediction_sha256=reference_sha,
                    selected_checkpoint_sha256=binding['selected_checkpoint_sha256'],
                    selected_model_state_sha256=before, input_identity=input_identity,
                    flow_state_capture_code_sha256=c.sha(c.ROOT / 'analysis' / c.STAGE / 'flow_state_capture.py'),
                    labels_or_future_support_in_cache=False, optimizer_updates=0)
                c.write(diagnostic_receipt_path, diagnostic_receipt)
                receipt['flow_diagnostic_cache'] = dict(path=diagnostic_path.relative_to(c.ROOT).as_posix(),
                                                       sha256=c.sha(diagnostic_path))
        receipt['collection_wall_seconds'] = time.perf_counter() - began
        if previous is None:
            c.write(receipt_path, receipt)
        else:
            require(previous['archive_sha256'] == receipt['archive_sha256'], 'EXACT_CACHE_REPLAY_SHA_CHANGED')
            replay_path = path.with_name(role + '_replay.json')
            c.write(replay_path, dict(status='PASS_EXACT_FROZEN_CACHE_REPLAY', archive_sha256=c.sha(path),
                previous_receipt_sha256=c.sha(receipt_path), selected_state_sha256=before,
                input_identity=input_identity, summary_and_anchor_bitwise_exact=True,
                optimizer_updates=0, wall_seconds=receipt['collection_wall_seconds']))
        del model, pack
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
        return previous or receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--role', choices=('train', 'val', 'test'), required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--replay', action='store_true')
    arguments = parser.parse_args()
    unit = next(row for row in c.encoder_units() if row['name'] == arguments.name)
    result = collect(unit, arguments.role, device=arguments.device, replay=arguments.replay)
    print(json.dumps({name: result[name] for name in ('status', 'unit', 'role', 'cells', 'available_cutoffs',
                                                    'archive_sha256', 'optimizer_updates')}))


if __name__ == '__main__':
    main()
