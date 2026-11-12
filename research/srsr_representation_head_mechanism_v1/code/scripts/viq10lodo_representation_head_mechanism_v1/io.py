"""Fixed-backend inference and compact source-validation prediction records."""
from __future__ import annotations

import time
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from . import common as c
from scripts.signal_only_4lodo_epo import metrics


ARCHIVE_FIELDS = (
    'target_encoded', 'score_mask', 'legacy_score_mask', 'ids', 'domains',
    'loss_mask', 'anchor_label_encoded', 'anchor_capacity_state', 'scaler_sha256',
    'query_records',
)
OPTIONAL_SUPERVISION_FIELDS = ('original_target_mask',)
COMPACT_FORMAT = 'compact_source_candidate_with_supervision_reference_v1'
COMPACT_FIELDS = frozenset(('archive_format', 'queries', 'learned_anchor', 'query_records',
                            'supervision_archive_path', 'supervision_archive_sha256'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def math_flags():
    """Use the same explicit numerical backend for source and target processes."""
    c.math_flags()
    actual = dict(threads=torch.get_num_threads(),
        matmul_TF32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_TF32=bool(torch.backends.cudnn.allow_tf32),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark))
    require(actual == dict(threads=2, matmul_TF32=False, cudnn_TF32=False,
                           cudnn_deterministic=True, cudnn_benchmark=False),
            'REGISTERED_FP32_BACKEND_FLAGS_NOT_EFFECTIVE')
    return actual


def inputs(pack, index, device='cuda', arm=None):
    return c.inputs_for(pack, index, arm=arm, device=device)


@torch.no_grad()
def predict(model, pack, device='cuda', microbatch=8):
    require(int(microbatch) == microbatch and microbatch > 0,
            'POSITIVE_INTEGER_MICROBATCH_REQUIRED')
    count = len(pack['ids'])
    require(count > 0, 'NONEMPTY_PREDICTION_COHORT_REQUIRED')
    require(np.array_equal(pack['query_records'], c.QUERY), 'FIXED_QUERY_COORDINATES_REQUIRED')
    require(not bool(getattr(model, 'native_output', False)), 'ENCODED_OUTPUT_MODEL_REQUIRED')
    backend = math_flags()
    model.eval()
    queries, anchors = [], []
    gpu = torch.device(device).type == 'cuda'
    began = time.perf_counter()
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record(torch.cuda.current_stream(device))
    for start in range(0, count, int(microbatch)):
        index = slice(start, min(start + int(microbatch), count))
        arguments = inputs(pack, index, device=device, arm=getattr(model, 'arm', None))
        arguments['cutoff'] = 100
        result = model(**arguments)
        query, anchor = result['queries'], result['anchor']
        batch = min(int(microbatch), count - start)
        require(query.shape == (batch, 128) and anchor.shape == (batch,),
                'QUERY_ANCHOR_GEOMETRY_CHANGED')
        require(query.dtype == anchor.dtype == torch.float32, 'FP32_ENCODED_PREDICTIONS_REQUIRED')
        require(bool(torch.isfinite(query).all() and torch.isfinite(anchor).all()),
                'NONFINITE_PREDICTIONS')
        queries.append(query.cpu().numpy().astype(np.float64))
        anchors.append(anchor.cpu().numpy().astype(np.float64))
    if gpu:
        end_event.record(torch.cuda.current_stream(device))
        end_event.synchronize()
    query, anchor = np.concatenate(queries), np.concatenate(anchors)
    model.last_inference_cost = dict(
        cells=count, microbatch=int(microbatch), forward_microbatches=len(queries),
        wall_seconds=time.perf_counter() - began,
        cuda_event_seconds=start_event.elapsed_time(end_event) / 1000.0 if gpu else None,
        cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if gpu else None,
        cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)) if gpu else None,
        input_kind=str(pack.get('kind', 'unspecified')), numerical_backend=backend,
        scope='one_K100_input_transfer_and_readout_or_VIQ_forward;shared_GPU_contention',
        cached_representation_cost_excludes_original_encoder_forward=str(pack.get('kind')) == 'B',
        allocator_scope='this_process_model_and_live_tensors;other_GPU_processes_excluded',
        native_to_encoded_conversion=False,
    )
    return dict(queries=query, learned_anchor=anchor, prediction=metrics.dense_from_queries(query))


def load_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def scalar_string(value, name):
    result = np.asarray(value)
    require(result.shape == () and result.dtype.kind in ('U', 'S'), name + '_SCALAR_STRING_REQUIRED')
    item = result.item()
    return item.decode('utf-8') if isinstance(item, bytes) else str(item)


def supervision_reference(pack):
    relative = scalar_string(pack['supervision_archive_path'], 'SUPERVISION_PATH')
    expected = scalar_string(pack['supervision_archive_sha256'], 'SUPERVISION_SHA')
    relative_path = PurePosixPath(relative)
    require(not relative_path.is_absolute() and '..' not in relative_path.parts
            and '\\' not in relative and ':' not in relative, 'ROOT_RELATIVE_SUPERVISION_PATH_REQUIRED')
    require(len(expected) == 64 and all(character in '0123456789abcdef' for character in expected),
            'SUPERVISION_SHA256_REQUIRED')
    path = c.ROOT / Path(*relative_path.parts)
    require(path.resolve().is_relative_to(c.ROOT.resolve()) and path.is_file(),
            'SUPERVISION_REFERENCE_OUTSIDE_PROJECT_OR_MISSING')
    require(c.sha(path) == expected, 'IMMUTABLE_SUPERVISION_ARCHIVE_SHA_CHANGED')
    stored = load_archive(path)
    for key in ARCHIVE_FIELDS:
        require(key in stored and key in pack, 'SUPERVISION_FIELD_MISSING_' + key)
        np.testing.assert_array_equal(stored[key], pack[key])
    for key in OPTIONAL_SUPERVISION_FIELDS:
        require((key in stored) == (key in pack), 'OPTIONAL_SUPERVISION_SCHEMA_CHANGED_' + key)
        if key in stored:
            np.testing.assert_array_equal(stored[key], pack[key])
    return relative, expected, stored


def validate_output(output, count):
    require(output['queries'].shape == (count, 128)
            and output['learned_anchor'].shape == (count,)
            and output['prediction'].shape == (count, 5000), 'PREDICTION_ARCHIVE_GEOMETRY_CHANGED')
    require(all(np.asarray(output[key]).dtype == np.float64
                for key in ('queries', 'learned_anchor', 'prediction')),
            'FP64_ARCHIVE_REPRESENTATION_REQUIRED')
    require(all(np.isfinite(output[key]).all() for key in ('queries', 'learned_anchor', 'prediction')),
            'NONFINITE_PREDICTION_ARCHIVE')
    np.testing.assert_array_equal(output['prediction'], metrics.dense_from_queries(output['queries']))


def archive_prediction(path, output, pack):
    path = Path(path)
    require(path.resolve().is_relative_to(c.PRIVATE.resolve()), 'PRIVATE_PREDICTION_ARCHIVE_PATH_REQUIRED')
    require(np.array_equal(pack['query_records'], c.QUERY), 'FIXED_QUERY_COORDINATES_REQUIRED')
    validate_output(output, len(pack['ids']))
    if path.parent.name == 'validations':
        relative, expected, _ = supervision_reference(pack)
        arrays = dict(archive_format=np.asarray(COMPACT_FORMAT), queries=output['queries'],
            learned_anchor=output['learned_anchor'], query_records=np.asarray(pack['query_records']),
            supervision_archive_path=np.asarray(relative), supervision_archive_sha256=np.asarray(expected))
    else:
        arrays = {key: output[key] for key in ('queries', 'learned_anchor', 'prediction')}
        arrays.update({key: pack[key] for key in ARCHIVE_FIELDS})
        arrays.update({key: pack[key] for key in OPTIONAL_SUPERVISION_FIELDS if key in pack})
    c.save_npz(path, **arrays)


def load_candidate(path, pack):
    """Bind compact predictions to the same immutable scoring supervision."""
    stored = load_archive(path)
    require(set(stored) == COMPACT_FIELDS, 'COMPACT_CANDIDATE_FIELD_SET_CHANGED')
    require(scalar_string(stored['archive_format'], 'ARCHIVE_FORMAT') == COMPACT_FORMAT,
            'COMPACT_SOURCE_CANDIDATE_FORMAT_REQUIRED')
    relative, expected, supervision = supervision_reference(pack)
    require(scalar_string(stored['supervision_archive_path'], 'SUPERVISION_PATH') == relative
            and scalar_string(stored['supervision_archive_sha256'], 'SUPERVISION_SHA') == expected,
            'CANDIDATE_SUPERVISION_REFERENCE_CHANGED')
    np.testing.assert_array_equal(stored['query_records'], pack['query_records'])
    output = dict(queries=stored['queries'], learned_anchor=stored['learned_anchor'],
                  prediction=metrics.dense_from_queries(stored['queries']))
    validate_output(output, len(pack['ids']))
    output.update({key: supervision[key] for key in ARCHIVE_FIELDS})
    output.update({key: supervision[key] for key in OPTIONAL_SUPERVISION_FIELDS if key in supervision})
    return output
