"""VIQ-only inference and private canonical prediction archives."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from . import common as c
from scripts.signal_only_4lodo_epo import metrics


ARCHIVE_FIELDS = (
    "target_encoded", "score_mask", "legacy_score_mask", "ids", "domains",
    "loss_mask", "anchor_label_encoded", "anchor_capacity_state", "scaler_sha256",
    "query_records",
)


def inputs(pack, index, device):
    """Deployment tensors exclude labels, identities and future support."""
    return c.inputs_for(pack, index, device=device)


@torch.no_grad()
def predict(model, pack, device="cuda", microbatch=8):
    if int(microbatch) != microbatch or microbatch <= 0:
        raise ValueError("POSITIVE_INTEGER_MICROBATCH_REQUIRED")
    count = len(pack["raw"])
    if count == 0:
        raise ValueError("EMPTY_PREDICTION_COHORT")
    if not np.array_equal(pack["query_records"], c.QUERY):
        raise ValueError("FIXED_QUERY_COORDINATES_REQUIRED")
    model.eval()
    queries, anchors, anchor_bases, anchor_deltas = [], [], [], []
    gpu = torch.device(device).type == "cuda"
    began = time.perf_counter()
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        event_start.record(torch.cuda.current_stream(device))
    for start in range(0, count, microbatch):
        index = slice(start, start + microbatch)
        arguments = inputs(pack, index, device)
        result = model(**arguments)
        query = result["queries"].float()
        anchor = result["anchor"].float()
        batch_count = len(arguments["raw"])
        if query.shape != (batch_count, 128) or anchor.shape != (batch_count,):
            raise ValueError("QUERY_ANCHOR_OUTPUT_GEOMETRY_CHANGED")
        if bool(getattr(model, "native_output", False)):
            query = (query - 0.8) / 0.2
            anchor = (anchor - 0.8) / 0.2
        if not bool(torch.isfinite(query).all() and torch.isfinite(anchor).all()):
            raise ValueError("NONFINITE_PREDICTIONS")
        queries.append(query.cpu().numpy().astype(np.float64))
        anchors.append(anchor.cpu().numpy().astype(np.float64))
        if 'anchor_base' in result:
            anchor_bases.append(result['anchor_base'].float().cpu().numpy().astype(np.float64))
            anchor_deltas.append(result['anchor_delta'].float().cpu().numpy().astype(np.float64))
    if gpu:
        event_end.record(torch.cuda.current_stream(device))
        event_end.synchronize()
    query = np.concatenate(queries)
    anchor = np.concatenate(anchors)
    model.last_inference_cost = {
        "cells": count,
        "microbatch": int(microbatch),
        "forward_microbatches": len(queries),
        "wall_seconds": time.perf_counter() - began,
        "cuda_event_seconds": event_start.elapsed_time(event_end) / 1000.0 if gpu else None,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if gpu else None,
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if gpu else None,
        "scope": "existing_microbatch_input_transfer_and_full_forward;shared_GPU_contention;no_extra_forward",
        "allocator_scope": "this_process_model_and_live_tensors;other_GPU_processes_excluded",
        "native_to_encoded_FP32": bool(getattr(model, "native_output", False)),
    }
    result = {
        "queries": query,
        "learned_anchor": anchor,
        "prediction": metrics.dense_from_queries(query),
    }
    if anchor_bases:
        assert len(anchor_bases) == len(queries)
        result['anchor_base_encoded'] = np.concatenate(anchor_bases)
        result['anchor_delta_encoded'] = np.concatenate(anchor_deltas)
    return result


def archive_prediction(path, output, pack):
    """Save labels and per-cell identities only to the caller's private path."""
    if not Path(path).resolve().is_relative_to(c.PRIVATE.resolve()):
        raise ValueError("PRIVATE_PREDICTION_ARCHIVE_PATH_REQUIRED")
    count = len(pack["ids"])
    if output["queries"].shape != (count, 128) or output["learned_anchor"].shape != (count,):
        raise ValueError("PREDICTION_COHORT_GEOMETRY_CHANGED")
    if output["prediction"].shape != (count, 5000):
        raise ValueError("DENSE_PREDICTION_GEOMETRY_CHANGED")
    if not np.array_equal(pack["query_records"], c.QUERY):
        raise ValueError("FIXED_QUERY_COORDINATES_REQUIRED")
    if not all(np.isfinite(output[key]).all() for key in ("queries", "learned_anchor", "prediction")):
        raise ValueError("NONFINITE_PREDICTION_ARCHIVE")
    np.testing.assert_array_equal(output["prediction"], metrics.dense_from_queries(output["queries"]))
    arrays = {key: output[key] for key in ("queries", "learned_anchor", "prediction")}
    for key in ('anchor_base_encoded', 'anchor_delta_encoded'):
        if key in output:
            arrays[key] = output[key]
    arrays.update({key: pack[key] for key in ARCHIVE_FIELDS})
    if "original_target_mask" in pack:
        arrays["original_target_mask"] = pack["original_target_mask"]
    c.save_npz(path, **arrays)
