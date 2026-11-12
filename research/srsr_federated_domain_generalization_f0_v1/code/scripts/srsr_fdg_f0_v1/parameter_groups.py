"""Scalar-exhaustive diagnostic groups for the locked 100,525-parameter SR111.

The partition operates on registered parameter slices. Shared frontend and
normalization parameters remain shared because both R and N use them. The
helpers only read tensors and return detached vectors, with no model update.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping

import torch


GROUPS = ("content", "selection", "shared_local", "history", "state_condition", "anchor", "future")
EXPECTED_GROUP_COUNTS = dict(content=8512, selection=812, shared_local=15688, history=56560,
                             state_condition=15112, anchor=1089, future=2752)
TOTAL_PARAMETERS = 100525
PARAMETER_SHAPES = {
    "anchor_head.0.bias": [
        32
    ],
    "anchor_head.0.weight": [
        32,
        32
    ],
    "anchor_head.2.bias": [
        1
    ],
    "anchor_head.2.weight": [
        1,
        32
    ],
    "condition_blocks.0.mixer.A_log": [
        8
    ],
    "condition_blocks.0.mixer.D": [
        8
    ],
    "condition_blocks.0.mixer.conv1d.bias": [
        160
    ],
    "condition_blocks.0.mixer.conv1d.weight": [
        160,
        1,
        4
    ],
    "condition_blocks.0.mixer.dt_bias": [
        8
    ],
    "condition_blocks.0.mixer.in_proj.weight": [
        296,
        64
    ],
    "condition_blocks.0.mixer.norm.weight": [
        128
    ],
    "condition_blocks.0.mixer.out_proj.weight": [
        64,
        128
    ],
    "condition_blocks.0.norm.bias": [
        64
    ],
    "condition_blocks.0.norm.weight": [
        64
    ],
    "condition_blocks.1.mixer.A_log": [
        8
    ],
    "condition_blocks.1.mixer.D": [
        8
    ],
    "condition_blocks.1.mixer.conv1d.bias": [
        160
    ],
    "condition_blocks.1.mixer.conv1d.weight": [
        160,
        1,
        4
    ],
    "condition_blocks.1.mixer.dt_bias": [
        8
    ],
    "condition_blocks.1.mixer.in_proj.weight": [
        296,
        64
    ],
    "condition_blocks.1.mixer.norm.weight": [
        128
    ],
    "condition_blocks.1.mixer.out_proj.weight": [
        64,
        128
    ],
    "condition_blocks.1.norm.bias": [
        64
    ],
    "condition_blocks.1.norm.weight": [
        64
    ],
    "condition_norm.bias": [
        64
    ],
    "condition_norm.weight": [
        64
    ],
    "condition_pool.0.bias": [
        64
    ],
    "condition_pool.0.weight": [
        64,
        128
    ],
    "condition_pool.2.bias": [
        16
    ],
    "condition_pool.2.weight": [
        16,
        64
    ],
    "cycle_projection.bias": [
        64
    ],
    "cycle_projection.weight": [
        64,
        132
    ],
    "decoder.0.bias": [
        64
    ],
    "decoder.0.weight": [
        64,
        16
    ],
    "decoder.2.weight": [
        1,
        64
    ],
    "frontend.embedding.0.bias": [
        64
    ],
    "frontend.embedding.0.weight": [
        64,
        40
    ],
    "frontend.embedding.2.bias": [
        64
    ],
    "frontend.embedding.2.weight": [
        64
    ],
    "frontend.phase_embedding": [
        2,
        64
    ],
    "generator_f.net.0.bias": [
        32
    ],
    "generator_f.net.0.weight": [
        32,
        16
    ],
    "generator_f.net.2.bias": [
        32
    ],
    "generator_f.net.2.weight": [
        32,
        32
    ],
    "local.mixer.A_log": [
        4
    ],
    "local.mixer.D": [
        4
    ],
    "local.mixer.conv1d.bias": [
        72
    ],
    "local.mixer.conv1d.weight": [
        72,
        1,
        4
    ],
    "local.mixer.dt_bias": [
        4
    ],
    "local.mixer.in_proj.weight": [
        140,
        64
    ],
    "local.mixer.norm.weight": [
        64
    ],
    "local.mixer.out_proj.weight": [
        64,
        64
    ],
    "local.norm.bias": [
        64
    ],
    "local.norm.weight": [
        64
    ],
    "state_projection.0.bias": [
        40
    ],
    "state_projection.0.weight": [
        40,
        128
    ],
    "state_projection.2.bias": [
        16
    ],
    "state_projection.2.weight": [
        16,
        40
    ]
}
BUFFER_SHAPES = {
    "frontend.patch_position": [
        15,
        64
    ],
    "query_records": [
        128
    ],
    "record_position": [
        100,
        64
    ]
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class ParameterSlice:
    parameter: str
    group: str
    start: int
    stop: int
    component: str

    @property
    def scalars(self):
        return self.stop - self.start


@dataclass(frozen=True)
class ParameterLayout:
    slices: tuple[ParameterSlice, ...]
    kind: str = "canonical_mechanism_slices"
    matched_seed: int | None = None

    def manifest(self):
        return layout_manifest(self)


def _group_for_whole_parameter(name):
    if name.startswith(("frontend.", "local.", "cycle_projection.")):
        return "shared_local"
    if name.startswith(("condition_blocks.", "condition_norm.")):
        return "history"
    if name.startswith(("state_projection.", "condition_pool.")):
        return "state_condition"
    if name.startswith("anchor_head."):
        return "anchor"
    if name.startswith(("generator_f.", "decoder.")):
        return "future"
    raise ValueError("UNREGISTERED_PARAMETER_PATH/" + name)


def canonical_layout():
    slices = []
    for name, shape in PARAMETER_SHAPES.items():
        size = math.prod(shape)
        if name == "local.mixer.in_proj.weight":
            for component, group, first, last in (
                ("z", "content", 0, 64), ("x", "content", 64, 128),
                ("B", "selection", 128, 132), ("C", "selection", 132, 136),
                ("delta", "selection", 136, 140)):
                slices.append(ParameterSlice(name, group, first * 64, last * 64, component))
        elif name in ("local.mixer.conv1d.weight", "local.mixer.conv1d.bias"):
            stride = math.prod(shape[1:])
            for component, group, first, last in (
                ("x_depthwise", "content", 0, 64),
                ("B_depthwise", "selection", 64, 68),
                ("C_depthwise", "selection", 68, 72)):
                slices.append(ParameterSlice(name, group, first * stride, last * stride, component))
        elif name == "local.mixer.dt_bias":
            slices.append(ParameterSlice(name, "selection", 0, size, "delta_bias"))
        else:
            slices.append(ParameterSlice(name, _group_for_whole_parameter(name), 0, size, "whole_parameter"))
    layout = ParameterLayout(tuple(slices))
    validate_layout(layout)
    return layout


def validate_layout(layout):
    coverage = {name: torch.zeros(math.prod(shape), dtype=torch.int16) for name, shape in PARAMETER_SHAPES.items()}
    counts = dict.fromkeys(GROUPS, 0)
    for part in layout.slices:
        require(part.parameter in coverage and part.group in counts, "UNKNOWN_PARAMETER_OR_GROUP_IN_LAYOUT")
        require(0 <= part.start < part.stop <= coverage[part.parameter].numel(), "SLICE_OUTSIDE_PARAMETER")
        coverage[part.parameter][part.start:part.stop] += 1
        counts[part.group] += part.scalars
    require(all(bool((value == 1).all()) for value in coverage.values()), "PARAMETER_SCALAR_GAP_OR_OVERLAP")
    require(counts == EXPECTED_GROUP_COUNTS and sum(counts.values()) == TOTAL_PARAMETERS,
            "REGISTERED_GROUP_SCALAR_COUNTS_CHANGED")
    return counts


def validate_model(model, layout=None):
    layout = canonical_layout() if layout is None else layout
    counts = validate_layout(layout)
    pairs = list(model.named_parameters(remove_duplicate=False))
    require(len({id(value) for _, value in pairs}) == len(pairs), "PARAMETER_ALIAS_REQUIRES_EXPLICIT_NEW_LAYOUT")
    parameters = dict(pairs)
    require(set(parameters) == set(PARAMETER_SHAPES), "FIXED_SR111_PARAMETER_NAMES_CHANGED")
    require(all(tuple(parameters[name].shape) == tuple(shape) for name, shape in PARAMETER_SHAPES.items()),
            "FIXED_SR111_PARAMETER_SHAPES_CHANGED")
    buffers = dict(model.named_buffers())
    require(set(buffers) == set(BUFFER_SHAPES)
            and all(tuple(buffers[name].shape) == tuple(shape) for name, shape in BUFFER_SHAPES.items()),
            "FIXED_SR111_BUFFER_SCHEMA_CHANGED")
    require(sum(value.numel() for value in parameters.values()) == TOTAL_PARAMETERS,
            "FIXED_SR111_PARAMETER_TOTAL_CHANGED")
    return dict(status="PASS_COMPLETE_SCALAR_PARTITION", group_counts=counts,
        total_parameters=TOTAL_PARAMETERS, parameter_tensors=len(parameters),
        excluded_buffers={name: dict(shape=list(value.shape), scalars=value.numel(), dtype=str(value.dtype))
                          for name, value in buffers.items()},
        excluded_buffer_scalars=sum(value.numel() for value in buffers.values()))


def _ranked_rows(rows, seed, key):
    def rank(index):
        return hashlib.sha256(
            f"pcsa_fdg_f0_matched_grouping_v1/{seed}/{key}/{index}".encode("utf-8")).digest()
    return sorted(range(rows), key=rank)


def _runs(rows):
    values = sorted(rows)
    first = previous = values[0]
    output = []
    for value in values[1:]:
        if value != previous + 1:
            output.append((first, previous + 1))
            first = value
        previous = value
    output.append((first, previous + 1))
    return output


def matched_random_layout(seed):
    """Preserve each tensor's group scalar counts using source-fixed row ranks.

    The projection shuffles complete output rows. The depthwise weight and its
    bias use the same channel permutation. dt_bias stays entirely selection,
    because its within-tensor selection count is four. No parameter value,
    gradient, domain label, validation error or target result enters the ranks.
    """
    require(isinstance(seed, int) and not isinstance(seed, bool), "EXPLICIT_INTEGER_MATCHED_SEED_REQUIRED")
    reference = canonical_layout()
    projection_rows = _ranked_rows(140, seed, "local.in_proj.output_rows")
    convolution_rows = _ranked_rows(72, seed, "local.depthwise.channels")
    replacements = {
        "local.mixer.in_proj.weight": (projection_rows[:128], projection_rows[128:]),
        "local.mixer.conv1d.weight": (convolution_rows[:64], convolution_rows[64:]),
        "local.mixer.conv1d.bias": (convolution_rows[:64], convolution_rows[64:])}
    slices = [part for part in reference.slices if part.parameter not in replacements]
    for name, (content_rows, selection_rows) in replacements.items():
        stride = math.prod(PARAMETER_SHAPES[name][1:])
        for group, rows in (("content", content_rows), ("selection", selection_rows)):
            for first, last in _runs(rows):
                slices.append(ParameterSlice(name, group, first * stride, last * stride,
                                             "source_fixed_random_same_tensor_rows"))
    layout = ParameterLayout(tuple(sorted(slices, key=lambda part: (part.parameter, part.start))),
                             kind="matched_source_fixed_row_partition", matched_seed=seed)
    validate_layout(layout)
    expected = tensor_group_counts(reference)
    require(tensor_group_counts(layout) == expected, "MATCHED_WITHIN_TENSOR_GROUP_COUNTS_CHANGED")
    return layout


def tensor_group_counts(layout):
    counts = {}
    for part in layout.slices:
        key = (part.parameter, part.group)
        counts[key] = counts.get(key, 0) + part.scalars
    return counts


def layout_manifest(layout=None):
    layout = canonical_layout() if layout is None else layout
    counts = validate_layout(layout)
    rows = []
    for name, shape in PARAMETER_SHAPES.items():
        stride = math.prod(shape[1:])
        parts = []
        for part in layout.slices:
            if part.parameter != name:
                continue
            entry = asdict(part)
            entry["scalars"] = part.scalars
            entry["axis0_start"] = part.start // stride if part.start % stride == 0 else None
            entry["axis0_stop"] = part.stop // stride if part.stop % stride == 0 else None
            parts.append(entry)
        rows.append(dict(parameter=name, shape=list(shape), scalars=math.prod(shape),
                         scalar_coverage_minimum=1, scalar_coverage_maximum=1, slices=parts))
    payload = dict(kind=layout.kind, matched_seed=layout.matched_seed, group_order=list(GROUPS),
        group_counts=counts, total_parameters=TOTAL_PARAMETERS, parameter_tensors=len(PARAMETER_SHAPES),
        parameters=rows, excluded_buffers={name: list(shape) for name, shape in BUFFER_SHAPES.items()},
        shared_parameter_interpretation="frontend_phase_embedding_norm_A_D_output_cycle_projection_shared_and_fixed_position_buffers_excluded",
        partition_is_parameter_ownership_not_exclusive_information_dependency=True)
    identity = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return dict(payload, layout_sha256=hashlib.sha256(identity).hexdigest())


def parameter_snapshot(model, layout=None):
    """Return independent CPU parameter clones, excluding every buffer."""
    validate_model(model, layout)
    return {name: value.detach().cpu().clone() for name, value in model.named_parameters()}


def _vectors(values: Mapping, layout, *, missing_zero=False, device="cpu", dtype=torch.float64):
    validate_layout(layout)
    require(set(values) <= set(PARAMETER_SHAPES) | set(BUFFER_SHAPES), "UNREGISTERED_STATE_VECTOR_KEYS")
    chunks = {name: [] for name in GROUPS}
    defined = dict.fromkeys(GROUPS, 0)
    missing = {name: [] for name in GROUPS}
    for part in layout.slices:
        tensor = values.get(part.parameter)
        if tensor is None:
            require(missing_zero, "MISSING_PARAMETER_VECTOR_SOURCE/" + part.parameter)
            chunk = torch.zeros(part.scalars, dtype=dtype, device=device)
            missing[part.group].append(asdict(part))
        else:
            require(isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided
                    and tensor.is_floating_point() and tuple(tensor.shape) == tuple(PARAMETER_SHAPES[part.parameter]),
                    "VECTOR_SOURCE_PARAMETER_SHAPE_OR_DTYPE_CHANGED/" + part.parameter)
            chunk = tensor.detach().reshape(-1)[part.start:part.stop].to(device=device, dtype=dtype)
            require(bool(torch.isfinite(chunk).all()), "NONFINITE_PARAMETER_VECTOR_SOURCE/" + part.parameter)
            defined[part.group] += part.scalars
        chunks[part.group].append(chunk)
    vectors = {group: torch.cat(chunks[group]) for group in GROUPS}
    receipt = {group: dict(scalars=EXPECTED_GROUP_COUNTS[group], defined_source_scalars=defined[group],
        missing_source_scalars=EXPECTED_GROUP_COUNTS[group] - defined[group], missing_slices=missing[group],
        exact_zero_scalars=int((vectors[group] == 0).sum()),
        L2_norm=float(torch.linalg.vector_norm(vectors[group].to(torch.float64)))) for group in GROUPS}
    return vectors, dict(layout_sha256=layout_manifest(layout)["layout_sha256"], groups=receipt,
                         buffers_excluded=True, model_or_tensor_values_modified=False)


def state_vectors(state_dict, layout=None, *, device="cpu", dtype=torch.float64):
    layout = canonical_layout() if layout is None else layout
    return _vectors(state_dict, layout, device=device, dtype=dtype)


def gradient_vectors(model, layout=None, *, device="cpu", dtype=torch.float64):
    layout = canonical_layout() if layout is None else layout
    validate_model(model, layout)
    values = {name: value.grad for name, value in model.named_parameters()}
    return _vectors(values, layout, missing_zero=True, device=device, dtype=dtype)


def update_vectors(before_state, after_state, layout=None, *, device="cpu", dtype=torch.float64):
    """Extract after-before and report shared-storage snapshot misuse."""
    layout = canonical_layout() if layout is None else layout
    before, before_receipt = _vectors(before_state, layout, device=device, dtype=dtype)
    after, after_receipt = _vectors(after_state, layout, device=device, dtype=dtype)
    updates = {group: after[group] - before[group] for group in GROUPS}
    require(all(bool(torch.isfinite(value).all()) for value in updates.values()), "NONFINITE_PARAMETER_UPDATE")
    aliases = [name for name in PARAMETER_SHAPES
               if before_state[name].device == after_state[name].device
               and before_state[name].untyped_storage().data_ptr() == after_state[name].untyped_storage().data_ptr()]
    norms = {group: float(torch.linalg.vector_norm(value.to(torch.float64))) for group, value in updates.items()}
    return updates, dict(layout_sha256=before_receipt["layout_sha256"], shared_storage_snapshot_parameter_names=aliases,
        shared_storage_snapshots_require_interpretation=bool(aliases),
        update_norms=norms,
        groups={group: dict(scalars=count, defined_source_scalars=count, missing_source_scalars=0,
                            L2_norm=norms[group]) for group, count in EXPECTED_GROUP_COUNTS.items()},
        before_groups=before_receipt["groups"], after_groups=after_receipt["groups"],
        buffers_excluded=True, model_or_tensor_values_modified=False)


def vector_cosine(left, right):
    """Return None for a zero-norm vector; finite nonzero vectors use FP64."""
    require(isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
            and left.ndim == right.ndim == 1 and left.shape == right.shape and left.numel() > 0,
            "MATCHED_NONEMPTY_VECTOR_GEOMETRY_REQUIRED")
    first, second = left.detach().cpu().double(), right.detach().cpu().double()
    require(bool(torch.isfinite(first).all() and torch.isfinite(second).all()), "FINITE_COSINE_VECTORS_REQUIRED")
    scales = first.abs().max(), second.abs().max()
    if bool(scales[0] == 0 or scales[1] == 0):
        return None
    first, second = first / scales[0], second / scales[1]
    first = first / torch.linalg.vector_norm(first)
    second = second / torch.linalg.vector_norm(second)
    value = float(torch.dot(first, second))
    return max(-1.0, min(1.0, value))


def group_cosines(left_vectors, right_vectors, left_receipt, right_receipt):
    require(set(left_vectors) == set(right_vectors) == set(GROUPS), "ALL_REGISTERED_GROUP_VECTORS_REQUIRED")
    require(left_receipt["layout_sha256"] == right_receipt["layout_sha256"], "COSINE_PARAMETER_COORDINATES_CHANGED")
    return {group: dict(cosine=vector_cosine(left_vectors[group], right_vectors[group]),
        left_defined_source_scalars=left_receipt["groups"][group]["defined_source_scalars"],
        right_defined_source_scalars=right_receipt["groups"][group]["defined_source_scalars"])
        for group in GROUPS}

