"""Visible-voltage references and charge-coordinate polarization primitives.

The physical cache uses charge-positive current. Q is phase-local transferred
Ah, never SOC. Original point availability and visible voltage are separate.
Only the target keys expose hidden voltage and must stay outside model inputs.
"""
from __future__ import annotations

import json

import torch

from ..shared_degradation_state_v1.model import affine_scan


RECORDS = 100
POINTS = 150
PHASES = 2
KNOTS = 12
REFERENCE_RECORDS = 20
MIN_REFERENCE_VISIBLE = 16
MIN_REFERENCE_UNIQUE = 4
MIN_CHARGE_SPAN_AH = 1e-5
MAX_EDGE_REFERENCE_FRACTION = .20
VALID_CUTOFFS = (40, 60, 80, 100)
MODEL_KEYS = (
    "q", "current", "valid", "voltage_visible", "segment_start", "edge_valid", "delta_q",
    "ref_idx", "ref_span", "ref_q", "ref_v", "ref_i", "ref_valid", "ref_knot_valid",
    "ref_interval_valid", "reference_potential", "r0_base", "rp_base", "lambda_Ah",
    "reference_summary", "reference_lookup", "reference_support", "normalized_q", "shape_basis",
)


def _previous(values):
    return torch.cat((torch.zeros_like(values[..., :1]), values[..., :-1]), dim=-1)


def held_voltage_blocks(point_valid, mode="train_blocks"):
    """Deterministic contiguous storage-index V blocks, before any V statistic."""
    if mode not in ("full", "train_blocks", "evaluation_blocks"):
        raise ValueError(mode)
    if mode == "full":
        return torch.zeros_like(point_valid, dtype=torch.bool)
    # Use the longest original-mask run, with earliest-end tie breaking.
    # A selected block never jumps across an unavailable storage position.
    positions = torch.arange(point_valid.shape[-1], device=point_valid.device).expand_as(point_valid)
    last_invalid = torch.where(~point_valid, positions, -1).cummax(-1).values
    run_length = torch.where(point_valid, positions - last_invalid, 0)
    count, run_end = run_length.max(-1)
    run_start = run_end - count + 1
    width = torch.maximum(torch.full_like(count, 5), torch.floor(.14 * count).long())
    record = torch.arange(point_valid.shape[1], device=point_valid.device)[None, :, None]
    phase = torch.arange(PHASES, device=point_valid.device)[None, None, :]
    base = .19 if mode == "train_blocks" else .32
    fraction = base + .06 * ((record + phase) % 3)
    first = run_start + torch.floor(count * fraction).long()
    return (point_valid & (count >= 32)[..., None] & (positions >= first[..., None])
            & (positions < (first + width)[..., None]))


def charge_polarization(current, delta_q, edge_valid, rp, lambda_Ah):
    """Vectorized p[j]=exp(-dQ/lambda)p[j-1]+Rp(1-exp(...))*mean(I).

    Each record/phase and each mask gap, current-sign break or charge reset
    starts at fixed p=0. No time is inferred during an unavailable interval.
    """
    if current.shape != delta_q.shape or current.shape != edge_valid.shape:
        raise ValueError("Current, charge increments and edge masks must match")
    if rp.ndim == 2:
        rp = rp[:, :, None, None]
    elif rp.ndim == 1:
        rp = rp[:, None, None, None]
    if lambda_Ah.ndim == 2:
        lambda_Ah = lambda_Ah[:, None, :, None]
    decay = delta_q / lambda_Ah.clamp_min(.001)
    coefficient = torch.where(edge_valid, torch.exp(-decay), 0.)
    mean_current = .5 * (current + _previous(current))
    forcing = torch.where(edge_valid, rp * (-torch.expm1(-decay)) * mean_current, 0.)
    return affine_scan(coefficient, forcing)


def _visible_unique(q, visible):
    positions = torch.arange(q.shape[-1], device=q.device).expand_as(q)
    last_seen = torch.where(visible, positions, -1).cummax(-1).values
    previous_seen = torch.cat((torch.full_like(last_seen[..., :1], -1), last_seen[..., :-1]), -1)
    previous_q = q.gather(-1, previous_seen.clamp_min(0))
    return visible & ((previous_seen < 0) | (q > previous_q + 1e-7))


def _lookup_profile(reference_q, reference_values, interval_valid, coordinate):
    """Piecewise-linear lookup with explicit support, zero outside support."""
    batch, records, phases, points = coordinate.shape
    grid = reference_q[:, None].expand(-1, records, -1, -1).contiguous()
    index = torch.searchsorted(grid, coordinate.contiguous(), right=True) - 1
    index = index.clamp(0, reference_q.shape[-1] - 2)
    left_q, right_q = grid.gather(-1, index), grid.gather(-1, index + 1)
    values = reference_values[:, None].expand(-1, records, -1, -1)
    fraction = (coordinate - left_q) / (right_q - left_q).clamp_min(1e-12)
    prediction = torch.lerp(values.gather(-1, index), values.gather(-1, index + 1), fraction)
    intervals = interval_valid[:, None].expand(-1, records, -1, -1)
    support = ((coordinate >= reference_q[:, None, :, :1])
               & (coordinate <= reference_q[:, None, :, -1:])
               & intervals.gather(-1, index) & (right_q > left_q))
    return torch.where(support, prediction, 0.), support


def smooth_shape_basis(normalized_q):
    """Four fixed shared cubic Bernstein functions on supported [0,1] Ah."""
    position = normalized_q.clamp(0., 1.)
    complement = 1 - position
    return torch.stack((complement ** 3, 3 * position * complement ** 2,
                        3 * position ** 2 * complement, position ** 3), dim=-1)


@torch.no_grad()
def prepare_voltage_view(physical_viq, point_mask, *, cutoff=100, mode="full", held_voltage_mask=None):
    """Prepare batch tensors from charge-positive physical VIQ.

    Input shapes are [B,100,2,150,3] and [B,100,2,150]. The original point
    mask is preserved as ``point_mask`` after cutoff. ``voltage_visible`` is a
    separate observation mask. Hidden V is cleaned before reference selection.
    ``voltage_target`` and loss masks belong to the training/scoring container,
    while MODEL_KEYS are the deployable observation inputs.
    """
    if cutoff not in VALID_CUTOFFS:
        raise ValueError(f"Registered cutoff required: {VALID_CUTOFFS}")
    if physical_viq.ndim != 5 or tuple(physical_viq.shape[1:]) != (RECORDS, PHASES, POINTS, 3):
        raise ValueError("Expected physical VIQ [B,100,2,150,3]")
    if point_mask.shape != physical_viq.shape[:-1]:
        raise ValueError("Point mask differs from physical VIQ shape")
    if physical_viq.dtype != torch.float32:
        physical_viq = physical_viq.float()
    original = point_mask.bool().clone()
    original[:, cutoff:] = False
    finite_iq = torch.isfinite(physical_viq[..., 1:]).all(-1)
    valid = original & finite_iq
    current = torch.where(valid, physical_viq[..., 1], 0.)
    absolute_q = torch.where(valid, physical_viq[..., 2], 0.)
    if held_voltage_mask is None:
        held = held_voltage_blocks(valid, mode)
    else:
        if held_voltage_mask.shape != point_mask.shape:
            raise ValueError("Custom voltage holdout mask has the wrong shape")
        held = held_voltage_mask.bool() & valid
    finite_v = torch.isfinite(physical_viq[..., 0])
    visible = valid & finite_v & ~held
    # No arithmetic is performed on hidden or invalid voltage before cleaning.
    observed_voltage = torch.where(visible, physical_viq[..., 0], 0.)
    target = torch.where(valid & finite_v, physical_viq[..., 0], 0.)
    first = valid.long().argmax(-1)
    q_start = absolute_q.gather(-1, first[..., None])
    q = torch.where(valid, absolute_q - q_start, 0.)
    unique = _visible_unique(q, visible)
    q_visible_low = torch.where(visible, q, torch.inf).amin(-1)
    q_visible_high = torch.where(visible, q, -torch.inf).amax(-1)
    # Reject a resetting reference curve. Recurrence on all ordinary records
    # still handles each reset locally and retains the battery in SOH scoring.
    positions = torch.arange(POINTS, device=q.device).expand_as(q)
    previous_valid_index = torch.where(valid, positions, -1).cummax(-1).values
    previous_valid_index = torch.cat((torch.full_like(previous_valid_index[..., :1], -1),
                                      previous_valid_index[..., :-1]), -1)
    previous_valid_q = q.gather(-1, previous_valid_index.clamp_min(0))
    has_reset = (valid & (previous_valid_index >= 0) & (q < previous_valid_q - 1e-7)).any(-1)
    eligible = ((visible.sum(-1) >= MIN_REFERENCE_VISIBLE)
                & (unique.sum(-1) >= MIN_REFERENCE_UNIQUE)
                & ((q_visible_high - q_visible_low) > MIN_CHARGE_SPAN_AH) & ~has_reset)
    eligible[:, REFERENCE_RECORDS:] = False
    reference_valid = eligible.any(1)
    ref_idx = eligible.long().argmax(1)
    batch = torch.arange(q.shape[0], device=q.device)[:, None]
    phase = torch.arange(PHASES, device=q.device)[None, :]
    ref_point_valid = valid[batch, ref_idx, phase]
    ref_unique = unique[batch, ref_idx, phase] & reference_valid[..., None]
    raw_ref_q = q[batch, ref_idx, phase]
    raw_ref_v = observed_voltage[batch, ref_idx, phase]
    raw_ref_i = current[batch, ref_idx, phase]
    ref_span = torch.where(reference_valid, torch.where(ref_point_valid, raw_ref_q, 0.).amax(-1), 0.)
    # Sharing one current scale avoids two independent unconstrained baselines.
    current_values = torch.where(ref_unique, raw_ref_i.abs(), torch.nan).flatten(1)
    current_scale = current_values.nanmedian(dim=-1).values
    current_scale = torch.where(torch.isfinite(current_scale), current_scale, .05).clamp_min(.05)
    r0_base, rp_base = .010 / current_scale, .005 / current_scale
    lambda_Ah = (.15 * ref_span).clamp_min(.001)
    delta = absolute_q - _previous(absolute_q)
    previous_valid = _previous(valid)
    same_sign = current * _previous(current) > 0
    edge_valid = (valid & previous_valid & same_sign & (delta >= 0.)
                  & (delta <= MAX_EDGE_REFERENCE_FRACTION * ref_span[:, None, :, None]))
    delta_q = torch.where(edge_valid, delta.clamp_min(0.), 0.)
    segment_start = valid & ~edge_valid
    base_p = charge_polarization(current, delta_q, edge_valid, rp_base, lambda_Ah)
    raw_ref_p = base_p[batch, ref_idx, phase]
    # Pack first visible samples at each distinct Ah, preserving original
    # storage indices so original-mask holes can invalidate interpolation.
    order = torch.argsort(torch.where(ref_unique, raw_ref_q, torch.inf), dim=-1, stable=True)
    sorted_q = raw_ref_q.gather(-1, order)
    sorted_valid = ref_unique.gather(-1, order)
    sorted_count = sorted_valid.sum(-1)
    first_q = sorted_q[..., :1]
    last_q = sorted_q.gather(-1, (sorted_count - 1).clamp_min(0)[..., None])
    knot_fraction = torch.linspace(0., 1., KNOTS, device=q.device, dtype=q.dtype)
    ref_q = first_q + (last_q - first_q) * knot_fraction
    ref_q = torch.where(reference_valid[..., None], ref_q, 0.)
    safe_sorted_q = torch.where(sorted_valid, sorted_q, torch.inf).contiguous()
    right = torch.searchsorted(safe_sorted_q, ref_q.contiguous(), right=False)
    right = right.clamp_min(1).minimum((sorted_count - 1).clamp_min(1)[..., None])
    left = right - 1
    lower, upper = sorted_q.gather(-1, left), sorted_q.gather(-1, right)
    fraction = ((ref_q - lower) / (upper - lower).clamp_min(1e-12)).clamp(0., 1.)

    def sample(values):
        ordered = values.gather(-1, order)
        result = torch.lerp(ordered.gather(-1, left), ordered.gather(-1, right), fraction)
        return torch.where(reference_valid[..., None], result, 0.)

    ref_v, ref_i, ref_p = sample(raw_ref_v), sample(raw_ref_i), sample(raw_ref_p)
    left_original, right_original = order.gather(-1, left), order.gather(-1, right)
    missing_prefix = (~ref_point_valid).long().cumsum(-1)
    missing_count = missing_prefix.gather(-1, right_original) - missing_prefix.gather(-1, left_original)
    knot_valid = (reference_valid[..., None] & (missing_count == 0)
                  & ((upper - lower) <= MAX_EDGE_REFERENCE_FRACTION * ref_span[..., None]))
    interval_valid = knot_valid[..., 1:] & knot_valid[..., :-1]
    # Ensure the entire interval between adjacent reference knots has original
    # point support, even when both individual knots happen to avoid the hole.
    interval_missing = (missing_prefix.gather(-1, right_original[..., 1:])
                        - missing_prefix.gather(-1, left_original[..., :-1]))
    interval_valid &= interval_missing == 0
    reference_potential = ref_v - ref_i * r0_base[:, None, None] - ref_p
    lookup, reference_support = _lookup_profile(ref_q, reference_potential, interval_valid, q)
    reference_support &= valid & reference_valid[:, None, :, None]
    lookup = torch.where(reference_support, lookup, 0.)
    normalized_q = q / ref_span[:, None, :, None].clamp_min(MIN_CHARGE_SPAN_AH)
    basis = smooth_shape_basis(normalized_q)
    basis = torch.where(reference_support[..., None], basis, 0.)
    after_reference = torch.arange(RECORDS, device=q.device)[None, :, None, None] >= REFERENCE_RECORDS
    voltage_valid = reference_support & finite_v & after_reference
    voltage_loss = voltage_valid & held
    summary = torch.cat((torch.log1p(ref_span), torch.log1p(current_scale)[:, None],
                         reference_valid.float().mean(-1, keepdim=True)), dim=-1)
    return dict(q=q, current=current, valid=valid, point_mask=original, voltage_visible=visible,
                observed_voltage=observed_voltage, held_voltage_mask=held,
                voltage_target=target, voltage_loss_mask=voltage_loss, voltage_valid_mask=voltage_valid,
                segment_start=segment_start, edge_valid=edge_valid, delta_q=delta_q,
                ref_idx=ref_idx, ref_span=ref_span, ref_q=ref_q, ref_v=ref_v, ref_i=ref_i,
                ref_valid=reference_valid, ref_knot_valid=knot_valid, ref_interval_valid=interval_valid,
                reference_potential=reference_potential, r0_base=r0_base, rp_base=rp_base,
                lambda_Ah=lambda_Ah, reference_summary=summary, reference_lookup=lookup,
                reference_support=reference_support, normalized_q=normalized_q, shape_basis=basis)


def reconstruct_voltage(inputs, a, r0_raw, rp_raw):
    """Read candidate states through the shared charge-positive observation.

    a is [B,100,4] with voltage-valued coefficients. R0/Rp raw each have
    shape [B,100]; both phases share one scalar per record. Lambda is fixed.
    """
    expected = inputs["q"].shape[:2]
    if a.shape != (*expected, 4) or r0_raw.shape != expected or rp_raw.shape != expected:
        raise ValueError("Expected shared a[B,100,4] and two resistance raw[B,100] states")
    r0 = inputs["r0_base"][:, None] * torch.exp(torch.tanh(r0_raw))
    rp = inputs["rp_base"][:, None] * torch.exp(torch.tanh(rp_raw))
    polarization = charge_polarization(inputs["current"], inputs["delta_q"], inputs["edge_valid"],
                                      rp, inputs["lambda_Ah"])
    shape_voltage = (inputs["shape_basis"] * a[:, :, None, None, :]).sum(-1)
    candidate = (inputs["reference_lookup"] + shape_voltage
                 + inputs["current"] * r0[:, :, None, None] + polarization)
    support = inputs["reference_support"]
    return dict(voltage=torch.where(support, candidate, 0.), polarization=polarization,
                shape_voltage=shape_voltage, r0=r0, rp=rp, support=support)


def self_test():
    torch.manual_seed(731)
    q = torch.linspace(0., 1., POINTS)
    physical = torch.zeros((2, RECORDS, PHASES, POINTS, 3))
    physical[..., 2] = q
    physical[:, :, 0, :, 1] = 1.5
    physical[:, :, 1, :, 1] = -1.5
    physical[:, :, 0, :, 0] = 3.1 + q
    physical[:, :, 1, :, 0] = 4.1 - q
    mask = torch.ones(physical.shape[:-1], dtype=torch.bool)
    first = prepare_voltage_view(physical, mask, mode="train_blocks")
    changed = physical.clone()
    changed[..., 0][first["held_voltage_mask"]] = torch.nan
    second = prepare_voltage_view(changed, mask, held_voltage_mask=first["held_voltage_mask"])
    hidden_difference = max(float((first[key].float() - second[key].float()).abs().max()) for key in MODEL_KEYS)
    cutoff_errors = {}
    for cutoff in VALID_CUTOFFS:
        baseline = prepare_voltage_view(physical, mask, cutoff=cutoff, mode="evaluation_blocks")
        altered = physical.clone()
        altered[:, cutoff:] = torch.nan
        checked = prepare_voltage_view(altered, mask, cutoff=cutoff, mode="evaluation_blocks")
        cutoff_errors[str(cutoff)] = max(float((baseline[key].float() - checked[key].float()).abs().max())
                                         for key in MODEL_KEYS)
    late = physical.clone()
    late[:, REFERENCE_RECORDS:, :, :, :2] += 9.
    changed_reference = prepare_voltage_view(late, mask, mode="train_blocks")
    reference_difference = max(float((first[key].float() - changed_reference[key].float()).abs().max())
                               for key in ("ref_idx", "ref_span", "ref_q", "ref_v", "ref_i", "reference_potential", "r0_base", "rp_base"))
    a = torch.zeros((2, RECORDS, 4), requires_grad=True)
    r0_raw = torch.zeros((2, RECORDS), requires_grad=True)
    rp_raw = torch.zeros((2, RECORDS), requires_grad=True)
    output = reconstruct_voltage(first, a, r0_raw, rp_raw)
    loss = (output["voltage"][first["voltage_loss_mask"]] - .5).square().mean()
    loss.backward()
    gradients = {"a": float(a.grad.norm()), "r0": float(r0_raw.grad.norm()), "rp": float(rp_raw.grad.norm())}
    # Independent sequential recurrence, including an interior unavailable point.
    gap_mask = mask.clone()
    gap_mask[..., 49] = False
    gap = prepare_voltage_view(physical, gap_mask)
    scanned = charge_polarization(gap["current"], gap["delta_q"], gap["edge_valid"],
                                  gap["rp_base"], gap["lambda_Ah"])
    sequential = torch.zeros_like(scanned)
    for index in range(1, POINTS):
        decay = gap["delta_q"][..., index] / gap["lambda_Ah"][:, None, :]
        mean_i = .5 * (gap["current"][..., index] + gap["current"][..., index - 1])
        step = torch.exp(-decay) * sequential[..., index - 1] + (
            gap["rp_base"][:, None, None] * -torch.expm1(-decay) * mean_i)
        sequential[..., index] = torch.where(gap["edge_valid"][..., index], step, 0.)
    scan_error = float((sequential - scanned).abs().max())
    basis_error = float((first["shape_basis"].sum(-1)[first["reference_support"]] - 1).abs().max())
    passed = (hidden_difference == 0. and reference_difference == 0.
              and max(cutoff_errors.values()) == 0. and scan_error < 1e-7 and basis_error < 1e-6
              and all(value > 0 for value in gradients.values())
              and not first["voltage_loss_mask"][:, :REFERENCE_RECORDS].any().item())
    result = dict(status="PASS" if passed else "FAIL", optimizer_updates=0,
                  hidden_voltage_model_input_max_difference=hidden_difference,
                  cutoff_max_differences=cutoff_errors, later_records_reference_max_difference=reference_difference,
                  scan_vs_sequential_max_abs=scan_error, shared_basis_partition_error=basis_error,
                  gradients=gradients, valid_reference_phases=int(first["ref_valid"].sum()),
                  masked_voltage_points=int(first["voltage_loss_mask"].sum()))
    print(json.dumps(result), flush=True)
    if not passed:
        raise AssertionError(result)
    return result


if __name__ == "__main__":
    self_test()
