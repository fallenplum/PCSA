"""Lossless gradient intents between complete optimizer checkpoints.

Recovery materializes already-recorded logical AdamW updates without a model
forward, label read, new sample presentation, or new logical training update.
The per-step checksums are non-cryptographic bit-pattern diagnostics; complete
checkpoint files additionally retain their ordinary SHA256 identities.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch

from . import common as c
from scripts.signal_only_4lodo_epo.train import atomic_torch_save, restore_rng


def _integer_view(tensor):
    value = tensor.detach().contiguous()
    if value.dtype in (torch.float32, torch.int32):
        return value.view(torch.int32)
    if value.dtype in (torch.float64, torch.int64):
        return value.view(torch.int64)
    if value.dtype in (torch.float16, torch.bfloat16, torch.int16):
        return value.view(torch.int16)
    return value.view(torch.int8)


def pack_gradient(gradient):
    if gradient is None:
        return None
    c.require(gradient.layout == torch.strided, 'STRIDED_FAIR_GRADIENT_REQUIRED')
    flat = gradient.detach().contiguous().reshape(-1)
    bits = _integer_view(flat)
    indices = torch.nonzero(bits != 0, as_tuple=False).reshape(-1)
    # A bitwise test preserves negative zero, unlike floating != 0.
    if indices.numel() * (8 + flat.element_size()) < flat.numel() * flat.element_size():
        return dict(kind='sparse_flat_bits_preserving', shape=list(gradient.shape),
            stride=list(gradient.stride()), dtype=str(gradient.dtype),
            indices=indices.cpu(), values=flat[indices].cpu())
    return dict(kind='dense', value=gradient.detach().to('cpu', copy=True),
        shape=list(gradient.shape), stride=list(gradient.stride()), dtype=str(gradient.dtype))


def unpack_gradient(payload, parameter):
    if payload is None:
        return None
    c.require(list(parameter.shape) == payload['shape']
        and str(parameter.dtype) == payload['dtype'], 'JOURNAL_GRADIENT_GEOMETRY_CHANGED')
    if payload['kind'] == 'dense':
        result = payload['value'].to(parameter.device, copy=True)
    else:
        c.require(payload['kind'] == 'sparse_flat_bits_preserving', 'UNKNOWN_JOURNAL_GRADIENT_FORMAT')
        flat = torch.zeros(parameter.numel(), dtype=parameter.dtype, device=parameter.device)
        flat[payload['indices'].to(parameter.device)] = payload['values'].to(parameter.device)
        result = flat.reshape(parameter.shape)
    if list(result.stride()) != payload['stride']:
        restored = torch.empty_strided(payload['shape'], payload['stride'],
            dtype=parameter.dtype, device=parameter.device)
        restored.copy_(result)
        result = restored
    return result


def pack_gradients(model):
    return [(name, pack_gradient(parameter.grad)) for name, parameter in model.named_parameters()]


def restore_gradients(model, payload):
    named = list(model.named_parameters())
    c.require([name for name, _ in named] == [name for name, _ in payload],
        'JOURNAL_PARAMETER_ORDER_CHANGED')
    for (_, parameter), (_, packed) in zip(named, payload):
        parameter.grad = unpack_gradient(packed, parameter)


def scaler_state_after(before, finite):
    if not before:
        return {}
    result = copy.deepcopy(before)
    c.require(0 <= int(before['_growth_tracker']) < int(before['growth_interval']),
        'INVALID_GRADSCALER_GROWTH_TRACKER')
    if not finite:
        result['scale'] = float(np.float32(np.float64(before['scale']) * before['backoff_factor']))
        result['_growth_tracker'] = 0
    else:
        growth = int(before['_growth_tracker']) + 1
        if growth >= int(before['growth_interval']):
            with np.errstate(over='ignore'):
                candidate = np.float32(np.float64(before['scale']) * before['growth_factor'])
            if math.isfinite(float(candidate)):
                result['scale'] = float(candidate)
            growth = 0
        result['_growth_tracker'] = growth
    return result


def summary_indices(count, device):
    """Exact bounded indices, including tensor lengths beyond FP32 integers."""
    count = int(count)
    c.require(count >= 0, 'NEGATIVE_SUMMARY_LENGTH')
    points = min(count, 17)
    if not points:
        return torch.empty(0, dtype=torch.int64, device=device)
    return torch.arange(points, dtype=torch.int64, device=device) * (count-1) // max(points-1, 1)


def _tensor_summary_payload(name, tensor):
    """Build exact integer diagnostics on-device, without synchronizing CPU."""
    bits = _integer_view(tensor).reshape(-1)
    count = bits.numel()
    total = torch.zeros((), dtype=torch.int64, device=bits.device)
    weighted = torch.zeros_like(total)
    chunk = 1 << 20
    for start in range(0, count, chunk):
        values = bits[start:start+chunk].to(torch.int64)
        weights = (torch.arange(len(values), device=bits.device, dtype=torch.int64) % 1024) + 1
        total += values.sum()
        weighted += (values * weights).sum()
    index = summary_indices(count, bits.device)
    numbers = torch.cat((total.reshape(1), weighted.reshape(1),
        bits[index].to(torch.int64) if count else bits.to(torch.int64)))
    metadata = dict(name=name, dtype=str(tensor.dtype), shape=list(tensor.shape),
        stride=list(tensor.stride()))
    return metadata, numbers


def _materialize_tensor_summary(metadata, numbers):
    return dict(metadata, bit_sum=numbers[0], weighted_bit_sum=numbers[1], samples=numbers[2:])


def _tensor_summary(name, tensor):
    """Preserved per-tensor interface used by independent diagnostic tests."""
    metadata, numbers = _tensor_summary_payload(name, tensor)
    return _materialize_tensor_summary(metadata, numbers.cpu().tolist())


def state_summary(model, optimizer):
    rows, by_device = [], {}

    def add_tensor(name, value):
        metadata, numbers = _tensor_summary_payload(name, value)
        row_index = len(rows)
        rows.append(metadata)
        by_device.setdefault(numbers.device, []).append((row_index, numbers))

    for name, value in model.state_dict().items():
        add_tensor('model/' + name, value)
    for name, parameter in model.named_parameters():
        for key, value in sorted(optimizer.state.get(parameter, {}).items()):
            if torch.is_tensor(value):
                add_tensor('optimizer/' + name + '/' + key, value)
            else:
                rows.append(dict(name='optimizer/' + name + '/' + key, value=value))
    # Tensor arithmetic, sums, weights, samples and row ordering are unchanged;
    # only their tiny integer results cross each device boundary together.
    for entries in by_device.values():
        flattened = torch.cat([numbers for _, numbers in entries]).cpu().tolist()
        cursor = 0
        for row_index, numbers in entries:
            count = numbers.numel()
            rows[row_index] = _materialize_tensor_summary(rows[row_index], flattened[cursor:cursor+count])
            cursor += count
    return dict(algorithm='noncryptographic_integer_bit_sums_weighted_sums_and17samples_per_tensor',
        sha256_of_diagnostic_rows=c.canonical_sha(rows), tensor_rows=len(rows))


def write_intent(directory, model, state_after, rng_after_forward, scaler_before, finite, step_record=None):
    directory = Path(directory)
    attempt = int(state_after['attempts'])
    path = directory / f'attempt_{attempt:06d}.pt'
    value = dict(format='gradient_intent_v1', attempt=attempt,
        gradients=pack_gradients(model), rng=rng_after_forward,
        state_after=copy.deepcopy(state_after), scaler_before=copy.deepcopy(scaler_before),
        scaler_after=scaler_state_after(scaler_before, finite), gradient_finite=bool(finite),
        logical_optimizer_step=bool(finite), step_record=copy.deepcopy(step_record))
    atomic_torch_save(path, value)
    return path, value


def commit(directory, intent, model, optimizer, scaler_state, replayed=False):
    c.require(scaler_state == intent['scaler_after'], 'AMP_STATE_TRANSITION_MISMATCH')
    row = dict(attempt=int(intent['attempt']),
        gradient_intent_sha256=c.sha(Path(directory)/f"attempt_{intent['attempt']:06d}.pt"),
        post_state_summary=state_summary(model, optimizer), scaler_after=scaler_state,
        gradient_finite=intent['gradient_finite'], logical_optimizer_step=intent['logical_optimizer_step'],
        recovered_from_uncommitted_intent=bool(replayed),
        original_physical_step_execution_known=not replayed)
    c.write(Path(directory)/f"commit_{intent['attempt']:06d}.json", row)
    return row


def recover(directory, model, optimizer, scaler, state):
    """Only apply intents newer than the complete snapshot's attempt cursor."""
    materialized, uncommitted = 0, 0
    for path in sorted(Path(directory).glob('attempt_*.pt')):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if int(payload['attempt']) <= int(state['attempts']):
            continue
        c.require(int(payload['attempt']) == int(state['attempts']) + 1,
            'JOURNAL_ATTEMPT_GAP')
        c.require(scaler.state_dict() == payload['scaler_before'], 'JOURNAL_AMP_PRESTATE_CHANGED')
        restore_gradients(model, payload['gradients'])
        if payload['logical_optimizer_step']:
            optimizer.step()
            materialized += 1
        scaler.load_state_dict(payload['scaler_after'])
        restore_rng(payload['rng'])
        old = Path(directory)/f"commit_{payload['attempt']:06d}.json"
        if old.exists():
            recorded = c.read(old)
            c.require(recorded['gradient_intent_sha256'] == c.sha(path)
                and recorded['post_state_summary'] == state_summary(model, optimizer)
                and recorded['scaler_after'] == scaler.state_dict(),
                'JOURNAL_POST_STEP_DIAGNOSTIC_MISMATCH')
        else:
            uncommitted += 1
            commit(directory, payload, model, optimizer, scaler.state_dict(), replayed=True)
        if payload.get('step_record') is not None:
            step = dict(payload['step_record'],
                commit_sha256=c.sha(Path(directory)/f"commit_{payload['attempt']:06d}.json"))
            c.write(Path(directory).parent/'steps'/f"attempt_{payload['attempt']:06d}.json", step)
        state = payload['state_after']
        del payload
    return state, dict(recovery_materialization_steps=materialized,
        uncommitted_intents_materialized=uncommitted,
        new_logical_optimizer_updates=0, new_model_forwards=0, new_sample_presentations=0)


def prune_completed_gradients(directory, snapshot_attempt):
    """Delete only named intent files covered by a complete durable snapshot."""
    directory = Path(directory).resolve()
    c.require(directory.is_relative_to(c.PRIVATE.resolve()), 'JOURNAL_PRUNE_OUTSIDE_PRIVATE_STAGE')
    removed = []
    for path in sorted(directory.glob('attempt_*.pt')):
        c.require(path.resolve().parent == directory, 'JOURNAL_INTENT_PATH_ESCAPES_DIRECTORY')
        attempt = int(path.stem.removeprefix('attempt_'))
        if attempt <= int(snapshot_attempt):
            removed.append(dict(attempt=attempt, sha256=c.sha(path)))
            path.unlink()
    return removed
