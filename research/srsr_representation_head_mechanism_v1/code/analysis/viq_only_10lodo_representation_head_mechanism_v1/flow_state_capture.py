"""Label-free diagnostics for the selected sixteen-mode SR111 Flow.

The caller restores and authenticates the selected checkpoint, keeps the model
in deterministic FP32 eval mode, and supplies only deployment input tensors.
Returned arrays are private model diagnostics. The caller adds cell identities
and provenance when writing its cache, while supervision stays separate.
"""
from __future__ import annotations

import numpy as np


CUTOFF = 100
TIME_SCALE = 1000.0
STATE_DIMENSION = 16
QUERY_RECORDS = np.linspace(101, 5000, 128).round().astype(np.int64)
HORIZON_OFFSETS = np.array([100, 200, 400, 800, 1200, 2000, 4000], dtype=np.int64)
PROBE_RECORDS = CUTOFF + HORIZON_OFFSETS


def capture_flow_cache(model, inputs, *, cutoff=CUTOFF):
    """Capture frozen Flow quantities without reading future labels or masks.

    This performs one history encoding. It then applies the existing decoder to
    its initial state, asymptotic state, the original 128 query states, and seven
    fixed diagnostic states. A state-only autograd derivative is diagnostic and
    never updates parameters or accumulates parameter gradients.
    """
    import torch

    if cutoff != CUTOFF:
        raise ValueError('FLOW_DIAGNOSTIC_REQUIRES_REGISTERED_K100')
    if set(inputs) != {'raw', 'point_mask', 'reference'}:
        raise ValueError('ONLY_REGISTERED_DEPLOYMENT_INPUT_TENSORS_ALLOWED')
    if model.training or any(module.training for module in model.modules()):
        raise ValueError('SELECTED_MODEL_MUST_ALREADY_BE_IN_EVAL_MODE')
    parameters = list(model.parameters())
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError('REGISTERED_FP32_SELECTED_MODEL_REQUIRED')
    if sum(parameter.numel() for parameter in parameters) != 100525:
        raise ValueError('ORIGINAL_SR111_FLOW_PARAMETER_IDENTITY_REQUIRED')
    if getattr(model, 'sr_arm', None) != 'SR-111':
        raise ValueError('EXPERIMENT_C_USES_ORIGINAL_SR111_FLOW_ONLY')
    if not hasattr(model, 'generator_f') or not hasattr(model, 'decoder'):
        raise ValueError('ORIGINAL_ANALYTIC_FLOW_MODULES_REQUIRED')
    raw = inputs['raw']
    if raw.dtype != torch.float32 or inputs['reference'].dtype != torch.float32:
        raise ValueError('REGISTERED_FP32_DEPLOYMENT_ARRAYS_REQUIRED')
    if inputs['point_mask'].dtype != torch.bool:
        raise ValueError('BOOLEAN_POINT_MASK_REQUIRED')
    if torch.is_autocast_enabled():
        raise ValueError('AUTOCAST_MUST_BE_DISABLED_FOR_FLOW_DIAGNOSTICS')

    def decode_states(state, anchor, rate, mean, query, initial_readout):
        tau = (query.to(raw.dtype) - cutoff) / TIME_SCALE
        product = rate[:, None] * tau[None, :, None]
        future = product.neg().exp() * state[:, None] + (-torch.expm1(-product)) * mean[:, None]
        correction = model.decoder(future).squeeze(-1) - initial_readout[:, None]
        encoded = anchor[:, None] + correction
        return future, encoded

    with torch.no_grad():
        state, anchor, theta, _ = model.infer(**inputs, cutoff=cutoff)
        rate, mean = theta
        batch = len(raw)
        if any(value.shape != (batch, STATE_DIMENSION) for value in (state, rate, mean)):
            raise ValueError('ORIGINAL_SIXTEEN_MODE_FLOW_GEOMETRY_REQUIRED')
        if anchor.shape != (batch,) or not bool((rate > 0).all()):
            raise ValueError('FINITE_POSITIVE_FLOW_RATE_AND_SCALAR_ANCHOR_REQUIRED')
        query = torch.as_tensor(QUERY_RECORDS, device=raw.device)
        saved_queries = model.query_records.detach().cpu().numpy()
        np.testing.assert_array_equal(saved_queries, QUERY_RECORDS)
        probes = torch.as_tensor(PROBE_RECORDS, device=raw.device)
        initial_readout = model.decoder(state).squeeze(-1)
        mean_readout = model.decoder(mean).squeeze(-1)
        _, query_prediction = decode_states(state, anchor, rate, mean, query, initial_readout)
        probe_future, probe_prediction = decode_states(state, anchor, rate, mean, probes, initial_readout)
        asymptote = anchor + (mean_readout - initial_readout)

    # Frozen decoder weights still admit a derivative with respect to state.
    # autograd.grad returns this derivative and does not write parameter .grad.
    with torch.enable_grad():
        probe_state = state.detach().clone().requires_grad_(True)
        derivative = torch.autograd.grad(model.decoder(probe_state).sum(), probe_state)[0]
    initial_velocity = rate.detach() * (mean.detach() - state.detach())
    initial_output_derivative = (derivative.detach() * initial_velocity).sum(-1)
    values = {
        'state': state,
        'rate': rate,
        'mean': mean,
        'learned_anchor': anchor,
        'decoder_initial_encoded': initial_readout,
        'decoder_mean_encoded': mean_readout,
        'asymptote_encoded': asymptote,
        'queries': query_prediction,
        'probe_queries': probe_prediction,
        'probe_future_state': probe_future,
        'initial_output_derivative_encoded_per_tau': initial_output_derivative,
    }
    if not all(bool(torch.isfinite(value).all()) for value in values.values()):
        raise ValueError('NONFINITE_FLOW_DIAGNOSTIC_QUANTITY')
    output = {name: value.detach().float().cpu().numpy() for name, value in values.items()}
    output.update(query_records=QUERY_RECORDS.copy(), probe_records=PROBE_RECORDS.copy(),
                  cutoff=np.array(cutoff, dtype=np.int64), time_scale=np.array(TIME_SCALE))
    return output
