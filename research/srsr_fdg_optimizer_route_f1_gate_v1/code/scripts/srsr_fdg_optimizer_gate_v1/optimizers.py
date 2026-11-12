"""CPU server updates for the preregistered FDG optimizer comparison.

FedAdam follows Reddi et al., ICLR 2021, Algorithm 5 with sample-weighted
client deltas, beta=(0.9, 0.99), v0=tau**2, and uncorrected moments.
The delta has the sign local_parameters - round_start_parameters.

The base may contain a complete state_dict. Only keys explicitly present in
weighted_delta are updated. The caller must supply named parameters only in
that delta. Every excluded buffer is returned as an independent unchanged
CPU clone. Inputs and the previous optimizer state are never mutated.

SCAFFOLD Option II remains in scripts.srsr_fdg_f0_v1.algorithms.
"""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import Mapping

import torch


TensorMap = Mapping[str, torch.Tensor]
FEDADAM_VERSION = 'paper_algorithm5_sample_weighted_uncorrected_moments_v1'
BETA1 = 0.9
BETA2 = 0.99
QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def _positive(value, name):
    if isinstance(value, bool):
        raise ValueError('POSITIVE_FINITE_' + name + '_REQUIRED')
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0:
        raise ValueError('POSITIVE_FINITE_' + name + '_REQUIRED')
    return converted


def _check_cpu_tensors(values, *, floating=False):
    if not isinstance(values, Mapping) or not values:
        raise ValueError('NONEMPTY_NAMED_CPU_TENSORS_REQUIRED')
    for name, value in values.items():
        if (not isinstance(name, str) or not isinstance(value, torch.Tensor)
                or value.device.type != 'cpu' or value.layout != torch.strided):
            raise ValueError('DENSE_NAMED_CPU_TENSORS_REQUIRED')
        if floating and (value.dtype not in (torch.float32, torch.float64) or value.numel() == 0):
            raise ValueError('NONEMPTY_FP32_OR_FP64_PARAMETERS_REQUIRED')
        if not bool(torch.isfinite(value).all()):
            raise ValueError('FINITE_SERVER_TENSORS_REQUIRED')


def _check_delta(base, weighted_delta):
    _check_cpu_tensors(base)
    _check_cpu_tensors(weighted_delta, floating=True)
    if not set(weighted_delta).issubset(base):
        raise ValueError('DELTA_KEYS_MUST_BE_ACTIVE_BASE_PARAMETER_SUBSET')
    for name, delta in weighted_delta.items():
        if base[name].shape != delta.shape or base[name].dtype != delta.dtype:
            raise ValueError('SERVER_PARAMETER_SHAPE_OR_DTYPE_DIFFERS')


def _clone(values):
    return OrderedDict((name, value.detach().clone()) for name, value in values.items())


def _moment_state(weighted_delta, state, tau):
    if state is None:
        first = OrderedDict((name, torch.zeros_like(value)) for name, value in weighted_delta.items())
        second = OrderedDict((name, torch.full_like(value, tau * tau))
                             for name, value in weighted_delta.items())
        if any(not bool((value > 0).all()) for value in second.values()):
            raise ValueError('TAU_SQUARED_MUST_BE_REPRESENTABLE_AND_POSITIVE')
        return 0, first, second
    if (not isinstance(state, Mapping) or state.get('version') != FEDADAM_VERSION
            or state.get('beta1') != BETA1 or state.get('beta2') != BETA2
            or state.get('tau') != tau):
        raise ValueError('FEDADAM_RESUME_FORMULA_OR_TAU_IDENTITY_DIFFERS')
    step = state.get('step')
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError('NONNEGATIVE_INTEGER_FEDADAM_STEP_REQUIRED')
    for key in ('m', 'v'):
        moments = state.get(key)
        _check_cpu_tensors(moments, floating=True)
        if set(moments) != set(weighted_delta):
            raise ValueError('FEDADAM_RESUME_PARAMETER_KEYS_DIFFER')
        for name, value in moments.items():
            if value.shape != weighted_delta[name].shape or value.dtype != weighted_delta[name].dtype:
                raise ValueError('FEDADAM_RESUME_PARAMETER_SHAPE_OR_DTYPE_DIFFERS')
    if any(bool((value < 0).any()) for value in state['v'].values()):
        raise ValueError('FEDADAM_SECOND_MOMENTS_MUST_BE_NONNEGATIVE')
    return step, _clone(state['m']), _clone(state['v'])


def _quantiles(values):
    probabilities = torch.tensor(QUANTILES, dtype=torch.float64)
    numbers = torch.quantile(values, probabilities).tolist()
    return {str(probability): number for probability, number in zip(QUANTILES, numbers)}


@torch.no_grad()
def server_fedavg(base: TensorMap, weighted_delta: TensorMap, *, server_lr=1.0):
    """Return base + server_lr * weighted_delta and retain every other buffer."""
    server_lr = _positive(server_lr, 'SERVER_LEARNING_RATE')
    _check_delta(base, weighted_delta)
    result = _clone(base)
    for name, delta in weighted_delta.items():
        result[name].add_(delta, alpha=server_lr)
    _check_cpu_tensors(result)
    return result


@torch.no_grad()
def server_fedadam(base: TensorMap, weighted_delta: TensorMap, state=None, *, server_lr, tau=0.001):
    """Return (new_base, new_state, ledger) after one uncorrected server step.

    State is CPU tensor metadata suitable for checkpoint serialization.
    Server_lr controls this call and can be supplied again after restoration.
    Tau, beta values, parameter keys, shapes and dtypes are resume identities.
    """
    server_lr = _positive(server_lr, 'SERVER_LEARNING_RATE')
    tau = _positive(tau, 'TAU')
    _check_delta(base, weighted_delta)
    step, first, second = _moment_state(weighted_delta, state, tau)
    result = _clone(base)
    for name, delta in weighted_delta.items():
        first[name].mul_(BETA1).add_(delta, alpha=1.0 - BETA1)
        second[name].mul_(BETA2).addcmul_(delta, delta, value=1.0 - BETA2)
        denominator = second[name].sqrt().add_(tau)
        result[name].addcdiv_(first[name], denominator, value=server_lr)
    for values in (result, first, second):
        _check_cpu_tensors(values)
    delta_abs = torch.cat([value.detach().reshape(-1).to(torch.float64).abs()
                           for value in weighted_delta.values()])
    sqrt_second = torch.cat([value.reshape(-1).to(torch.float64).sqrt() for value in second.values()])
    if not bool((sqrt_second > 0).all()):
        raise FloatingPointError('FEDADAM_SECOND_MOMENT_UNDERFLOW_PREVENTS_DIAGNOSTIC_RATIO')
    step_vector = torch.cat([(result[name] - base[name]).reshape(-1).to(torch.float64)
                             for name in weighted_delta])
    ledger = dict(version=FEDADAM_VERSION, server_update=step + 1,
                  server_learning_rate=server_lr, tau=tau, beta1=BETA1, beta2=BETA2,
                  bias_correction=False, initial_second_moment='tau_squared',
                  parameter_scalars=delta_abs.numel(), delta_abs_quantiles=_quantiles(delta_abs),
                  sqrt_second_moment_quantiles=_quantiles(sqrt_second),
                  tau_over_sqrt_second_moment_quantiles=_quantiles(tau / sqrt_second),
                  tau_fraction_of_denominator_quantiles=_quantiles(tau / (sqrt_second + tau)),
                  fraction_coordinates_tau_ge_sqrt_second_moment=float((tau >= sqrt_second).double().mean()),
                  delta_l2_norm=float(torch.linalg.vector_norm(delta_abs)),
                  server_step_l2_norm=float(torch.linalg.vector_norm(step_vector)),
                  server_optimizer_moment_fp32_equivalent_bytes=2 * delta_abs.numel() * 4)
    next_state = dict(version=FEDADAM_VERSION, step=step + 1, beta1=BETA1, beta2=BETA2,
                      tau=tau, m=first, v=second)
    return result, next_state, ledger
