"""Small, explicit SGD/FedAvg/FedProx/SCAFFOLD kernels for the F0 study.

Client objectives are local sample means, and alpha_i = n_i / sum_j n_j.
All clients participate. Server learning rate is one. SCAFFOLD Option II
requires the same positive number of successful local SGD steps and a constant
positive local learning rate. This sample-weighted adaptation preserves
c = sum_i alpha_i c_i. It does not assert the original uniform-client theorem.

Only registered, explicitly active parameters enter these operators. Buffers
and excluded unused parameters are absent. Transport states are independent
CPU clones. Client updates are accumulated one at a time without stacking them.
"""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import Mapping

import torch


TensorMap = Mapping[str, torch.Tensor]
ALGORITHMS = ("FEDAVG", "FEDPROX", "SCAFFOLD")


def sample_weights(sample_counts: Mapping[str, int]) -> dict[str, float]:
    """Weights for a sample-weighted mean of local sample-mean objectives."""
    if not sample_counts:
        raise ValueError("NONEMPTY_CLIENT_SAMPLE_COUNTS_REQUIRED")
    for count in sample_counts.values():
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("POSITIVE_INTEGER_CLIENT_SAMPLE_COUNTS_REQUIRED")
    total = sum(sample_counts.values())
    return {name: count / total for name, count in sample_counts.items()}


def _check_values(values: TensorMap, *, finite: bool = True) -> None:
    if not values:
        raise ValueError("NONEMPTY_NAMED_FLOATING_TENSORS_REQUIRED")
    for name, value in values.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("NAMED_TENSORS_REQUIRED")
        if not value.is_floating_point() or value.layout != torch.strided:
            raise ValueError("DENSE_FLOATING_TENSORS_REQUIRED")
        if finite and not bool(torch.isfinite(value).all()):
            raise ValueError("FINITE_TENSORS_REQUIRED")


def _check_like(reference: TensorMap, values: TensorMap, *, finite: bool = True) -> None:
    if set(reference) != set(values):
        raise ValueError("NAMED_TENSOR_KEYS_DIFFER")
    _check_values(values, finite=finite)
    for name, value in values.items():
        if value.shape != reference[name].shape or value.dtype != reference[name].dtype:
            raise ValueError("NAMED_TENSOR_SHAPE_OR_DTYPE_DIFFERS")


def active_parameters(model: torch.nn.Module, *, exclude_names=()) -> OrderedDict:
    """Select optimizer parameters without mutating model flags or buffers.

    An unused trainable parameter must be explicitly listed in exclude_names.
    A parameter declared active must have a task gradient on every SGD step.
    """
    named = OrderedDict(model.named_parameters())
    excluded = set(exclude_names)
    if not excluded.issubset(named):
        raise ValueError("UNKNOWN_EXCLUDED_PARAMETER")
    result = OrderedDict((name, value) for name, value in named.items()
                         if value.requires_grad and name not in excluded)
    _check_values(result)
    return result


def make_sgd(parameters: TensorMap, lr: float) -> torch.optim.SGD:
    """Fresh SGD with zero momentum and weight decay, and no clipping."""
    _positive_lr(lr)
    _check_values(parameters)
    if len({id(value) for value in parameters.values()}) != len(parameters):
        raise ValueError("DUPLICATE_OPTIMIZER_PARAMETER")
    if any(not value.is_leaf or not value.requires_grad for value in parameters.values()):
        raise ValueError("OPTIMIZER_REQUIRES_ACTIVE_LEAF_PARAMETERS")
    return torch.optim.SGD(list(parameters.values()), lr=float(lr), momentum=0.,
                           dampening=0., weight_decay=0., nesterov=False,
                           maximize=False, foreach=False)


def _positive_lr(lr: float) -> None:
    if not math.isfinite(float(lr)) or float(lr) <= 0:
        raise ValueError("POSITIVE_FINITE_CONSTANT_LEARNING_RATE_REQUIRED")


def parameter_snapshot(parameters: TensorMap, *, device="cpu") -> OrderedDict:
    """Detached independent transport copy of active parameters only."""
    _check_values(parameters)
    return OrderedDict((name, value.detach().to(device=device, copy=True))
                       for name, value in parameters.items())


def zeros_like(parameters: TensorMap, *, device="cpu") -> OrderedDict:
    _check_values(parameters)
    return OrderedDict((name, torch.zeros_like(value, device=device,
                                               memory_format=torch.preserve_format))
                       for name, value in parameters.items())


@torch.no_grad()
def add_named(base: TensorMap, change: TensorMap, *, scale: float = 1.) -> OrderedDict:
    """Return independent CPU tensors base + scale * change."""
    _check_values(base)
    _check_like(base, change)
    if not math.isfinite(float(scale)):
        raise ValueError("FINITE_SCALE_REQUIRED")
    result = parameter_snapshot(base)
    for name, value in result.items():
        value.add_(change[name].detach().to(device="cpu"), alpha=float(scale))
    _check_values(result)
    return result


def parameter_delta(server: TensorMap, local: TensorMap) -> OrderedDict:
    """Client delta y - x, retaining no graph or mutable state_dict alias."""
    return add_named(local, server, scale=-1.)


@torch.no_grad()
def apply_gradient_correction(parameters: TensorMap, *, algorithm: str,
                              server_parameters: TensorMap | None = None,
                              mu: float = 0., client_control: TensorMap | None = None,
                              server_control: TensorMap | None = None) -> dict:
    """Modify task gradients before the matching fresh SGD optimizer step.

    FEDPROX uses grad + mu * (w - x), the gradient of
    F_i(w) + (mu/2) ||w - x||^2. SCAFFOLD uses grad - c_i + c.
    The caller performs backward, this correction, and optimizer.step exactly
    once per successful step. No gradient clipping occurs here.
    """
    algorithm = str(algorithm).upper()
    if algorithm not in ALGORITHMS:
        raise ValueError("UNKNOWN_FEDERATED_ALGORITHM")
    _check_values(parameters)
    if not math.isfinite(float(mu)) or float(mu) < 0:
        raise ValueError("NONNEGATIVE_FINITE_PROX_MU_REQUIRED")
    if algorithm != "FEDPROX" and mu != 0:
        raise ValueError("PROX_MU_ONLY_VALID_FOR_FEDPROX")
    if algorithm == "FEDPROX":
        if server_parameters is None:
            raise ValueError("FEDPROX_REQUIRES_ROUND_START_PARAMETERS")
        _check_like(parameters, server_parameters)
    if algorithm == "SCAFFOLD":
        if client_control is None or server_control is None:
            raise ValueError("SCAFFOLD_REQUIRES_BOTH_CONTROLS")
        _check_like(parameters, client_control)
        _check_like(parameters, server_control)
    for value in parameters.values():
        if value.grad is None:
            raise ValueError("ACTIVE_PARAMETER_MISSING_TASK_GRADIENT")
        if value.grad.is_sparse or not bool(torch.isfinite(value.grad).all()):
            raise ValueError("FINITE_DENSE_TASK_GRADIENT_REQUIRED")
    # Validate every input first so schema failures cannot partly modify grads.
    for name, value in parameters.items():
        if algorithm == "FEDPROX" and mu:
            origin = server_parameters[name].detach().to(device=value.device)
            value.grad.add_(value.detach() - origin, alpha=float(mu))
        elif algorithm == "SCAFFOLD":
            value.grad.sub_(client_control[name].detach().to(device=value.device))
            value.grad.add_(server_control[name].detach().to(device=value.device))
    if any(not bool(torch.isfinite(value.grad).all()) for value in parameters.values()):
        raise ValueError("NONFINITE_CORRECTED_GRADIENT")
    return dict(algorithm=algorithm, parameter_tensors=len(parameters),
                parameter_scalars=sum(value.numel() for value in parameters.values()),
                momentum=0., weight_decay=0., gradient_clipping=False)


class WeightedDeltaAccumulator:
    """Streaming complete-participation sample-weighted delta aggregation.

    Store one CPU sum, never a list or stack of client tensors. add copies each
    value into that sum immediately. Clients may then release their local state.
    The same operator aggregates client control deltas for SCAFFOLD.
    """

    def __init__(self, reference: TensorMap, weights: Mapping[str, float]):
        _check_values(reference)
        if not weights or any(not math.isfinite(float(weight)) or float(weight) <= 0
                              for weight in weights.values()):
            raise ValueError("POSITIVE_FINITE_CLIENT_WEIGHTS_REQUIRED")
        if not math.isclose(math.fsum(weights.values()), 1., rel_tol=0., abs_tol=1e-12):
            raise ValueError("CLIENT_WEIGHTS_MUST_SUM_TO_ONE")
        self.weights = dict(weights)
        self.total = zeros_like(reference)
        self.seen = set()
        self.finished = False

    @torch.no_grad()
    def add(self, client: str, delta: TensorMap) -> None:
        if self.finished:
            raise ValueError("AGGREGATOR_ALREADY_FINISHED")
        if client not in self.weights or client in self.seen:
            raise ValueError("UNKNOWN_OR_DUPLICATE_CLIENT_DELTA")
        _check_like(self.total, delta)
        for name, value in self.total.items():
            value.add_(delta[name].detach().to(device="cpu"), alpha=float(self.weights[client]))
        self.seen.add(client)

    def finish(self) -> OrderedDict:
        if self.finished or self.seen != set(self.weights):
            raise ValueError("ALL_CLIENT_DELTAS_EXACTLY_ONCE_REQUIRED")
        _check_values(self.total)
        self.finished = True
        # Transfer ownership, avoiding a duplicate full-model transport copy.
        result = self.total
        self.total = OrderedDict()
        return result


@torch.no_grad()
def load_parameters_(parameters: TensorMap, values: TensorMap) -> None:
    """Copy active parameters without touching any model buffer or other param."""
    _check_values(parameters)
    _check_like(parameters, values)
    for name, value in parameters.items():
        value.copy_(values[name])


@torch.no_grad()
def scaffold_option_ii(server_parameters: TensorMap, local_parameters: TensorMap,
                       client_control: TensorMap, server_control: TensorMap,
                       *, steps: int, lr: float) -> OrderedDict:
    """c_i^+ = c_i - c + (x - y_i)/(E eta), in independent CPU storage.

    E counts successful constant-lr SGD steps, including their control
    corrections. For these exact steps the expression equals the arithmetic
    mean of the E original task gradients along the client's local path.
    """
    _positive_lr(lr)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("POSITIVE_INTEGER_SUCCESSFUL_LOCAL_STEPS_REQUIRED")
    _check_values(server_parameters)
    for values in (local_parameters, client_control, server_control):
        _check_like(server_parameters, values)
    result = parameter_snapshot(client_control)
    denominator = steps * float(lr)
    for name, value in result.items():
        value.sub_(server_control[name].detach().to(device="cpu"))
        difference = server_parameters[name].detach().to(device="cpu") - local_parameters[name].detach().to(device="cpu")
        value.add_(difference, alpha=1. / denominator)
    _check_values(result)
    return result


def weighted_controls(controls: Mapping[str, TensorMap],
                      weights: Mapping[str, float]) -> OrderedDict:
    if set(controls) != set(weights) or not controls:
        raise ValueError("ALL_CLIENT_CONTROLS_REQUIRED")
    accumulator = WeightedDeltaAccumulator(next(iter(controls.values())), weights)
    for name, values in controls.items():
        accumulator.add(name, values)
    return accumulator.finish()


def weighted_control_error(server_control: TensorMap,
                           client_controls: Mapping[str, TensorMap],
                           weights: Mapping[str, float]) -> float:
    """Maximum absolute error in c = sum_i alpha_i c_i, using CPU FP64."""
    _check_values(server_control)
    if set(client_controls) != set(weights) or not client_controls:
        raise ValueError("ALL_CLIENT_CONTROLS_REQUIRED")
    promoted = {name: value.detach().to(device="cpu", dtype=torch.float64)
                for name, value in server_control.items()}
    accumulator = WeightedDeltaAccumulator(promoted, weights)
    for client, values in client_controls.items():
        _check_like(server_control, values)
        accumulator.add(client, {name: value.detach().to(device="cpu", dtype=torch.float64)
                                 for name, value in values.items()})
    expected = accumulator.finish()
    return max(float((promoted[name] - expected[name]).abs().max())
               for name in promoted)
