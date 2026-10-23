"""Pure CPU training helpers for the ordinary native-curve information probe.

There is no data/checkpoint reader, fit loop, label scorer, or command entrypoint.
Prefix inference accepts exactly S/RAW/point_valid/z100, never target containers.
Only ``train_batch`` calls optimizer.step, once for a supported batch. Importing
this module and calling backward_batch/predict_queries never performs a step.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from src.models.h_aux_route_audit.model import masked_query_mse
from src.models.native_curve_information_probe import NativeCurveInformationProbe, numeric_slots


PREFIX_KEYS = frozenset(("S", "RAW", "point_valid", "z100"))
QUERY_COUNT = 128
PREDICTION_BATCH_SIZE = 32
VIEWS = ("base", "fused", "residual")


@dataclass(frozen=True)
class BatchResult:
    """Detached logging values; the .grad tensors remain on owned parameters."""

    count: int
    skipped: bool
    loss: float | None
    squared_error: float | None
    gradient_norm_before_clip: float | None
    optimizer_step_calls: int = 0


def trainable_parameters(model: NativeCurveInformationProbe):
    """Validate complete ownership: only the declared new branch is trainable."""
    if not isinstance(model, NativeCurveInformationProbe):
        raise ValueError("native curve probe model required")
    named = tuple(model.named_parameters())
    if any(value.device.type != "cpu" or value.dtype != torch.float32 for _, value in named):
        raise ValueError("all model parameters must remain CPU float32")
    if any(value.device.type != "cpu" or value.dtype != torch.float32 for value in model.buffers()):
        raise ValueError("model buffers must remain CPU float32")
    base = tuple(value for name, value in named if name.startswith("base."))
    branch = tuple(value for name, value in named if not name.startswith("base."))
    if not base or not branch or any(value.requires_grad or value.grad is not None for value in base):
        raise ValueError("history must be frozen and have no gradient tensors")
    if any(not value.requires_grad for value in branch):
        raise ValueError("the complete declared new branch must remain trainable")
    if sum(value.numel() for value in base) != 93355 or sum(value.numel() for value in branch) != 49056:
        raise ValueError("registered parameter ownership/count changed")
    if model.base.training:
        raise ValueError("frozen history must remain in eval mode")
    return branch


def make_optimizer(model: NativeCurveInformationProbe):
    """Construct the one AdamW on new parameters only; performs no update."""
    return torch.optim.AdamW(trainable_parameters(model), lr=3e-4, weight_decay=1e-4)


def _validate_optimizer(model, optimizer):
    owned = trainable_parameters(model)
    if not isinstance(optimizer, torch.optim.AdamW) or len(optimizer.param_groups) != 1:
        raise ValueError("one AdamW parameter group required")
    group = optimizer.param_groups[0]
    if tuple(map(id, group["params"])) != tuple(map(id, owned)):
        raise ValueError("optimizer must own exactly the new parameters in registration order")
    fixed = {"lr": 3e-4, "weight_decay": 1e-4, "betas": (.9, .999), "eps": 1e-8,
             "amsgrad": False, "maximize": False, "capturable": False, "differentiable": False}
    if any(group.get(key) != value for key, value in fixed.items()):
        raise ValueError("registered AdamW settings changed")
    if group.get("foreach") is not None or group.get("fused") is not None:
        raise ValueError("registered AdamW uses the unchanged default foreach/fused settings")
    return owned


def _validate_updated_optimizer(model, optimizer):
    """A returned step must leave finite new weights and complete AdamW state."""
    owned = _validate_optimizer(model, optimizer)
    if any(not bool(torch.isfinite(value).all()) for value in owned):
        raise ValueError("updated new parameters must be finite")
    if set(optimizer.state) != set(owned):
        raise ValueError("a supported update must populate every owned AdamW state")
    for parameter in owned:
        state = optimizer.state[parameter]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("registered AdamW state structure changed")
        if not all(isinstance(value, torch.Tensor) and value.device.type == "cpu" and
                   bool(torch.isfinite(value).all()) for value in state.values()):
            raise ValueError("updated AdamW state must contain finite CPU tensors")
        if state["step"].ndim != 0 or float(state["step"]) <= 0:
            raise ValueError("updated AdamW step cursor must be positive scalar")
        if any(state[name].shape != parameter.shape or state[name].dtype != torch.float32
               for name in ("exp_avg", "exp_avg_sq")):
            raise ValueError("AdamW moments must match owned CPU float32 parameters")


def _validate_prefix(prefix):
    if not isinstance(prefix, Mapping) or set(prefix) != PREFIX_KEYS:
        raise ValueError("prefix must contain exactly S, RAW, point_valid and z100; labels forbidden")
    if not all(isinstance(value, torch.Tensor) for value in prefix.values()):
        raise ValueError("prefix values must be tensors")
    history, raw, valid, anchor = (prefix[name] for name in ("S", "RAW", "point_valid", "z100"))
    if history.ndim != 2 or history.shape[0] == 0 or history.shape[1] != 100:
        raise ValueError("S must have exact nonempty shape [B,100]")
    rows = history.shape[0]
    if raw.shape != (rows, 100, 2, 3, 150) or valid.shape != (rows, 100, 2, 150) or anchor.shape != (rows,):
        raise ValueError("prefix shapes must agree on exact native 100-record support")
    if valid.dtype != torch.bool or any(value.device.type != "cpu" for value in prefix.values()):
        raise ValueError("prefix must remain on CPU with boolean point_valid")
    if any(value.dtype != torch.float32 for value in (history, raw, anchor)):
        raise ValueError("prefix numeric tensors must be float32")
    if not bool(torch.isfinite(history).all()) or not bool(torch.isfinite(anchor).all()):
        raise ValueError("history and anchor must be finite")
    return rows


def _forward(model, prefix, mode):
    values = numeric_slots(prefix["RAW"], prefix["point_valid"], mode)
    return model(prefix["S"], values, prefix["point_valid"], prefix["z100"])


def predict_queries(model: NativeCurveInformationProbe, prefix, mode: str):
    """Target-free inference, fixed batches of 32, CPU FP32 128-query views.

    No dense interpolation or risk is computed here. Caller must explicitly
    whitelist the four prefix fields instead of passing a labeled role pack.
    """
    trainable_parameters(model)
    rows = _validate_prefix(prefix)
    model.eval()
    pieces = {view: [] for view in VIEWS}
    with torch.no_grad():
        for start in range(0, rows, PREDICTION_BATCH_SIZE):
            batch = {name: value[start:start + PREDICTION_BATCH_SIZE] for name, value in prefix.items()}
            outputs = _forward(model, batch, mode)
            for view in VIEWS:
                pieces[view].append(outputs[view].detach())
    predicted = {view: torch.cat(pieces[view], dim=0) for view in VIEWS}
    if any(value.shape != (rows, QUERY_COUNT) or value.dtype != torch.float32 or
           value.device.type != "cpu" or not bool(torch.isfinite(value).all()) for value in predicted.values()):
        raise ValueError("finite CPU float32 128-query predictions required")
    trainable_parameters(model)
    return predicted


def backward_batch(model: NativeCurveInformationProbe, prefix, target, valid, mode: str):
    """Clear grads, compute the original supported MSE, backward and clip1.

    Returns detached logging fields and never calls optimizer.step. Invalid
    targets are masked before subtraction by the unchanged route loss helper.
    Empty support clears grads and skips backward/clipping. Finite valid inputs,
    loss, gradients and frozen-base ownership fail closed.
    """
    parameters = trainable_parameters(model)
    _validate_prefix(prefix)
    model.train()
    model.zero_grad(set_to_none=True)
    outputs = _forward(model, prefix, mode)
    loss, squared, count = masked_query_mse(outputs["fused"], target, valid)
    if not count:
        return BatchResult(0, True, None, None, None)
    if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(squared)):
        raise ValueError("supported query reduction must be finite")
    loss.backward()
    if any(value.grad is None or not bool(torch.isfinite(value.grad).all()) for value in parameters):
        raise ValueError("all new parameter gradients must exist and be finite")
    trainable_parameters(model)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    return BatchResult(count, False, float(loss.detach()), float(squared.detach()), float(norm))


def train_batch(model: NativeCurveInformationProbe, optimizer, prefix, target, valid, mode: str,
                *, before_step: Callable[[BatchResult], None] | None = None,
                after_step: Callable[[BatchResult], None] | None = None):
    """One supported batch update; hooks only surround the actual single step.

    A durable ledger should increment attempts in before_step and completed
    calls in after_step. No hook is called for empty support. This helper has no
    retry, persistence or formal-fit authorization; an external locked runner
    must provide those. Hook exceptions propagate without hidden re-execution.
    """
    _validate_optimizer(model, optimizer)
    result = backward_batch(model, prefix, target, valid, mode)
    if result.skipped:
        return result
    _validate_optimizer(model, optimizer)
    if before_step is not None:
        before_step(result)
    optimizer.step()
    if after_step is not None:
        after_step(result)
    _validate_updated_optimizer(model, optimizer)
    return BatchResult(result.count, False, result.loss, result.squared_error,
                       result.gradient_norm_before_clip, 1)
