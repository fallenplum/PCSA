"""Engineering control for H/auxiliary gradient routes, not a novel predictor.

The base is the unchanged 100-input C information MLP. Auxiliary predictions
always read a detached base hidden state. JOINT therefore reaches base weights
only through the additive base prediction, never through the auxiliary input.
No optimizer, clipping, data loader, loss weighting search or file I/O is here.
"""
from __future__ import annotations

from numbers import Integral
from typing import Literal

import torch
from torch import nn

from src.models.c_raw_information_baselines.model import build_model as build_base_model


BASE_INPUT_DIM = 100
AUXILIARY_INPUT_DIM = 300
QUERY_COUNT = 128
ROUTES = ("ISOLATED", "JOINT")
VIEWS = ("base", "fused", "residual")


class HAuxRouteAudit(nn.Module):
    """Same H_STRONG base plus a separately owned, zero-initialized correction."""

    def __init__(self, seed: int):
        super().__init__()
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("seed must be an integer")
        self.base = build_base_model(BASE_INPUT_DIM, int(seed))
        # The base retains its exact relative names, six parameters, and query
        # position buffer. Only the new branch uses this forked CPU RNG stream.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(int(seed) + 14939)
            self.aux_encoder = nn.Sequential(
                nn.Linear(AUXILIARY_INPUT_DIM, 64, dtype=torch.float32), nn.GELU()
            )
            self.fusion = nn.Sequential(nn.Linear(128 + 64, 128, dtype=torch.float32), nn.GELU())
            self.out = nn.Linear(128, QUERY_COUNT, dtype=torch.float32)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def named_parameter_sets(self):
        """Return complete, disjoint named groups in native registration order."""
        base = tuple(("base." + name, value) for name, value in self.base.named_parameters())
        auxiliary = tuple(
            (prefix + "." + name, value)
            for prefix, module in (("aux_encoder", self.aux_encoder), ("fusion", self.fusion), ("out", self.out))
            for name, value in module.named_parameters()
        )
        base_ids, auxiliary_ids = {id(value) for _, value in base}, {id(value) for _, value in auxiliary}
        if (len(base) != 6 or len(auxiliary) != 6 or base_ids & auxiliary_ids or
                base_ids | auxiliary_ids != {id(value) for value in self.parameters()}):
            raise ValueError("parameter ownership must be complete and disjoint")
        return {"base": base, "auxiliary": auxiliary}

    def base_parameters(self):
        return tuple(value for _, value in self.named_parameter_sets()["base"])

    def auxiliary_parameters(self):
        return tuple(value for _, value in self.named_parameter_sets()["auxiliary"])

    def parameter_counts(self):
        groups = self.named_parameter_sets()
        counts = {name: sum(value.numel() for _, value in group) for name, group in groups.items()}
        return {**counts, "total": sum(counts.values())}

    def _validate_inputs(self, history, auxiliary, anchor):
        if not all(isinstance(value, torch.Tensor) for value in (history, auxiliary, anchor)):
            raise ValueError("history, auxiliary and anchor must be tensors")
        if history.ndim != 2 or history.shape[0] == 0 or history.shape[1] != BASE_INPUT_DIM:
            raise ValueError("history must have exact nonempty shape [B,100]")
        batch = history.shape[0]
        if auxiliary.shape != (batch, AUXILIARY_INPUT_DIM) or anchor.shape != (batch,):
            raise ValueError("auxiliary and anchor must have shapes [B,300] and [B]")
        if any(value.device.type != "cpu" or value.dtype != torch.float32
               for value in (history, auxiliary, anchor, *self.parameters(), *self.buffers())):
            raise ValueError("model, buffers and inputs must be CPU float32")
        if not all(bool(torch.isfinite(value).all()) for value in (history, auxiliary, anchor)):
            raise ValueError("input values must be finite")

    def forward(self, history: torch.Tensor, auxiliary: torch.Tensor, anchor: torch.Tensor):
        self._validate_inputs(history, auxiliary, anchor)
        # Enforce the registered FP32 path even under an ambient CPU autocast.
        with torch.autocast(device_type="cpu", enabled=False):
            hidden = self.base.extractor(history)
            base = self.base.common_head(hidden) + anchor[:, None]
            auxiliary_hidden = self.aux_encoder(auxiliary)
            residual = self.out(self.fusion(torch.cat((hidden.detach(), auxiliary_hidden), dim=-1)))
            outputs = {"base": base, "fused": base + residual, "residual": residual}
        if not all(bool(torch.isfinite(value).all()) for value in outputs.values()):
            raise ValueError("model outputs must be finite")
        return outputs

    def predict(self, history, auxiliary, anchor, *, view: Literal["base", "fused", "residual"] = "fused"):
        """Select one view; does not change train/eval or autograd mode."""
        if view not in VIEWS:
            raise ValueError("view must be base, fused or residual")
        return self(history, auxiliary, anchor)[view]


def masked_query_mse(prediction, target, valid):
    """Literal original mask/subtraction/reduction order; no scoring threshold.

    Returns graph-bearing loss, squared-error sum, and integer count. Unsupported
    NaNs are masked before subtraction. Empty support returns (None, None, 0).
    """
    if not all(isinstance(value, torch.Tensor) for value in (prediction, target, valid)):
        raise ValueError("prediction, target and valid must be tensors")
    if (prediction.ndim != 2 or prediction.shape[1] != QUERY_COUNT or
            target.shape != prediction.shape or valid.shape != prediction.shape or valid.dtype != torch.bool):
        raise ValueError("exact common 128-query shapes and boolean mask required")
    if (prediction.dtype != torch.float32 or target.dtype != torch.float32 or
            any(value.device.type != "cpu" for value in (prediction, target, valid))):
        raise ValueError("query values must be CPU float32 and masks on CPU")
    count = int(valid.sum())
    if not count:
        return None, None, 0
    if not bool(torch.isfinite(prediction[valid]).all()) or not bool(torch.isfinite(target[valid]).all()):
        raise ValueError("supported query predictions and targets must be finite")
    difference = prediction.masked_fill(~valid, 0) - target.masked_fill(~valid, 0)
    squared_error = difference.square().sum()
    return squared_error / count, squared_error, count


def route_gradients(model: HAuxRouteAudit, outputs, target, valid, route: Literal["ISOLATED", "JOINT"]):
    """Assign raw gradients, leaving independent clipping/optimizers to caller.

    ISOLATED: base receives grad(LH), auxiliary receives grad(LF).
    JOINT: base receives grad(.5*LH + .5*LF), auxiliary receives grad(LF).
    LF can reach base only through p: the residual branch's hidden is detached.
    Returned loss/squared-error tensors are detached logging scalars. Empty
    support clears every owned .grad to None and reports skipped=True.
    """
    if not isinstance(model, HAuxRouteAudit) or route not in ROUTES:
        raise ValueError("a route audit model and registered route are required")
    if not isinstance(outputs, dict) or set(outputs) != set(VIEWS):
        raise ValueError("outputs must contain exactly base, fused and residual")
    if not isinstance(outputs["residual"], torch.Tensor) or outputs["residual"].shape != outputs["base"].shape:
        raise ValueError("residual must share the base query shape")
    base_parameters, auxiliary_parameters = model.base_parameters(), model.auxiliary_parameters()
    if any(not value.requires_grad for value in (*base_parameters, *auxiliary_parameters)):
        raise ValueError("both declared parameter groups must be trainable for gradient routing")
    loss_h, squared_h, count = masked_query_mse(outputs["base"], target, valid)
    loss_f, squared_f, count_f = masked_query_mse(outputs["fused"], target, valid)
    if count_f != count:
        raise ValueError("base and fused supervision support must match")
    for value in (*base_parameters, *auxiliary_parameters):
        value.grad = None
    metadata = {"route": route, "base_objective": "LH" if route == "ISOLATED" else ".5LH+.5LF",
                "auxiliary_objective": "LF", "auxiliary_hidden_detached": True,
                "joint_gradient_to_base": "base_prediction_only", "clipping_performed": False,
                "optimizer_calls": 0}
    if not count:
        return {"loss_h": None, "loss_f": None, "squared_h": None, "squared_f": None,
                "count": 0, "skipped": True, "base_gradient_tensors": 0,
                "auxiliary_gradient_tensors": 0, **metadata}
    base_loss = loss_h if route == "ISOLATED" else .5 * loss_h + .5 * loss_f
    base_gradients = torch.autograd.grad(base_loss, base_parameters, retain_graph=True, allow_unused=False)
    auxiliary_gradients = torch.autograd.grad(loss_f, auxiliary_parameters, allow_unused=False)
    all_gradients = (*base_gradients, *auxiliary_gradients)
    if any(not bool(torch.isfinite(value).all()) for value in all_gradients):
        raise ValueError("routed parameter gradients must be finite")
    # Assignment occurs only after both routes were computed and validated.
    for value, gradient in zip((*base_parameters, *auxiliary_parameters), all_gradients):
        value.grad = gradient.detach()
    return {"loss_h": loss_h.detach(), "loss_f": loss_f.detach(),
            "squared_h": squared_h.detach(), "squared_f": squared_f.detach(),
            "count": count, "skipped": False, "base_gradient_tensors": len(base_gradients),
            "auxiliary_gradient_tensors": len(auxiliary_gradients), **metadata}


def build_model(seed: int) -> HAuxRouteAudit:
    return HAuxRouteAudit(seed)
