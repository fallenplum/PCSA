"""Prediction-only exports of frozen selected weights, without learning updates.

These views retain the existing query and anchor computations. Removing a
training auxiliary branch does not change the original training procedure or
retroactively validate its accuracy protocol.
"""
from __future__ import annotations

import copy

import torch
from torch import nn


class BatteryMFormerPredictionOnly(nn.Module):
    """Use the unchanged prediction forward with the teacher-only pair removed."""

    def record_descriptors(self, raw, point_mask):
        from scripts.viq10lodo.bmf_ic2ml import BatteryMFormerVIQ

        return BatteryMFormerVIQ.record_descriptors(self, raw, point_mask)

    def forward(self, raw, point_mask):
        from scripts.viq10lodo.bmf_ic2ml import BatteryMFormerVIQ

        return BatteryMFormerVIQ.forward(self, raw, point_mask)


class IC2MLPredictionOnly(nn.Module):
    """Keep the original context-to-trajectory and context-to-anchor paths."""

    def forward(self, raw, point_mask):
        from scripts.viq10lodo.bmf_ic2ml import curve_interface, _safe_valid

        curves, _, records = curve_interface(raw, point_mask)
        base = self.base
        batch = len(curves)
        tokens = base.intra_embedding(curves.flatten(2))
        tokens = base.pos_embedding(tokens)
        tokens = torch.where(records[..., None], tokens, 0.0)
        attended, _ = base.intercycle_attention(
            tokens, tokens, tokens, key_padding_mask=~_safe_valid(records),
            need_weights=False)
        tokens = base.norm1(tokens + attended)
        tokens = torch.where(records[..., None], tokens, 0.0)
        context = base.flatten_processor(tokens.reshape(batch, -1))
        return {
            "queries": base.trajectory_predictor(context),
            "anchor": self.anchor_projection(context).squeeze(-1),
        }


REMOVED_MODULES = {
    "BatteryMFormer-VIQ": ("trajectory_encoder", "trajectory_decoder"),
    "IC2ML-VIQ": ("soh_predictor", "intraintercycle_embedding", "cnn_projection",
                  "cross_attention", "RUL_predictor"),
}


def prediction_only_export(original, label):
    """Copy selected weights and remove only named prediction-independent parts."""
    if label not in REMOVED_MODULES:
        raise ValueError("UNREGISTERED_PREDICTION_ONLY_EXPORT_" + label)
    if original.training or any(module.training for module in original.modules()):
        raise ValueError("ORIGINAL_MUST_ALREADY_BE_EVAL")
    exported = copy.deepcopy(original)
    exported.__class__ = (BatteryMFormerPredictionOnly if label == "BatteryMFormer-VIQ"
                          else IC2MLPredictionOnly)
    removed = {}
    for name in REMOVED_MODULES[label]:
        module = getattr(exported.base, name)
        removed["base." + name] = sum(parameter.numel() for parameter in module.parameters())
        delattr(exported.base, name)
    exported.eval()
    original_state = original.state_dict()
    for name, value in exported.state_dict().items():
        if name not in original_state or not torch.equal(value, original_state[name]):
            raise ValueError("EXPORT_CHANGED_SELECTED_PARAMETER_OR_BUFFER_" + name)
    return exported, removed


def prediction_gradient_summary(network, arguments):
    """Audit eval-output graph connectivity without optimizer or .grad mutation."""
    parameters = dict(network.named_parameters())
    trainable = {name: value for name, value in parameters.items() if value.requires_grad}
    with torch.enable_grad():
        result = network(**arguments)
        query, anchor = result["queries"], result["anchor"]
        gradients = torch.autograd.grad(
            outputs=(query, anchor), inputs=tuple(trainable.values()),
            grad_outputs=(torch.ones_like(query), torch.ones_like(anchor)),
            allow_unused=True, materialize_grads=False)
    rows = []
    for (name, parameter), gradient in zip(trainable.items(), gradients):
        if gradient is not None and not torch.isfinite(gradient).all():
            raise ValueError("NONFINITE_OUTPUT_GRADIENT_" + name)
        rows.append({"name": name, "numel": parameter.numel(),
                     "gradient_is_none": gradient is None,
                     "nonzero_gradient_elements": 0 if gradient is None
                     else int(torch.count_nonzero(gradient))})
    if any(parameter.grad is not None for parameter in parameters.values()):
        raise ValueError("AUDIT_UNEXPECTED_PARAMETER_GRAD_BUFFER")
    return {
        "registered_parameters": sum(parameter.numel() for parameter in parameters.values()),
        "trainable_flag_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "prediction_gradient_path_parameters": sum(row["numel"] for row in rows
                                                    if not row["gradient_is_none"]),
        "prediction_gradient_none_parameters": sum(row["numel"] for row in rows
                                                    if row["gradient_is_none"]),
        "prediction_gradient_none_names": [row["name"] for row in rows
                                           if row["gradient_is_none"]],
        "parameter_rows": rows,
        "input_scope": "one fixed source-validation VIQ battery, K100",
        "gradient_scalar": "sum(128 query predictions) + anchor prediction",
        "interpretation": ("Connectivity for this eval input, with None distinguished from "
                           "zero. It does not prove globally minimal size or a module's "
                           "predictive contribution. Trainable flags are separate."),
    }
