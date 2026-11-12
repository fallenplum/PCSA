"""Jointly trained residual anchor controls on an authenticated SR-111 Flow.

The caller authenticates and restores the original untrained network before
calling ``build``. Both controls keep the local SR-111 route and the inherited
Flow forward. The correction is in the original encoded SOH coordinates.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from scripts.viq10lodo_factorial_extension.model import SelfReferenceFlow
from scripts.signal_only_4lodo_epo.model import parameter_hash


INITIALIZATION_KEY = "pcsa_srsr_anchor_shortpath_v1_controller"
VARIANCE_EPSILON = 1e-12
BASE_PARAMETERS = 100525
ADDED_PARAMETERS = 545
ARMS = ("SR111-AnchorRaw", "SR111-AnchorDeep")


def raw_scale_summary(raw, point_mask, cutoff=100):
    """Summarize the original source-global affine R view in 32 dimensions.

    Windows are provided records 1--20 and cutoff-19 through cutoff. Each
    window/phase contributes V/I/Q means, stabilized population standard
    deviations, valid-point fraction, and valid-record fraction. Phase labels
    preserve the cache's 0/1 definition. Statistics have no new fitted scaler.
    """
    if cutoff not in (40, 60, 80, 100):
        raise ValueError("REGISTERED_PREFIX_REQUIRED")
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError("FROZEN_VIQ_SHAPE_REQUIRED")
    if point_mask.dtype != torch.bool or tuple(point_mask.shape) != tuple(raw.shape[:-1]):
        raise ValueError("FROZEN_POINT_MASK_REQUIRED")
    allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
    mask = point_mask & allowed
    safe = torch.where(mask[..., None], raw, 0.0)
    if not bool(torch.isfinite(safe).all()):
        raise ValueError("NONFINITE_ALLOWED_PREFIX")
    features = []
    for left, right in ((0, 20), (cutoff - 20, cutoff)):
        values = safe[:, left:right].double()
        window_mask = mask[:, left:right]
        for phase in (0, 1):
            phase_mask = window_mask[:, :, phase]
            phase_values = values[:, :, phase]
            count = phase_mask.sum(dim=(1, 2)).double()
            denominator = count.clamp_min(1.0)[:, None]
            mean = phase_values.sum(dim=(1, 2)) / denominator
            centered = torch.where(
                phase_mask[..., None], phase_values - mean[:, None, None], 0.0)
            variance = centered.square().sum(dim=(1, 2)) / denominator
            deviation = (variance.clamp_min(0.0) + VARIANCE_EPSILON).sqrt()
            supported = (count > 0)[:, None]
            mean = torch.where(supported, mean, 0.0)
            deviation = torch.where(supported, deviation, 0.0)
            point_fraction = count / (20.0 * 150.0)
            record_fraction = phase_mask.any(dim=-1).double().mean(dim=1)
            features.append(torch.cat((
                mean, deviation, point_fraction[:, None], record_fraction[:, None]), dim=-1))
    return torch.cat(features, dim=-1).to(dtype=raw.dtype)


def make_anchor_residual(seed):
    """Construct the same 545-parameter initializer for Raw and Deep arms.

    Only an isolated CPU generator is seeded. Existing CPU and CUDA training
    random streams are preserved by construction.
    """
    derived = int.from_bytes(hashlib.sha256(
        f"{int(seed)}/{INITIALIZATION_KEY}".encode()).digest()[:8], "big") % (2**31)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(derived)
        residual = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(residual[-1].weight)
        nn.init.zeros_(residual[-1].bias)
    return residual


class AnchorShortpathFlow(SelfReferenceFlow):
    """Change the anchor returned by infer and retain the original forward."""

    def infer(self, raw, point_mask, cutoff=100, history_identity=False,
              theta_override=None, reference=None):
        state, base_anchor, theta, context = super().infer(
            raw, point_mask, cutoff=cutoff, history_identity=history_identity,
            theta_override=theta_override, reference=reference)
        if self.anchor_feature_source == "raw":
            features = raw_scale_summary(raw, point_mask, cutoff)
        else:
            condition = context["c"]
            if state.shape[-1] != 16 or condition.shape[-1] != 16:
                raise ValueError("ORIGINAL_ANCHOR_INPUT_WIDTH_REQUIRED")
            features = torch.cat((state, condition), dim=-1)
        delta = self.anchor_residual(features).squeeze(-1)
        context = dict(context, anchor_base=base_anchor, anchor_delta=delta)
        return state, base_anchor + delta, theta, context

    def forward(self, raw, point_mask, reference=None, query_records=None,
                cutoff=100, return_context=False):
        result = super().forward(
            raw, point_mask, reference=reference, query_records=query_records,
            cutoff=cutoff, return_context=True)
        context = result["context"]
        result["anchor_base"] = context["anchor_base"]
        result["anchor_delta"] = context["anchor_delta"]
        if not return_context:
            del result["context"]
        return result


def build(network, arm, seed):
    """Attach a control to a caller-authenticated untrained SR-111 network.

    Returns the same network object and new-module identity metadata. Original
    parameters are left intact and remain jointly trainable. Authentication of
    the original model archive belongs to the caller's existing builder.
    """
    if type(network) is not SelfReferenceFlow or network.sr_arm != "SR-111":
        raise ValueError("AUTHENTICATED_UNMODIFIED_SR111_REQUIRED")
    if arm not in ARMS:
        raise ValueError("REGISTERED_ANCHOR_ARM_REQUIRED")
    original_parameters = list(network.parameters())
    if sum(parameter.numel() for parameter in original_parameters) != BASE_PARAMETERS:
        raise ValueError("ORIGINAL_SR111_PARAMETER_COUNT_MISMATCH")
    if not all(parameter.requires_grad for parameter in original_parameters):
        raise ValueError("ORIGINAL_SR111_MUST_BE_JOINTLY_TRAINABLE")
    device = original_parameters[0].device
    dtype = original_parameters[0].dtype
    if any(parameter.device != device or parameter.dtype != dtype
           for parameter in original_parameters):
        raise ValueError("SINGLE_DEVICE_FP32_SR111_REQUIRED")
    if dtype != torch.float32:
        raise ValueError("REGISTERED_FP32_PARAMETERS_REQUIRED")
    original_hash = parameter_hash(network)
    residual = make_anchor_residual(seed).to(device=device, dtype=dtype)
    network.__class__ = AnchorShortpathFlow
    network.anchor_feature_source = "raw" if arm == ARMS[0] else "deep"
    network.experiment_arm = arm
    network.anchor_residual = residual
    network.anchor_residual.train(network.training)
    total = sum(parameter.numel() for parameter in network.parameters())
    if total != BASE_PARAMETERS + ADDED_PARAMETERS:
        raise ValueError("ANCHOR_RESIDUAL_PARAMETER_COUNT_MISMATCH")
    if not all(parameter.requires_grad for parameter in network.parameters()):
        raise ValueError("ALL_JOINT_PARAMETERS_REQUIRED")
    return network, dict(
        experiment_arm=arm, sr_arm="SR-111", anchor_feature_source=network.anchor_feature_source,
        original_parameters=BASE_PARAMETERS, additional_parameters=ADDED_PARAMETERS,
        anchor_added_parameters=ADDED_PARAMETERS,
        parameters=total, active_parameters=total, initialization_key=INITIALIZATION_KEY,
        original_SR111_initial_state_sha256=original_hash,
        anchor_residual_initial_state_sha256=parameter_hash(residual),
        initial_state_sha256=parameter_hash(network),
        input_features=32, hidden_features=16, anchor_units="encoded_SOH",
        final_anchor="original_anchor_plus_encoded_correction",
        joint_training=True, original_flow_forward_inherited=True,
        additional_input_scaler=False, original_scaler_reused=True)
