"""SR-111 wrappers with a masked observable adapter and causal diagnostics.

Only F/R arms register the 1,920-parameter physical patch adapter. Diagnostic
arms also register a removable 13,000-parameter linear readout. The inherited
PM16 encoder, affine Flow and original parameter names are preserved.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from scripts.common_flow_state_encoder_factorial import model as original
from scripts.multiprefix_signal_confirmation.model import prefix_support
from scripts.self_reference_selection.model import SelfReferenceFlow
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.state_dynamics_shared_flow.model import flow
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


ARMS = ("O", "F", "R", "O_D", "F_D", "R_D")
SEEDS = (11, 22, 33)
ADAPTER_INITIALIZATION_KEY = "pcsa_sr111_physical_view_v1_adapter"
DIAGNOSTIC_INITIALIZATION_KEY = "pcsa_sr111_physical_view_v1_diagnostic"
FUSION_INITIALIZATION_KEY = "pcsa_self_reference_selection_fuse_v1"
EXPECTED_PARAMETERS = {
    "O": 100525,
    "F": 110701,
    "R": 102445,
    "O_D": 113525,
    "F_D": 123701,
    "R_D": 115445,
}


class PhysicalViewFlow(SelfReferenceFlow):
    """Route a source-scaled observable residual through the reference view."""

    def _physical_tokens(self, features, physical_mask, observed_mask):
        expected = (*observed_mask.shape, 2)
        if features is None or tuple(features.shape) != expected:
            raise ValueError("PHYSICAL_FEATURES_B_100_2_150_2_REQUIRED")
        if (physical_mask is None or physical_mask.dtype != torch.bool
                or physical_mask.shape != observed_mask.shape):
            raise ValueError("BOOLEAN_PHYSICAL_MASK_B_100_2_150_REQUIRED")
        # Prefix isolation precedes checks on values outside the allowed input.
        supported = physical_mask & observed_mask
        safe = torch.where(supported[..., None], features, 0.)
        if not bool(torch.isfinite(safe).all()):
            raise ValueError("FINITE_SUPPORTED_PHYSICAL_FEATURES_REQUIRED")
        batch = len(safe)
        values = safe.reshape(batch, 100, 2, 15, 10, 2)
        values = values.transpose(-1, -2).flatten(-2)
        flags = supported.reshape(batch, 100, 2, 15, 10)
        patch_input = torch.cat((values, flags.to(values.dtype)), -1)
        return self.physical_adapter(patch_input)

    def local_encode_views(self, raw, reference, point_mask, cutoff,
                           physical_features=None, physical_mask=None):
        mask = prefix_support(raw, point_mask, cutoff)
        prefix_support(reference, point_mask, cutoff)
        raw = torch.where(mask[..., None], raw, 0.)
        reference = torch.where(mask[..., None], reference, 0.)
        raw_tokens, valid = self.frontend(raw, mask, None, None)
        reference_tokens = self.frontend(reference, mask, None, None)[0]
        if self.physical_family in ("F", "R"):
            reference_tokens = reference_tokens + self._physical_tokens(
                physical_features, physical_mask, mask)
        if self.capture_selection:
            positions = torch.tensor(
                (0, 4, 9, 19, 39, 59, 79, 99), device=raw.device)
            batteries = torch.arange(len(raw), device=raw.device)[:, None, None]
            phases = torch.arange(2, device=raw.device)[None, None, :]
            self._capture_indices = (
                (batteries * 100 + positions[None, :, None]) * 2 + phases).flatten()
        shape = raw_tokens.shape
        local_tokens = self.local_block(
            raw_tokens.reshape(-1, 15, 64),
            reference_tokens.reshape(-1, 15, 64),
            valid.reshape(-1, 15)).reshape(shape)
        pooled = ((local_tokens * valid[..., None]).sum(-2)
                  / valid.sum(-1).clamp_min(1)[..., None])
        phase_valid = mask.any(-1)
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(
            edges, (raw[..., 1:, :] - raw[..., :-1, :]).abs().sum(-1), 0.).sum(-1)
        encoded = self.cycle_projection(torch.cat(
            (pooled.flatten(2), phase_valid.to(raw.dtype), lengths), -1))
        record_valid = phase_valid.any(-1)
        encoded = torch.where(record_valid[..., None], encoded, 0.)
        return encoded[:, :cutoff], record_valid[:, :cutoff]

    def infer(self, raw, point_mask, cutoff=100, history_identity=False,
              theta_override=None, reference=None, physical_features=None,
              physical_mask=None):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError("REGISTERED_PREFIX_REQUIRED")
        if reference is None:
            raise ValueError("AUTHENTICATED_REFERENCE_VIEW_REQUIRED")
        encoded, valid = self.local_encode_views(
            raw, reference, point_mask, cutoff, physical_features, physical_mask)
        position = self.record_position[:cutoff]
        history = torch.where(valid[..., None], encoded + position[None], 0.)
        for block in self.condition_blocks:
            history = block(history, valid)
        history = torch.where(valid[..., None], self.condition_norm(history), 0.)
        mean = history.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(
            valid, torch.arange(cutoff, device=history.device)[None], -1
        ).max(-1).values
        last = history[
            torch.arange(len(history), device=history.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        theta = self.generator_f(condition)
        if theta_override is not None:
            _, theta = theta_override
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)
        context = dict(
            c=condition, theta_f=theta, valid=valid, e=encoded, h=history,
            position=position, record_valid=valid)
        return state, anchor, theta, context

    def forward(self, raw, point_mask, reference=None, physical_features=None,
                physical_mask=None, query_records=None, cutoff=100,
                return_context=False):
        state, anchor, theta, context = self.infer(
            raw, point_mask, cutoff, reference=reference,
            physical_features=physical_features, physical_mask=physical_mask)
        queries = (self.query_records if query_records is None else
                   torch.as_tensor(query_records, device=raw.device))
        if (queries.ndim != 1 or not bool(torch.isfinite(queries).all())
                or not bool((queries >= cutoff).all())):
            raise ValueError("KNOWN_FUTURE_QUERY_REQUIRED")
        tau = (queries.to(raw.dtype) - cutoff) / 1000.
        future = flow(
            state[:, None], tau[None, :, None],
            (theta[0][:, None], theta[1][:, None]))
        correction = (self.decoder(future).squeeze(-1)
                      - self.decoder(state).squeeze(-1)[:, None])
        correction = torch.where((queries == cutoff)[None], 0., correction)
        result = dict(queries=anchor[:, None] + correction, anchor=anchor)
        if self.has_diagnostic_head and cutoff == 100:
            # Each h_n is computed before pooling, using causal history blocks.
            result["diagnostic"] = self.diagnostic_head(context["h"])
        if return_context:
            result["context"] = dict(context, state=state, future=future)
        return result

    def forward_physical(self, physical_viq, point_mask, original_scaler,
                         reference_scaler, physical_scaler=None, **kwargs):
        """Build deployment inputs using permitted VIQ and frozen source scalers.

        Observations after cutoff are masked before either reference definition
        or the observable feature extraction runs. No target labels are used.
        """
        import numpy as np
        from scripts.self_reference_selection.views import construct_views
        from .views import apply_physical_scaler, construct_physical_view

        values = np.asarray(physical_viq, dtype=np.float32)
        mask = np.asarray(point_mask, dtype=bool)
        if values.ndim == 4:
            values, mask = values[None], mask[None]
        if (values.shape[1:] != (100, 2, 150, 3)
                or mask.shape != values.shape[:-1]):
            raise ValueError("PHYSICAL_DEPLOYMENT_INPUT_GEOMETRY_REQUIRED")
        cutoff = kwargs.get("cutoff", 100)
        if cutoff not in (40, 60, 80, 100):
            raise ValueError("REGISTERED_PREFIX_REQUIRED")
        allowed = np.arange(100)[None, :, None, None] < cutoff
        mask = mask & allowed
        values = np.where(mask[..., None], values, np.float32(0.))
        raw, reference, _ = construct_views(
            values, mask, original_scaler, reference_scaler)
        device = next(self.parameters()).device
        inputs = dict(
            raw=torch.as_tensor(raw, device=device),
            reference=torch.as_tensor(reference, device=device),
            point_mask=torch.as_tensor(mask, device=device))
        if self.physical_family in ("F", "R"):
            if physical_scaler is None:
                raise ValueError("FROZEN_SOURCE_PHYSICAL_SCALER_REQUIRED")
            feature_rows, support_rows = [], []
            for value, observed in zip(values, mask):
                view = construct_physical_view(value, observed)
                features, support = apply_physical_scaler(view, physical_scaler)
                feature_rows.append(features)
                support_rows.append(support)
            inputs.update(
                physical_features=torch.as_tensor(
                    np.stack(feature_rows), device=device),
                physical_mask=torch.as_tensor(
                    np.stack(support_rows), device=device))
        return self(**inputs, **kwargs)


def build(arm, seed=11, *, base_state: Mapping | None = None):
    """Construct matched public weights, optionally restoring a sealed PM16 init.

    The caller authenticates and archives base_state. Existing selected weights
    are never loaded implicitly. New seeds retain the inherited constructor keys.
    """
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("REGISTERED_PHYSICAL_VIEW_ARM_AND_SEED_REQUIRED")
    network, metadata = original.build("PM16", seed, require_canonical=False)
    if base_state is not None:
        network.load_state_dict(base_state, strict=True)
    base_hash = parameter_hash(network)
    network.__class__ = PhysicalViewFlow
    network._forward_pre_hooks.clear()
    network._forward_pre_hooks_with_kwargs.clear()
    network.physical_arm = arm
    network.physical_family = arm.split("_")[0]
    network.has_diagnostic_head = arm.endswith("_D")
    network.sr_arm = "FUSE" if network.physical_family == "F" else "SR-111"
    network.capture_selection = False
    if network.physical_family in ("F", "R"):
        with isolated_cpu_seed(_seed(seed, ADAPTER_INITIALIZATION_KEY)):
            network.physical_adapter = nn.Linear(30, 64, bias=False)
            nn.init.zeros_(network.physical_adapter.weight)
    if network.physical_family == "F":
        with isolated_cpu_seed(_seed(seed, FUSION_INITIALIZATION_KEY)):
            network.fusion = nn.Linear(128, 64)
            nn.init.zeros_(network.fusion.weight)
            nn.init.zeros_(network.fusion.bias)
    if network.has_diagnostic_head:
        with isolated_cpu_seed(_seed(seed, DIAGNOSTIC_INITIALIZATION_KEY)):
            network.diagnostic_head = nn.Linear(64, 200, bias=True)
    total = sum(parameter.numel() for parameter in network.parameters())
    if total != EXPECTED_PARAMETERS[arm]:
        raise RuntimeError("PHYSICAL_VIEW_PARAMETER_COUNT_MISMATCH")
    metadata.update(
        arm=arm, seed=seed, parameters=total,
        active_parameters=total,
        deployment_parameters=total - (13000 if network.has_diagnostic_head else 0),
        diagnostic_parameters=13000 if network.has_diagnostic_head else 0,
        adapter_parameters=1920 if network.physical_family in ("F", "R") else 0,
        initial_state_sha256=parameter_hash(network),
        original_PM16_initial_state_sha256=base_hash,
        initialization_keys=dict(
            adapter=ADAPTER_INITIALIZATION_KEY,
            diagnostic=DIAGNOSTIC_INITIALIZATION_KEY,
            fusion=FUSION_INITIALIZATION_KEY),
        shared_embedding_and_local_norm=True,
        diagnostic_input="causal_condition_norm_output_before_pooling",
        output_space="encoded", no_observed_SOH_or_metadata_input=True)
    return network, metadata
