"""Frozen selected PM16 with a small, authenticated clock or rate controller."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import common as c
from scripts.common_flow_state_encoder_factorial import model as original_model
from scripts.normalized_clock_flow.clock import (
    ClockController, normalized_clock, parameters_from_raw, rate_basis, rate_multiplier,
)
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.state_dynamics_shared_flow.model import flow
from scripts.multiprefix_signal_confirmation.model import prefix_support


CACHE_FIELDS = ("state", "condition", "rate", "mean", "anchor")
ARMS = ("FNC-CLOCK", "FNC-RATE")


class FrozenClockValue(nn.Module):
    def __init__(self, base, controller, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("REGISTERED_FROZEN_CLOCK_ARM_REQUIRED")
        self.base = base
        self.clock_controller = controller
        self.arm = arm
        self.fair_arm = "B0-FAIR"
        self.base.requires_grad_(False)
        self.base.eval()
        self.frozen_base_state_sha256 = parameter_hash(self.base)

    @property
    def query_records(self):
        return self.base.query_records

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def frozen_base_state_hash(self):
        return parameter_hash(self.base)

    def assert_frozen(self):
        assert not self.base.training
        assert all(not module.training for module in self.base.modules())
        assert all(not parameter.requires_grad and parameter.grad is None
                   for parameter in self.base.parameters())
        assert self.frozen_base_state_hash() == self.frozen_base_state_sha256

    @torch.no_grad()
    def encode_context(self, raw, point_mask, cutoff=100):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError("REGISTERED_PREFIX_REQUIRED")
        prefix_support(raw, point_mask, cutoff)
        self.base.eval()
        state, anchor, (rate, mean), context = self.base.infer(
            raw, point_mask, cutoff=cutoff)
        return dict(state=state, condition=context["c"], rate=rate,
                    mean=mean, anchor=anchor)

    def forward_cached(self, context, query_records=None, cutoff=100,
                       mode="ORIGINAL", return_context=False):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError("REGISTERED_PREFIX_REQUIRED")
        if set(context) != set(CACHE_FIELDS):
            raise ValueError("FIVE_FROZEN_CACHE_FIELDS_REQUIRED")
        state, condition, rate, mean, anchor = [context[key] for key in CACHE_FIELDS]
        if any(value.requires_grad for value in context.values()):
            raise ValueError("FROZEN_CACHE_MUST_BE_DETACHED")
        if any(value.dtype != torch.float32 for value in context.values()):
            raise ValueError("FROZEN_CACHE_MUST_BE_FP32")
        q = self.query_records if query_records is None else torch.as_tensor(
            query_records, device=state.device)
        if q.ndim != 1 or not bool(torch.isfinite(q).all() and (q >= cutoff).all()):
            raise ValueError("KNOWN_FUTURE_QUERY_REQUIRED")
        tau = (q.to(state.dtype) - cutoff) / 1000.
        tau = tau[None].expand(len(state), -1)
        raw = self.clock_controller(condition)
        multipliers = torch.ones_like(rate)
        effective_rate = rate
        if self.arm == "FNC-RATE":
            if mode != "ORIGINAL":
                raise ValueError("ONLY_REGISTERED_RATE_READOUT_ALLOWED")
            T, speed = tau, torch.ones_like(tau)
            multipliers = rate_multiplier(raw, self.clock_controller.basis)
            effective_rate = rate * multipliers
        else:
            T, speed = normalized_clock(tau, raw)
            if mode == "IDENTITY":
                T = tau
                speed = torch.ones_like(tau)
            elif mode == "AFFINE":
                fixed = (self.query_records.to(state.dtype) - cutoff) / 1000.
                fixed_T, _ = normalized_clock(fixed[None], raw)
                k = (fixed[None] * fixed_T).sum(-1) / fixed.square().sum().clamp_min(1e-12)
                T = k[:, None] * tau
                speed = k[:, None].expand_as(tau)
            elif mode != "ORIGINAL":
                raise ValueError("REGISTERED_CLOCK_READOUT_REQUIRED")
        future = flow(state[:, None], T[..., None],
                      (effective_rate[:, None], mean[:, None]))
        # Frozen decoder weights still transmit derivatives with respect to future.
        residual = self.base.decoder(future).squeeze(-1)
        residual = residual - self.base.decoder(state).squeeze(-1)[:, None]
        residual = torch.where((q == cutoff)[None], 0., residual)
        output = dict(queries=anchor[:, None] + residual, anchor=anchor)
        if self.training and cutoff == 100 and getattr(self, "_collect_clock_diagnostics", False):
            self._training_clock_outputs.append(raw.detach())
        if return_context:
            output["context"] = dict(
                context, clock_raw=raw, T=T, speed=speed, future=future,
                rate_multipliers=multipliers, rate_multiplier=multipliers,
                effective_rate=effective_rate)
        return output

    def forward(self, raw, point_mask, query_records=None, cutoff=100,
                return_context=False):
        context = self.encode_context(raw, point_mask, cutoff)
        return self.forward_cached(context, query_records, cutoff,
                                   return_context=return_context)


def load_base(unit):
    """Restore the authenticated source-selected PM16, including every buffer."""
    binding = c.base_binding(unit)
    selected_path = Path(binding["selected_path"])
    assert c.sha(selected_path) == binding["selected_checkpoint_sha256"]
    checkpoint = torch.load(selected_path, map_location="cpu", weights_only=False)
    identity = checkpoint["unit"]
    assert (identity["arm"], identity["fold"], identity["seed"]) == (
        "PM16", unit["fold"], unit["seed"])
    network, metadata = original_model.build("PM16", unit["seed"], require_canonical=False)
    network.load_state_dict(checkpoint["model"], strict=True)
    network.requires_grad_(False)
    network.eval()
    assert sum(parameter.numel() for parameter in network.parameters()) == 100525
    assert parameter_hash(network) == binding["base_state_sha256"]
    assert c.sha(selected_path) == binding["selected_checkpoint_sha256"]
    return network, metadata


def authenticated_controller(unit):
    binding = c.initializer_binding(unit["seed"])
    path = Path(binding["archive_path"])
    assert c.sha(path) == binding["archive_sha256"]
    archive = torch.load(path, map_location="cpu", weights_only=True)
    assert archive["untrained"] is True and archive["arm"] == "NC-RATE"
    assert archive["seed"] == unit["seed"]
    base_path = Path(binding["base_archive_path"])
    assert c.sha(base_path) == binding["base_archive_sha256"]
    initial_base = torch.load(base_path, map_location="cpu", weights_only=True)
    assert initial_base["untrained"] is True and initial_base["arm"] == "PM16"
    assert initial_base["seed"] == unit["seed"]
    reference = F.softplus(initial_base["model"]["generator_f.net.2.bias"][:16]) + 1e-4
    arm = "NC-COND" if unit["arm"] == "FNC-CLOCK" else "NC-RATE"
    controller = ClockController(arm, unit["seed"], reference)
    prefix = "clock_controller."
    saved = {key[len(prefix):]: value for key, value in archive["model"].items()
             if key.startswith(prefix)}
    controller.load_state_dict(saved, strict=True)
    assert torch.equal(controller.basis, rate_basis(reference))
    assert torch.count_nonzero(controller.net[-1].weight) == 0
    assert torch.count_nonzero(controller.net[-1].bias) == 0
    assert sum(parameter.numel() for parameter in controller.parameters()) == 323
    return controller


def build(unit, *, require_canonical=True):
    if unit["arm"] not in ARMS:
        raise ValueError("ONLY_TWO_REGISTERED_ADAPTER_ARMS")
    base, old_metadata = load_base(unit)
    controller = authenticated_controller(unit)
    network = FrozenClockValue(base, controller, unit["arm"])
    network.assert_frozen()
    total = sum(parameter.numel() for parameter in network.parameters())
    trainable = sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)
    assert (total, trainable) == (100848, 323)
    metadata = dict(
        arm=unit["arm"], fold=unit["fold"], seed=unit["seed"],
        parameters=total, active_parameters=trainable, trainable_parameters=trainable,
        frozen_parameters=100525, initial_state_sha256=parameter_hash(network),
        frozen_base_state_sha256=network.frozen_base_state_sha256,
        selected_PM16_checkpoint_sha256=c.base_binding(unit)["selected_checkpoint_sha256"],
        controller_initialization_sha256=parameter_hash(controller),
        initialization_tag="pcsa_normalized_clock_flow_v1_controller",
        initialization_source="authenticated_untrained_NC_RATE_archive",
        frozen_backbone="PM16_source_selected", state_dim=16,
        original_base_build_parameters=old_metadata["parameters"],
        basis_source="authenticated_untrained_PM16_initial_generator_bias")
    return network, metadata


def training_mechanism(model, update):
    raw = torch.cat(model._training_clock_outputs)
    last = model.clock_controller.net[-1]
    row_norms = [float(torch.sqrt(last.weight.grad[j].square().sum()
                                 + last.bias.grad[j].square())) for j in range(3)]
    def stats(value):
        return dict(min=float(value.min()), mean=float(value.mean()),
                    median=float(value.median()), max=float(value.max()))
    parameters = list(model.clock_controller.parameters())
    norm = torch.sqrt(sum((parameter.grad.square().sum() for parameter in parameters
                           if parameter.grad is not None), raw.new_zeros(())))
    gamma, onset, width = parameters_from_raw(raw)
    return dict(
        optimizer_update=update, gradient_scope="full_effective_batch_before_clip",
        norms=dict(controller=float(norm), frozen_base=0.),
        controller_output_row_gradient_norms=row_norms,
        raw_coordinates=[stats(raw[:, j]) for j in range(3)],
        gamma=stats(gamma) if model.arm == "FNC-CLOCK" else None,
        onset=stats(onset) if model.arm == "FNC-CLOCK" else None,
        width=stats(width) if model.arm == "FNC-CLOCK" else None,
        rate_multipliers=stats(rate_multiplier(raw, model.clock_controller.basis))
        if model.arm == "FNC-RATE" else None,
        frozen_base_has_gradients=any(parameter.grad is not None for parameter in model.base.parameters()))
