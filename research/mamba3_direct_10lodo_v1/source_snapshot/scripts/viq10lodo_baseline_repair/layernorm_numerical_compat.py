"""Scoped RUL LayerNorm fallback for finite inputs with nonfinite FP32 output.

The native forward and its original autograd graph are returned unchanged when
finite. Otherwise the same LayerNorm equation, affine parameters and epsilon
are evaluated in FP64 and cast back. No parameter or buffer is replaced.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_MODULE_NAMES = ("base.dec.0.grn.norm",)
RUL_IDENTITIES = frozenset(("RUL-Mamba-VIQ", "RUL-Mamba", "RULMamba", "RULMambaVIQ"))


class RULLayerNorm(nn.LayerNorm):
    """Native LayerNorm with an exceptional FP64 evaluation of the same formula."""

    @property
    def fallback_calls(self):
        """Nonpersistent diagnostic count, excluding rejected nonfinite inputs."""
        return self.__dict__.get("_rul_layernorm_fallback_calls", 0)

    def forward(self, input):
        original = super().forward(input)
        if bool(torch.isfinite(original).all()):
            return original
        if not bool(torch.isfinite(input).all()):
            raise FloatingPointError("RUL_LAYERNORM_NONFINITE_INPUT_REJECTED")
        if self.weight is not None and not bool(torch.isfinite(self.weight).all()):
            raise FloatingPointError("RUL_LAYERNORM_NONFINITE_WEIGHT_REJECTED")
        if self.bias is not None and not bool(torch.isfinite(self.bias).all()):
            raise FloatingPointError("RUL_LAYERNORM_NONFINITE_BIAS_REJECTED")
        self.__dict__["_rul_layernorm_fallback_calls"] = self.fallback_calls + 1
        output = F.layer_norm(
            input.double(),
            self.normalized_shape,
            self.weight.double() if self.weight is not None else None,
            self.bias.double() if self.bias is not None else None,
            self.eps,
        ).to(dtype=input.dtype)
        if not bool(torch.isfinite(output).all()):
            raise FloatingPointError("RUL_LAYERNORM_FP64_FALLBACK_NONFINITE_OUTPUT")
        return output


def install_rul_layernorm_compat(model, module_names=DEFAULT_MODULE_NAMES):
    """Change only explicit exact LayerNorm instances on the supplied RUL model.

    This operation preserves parameter objects, optimizer references, module
    hooks, training modes, epsilon, normalized shapes and state_dict contents.
    It is idempotent and preflights the entire explicit target set before any
    class change. The default scope is the single diagnosed decoder GRN norm.
    """
    identity = {
        type(model).__name__,
        str(getattr(model, "model_name", "")),
        str(getattr(model, "arm", "")),
    }
    if not identity.intersection(RUL_IDENTITIES):
        raise ValueError("EXPLICIT_RUL_MODEL_IDENTITY_REQUIRED")
    arm = getattr(model, "arm", None)
    if arm is not None and arm != "RUL-Mamba-VIQ":
        raise ValueError("CONFLICTING_RUL_MODEL_ARM")
    names = (module_names,) if isinstance(module_names, str) else tuple(module_names)
    if not names or len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError("NONEMPTY_UNIQUE_RUL_LAYERNORM_TARGETS_REQUIRED")
    targets = []
    for name in names:
        module = model.get_submodule(name)
        if type(module) not in (nn.LayerNorm, RULLayerNorm):
            raise ValueError("EXACT_RUL_LAYER_NORM_TARGET_REQUIRED_" + name)
        targets.append((name, module))
    if len({id(module) for _, module in targets}) != len(targets):
        raise ValueError("ALIASED_RUL_LAYERNORM_TARGETS_REJECTED")
    installed = []
    existing = []
    for name, module in targets:
        if type(module) is RULLayerNorm:
            existing.append(name)
        else:
            module.__class__ = RULLayerNorm
            installed.append(name)
    return dict(
        status="SCOPED_RUL_LAYERNORM_COMPAT_INSTALLED",
        module_names=list(names),
        newly_installed_modules=installed,
        already_installed_modules=existing,
        parameter_objects_preserved=True,
        state_dict_unchanged=True,
        native_finite_forward_and_backward_unchanged=True,
        fallback="same_equation_FP64_then_original_input_dtype",
        diagnostics="model.get_submodule(name).fallback_calls; ordinary_nonpersistent_Python_counter",
    )


def layernorm_compat_stats(model, module_names=DEFAULT_MODULE_NAMES):
    """Report counters for this model instance without modifying checkpoint state."""
    names = (module_names,) if isinstance(module_names, str) else tuple(module_names)
    rows = {}
    for name in names:
        module = model.get_submodule(name)
        if type(module) is not RULLayerNorm:
            raise ValueError("SCOPED_RUL_LAYERNORM_COMPAT_NOT_INSTALLED_" + name)
        rows[name] = dict(fallback_calls=int(module.fallback_calls), eps=float(module.eps),
                          normalized_shape=list(module.normalized_shape))
    return dict(scope="current_model_instance_nonpersistent_counters", modules=rows,
                fallback_calls=sum(row["fallback_calls"] for row in rows.values()))
