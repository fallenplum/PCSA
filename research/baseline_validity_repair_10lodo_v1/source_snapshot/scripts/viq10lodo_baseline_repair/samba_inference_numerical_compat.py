"""Approved inference-only LayerNorm exception over fixed SambaMixer weights.

The existing guarded LayerNorm equation is reused without modifying its file.
Ordinary finite outputs retain the native operation. The exception is available
only in eval/no-grad inference and adds no parameters, buffers or optimizer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from . import common as c
from .layernorm_numerical_compat import RULLayerNorm


ARM = "SambaMixer-VIQ"
COMPATIBILITY_ID = "SAMBA_INFERENCE_LAYERNORM_FINITE_INPUT_FP64_EXCEPTION_V1"
DEFAULT_CERTIFICATE = "numerical_compat/SAMBA_INFERENCE_LAYERNORM_COMPAT_APPROVED.json"
PACKAGE_PATH = "scripts/viq10lodo_baseline_repair/"
CODE_FILES = (PACKAGE_PATH + "samba_inference_numerical_compat.py",
              PACKAGE_PATH + "layernorm_numerical_compat.py")
MODULE_NAMES = tuple("backbone.layers." + str(index) + "." + kind + ".norm"
                     for index in range(8) for kind in ("token_mixer", "channel_mixer")) + ("backbone.norm_f",)
MODULE_SPECS = {name: {"normalized_shape": [256], "eps": 1e-5,
                       "elementwise_affine": True, "bias": True} for name in MODULE_NAMES}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def within(root, relative):
    result = (Path(root) / relative).resolve()
    require(result.is_relative_to(Path(root).resolve()), "SAMBA_COMPAT_PATH_OUTSIDE_ROOT")
    return result


def load_approval(expected_sha256=None):
    path = within(c.PUBLIC, DEFAULT_CERTIFICATE)
    actual_sha = c.sha(path)
    if expected_sha256 is not None:
        require(digest(expected_sha256) and actual_sha == expected_sha256,
                "SAMBA_INFERENCE_APPROVAL_SHA_CHANGED")
    certificate = json.loads(path.read_bytes())
    require(certificate.get("schema_version") == 1 and certificate.get("status") == "APPROVED"
            and certificate.get("arm") == ARM and certificate.get("compatibility_id") == COMPATIBILITY_ID,
            "SAMBA_INFERENCE_CERTIFICATE_NOT_APPROVED")
    require(certificate.get("user_authorized") is True
            and certificate.get("scope") == "inference_only_all_registered_LayerNorm"
            and certificate.get("training_unchanged") is True
            and certificate.get("selected_checkpoints_unchanged") is True
            and certificate.get("no_new_parameters") is True
            and certificate.get("optimizer_updates") == 0,
            "SAMBA_INFERENCE_APPROVED_SCOPE_CHANGED")
    require(certificate.get("ordinary_forward") == "original_nn_LayerNorm_unchanged"
            and certificate.get("fallback_trigger") == "native_output_nonfinite_and_input_parameters_finite"
            and certificate.get("exception_compute_dtype") == "FP64"
            and certificate.get("parameter_dtype") == certificate.get("output_dtype") == "FP32"
            and certificate.get("module_names") == list(MODULE_NAMES)
            and certificate.get("module_specs") == MODULE_SPECS,
            "SAMBA_INFERENCE_OPERATOR_OR_MODULE_SCOPE_CHANGED")
    require(certificate.get("base_arm_lock_sha256") == c.sha(c.arm_lock_path(ARM)),
            "SAMBA_INFERENCE_BASE_ARM_LOCK_CHANGED")
    require(set(certificate.get("code_sha256", {})) == set(CODE_FILES), "SAMBA_INFERENCE_EXACT_CODE_SET_REQUIRED")
    for relative, value in certificate["code_sha256"].items():
        require(digest(value) and c.sha(within(c.ROOT, relative)) == value,
                "SAMBA_INFERENCE_CODE_SHA_CHANGED_" + relative)
    authorization = certificate.get("authorization", {})
    authorization_path = within(c.PUBLIC, authorization.get("public_relative_path", ""))
    require(authorization_path.is_file() and digest(authorization.get("sha256"))
            and c.sha(authorization_path) == authorization["sha256"], "SAMBA_INFERENCE_AUTHORIZATION_SHA_CHANGED")
    authorized = c.read(authorization_path)
    require(authorized.get("status") == "APPROVED_BY_USER" and bool(authorized.get("user_reply"))
            and authorized.get("training_jobs_added") == 0
            and authorized.get("weights_or_checkpoint_selection_changed") is False
            and authorized.get("loss_data_budget_unchanged") is True,
            "SAMBA_INFERENCE_USER_AUTHORIZATION_SCOPE_CHANGED")
    require(certificate.get("original_target_forward_failed_invocations") ==
            authorized.get("original_target_evaluation_failed_calls") == 2,
            "SAMBA_INFERENCE_ORIGINAL_FAILURE_COUNT_CHANGED")
    for key in ("prior_failure_evidence_sha256", "diagnostic_evidence_sha256"):
        values = certificate.get(key)
        require(isinstance(values, list) and bool(values) and all(digest(value) for value in values),
                "SAMBA_INFERENCE_PRIOR_EVIDENCE_SHA_REQUIRED_" + key)
    return {"certificate": certificate, "sha256": actual_sha,
            "public_relative_path": DEFAULT_CERTIFICATE}


class SambaInferenceLayerNorm(RULLayerNorm):
    """The existing same-equation guard, restricted to eval/no-grad execution."""

    def forward(self, input):
        require(not self.training and not torch.is_grad_enabled(), "SAMBA_COMPAT_INFERENCE_EVAL_NO_GRAD_ONLY")
        return super().forward(input)


def module_spec(module):
    return {"normalized_shape": list(module.normalized_shape), "eps": float(module.eps),
            "elementwise_affine": bool(module.elementwise_affine), "bias": module.bias is not None}


def install_for_evaluation(unit, fit_receipt, model, selected_model_state_sha256):
    """Wrap every registered Samba LayerNorm without changing selected state."""
    require(unit["arm"] == ARM and getattr(model, "arm", None) == ARM,
            "SAMBA_INFERENCE_EXPLICIT_MODEL_IDENTITY_REQUIRED")
    require(not any(module.training for module in model.modules()), "SAMBA_COMPAT_INSTALL_REQUIRES_ALL_MODULES_EVAL")
    require(all(parameter.dtype == torch.float32 for parameter in model.parameters()), "SAMBA_COMPAT_FP32_PARAMETERS_REQUIRED")
    require(fit_receipt["unit"] == unit and fit_receipt["status"] == "COMPLETE"
            and fit_receipt["lock_sha256"] == c.sha(c.arm_lock_path(ARM)), "SAMBA_COMPAT_FIT_IDENTITY")
    approval = load_approval()
    found = {name: module for name, module in model.named_modules()
             if isinstance(module, nn.LayerNorm)}
    require(set(found) == set(MODULE_NAMES), "SAMBA_COMPAT_ALL_REGISTERED_LAYERNORM_SCOPE_CHANGED")
    require(all(type(module) in (nn.LayerNorm, SambaInferenceLayerNorm) for module in found.values()),
            "SAMBA_COMPAT_EXACT_NATIVE_LAYERNORM_REQUIRED")
    require({name: module_spec(module) for name, module in found.items()} == MODULE_SPECS,
            "SAMBA_COMPAT_NATIVE_LAYERNORM_PARAMETERS_CHANGED")
    from scripts.signal_only_4lodo_epo.train import state_hash
    before = state_hash(model.state_dict())
    require(before == selected_model_state_sha256, "SAMBA_COMPAT_SELECTED_STATE_IDENTITY")
    parameter_identity = [(name, id(value), value.requires_grad) for name, value in model.named_parameters()]
    buffer_identity = [(name, id(value)) for name, value in model.named_buffers()]
    rng_cpu = torch.get_rng_state().clone()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    for module in found.values():
        module.__class__ = SambaInferenceLayerNorm
    require(before == state_hash(model.state_dict())
            and parameter_identity == [(name, id(value), value.requires_grad) for name, value in model.named_parameters()]
            and buffer_identity == [(name, id(value)) for name, value in model.named_buffers()]
            and torch.equal(rng_cpu, torch.get_rng_state()), "SAMBA_COMPAT_INSTALL_CHANGED_STATE_PARAMETERS_OR_RNG")
    if rng_cuda is not None:
        require(all(torch.equal(old, new) for old, new in zip(rng_cuda, torch.cuda.get_rng_state_all())),
                "SAMBA_COMPAT_INSTALL_CHANGED_CUDA_RNG")
    return dict(compatibility_id=COMPATIBILITY_ID, approved_certificate_sha256=approval["sha256"],
                approved_certificate_public_relative_path=DEFAULT_CERTIFICATE,
                base_arm_lock_sha256=fit_receipt["lock_sha256"], code_sha256=approval["certificate"]["code_sha256"],
                selected_checkpoint_sha256=fit_receipt["selected_checkpoint_sha256"],
                selected_model_state_sha256=selected_model_state_sha256,
                module_names=list(MODULE_NAMES), module_specs=MODULE_SPECS,
                parameter_objects_preserved=True, state_dict_unchanged=True, rng_unchanged_at_installation=True,
                inference_only=True, optimizer_updates=0)


def counters(model):
    values = {}
    for name in MODULE_NAMES:
        module = model.get_submodule(name)
        require(type(module) is SambaInferenceLayerNorm and not module.training,
                "SAMBA_COMPAT_COUNTER_MODEL_SCOPE_CHANGED")
        values[name] = int(module.fallback_calls)
    return values


def counter_delta(before, after):
    require(set(before) == set(after) == set(MODULE_NAMES), "SAMBA_COMPAT_COUNTER_MODULES_CHANGED")
    values = {name: after[name] - before[name] for name in MODULE_NAMES}
    require(all(value >= 0 for value in values.values()), "SAMBA_COMPAT_COUNTER_DECREASED")
    return {"modules": values, "fallback_calls": sum(values.values())}


def receipt_metadata(identity, role_counters):
    return dict(identity, fallback_counters=role_counters,
                total_fallback_calls=sum(item["fallback_calls"] for item in role_counters.values()))


def verify_receipt_metadata(unit, fit_receipt, metadata, roles, selected_model_state_sha256=None):
    """Authenticate inference identity separately from unchanged fit/build data."""
    if unit["arm"] != ARM:
        require(metadata is None, "SAMBA_INFERENCE_OVERLAY_ON_OTHER_ARCHITECTURE")
        return None
    require(isinstance(metadata, dict), "SAMBA_INFERENCE_RECEIPT_METADATA_REQUIRED")
    approval = load_approval(metadata.get("approved_certificate_sha256"))
    expected = dict(compatibility_id=COMPATIBILITY_ID,
                    approved_certificate_sha256=approval["sha256"],
                    approved_certificate_public_relative_path=DEFAULT_CERTIFICATE,
                    base_arm_lock_sha256=fit_receipt["lock_sha256"],
                    code_sha256=approval["certificate"]["code_sha256"],
                    selected_checkpoint_sha256=fit_receipt["selected_checkpoint_sha256"],
                    selected_model_state_sha256=selected_model_state_sha256,
                    module_names=list(MODULE_NAMES), module_specs=MODULE_SPECS,
                    parameter_objects_preserved=True, state_dict_unchanged=True, rng_unchanged_at_installation=True,
                    inference_only=True, optimizer_updates=0)
    require(all(metadata.get(key) == value for key, value in expected.items()),
            "SAMBA_INFERENCE_RECEIPT_STATIC_IDENTITY_CHANGED")
    recorded = metadata.get("fallback_counters")
    require(isinstance(recorded, dict) and set(recorded) == set(roles), "SAMBA_INFERENCE_RECEIPT_ROLE_SCOPE_CHANGED")
    for role in roles:
        item = recorded[role]
        values = item.get("modules", {})
        require(set(values) == set(MODULE_NAMES)
                and all(type(value) is int and value >= 0 for value in values.values())
                and item.get("fallback_calls") == sum(values.values()), "SAMBA_INFERENCE_FALLBACK_COUNTER_INVALID")
    require(metadata.get("total_fallback_calls") == sum(item["fallback_calls"] for item in recorded.values()),
            "SAMBA_INFERENCE_TOTAL_FALLBACK_COUNTER_INVALID")
    return approval
