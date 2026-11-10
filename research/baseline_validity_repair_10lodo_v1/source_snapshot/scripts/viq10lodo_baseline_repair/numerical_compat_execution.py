"""Additional approved numerical identity over the unchanged RUL execution lock.

This module never edits the old configuration, initialization, trainer, worker,
checkpoint or lock. Each invocation creates immutable BEGIN/END receipts. The
old initializer is temporarily wrapped in the current worker process because
the locked trainer imports that initializer locally inside _fit.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import time
import uuid

import torch


COMPATIBILITY_ID = "RUL_LAYERNORM_FINITE_INPUT_FP64_EXCEPTION_V1"
ARM = "RUL-Mamba-VIQ"
PACKAGE_PATH = "scripts/viq10lodo_baseline_repair"
CODE_FILES = (
    PACKAGE_PATH + "/layernorm_numerical_compat.py",
    PACKAGE_PATH + "/numerical_compat_execution.py",
    PACKAGE_PATH + "/run_rul_unit_numerical_compat.py",
)
DEFAULT_CERTIFICATE = "numerical_compat/RUL_LAYERNORM_COMPAT_APPROVED.json"
MODULE_NAMES = ("base.dec.0.grn.norm",)


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _common():
    return importlib.import_module(__package__ + ".common")


def _hash_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _within(root, relative):
    path = (Path(root) / relative).resolve()
    _require(path.is_relative_to(Path(root).resolve()), "NUMERICAL_COMPAT_PATH_OUTSIDE_ALLOWED_ROOT")
    return path


def load_approval(certificate_path=None, expected_sha256=None):
    """Fail closed on the independently created public APPROVED certificate.

    Required schema is intentionally explicit. Only root creates approval.
    ``acceptance`` binds an existing PASS receipt by public relative path/SHA.
    ``code_sha256`` binds exactly CODE_FILES. No old execution lock is replaced.
    """
    c = _common()
    path = _within(c.PUBLIC, certificate_path or DEFAULT_CERTIFICATE)
    _require(isinstance(expected_sha256, str) and len(expected_sha256) == 64,
             "EXPLICIT_APPROVED_CERTIFICATE_SHA256_REQUIRED")
    payload = path.read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == expected_sha256, "APPROVED_CERTIFICATE_SHA_CHANGED")
    certificate = json.loads(payload)
    _require(certificate.get("schema_version") == 1 and certificate.get("status") == "APPROVED"
             and certificate.get("compatibility_id") == COMPATIBILITY_ID
             and certificate.get("arm") == ARM, "NUMERICAL_COMPAT_CERTIFICATE_NOT_APPROVED")
    _require(certificate.get("user_authorized") is True
             and bool(certificate.get("user_authorization_reference"))
             and certificate.get("no_new_parameters") is True
             and certificate.get("network_architecture_unchanged") is True
             and certificate.get("resume_existing_progress") is True
             and certificate.get("initialization_unchanged") is True
             and certificate.get("budget_unchanged") is True
             and certificate.get("optimizer_unchanged") is True
             and certificate.get("loss") == "MSE", "NUMERICAL_COMPAT_SCOPE_NOT_AUTHORIZED")
    _require(certificate.get("parameter_dtype") == "FP32"
             and certificate.get("ordinary_forward") == "original_nn_LayerNorm_unchanged"
             and certificate.get("fallback_trigger") == "native_output_nonfinite_and_input_parameters_finite"
             and certificate.get("exception_compute_dtype") == "FP64"
             and certificate.get("output_dtype") == "FP32"
             and tuple(certificate.get("module_names", ())) == MODULE_NAMES,
             "NUMERICAL_COMPAT_OPERATOR_SCOPE_CHANGED")
    lock = c.verify_lock(ARM)
    _require(certificate.get("base_arm_lock_sha256") == c.sha(c.arm_lock_path(ARM)),
             "NUMERICAL_COMPAT_BASE_LOCK_SHA_CHANGED")
    _require(lock["configuration"].get("loss") == "MSE"
             and lock["configuration"].get("precision") == "FP32", "NUMERICAL_COMPAT_BASE_TRAINING_CHANGED")
    _require(set(certificate.get("code_sha256", {})) == set(CODE_FILES), "EXACT_NUMERICAL_COMPAT_CODE_SET_REQUIRED")
    for relative, expected in certificate["code_sha256"].items():
        _require(c.sha(_within(c.ROOT, relative)) == expected, "NUMERICAL_COMPAT_CODE_SHA_CHANGED_" + relative)
    acceptance = certificate.get("acceptance", {})
    acceptance_path = _within(c.PUBLIC, acceptance.get("relative_path", ""))
    _require(acceptance_path.is_file() and c.sha(acceptance_path) == acceptance.get("sha256"),
             "NUMERICAL_COMPAT_ACCEPTANCE_SHA_CHANGED")
    _require(c.read(acceptance_path).get("status") == "PASS", "NUMERICAL_COMPAT_ACCEPTANCE_NOT_PASSED")
    return {"certificate": certificate, "sha256": expected_sha256,
            "public_relative_path": path.relative_to(c.PUBLIC.resolve()).as_posix()}


def _parameter_identity(model):
    return [(name, id(value), str(value.dtype), bool(value.requires_grad), tuple(value.shape))
            for name, value in model.named_parameters()]


def install_on_initialized_model(unit, model, metadata, approval, execution_reference=None):
    """Install only on a newly constructed instance and prove unchanged state."""
    _require(unit["arm"] == ARM, "NUMERICAL_COMPAT_RUL_ONLY")
    from scripts.signal_only_4lodo_epo.train import state_hash
    from .layernorm_numerical_compat import install_rul_layernorm_compat

    before_sha = state_hash(model.state_dict())
    before_parameters = _parameter_identity(model)
    before_count = sum(parameter.numel() for parameter in model.parameters())
    _require(before_sha == metadata["initial_state_sha256"], "CANONICAL_INITIALIZATION_SHA_CHANGED_BEFORE_COMPAT")
    _require(all(parameter.dtype == torch.float32 for parameter in model.parameters()),
             "NUMERICAL_COMPAT_REQUIRES_ORIGINAL_FP32_PARAMETERS")
    installed = install_rul_layernorm_compat(model, module_names=MODULE_NAMES)
    _require(before_sha == state_hash(model.state_dict()) and before_parameters == _parameter_identity(model),
             "NUMERICAL_COMPAT_CHANGED_STATE_OR_PARAMETER_OBJECTS")
    revised = dict(metadata)
    revised["numerical_compatibility"] = {
        "compatibility_id": COMPATIBILITY_ID,
        "approved_certificate_sha256": approval["sha256"],
        "approved_certificate_public_relative_path": approval["public_relative_path"],
        "base_arm_lock_sha256": approval["certificate"]["base_arm_lock_sha256"],
        "operator_sha256": approval["certificate"]["code_sha256"][CODE_FILES[0]],
        "worker_sha256": approval["certificate"]["code_sha256"][CODE_FILES[2]],
        "canonical_initial_state_sha256": before_sha,
        "parameter_count_before": before_count,
        "parameter_count_after": sum(p.numel() for p in model.parameters()),
        "new_parameters": 0, "installation": installed,
        "execution_reference": execution_reference,
    }
    return model, revised


def verify_fit_numerical_compatibility(unit, fit_receipt):
    """Authenticate the approved code and the immutable private BEGIN receipt."""
    compatibility = fit_receipt.get("build", {}).get("numerical_compatibility")
    if compatibility is None:
        return None, None
    _require(unit["arm"] == ARM, "NUMERICAL_COMPAT_METADATA_ON_NON_RUL_FIT")
    approval = load_approval(compatibility["approved_certificate_public_relative_path"],
                             compatibility["approved_certificate_sha256"])
    _require(compatibility["compatibility_id"] == COMPATIBILITY_ID
             and compatibility["base_arm_lock_sha256"] == fit_receipt["lock_sha256"]
             == approval["certificate"]["base_arm_lock_sha256"],
             "EVALUATION_NUMERICAL_COMPAT_TRAINING_LOCK_CHANGED")
    _require(compatibility["operator_sha256"] == approval["certificate"]["code_sha256"][CODE_FILES[0]]
             and compatibility["worker_sha256"] == approval["certificate"]["code_sha256"][CODE_FILES[2]],
             "EVALUATION_NUMERICAL_COMPAT_CODE_IDENTITY_CHANGED")
    reference = compatibility.get("execution_reference")
    _require(isinstance(reference, dict) and isinstance(reference.get("sha256"), str),
             "NUMERICAL_COMPAT_EXECUTION_BEGIN_REFERENCE_REQUIRED")
    c = _common()
    begin_path = _within(c.PRIVATE, reference["private_relative_path"])
    execution_root = (c.PRIVATE / "numerical_compat_execution" / unit["name"]).resolve()
    _require(begin_path.name == "BEGIN.json" and begin_path.is_relative_to(execution_root)
             and begin_path.is_file() and c.sha(begin_path) == reference["sha256"],
             "NUMERICAL_COMPAT_EXECUTION_BEGIN_SHA_OR_PATH_CHANGED")
    begin = c.read(begin_path)
    _require(begin.get("status") == "STARTED" and begin.get("unit") == unit
             and begin.get("approved_certificate_sha256") == approval["sha256"]
             and begin.get("base_arm_lock_sha256") == fit_receipt["lock_sha256"]
             and begin.get("code_sha256") == approval["certificate"]["code_sha256"]
             and begin.get("user_authorization_reference") == approval["certificate"]["user_authorization_reference"],
             "NUMERICAL_COMPAT_EXECUTION_BEGIN_IDENTITY_CHANGED")
    return compatibility, approval


def initialize_for_evaluation(unit, fit_receipt, original_factory):
    """Use the exact numerical identity certified by this fit's BEGIN chain."""
    compatibility, approval = verify_fit_numerical_compatibility(unit, fit_receipt)
    if compatibility is None:
        return original_factory(unit)
    model, metadata = original_factory(unit)
    model, metadata = install_on_initialized_model(unit, model, metadata, approval,
                                                   execution_reference=compatibility["execution_reference"])
    _require(metadata["numerical_compatibility"] == compatibility,
             "EVALUATION_FULL_NUMERICAL_COMPATIBILITY_METADATA_CHANGED")
    return model, metadata


def _immutable_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(payload).hexdigest()


def _private_relative(c, path):
    return path.resolve().relative_to(c.PRIVATE.resolve()).as_posix()


def _checkpoint_snapshot(root):
    result = {}
    for filename in ("BEGIN.json", "last.pt", "selected.pt", "RECOVERY_ACCOUNTING.json"):
        path = root / filename
        result[filename] = {"present": path.is_file(), "sha256": _hash_file(path) if path.is_file() else None}
    return result


def run_registered_fit(unit, device="cuda", certificate_path=None, certificate_sha256=None):
    """Resume through the original trainer while adding an immutable receipt chain.

    The caller holds the same original per-unit process lock. This context only
    changes a Python function attribute in this process and restores it on exit.
    It does not modify the locked model.py file.
    """
    c = _common()
    _require(unit in c.units() and unit["arm"] == ARM, "REGISTERED_RUL_UNIT_REQUIRED")
    approval = load_approval(certificate_path, certificate_sha256)
    model_module = importlib.import_module(__package__ + ".model")
    trainer = importlib.import_module(__package__ + ".rul_train_native")
    from .layernorm_numerical_compat import layernorm_compat_stats

    root = c.PRIVATE / "numerical_compat_execution" / unit["name"]
    root.mkdir(parents=True, exist_ok=True)
    head_path = root / "HEAD.json"
    previous = c.read(head_path) if head_path.is_file() else None
    if previous:
        previous_receipt = _within(c.PRIVATE, previous["receipt"])
        _require(c.sha(previous_receipt) == previous["sha256"], "NUMERICAL_EXECUTION_CHAIN_CHANGED")
    invocation = str(time.time_ns()) + "_" + uuid.uuid4().hex
    begin_path = root / invocation / "BEGIN.json"
    before = _checkpoint_snapshot(c.PRIVATE / "fits" / unit["name"])
    begin = {
        "status": "STARTED", "unit": unit, "invocation": invocation,
        "approved_certificate_sha256": approval["sha256"],
        "base_arm_lock_sha256": approval["certificate"]["base_arm_lock_sha256"],
        "code_sha256": approval["certificate"]["code_sha256"],
        "user_authorization_reference": approval["certificate"]["user_authorization_reference"],
        "previous_execution": previous, "prior_checkpoint_identity": before,
        "device": str(device), "started_unix": time.time(),
        "original_trainer_code_unchanged": True, "new_optimizer_configuration": False,
    }
    begin_sha = _immutable_json(begin_path, begin)
    reference = {"private_relative_path": _private_relative(c, begin_path), "sha256": begin_sha}
    c.write(head_path, {"receipt": reference["private_relative_path"], "sha256": begin_sha})
    original_factory = model_module.initialized_model
    models = []

    def initialized_with_compatibility(actual_unit):
        _require(actual_unit == unit, "WORKER_INITIALIZED_ANOTHER_UNIT")
        # Recheck the approved bytes immediately before model construction.
        checked = load_approval(approval["public_relative_path"], approval["sha256"])
        model, metadata = original_factory(actual_unit)
        model, metadata = install_on_initialized_model(actual_unit, model, metadata, checked, reference)
        models.append(model)
        return model, metadata

    end = {"unit": unit, "invocation": invocation, "begin_receipt_sha256": begin_sha,
           "approved_certificate_sha256": approval["sha256"], "previous_execution": previous}
    result = None
    model_module.initialized_model = initialized_with_compatibility
    try:
        result = trainer.fit(unit, device=device)
        end.update(status="COMPLETE", successful_updates=result["successful_updates"],
                   selected_update=result["selected_update"],
                   final_fit_receipt_sha256=c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json")),
                   selected_checkpoint_sha256=result["selected_checkpoint_sha256"],
                   initializer_calls=len(models))
        if models:
            _require(result.get("build", {}).get("numerical_compatibility", {}).get("approved_certificate_sha256")
                     == approval["sha256"], "FINAL_FIT_MISSING_APPROVED_NUMERICAL_IDENTITY")
        else:
            end["execution_scope"] = "existing_COMPLETE_receipt_returned_without_model_forward_or_updates"
        return result
    except BaseException as error:
        end.update(status="FAILED_RETAINED", error_type=type(error).__name__, error=str(error),
                   initializer_calls=len(models))
        raise
    finally:
        model_module.initialized_model = original_factory
        end["finished_unix"] = time.time()
        end["fallback_diagnostics"] = [layernorm_compat_stats(model, MODULE_NAMES) for model in models]
        end["fallback_counter_scope"] = "current_model_instances_only_not_cumulative_across_resumes"
        end_path = root / invocation / "END.json"
        end_sha = _immutable_json(end_path, end)
        c.write(head_path, {"receipt": _private_relative(c, end_path), "sha256": end_sha})
        models.clear()
