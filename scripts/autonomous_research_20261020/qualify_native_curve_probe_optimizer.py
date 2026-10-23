"""One-use synthetic optimizer/resume qualification, gated by a separate budget.

No Torch import/model creation occurs until a fixed, independently registered
budget, its expected SHA, exact source hashes and the exclusive attempt path
have passed. budget_spec() only returns stdlib metadata; it does not register a
budget or execute the qualification. No real arrays/checkpoints are opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
STAGE = "native_curve_information_probe_v1"
BUDGET = ROOT / "report/autonomous_research_20261020" / STAGE / "SYNTHETIC_TRAINING_BUDGET.json"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / STAGE / "synthetic_optimizer_qualification_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020" / STAGE / "SYNTHETIC_TRAINING_QUALIFICATION.json"
CODE_FILES = (
    "scripts/autonomous_research_20261020/native_curve_probe_training.py",
    "scripts/autonomous_research_20261020/qualify_native_curve_probe_optimizer.py",
    "tests/test_native_curve_probe_training.py",
    "src/models/native_curve_information_probe/__init__.py",
    "src/models/native_curve_information_probe/model.py",
    "src/models/c_raw_information_baselines/__init__.py",
    "src/models/c_raw_information_baselines/model.py",
    "src/models/h_aux_route_audit/__init__.py",
    "src/models/h_aux_route_audit/model.py",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _guard(path, expected):
    path, expected = Path(path).absolute(), Path(expected).absolute()
    if path != expected or path.resolve() != expected or not expected.is_relative_to(ROOT):
        raise RuntimeError("EXACT_NONSYMLINK_STAGE_PATH_REQUIRED")
    return path


def budget_spec():
    """Describe, but never write/authorize, the proposed independent 8-step cap."""
    return {
        "schema": "NATIVE_CURVE_PROBE_SYNTHETIC_TRAINING_BUDGET_V1",
        "stage": STAGE,
        "purpose": "synthetic_optimizer_gradient_and_disk_resume_only",
        "maximum_optimizer_step_calls": 8,
        "real_source_debug_steps": 0,
        "new_formal_fits": 0,
        "synthetic_model_seed": 42,
        "plan": ["Z_step_1", "Z_step_2", "C_step_1", "C_step_2", "F_step_1", "F_step_2",
                 "F_original_step_3", "F_disk_restored_step_3"],
        "code_sha256": {name: sha(ROOT / name) for name in CODE_FILES},
    }


def verify_budget(path, expected_sha256):
    path = _guard(path, BUDGET)
    if not isinstance(expected_sha256, str) or re.fullmatch("[0-9a-f]{64}", expected_sha256) is None:
        raise RuntimeError("EXPLICIT_LOWERCASE_EXPECTED_BUDGET_SHA256_REQUIRED")
    if sha(path) != expected_sha256:
        raise RuntimeError("SYNTHETIC_TRAINING_BUDGET_SHA256_MISMATCH")
    with path.open("r", encoding="utf-8") as stream:
        registered = json.load(stream)
    expected = budget_spec()
    if not isinstance(registered, dict) or set(registered) - set(expected) - {"registered_utc", "note"}:
        raise RuntimeError("EXACT_SYNTHETIC_BUDGET_SCHEMA_REQUIRED")
    if any(registered.get(key) != value for key, value in expected.items()):
        raise RuntimeError("SYNTHETIC_BUDGET_PLAN_OR_SOURCE_HASH_CHANGED")
    return registered


def _write_json(path, value, *, exclusive=False):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        return
    temporary = path.with_name(path.name + ".next")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    os.replace(temporary, path)


def _exact(a, b, torch, *, equal_nan=False):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if equal_nan and a.is_floating_point():
            return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
        return torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_exact(a[k], b[k], torch, equal_nan=equal_nan) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(
            _exact(x, y, torch, equal_nan=equal_nan) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _tensor_sha(value):
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _state_sha(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(_tensor_sha(value).encode())
    return digest.hexdigest()


def qualify(path, expected_sha256):
    registered = verify_budget(path, expected_sha256)
    _guard(PRIVATE, PRIVATE)
    _guard(PUBLIC, PUBLIC)
    if PUBLIC.exists():
        raise RuntimeError("EXISTING_SYNTHETIC_RESULT_FORBIDS_RERUN")
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    _guard(PRIVATE.parent, PRIVATE.parent)
    # mkdir itself is the durable exclusive claim, even if later file I/O fails.
    PRIVATE.mkdir(exist_ok=False)
    _write_json(PRIVATE / "CLAIM.json", {"budget_sha256": expected_sha256,
        "maximum_optimizer_step_calls": 8, "rerun_or_overwrite_allowed": False}, exclusive=True)
    ledger = {"status": "RUNNING", "budget_sha256": expected_sha256,
              "maximum_optimizer_step_calls": 8, "optimizer_step_attempts": 0,
              "optimizer_step_calls_completed": 0, "events": [], "real_array_reads": 0,
              "real_checkpoint_reads": 0, "real_source_debug_steps": 0, "new_formal_fits": 0,
              "synthetic_checkpoint_writes": 0, "synthetic_checkpoint_reads": 0,
              "synthetic_checkpoint_discarded": False}
    checkpoint = PRIVATE / "DISPOSABLE_SYNTHETIC_TWO_STEP_STATE.pt"

    def save():
        _write_json(PRIVATE / "LEDGER.json", ledger)

    save()
    try:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        sys.path.insert(0, str(ROOT))
        import torch
        from scripts.autonomous_research_20261020 import native_curve_probe_training as training
        from src.models.native_curve_information_probe import NativeCurveInformationProbe

        torch.set_num_threads(1)
        ledger["runtime"] = {"python": sys.version.split()[0], "torch": str(torch.__version__),
                             "torch_num_threads": torch.get_num_threads(), "device": "cpu", "dtype": "float32"}
        save()
        torch.default_generator.manual_seed(472819)
        generator = torch.Generator().manual_seed(19283)
        fixture_generator = torch.Generator().manual_seed(62571)
        prefix = {"S": torch.randn(3, 100, generator=fixture_generator),
                  "RAW": torch.randn(3, 100, 2, 3, 150, generator=fixture_generator),
                  "point_valid": torch.rand(3, 100, 2, 150, generator=fixture_generator) > .2,
                  "z100": torch.tensor([-.2, .1, .7], dtype=torch.float32)}
        target = torch.randn(3, 128, generator=fixture_generator)
        valid = torch.rand(3, 128, generator=fixture_generator) > .2
        target[~valid] = float("nan")
        models = {mode: NativeCurveInformationProbe(42) for mode in ("Z", "C", "F")}
        initial_sha = {_state_sha(model.state_dict()) for model in models.values()}
        if len(initial_sha) != 1:
            raise RuntimeError("THREE_ARM_INITIAL_STATE_MISMATCH")
        base_sha = _state_sha(models["F"].base.state_dict())
        counts = models["F"].parameter_counts()
        if counts != {"total": 142411, "trainable": 49056, "frozen_history": 93355}:
            raise RuntimeError("REGISTERED_PARAMETER_COUNTS_CHANGED")

        def run_step(model, optimizer, batch, target_batch, valid_batch, mode, name, phase=None):
            expected_name = registered["plan"][ledger["optimizer_step_calls_completed"]]
            if name != expected_name:
                raise RuntimeError("SYNTHETIC_STEP_ORDER_CHANGED")

            def before(result):
                if ledger["optimizer_step_attempts"] >= registered["maximum_optimizer_step_calls"]:
                    raise RuntimeError("SYNTHETIC_OPTIMIZER_BUDGET_EXHAUSTED")
                gradients = {key: value.grad for key, value in model.named_parameters() if not key.startswith("base.")}
                upstream = {key: value for key, value in gradients.items() if not key.startswith("out.")}
                modules = ("curve1.", "curve2.", "record.", "temporal.", "fusion.", "out.")
                module_nonzero = {module[:-1]: any(bool(torch.count_nonzero(value)) for key, value in gradients.items()
                                                    if key.startswith(module)) for module in modules}
                if phase == 1 and (any(bool(torch.count_nonzero(value)) for value in upstream.values()) or
                                   not module_nonzero["out"]):
                    raise RuntimeError("ZERO_HEAD_FIRST_BACKWARD_GRADIENT_CONTRACT_FAILED")
                if phase == 2 and not all(module_nonzero.values()):
                    raise RuntimeError("UPSTREAM_DATA_GRADIENT_DID_NOT_OPEN_AFTER_REAL_FIRST_STEP")
                numeric_nonzero = bool(torch.count_nonzero(model.curve1.weight.grad[:, :3]))
                mask_nonzero = bool(torch.count_nonzero(model.curve1.weight.grad[:, 3:]))
                if mode == "Z" and numeric_nonzero:
                    raise RuntimeError("Z_INACTIVE_NUMERIC_CHANNEL_RECEIVED_DATA_GRADIENT")
                if phase == 2 and (not mask_nonzero or (mode != "Z" and not numeric_nonzero)):
                    raise RuntimeError("ACTIVE_FIRST_LAYER_INPUT_DATA_GRADIENT_MISSING")
                if _state_sha(model.base.state_dict()) != base_sha:
                    raise RuntimeError("FROZEN_BASE_CHANGED_BEFORE_STEP")
                ledger["optimizer_step_attempts"] += 1
                ledger["events"].append({"name": name, "status": "BEFORE_STEP",
                    "supported_queries": result.count, "loss": result.loss,
                    "gradient_norm_before_clip": result.gradient_norm_before_clip,
                    "module_data_gradient_nonzero": module_nonzero,
                    "numeric_channel_data_gradient_nonzero": numeric_nonzero,
                    "support_channel_data_gradient_nonzero": mask_nonzero,
                    "base_frozen_no_gradient": all(not value.requires_grad and value.grad is None
                                                    for value in model.base.parameters())})
                save()

            def after(result):
                ledger["optimizer_step_calls_completed"] += 1
                ledger["events"][-1]["status"] = "STEP_RETURNED"
                save()

            result = training.train_batch(model, optimizer, batch, target_batch, valid_batch, mode,
                                          before_step=before, after_step=after)
            if result.skipped or result.optimizer_step_calls != 1 or _state_sha(model.base.state_dict()) != base_sha:
                raise RuntimeError("EXPECTED_ONE_SUPPORTED_UPDATE_AND_UNCHANGED_BASE")
            ledger["events"][-1]["base_state_unchanged_after_step"] = True
            save()
            return result

        f_optimizer = None
        for mode in ("Z", "C", "F"):
            model = models[mode]
            optimizer = training.make_optimizer(model)
            initial = training.predict_queries(model, prefix, mode)
            if not torch.equal(initial["base"], initial["fused"]):
                raise RuntimeError("INITIAL_FUSION_NOT_EXACT_BASE")
            for phase in (1, 2):
                run_step(model, optimizer, prefix, target, valid, mode, f"{mode}_step_{phase}", phase)
            if mode == "F":
                f_optimizer = optimizer

        # The disposable disk image contains an actual nonempty AdamW state.
        f_model = models["F"]
        if not f_optimizer.state:
            raise RuntimeError("NONEMPTY_REAL_ADAMW_STATE_REQUIRED_FOR_RESUME_TEST")
        snapshot = {"schema": "SYNTHETIC_ONLY_NATIVE_CURVE_TWO_STEP_STATE_V1",
                    "synthetic_only": True, "model": f_model.state_dict(),
                    "optimizer": f_optimizer.state_dict(), "torch_rng": torch.get_rng_state().clone(),
                    "shuffle_rng": generator.get_state().clone(), "completed_batch_cursor": 2,
                    "budget_sha256": expected_sha256, "code_sha256": registered["code_sha256"]}
        _guard(checkpoint, checkpoint)
        with checkpoint.open("xb") as stream:
            torch.save(snapshot, stream)
        ledger["synthetic_checkpoint_writes"] = 1
        ledger["synthetic_checkpoint_sha256"] = sha(checkpoint)
        save()

        def next_batch():
            order = torch.randperm(3, generator=generator)
            # This artificial batch perturbation actually consumes CPU RNG;
            # it is solely a resume fixture, not a proposed training augmentation.
            jitter = torch.randn(3, 100) * .01
            batch = {key: value[order].clone() for key, value in prefix.items()}
            batch["S"] += jitter
            return batch, target[order], valid[order], order, jitter

        original_next = next_batch()
        original_loss = run_step(f_model, f_optimizer, *original_next[:3], "F", "F_original_step_3")
        original_rng = torch.get_rng_state().clone()
        original_shuffle = generator.get_state().clone()
        original_output = training.predict_queries(f_model, original_next[0], "F")

        if sha(checkpoint) != ledger["synthetic_checkpoint_sha256"]:
            raise RuntimeError("SYNTHETIC_CHECKPOINT_BYTES_CHANGED")
        ledger["synthetic_checkpoint_reads"] += 1
        save()
        restored_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (restored_state.get("schema") != snapshot["schema"] or restored_state.get("synthetic_only") is not True or
                restored_state.get("budget_sha256") != expected_sha256 or
                restored_state.get("code_sha256") != registered["code_sha256"] or
                restored_state.get("completed_batch_cursor") != 2):
            raise RuntimeError("SYNTHETIC_RESUME_IDENTITY_CHANGED")
        restored = NativeCurveInformationProbe(42)
        restored.load_state_dict(restored_state["model"], strict=True)
        restored_optimizer = training.make_optimizer(restored)
        restored_optimizer.load_state_dict(restored_state["optimizer"])
        if not _exact(restored.state_dict(), restored_state["model"], torch) or not _exact(
                restored_optimizer.state_dict(), restored_state["optimizer"], torch):
            raise RuntimeError("DISK_MODEL_OR_ADAMW_RESTORE_NOT_EXACT")
        torch.set_rng_state(restored_state["torch_rng"])
        generator.set_state(restored_state["shuffle_rng"])
        restored_next = next_batch()
        if not _exact(original_next, restored_next, torch, equal_nan=True):
            raise RuntimeError("RESUMED_NEXT_BATCH_ORDER_OR_RANDOM_HISTORY_CHANGED")
        restored_loss = run_step(restored, restored_optimizer, *restored_next[:3], "F", "F_disk_restored_step_3")
        if original_loss != restored_loss or not _exact(f_model.state_dict(), restored.state_dict(), torch) or not _exact(
                f_optimizer.state_dict(), restored_optimizer.state_dict(), torch):
            raise RuntimeError("RESUMED_NEXT_UPDATE_LOSS_MODEL_OR_ADAMW_NOT_EXACT")
        if not torch.equal(original_rng, torch.get_rng_state()) or not torch.equal(original_shuffle, generator.get_state()):
            raise RuntimeError("RESUMED_NEXT_UPDATE_RNG_NOT_EXACT")
        restored_output = training.predict_queries(restored, restored_next[0], "F")
        if not _exact(original_output, restored_output, torch):
            raise RuntimeError("RESUMED_NEXT_UPDATE_PREDICTIONS_NOT_EXACT")
        if ledger["optimizer_step_attempts"] != 8 or ledger["optimizer_step_calls_completed"] != 8:
            raise RuntimeError("EXPECTED_EXACTLY_EIGHT_SYNTHETIC_OPTIMIZER_CALLS")
        verify_budget(path, expected_sha256)
        ledger["resume_checks"] = {"model_state_exact": True, "adamw_state_exact": True,
            "next_batch_order_and_random_history_exact": True, "third_update_loss_and_model_exact": True,
            "third_update_adamw_exact": True, "torch_rng_exact": True, "shuffle_rng_exact": True,
            "third_update_predictions_exact": True, "completed_batch_cursor": 3,
            "rng_scope": "CPU_Torch_and_explicit_shuffle_generator_only",
            "next_order_sha256": _tensor_sha(original_next[3]),
            "next_random_history_jitter_sha256": _tensor_sha(original_next[4])}
        # Only this exact self-created synthetic file is discarded. The claim,
        # counters and hash evidence remain and permanently forbid a rerun.
        _guard(checkpoint, checkpoint)
        checkpoint.unlink()
        ledger["synthetic_checkpoint_discarded"] = True
        ledger["status"] = "PASS_EIGHT_STEP_SYNTHETIC_TRAINING_QUALIFICATION"
        save()
        result = {"schema": "NATIVE_CURVE_PROBE_SYNTHETIC_TRAINING_QUALIFICATION_V1",
            "status": ledger["status"], "budget_sha256": expected_sha256,
            "code_sha256": registered["code_sha256"], "parameter_counts": counts,
            "initial_state_sha256_all_three_arms": next(iter(initial_sha)),
            "optimizer_step_attempts": 8, "optimizer_step_calls_completed": 8,
            "per_mode_calls": {"Z": 2, "C": 2, "F_original": 3, "F_disk_restored": 1},
            "base_frozen_eval_no_gradient_unchanged_every_update": True,
            "zero_head_first_upstream_zero_then_second_backward_open": True,
            "Z_numeric_first_layer_data_gradient_inactive_expected": True,
            "resume_checks": ledger["resume_checks"], "real_array_reads": 0, "real_checkpoint_reads": 0,
            "runtime": ledger["runtime"],
            "real_source_debug_steps": 0, "new_formal_fits": 0,
            "synthetic_weights_retained_or_reused": False,
            "synthetic_checkpoint_discarded": True,
            "synthetic_checkpoint_sha256_before_discard": ledger["synthetic_checkpoint_sha256"],
            "private_ledger_sha256": sha(PRIVATE / "LEDGER.json")}
        PUBLIC.parent.mkdir(parents=True, exist_ok=True)
        _guard(PUBLIC, PUBLIC)
        _write_json(PUBLIC, result, exclusive=True)
        return result
    except BaseException as error:
        if checkpoint.exists():
            _guard(checkpoint, checkpoint)
            checkpoint.unlink()
            ledger["synthetic_checkpoint_discarded"] = True
        ledger["status"] = "FAILED_NO_AUTOMATIC_RERUN"
        ledger["error_type"] = type(error).__name__
        ledger["error_code"] = str(error) if re.fullmatch("[A-Z0-9_]+", str(error)) else "NONPUBLIC_EXCEPTION_DETAILS"
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", required=True, type=Path)
    parser.add_argument("--expected-budget-sha256", required=True)
    args = parser.parse_args()
    result = qualify(args.budget, args.expected_budget_sha256)
    print(json.dumps({key: result[key] for key in ("status", "optimizer_step_calls_completed", "new_formal_fits")}))


if __name__ == "__main__":
    main()
