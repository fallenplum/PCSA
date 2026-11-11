"""Trace the fixed failing batch after the already approved inference LN guard.

This does not widen that guard. Expected, successfully guarded native LN
exceptions are recorded separately from the first subsequent nonfinite op.
All arrays and diagnostics remain private; no target labels are decompressed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

import torch


def require(value, message):
    if not value:
        raise ValueError(message)


def load_helpers():
    path = Path(__file__).with_name("diagnose_samba_nonfinite.py")
    spec = importlib.util.spec_from_file_location("_samba_guard_diagnostic_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args, report):
    from scripts.viq10lodo_baseline_repair import common as c
    from scripts.viq10lodo_baseline_repair import samba_inference_numerical_compat as compat
    from scripts.viq10lodo.io import inputs
    from scripts.signal_only_4lodo_epo.train import state_hash

    directory = args.output.resolve()
    require(directory.is_relative_to(c.PRIVATE.resolve()) and not directory.exists(), "FRESH_PRIVATE_DIAGNOSTIC_DIRECTORY_REQUIRED")
    directory.mkdir(parents=True)
    report["output_directory_created"] = True
    helper = load_helpers()
    unit = next(item for item in c.units() if item["name"] == "SambaMixer_VIQ__outer_SNL__seed_1234")
    c.verify_lock(unit["arm"])
    approval = compat.load_approval()
    diagnostic = c.read(args.diagnostic)
    require(c.sha(args.diagnostic) in approval["certificate"]["diagnostic_evidence_sha256"]
            and diagnostic["unit"] == unit and diagnostic["status"] == "NONFINITE_REPRODUCED_DIAGNOSIS_ONLY",
            "ORIGINAL_DIAGNOSTIC_IDENTITY")
    require(c.sha(args.source_seal) == diagnostic["source_seal_sha256"]
            == approval["certificate"]["original_source_seal_sha256"], "ORIGINAL_SOURCE_SEAL_SHA")
    seal = c.read(args.source_seal)
    require(len(seal["units"]) == 210 and set(seal["units"]) == {item["name"] for item in c.units()},
            "ORIGINAL_210_SOURCE_UNITS_REQUIRED")
    fit_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    fit = c.read(fit_path)
    require(c.sha(fit_path) == diagnostic["fit_receipt_sha256"] and fit["status"] == "COMPLETE"
            and fit["configuration"]["microbatch"] == 2, "ORIGINAL_FIT_CHANGED")
    selected_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    require(c.sha(selected_path) == diagnostic["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
            == seal["units"][unit["name"]]["selected_checkpoint_sha256"], "ORIGINAL_SELECTED_SHA")
    selected = torch.load(selected_path, map_location="cpu", weights_only=False)
    require(selected["unit"] == unit and selected["configuration"] == fit["configuration"]
            and selected["lock_sha256"] == fit["lock_sha256"]
            and selected["initial_state_sha256"] == fit["initial_state_sha256"]
            and selected["state"]["epoch"] == fit["selected_epoch"]
            and selected["state"]["update"] == fit["selected_update"], "SELECTED_PAYLOAD_IDENTITY")
    official = importlib.import_module("scripts.viq10lodo_baseline_repair.official_models")
    model = official.build(unit["arm"], backend=fit["configuration"]["operator_backend"])
    model.arm = unit["arm"]
    model.load_state_dict(selected["model"], strict=True)
    del selected
    state_before = state_hash(model.state_dict())
    require(state_before == diagnostic["selected_model_state_sha256"], "ORIGINAL_STATE_CHANGED")
    model.to(args.device).eval()
    identity = compat.install_for_evaluation(unit, fit, model, state_before)
    pack, provenance = helper.input_only_pack(c, unit["fold"])
    require(provenance == diagnostic["input_provenance"]
            and diagnostic["failed_original_batch"]["start"] == 6
            and diagnostic["failed_original_batch"]["size"] == 2, "ORIGINAL_FAILING_INPUT_CHANGED")
    arguments = inputs(pack, slice(6, 8), args.device)
    report.update(unit=unit, approved_certificate_sha256=approval["sha256"],
                  original_diagnostic_sha256=c.sha(args.diagnostic), original_source_seal_sha256=c.sha(args.source_seal),
                  selected_checkpoint_sha256=c.sha(selected_path), selected_model_state_sha256=state_before,
                  input_provenance=provenance, fixed_batch_start=6, fixed_batch_size=2,
                  inference_compatibility_identity=identity)
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(args.device).clone() if torch.device(args.device).type == "cuda" else None
    capture = helper.Capture(64 * 1024 * 1024)
    events, stack = [], []
    before = compat.counters(model)
    try:
        with torch.no_grad(), helper.module_observers(model, events, capture, stack), helper.opaque_observers(model, events):
            result = model(**arguments)
        report["guarded_full_forward"] = {"status": "RETURNED", "outputs_finite": helper.finite(result)}
    except Exception as error:
        report["guarded_full_forward"] = {"status": "FAILED", "error_type": type(error).__name__, "error": str(error)}
    report["full_forward_fallback_counters"] = compat.counter_delta(before, compat.counters(model))
    report["ordered_module_and_opaque_events"] = events
    report["first_nonfinite_module_input"] = next(
        (item for item in events if item["kind"] == "module_input"
         and any(not tensor["all_finite"] for tensor in item["tensors"])), None)
    report["first_nonfinite_module_output"] = next(
        (item for item in events if item.get("first_observed_nonfinite_module_output")), None)
    report["first_nonfinite_opaque_output"] = next(
        (item for item in events if item["kind"] == "opaque_operator_output" and not item["outputs_all_finite"]), None)

    class GuardAwareTrace(helper.OperatorTrace):
        """Allow exactly the native exception already handled by approved LN."""

        def __init__(self, captured, module_stack):
            super().__init__(captured, module_stack)
            self.approved_native_ln_exceptions = []
            self.approved_guard_predicate_propagations = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            self.calls += 1
            floats = [tensor for _, tensor in helper.tensors(output)
                      if tensor.is_floating_point() or tensor.is_complex()]
            if not floats or helper.finite(floats):
                return output
            observed = dict(operator=str(func), module_stack=list(self.stack), operation_index=self.calls,
                            inputs=helper.stats((args, kwargs or {})), outputs=helper.stats(output),
                            inputs_all_finite=helper.finite((args, kwargs or {})))
            current_module = self.stack[-1] if self.stack else None
            if (str(func) == "aten.native_layer_norm.default" and current_module in compat.MODULE_NAMES
                    and args[0].dtype == torch.float32 and observed["inputs_all_finite"]):
                # Return the exact native result to the existing approved guard.
                # No threshold, precision change or replacement is added here.
                self.approved_native_ln_exceptions.append(observed)
                return output
            if (str(func) == "aten.abs.default" and current_module in compat.MODULE_NAMES
                    and any(event["module_stack"][-1] == current_module
                            for event in self.approved_native_ln_exceptions)
                    and not observed["inputs_all_finite"]):
                # torch.isfinite(native_output) internally evaluates abs on
                # that known nonfinite native result before returning a bool.
                # This is the existing guard's predicate, not a repaired output.
                self.approved_guard_predicate_propagations.append(observed)
                return output
            self.first = observed
            self.capture.add("first_unguarded_aten_inputs", (args, kwargs or {}))
            self.capture.add("first_unguarded_aten_outputs", output)
            raise helper.FirstNonfinite(str(func))

    trace_events, stack = [], []
    trace = GuardAwareTrace(capture, stack)
    before_trace = compat.counters(model)
    try:
        with torch.no_grad(), helper.module_observers(model, trace_events, capture, stack), trace:
            model(**arguments)
        report["aten_trace_status"] = "RETURNED"
    except helper.FirstNonfinite:
        report["aten_trace_status"] = "FIRST_UNGUARDED_NONFINITE_OBSERVED"
    except Exception as error:
        report["aten_trace_status"] = "GUARD_OR_OPERATOR_REJECTED"
        report["aten_trace_error"] = {"error_type": type(error).__name__, "error": str(error)}
    report["approved_native_ln_nonfinite_events"] = trace.approved_native_ln_exceptions
    report["approved_guard_isfinite_predicate_propagations"] = trace.approved_guard_predicate_propagations
    report["first_unguarded_nonfinite_aten"] = trace.first
    report["aten_trace_fallback_counters"] = compat.counter_delta(before_trace, compat.counters(model))
    report["operator_scope_limit"] = "CUDA extension internals are opaque; first observed ATen operation and fused boundaries are separate evidence"
    require(state_hash(model.state_dict()) == state_before and c.sha(selected_path) == fit["selected_checkpoint_sha256"],
            "DIAGNOSTIC_CHANGED_STATE_OR_CHECKPOINT")
    require(torch.equal(torch.get_rng_state(), cpu_rng), "DIAGNOSTIC_CHANGED_CPU_RNG")
    if cuda_rng is not None:
        require(torch.equal(torch.cuda.get_rng_state(args.device), cuda_rng), "DIAGNOSTIC_CHANGED_CUDA_RNG")
    snapshot = directory / "private_guarded_failure_tensors.pt"
    torch.save(capture.data, snapshot)
    report.update(status="GUARDED_FAILURE_DIAGNOSED" if report["guarded_full_forward"]["status"] == "FAILED"
                  else "GUARDED_FAILURE_NOT_REPRODUCED", model_state_unchanged=True,
                  checkpoint_file_unchanged=True, rng_unchanged=True, captured_bytes=capture.used,
                  private_capture_sha256=c.sha(snapshot), capture_omissions=capture.omitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--source-seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(status="STARTED", started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment={"torch": str(torch.__version__), "cuda": torch.version.cuda, "device": args.device},
                  backward_calls=0, optimizer_updates=0, model_updates=0, target_labels_read=False,
                  target_future_masks_read=False, target_errors_computed=False, official_predictions_written=False,
                  approved_operator_scope_widened=False)
    try:
        run(args, report)
    except Exception as error:
        report.update(status="DIAGNOSTIC_FAILED", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        report["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if report.get("output_directory_created"):
            (args.output / "guarded_diagnostic_receipt.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: report.get(key) for key in ("status", "error", "backward_calls", "optimizer_updates")}), flush=True)


if __name__ == "__main__":
    main()
