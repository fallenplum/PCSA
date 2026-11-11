"""Finite, zero-update GPU acceptance of approved Samba inference LayerNorm.

Uses the exact previously failing input batch and three earlier finite batches.
Only the four input-side NPZ members in diagnose_samba_nonfinite are accessed.
No official prediction, target label, future support or error metric is written.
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

import numpy as np
import torch
from torch.nn import functional as F


def require(condition, message):
    if not condition:
        raise ValueError(message)


def diagnostic_helpers():
    path = Path(__file__).with_name("diagnose_samba_nonfinite.py")
    spec = importlib.util.spec_from_file_location("_samba_original_input_diagnostic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args, report):
    from scripts.viq10lodo_baseline_repair import common as c
    from scripts.viq10lodo_baseline_repair import samba_inference_numerical_compat as compatibility
    from scripts.viq10lodo.io import inputs
    from scripts.signal_only_4lodo_epo.train import state_hash

    require(torch.device(args.device).type == "cuda" and torch.cuda.is_available(), "CUDA_ACCEPTANCE_REQUIRED")
    directory = args.output.resolve()
    require(directory.is_relative_to(c.PRIVATE.resolve()) and not directory.exists(),
            "FRESH_PRIVATE_ACCEPTANCE_DIRECTORY_REQUIRED")
    directory.mkdir(parents=True)
    report["output_directory_created"] = True
    helper = diagnostic_helpers()
    unit = next(unit for unit in c.units() if unit["name"] == "SambaMixer_VIQ__outer_SNL__seed_1234")
    lock = c.verify_lock(unit["arm"])
    approval = compatibility.load_approval()
    certificate = approval["certificate"]
    require(c.sha(args.diagnostic) in certificate["diagnostic_evidence_sha256"], "ORIGINAL_DIAGNOSTIC_SHA_NOT_APPROVED")
    diagnostic = c.read(args.diagnostic)
    require(diagnostic["status"] == "NONFINITE_REPRODUCED_DIAGNOSIS_ONLY"
            and diagnostic["unit"] == unit and diagnostic["optimizer_steps"] == diagnostic["backward_calls"] == 0
            and diagnostic["target_labels_read"] is False and diagnostic["target_future_masks_read"] is False,
            "ORIGINAL_INPUT_DIAGNOSTIC_BOUNDARY_CHANGED")
    require(c.sha(args.source_seal) == certificate["original_source_seal_sha256"]
            == diagnostic["source_seal_sha256"], "ORIGINAL_COMPLETE_SOURCE_SEAL_CHANGED")
    seal = c.read(args.source_seal)
    require(set(seal["units"]) == {item["name"] for item in c.units()} and len(seal["units"]) == 210,
            "ORIGINAL_ALL_210_SOURCE_UNITS_REQUIRED")
    fit_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    fit = c.read(fit_path)
    require(fit["status"] == "COMPLETE" and fit["unit"] == unit
            and fit["configuration"] == lock["configuration"]
            and fit["configuration"]["microbatch"] == 2
            and c.sha(fit_path) == diagnostic["fit_receipt_sha256"], "ORIGINAL_SELECTED_FIT_IDENTITY_CHANGED")
    require(seal["units"][unit["name"]]["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
            == diagnostic["selected_checkpoint_sha256"], "ORIGINAL_SELECTED_SOURCE_SEAL_IDENTITY_CHANGED")
    selected_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    require(c.sha(selected_path) == fit["selected_checkpoint_sha256"], "SELECTED_CHECKPOINT_SHA_CHANGED")
    selected = torch.load(selected_path, map_location="cpu", weights_only=False)
    require(selected["unit"] == unit and selected["configuration"] == fit["configuration"]
            and selected["initial_state_sha256"] == fit["initial_state_sha256"]
            and selected["lock_sha256"] == fit["lock_sha256"]
            and selected["state"]["epoch"] == fit["selected_epoch"]
            and selected["state"]["update"] == fit["selected_update"], "SELECTED_PAYLOAD_CHANGED")
    official = importlib.import_module("scripts.viq10lodo_baseline_repair.official_models")
    network = official.build(unit["arm"], backend=fit["configuration"]["operator_backend"])
    network.arm = unit["arm"]
    network.load_state_dict(selected["model"], strict=True)
    del selected
    before = state_hash(network.state_dict())
    require(before == diagnostic["selected_model_state_sha256"], "SELECTED_MODEL_STATE_CHANGED")
    network.to(args.device).eval()
    parameter_ids = [(name, id(parameter)) for name, parameter in network.named_parameters()]
    buffer_ids = [(name, id(buffer)) for name, buffer in network.named_buffers()]
    pack, provenance = helper.input_only_pack(c, unit["fold"])
    require(provenance == diagnostic["input_provenance"], "ORIGINAL_ALLOWED_INPUT_IDENTITIES_CHANGED")
    failed = diagnostic["failed_original_batch"]
    require(failed["start"] == 6 and failed["size"] == 2, "REGISTERED_FAILED_BATCH_CHANGED")
    require(c.sha(args.captured_tensors) == diagnostic["private_capture_sha256"], "ORIGINAL_INTERMEDIATE_CAPTURE_CHANGED")
    original_capture = torch.load(args.captured_tensors, map_location="cpu", weights_only=False)
    saved_inputs = original_capture["first_module_inputs"]
    require(set(saved_inputs) == {"/0"}, "ORIGINAL_FAILED_LAYER_INPUT_GEOMETRY_CHANGED")
    original_layer_input = saved_inputs["/0"]
    layer_name = diagnostic["first_observed_nonfinite_module"]["module"]
    require(layer_name == "backbone.layers.6.token_mixer.norm", "ORIGINAL_FIRST_NONFINITE_LAYER_CHANGED")
    rng_cpu = torch.get_rng_state().clone()
    rng_cuda = torch.cuda.get_rng_state(args.device).clone()
    ordinary_outputs = []
    with torch.no_grad():
        for start in (0, 2, 4):
            arguments = inputs(pack, slice(start, start + 2), args.device)
            result = network(**arguments)
            require(helper.finite(result), "ORIGINAL_FINITE_BATCH_NO_LONGER_FINITE")
            ordinary_outputs.append({key: result[key].detach().cpu().clone() for key in ("queries", "anchor")})
    identity = compatibility.install_for_evaluation(unit, fit, network, before)
    count_before = compatibility.counters(network)
    with torch.no_grad():
        for start, expected in zip((0, 2, 4), ordinary_outputs):
            result = network(**inputs(pack, slice(start, start + 2), args.device))
            require(all(torch.equal(result[key].cpu(), expected[key]) for key in expected),
                    "ORDINARY_FINITE_BATCH_OUTPUT_CHANGED")
    ordinary_counts = compatibility.counter_delta(count_before, compatibility.counters(network))
    require(ordinary_counts["fallback_calls"] == 0, "ORDINARY_FINITE_BATCH_UNEXPECTED_FALLBACK")
    observed = {}
    def exact_layer_hook(module, arguments, output):
        value = arguments[0]
        require(torch.equal(value.detach().cpu(), original_layer_input), "FAILED_LAYER_INPUT_CHANGED")
        with torch.no_grad():
            reference = F.layer_norm(value.double(), module.normalized_shape,
                                     module.weight.double(), module.bias.double(), module.eps).to(value.dtype)
            require(torch.equal(output, reference), "LOCAL_GUARDED_LAYER_DIFFERS_FROM_SAME_INPUT_FP64_REFERENCE")
        observed.update(input_bitwise_equal_to_original_capture=True, fp64_reference_bitwise_equal=True,
                        inputs=helper.stats(arguments), outputs=helper.stats(output))
    handle = network.get_submodule(layer_name).register_forward_hook(exact_layer_hook)
    count_before_failed = compatibility.counters(network)
    try:
        with torch.no_grad():
            result = network(**inputs(pack, slice(6, 8), args.device))
            encoded = ((result["queries"].float() - 0.8) / 0.2,
                       (result["anchor"].float() - 0.8) / 0.2)
            require(helper.finite(result) and helper.finite(encoded), "GUARDED_ORIGINAL_FAILED_BATCH_NONFINITE")
            require(result["queries"].shape == (2, 128) and result["anchor"].shape == (2,),
                    "GUARDED_OUTPUT_GEOMETRY_CHANGED")
    finally:
        handle.remove()
    require(bool(observed), "REGISTERED_LAYER_HOOK_NOT_REACHED")
    failed_counts = compatibility.counter_delta(count_before_failed, compatibility.counters(network))
    require(failed_counts["modules"][layer_name] > 0, "REGISTERED_FAILED_LAYER_DID_NOT_TRIGGER_GUARD")
    require(state_hash(network.state_dict()) == before
            and [(name, id(value)) for name, value in network.named_parameters()] == parameter_ids
            and [(name, id(value)) for name, value in network.named_buffers()] == buffer_ids,
            "ACCEPTANCE_CHANGED_MODEL_STATE_OR_OBJECTS")
    require(torch.equal(torch.get_rng_state(), rng_cpu)
            and torch.equal(torch.cuda.get_rng_state(args.device), rng_cuda), "ACCEPTANCE_CHANGED_RNG")
    require(c.sha(selected_path) == fit["selected_checkpoint_sha256"], "ACCEPTANCE_CHANGED_CHECKPOINT_FILE")
    report.update(status="PASS", unit=unit, selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                  selected_model_state_sha256=before, fit_receipt_sha256=c.sha(fit_path),
                  approved_certificate_sha256=approval["sha256"], original_source_seal_sha256=c.sha(args.source_seal),
                  diagnostic_sha256=c.sha(args.diagnostic), captured_tensors_sha256=c.sha(args.captured_tensors),
                  input_provenance=provenance, ordinary_batch_starts=[0, 2, 4], ordinary_outputs_bitwise_equal=True,
                  ordinary_fallback_counters=ordinary_counts, original_failed_batch_start=6, original_failed_batch_size=2,
                  guarded_failed_batch_outputs_finite=True, failed_batch_fallback_counters=failed_counts,
                  registered_layer=layer_name, exact_layer_comparison=observed,
                  model_state_unchanged=True, parameter_objects_unchanged=True, buffer_objects_unchanged=True,
                  rng_unchanged=True, selected_file_unchanged=True,
                  source_restore_this_probe=False,
                  source_restore_scope="prior selected source certified; new evaluator separately repeats all210 full source restores",
                  samba_inference_numerical_compat=compatibility.receipt_metadata(
                      identity, {"ordinary_three_batches": ordinary_counts, "original_failed_batch": failed_counts}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--captured-tensors", type=Path, required=True)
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
                  optimizer_updates=0, backward_calls=0, new_training_jobs=0, target_labels_read=False,
                  target_future_masks_read=False, target_errors_computed=False, target_sample_filtering=False,
                  official_prediction_outputs_written=False)
    try:
        run(args, report)
    except Exception as error:
        report.update(status="FAILED", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        report["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if report.get("output_directory_created"):
            (args.output / "acceptance_receipt.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: report.get(key) for key in ("status", "error", "optimizer_updates", "backward_calls")}), flush=True)


if __name__ == "__main__":
    main()
