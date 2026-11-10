"""One fixed source-microbatch compatibility backward, with no new update.

The three previously recorded optimizer intents are materialized into an
in-memory clone. After that recovery, the compatibility probe performs exactly
one backward and zero optimizer steps. It does not resume the formal unit.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import common as c
from . import io
from . import rul_train_native as engine
from .official_models import rul_mamba as official
from .layernorm_numerical_compat import install_rul_layernorm_compat, layernorm_compat_stats
from .rul_failure_forensics import require, statistics
from scripts.mamba_flow_fair_confirmation.journal import state_summary
from scripts.signal_only_4lodo_epo.train import rng_state, restore_rng, state_hash


NORM_NAME = "base.dec.0.grn.norm"


def capture_norm(module, retain_gradient):
    values = {}

    def before(module, arguments):
        value = arguments[0]
        values["input_snapshot"] = value.detach().clone()
        if retain_gradient:
            require(value.requires_grad, "COMPAT_NORM_INPUT_HAS_NO_GRADIENT_PATH")
            value.retain_grad()
            values["input_live"] = value

    def after(module, arguments, output):
        values["output_snapshot"] = output.detach().clone()

    return values, [module.register_forward_pre_hook(before), module.register_forward_hook(after)]


def failure_count(name):
    path = c.PUBLIC / "LIVE_PROGRESS.json"
    return c.read(path).get("failures", {}).get(name) if path.exists() else None


def run(args, report):
    forensic = c.read(args.forensic_report)
    require(forensic["status"] == "FORENSIC_DIAGNOSTICS_COMPLETE"
            and forensic["recovered_state"]["attempt"] == 311
            and forensic["recovered_state"]["cursor"] == 48,
            "CERTIFIED_CLONE311_FORENSIC_REPORT_REQUIRED")
    unit = forensic["unit"]
    require(unit in c.units() and unit["arm"] == "RUL-Mamba-VIQ", "REGISTERED_RUL_SOURCE_UNIT_REQUIRED")
    original_probe = forensic["forward_diagnostics"]["FP32_train"]["rows"][0]
    require(original_probe["microbatch"] == 1
            and original_probe["first_nonfinite_hook"]["module"] == NORM_NAME,
            "EXPECTED_FIRST_FAILED_MICROBATCH_AND_LAYER_NORM")
    c.verify_lock(unit["arm"])
    root = c.PRIVATE / "fits" / unit["name"]
    protected = [root / "last.pt", root / "selected.pt", root / "history.json", c.arm_lock_path(unit["arm"])]
    protected += sorted((root / "journal").glob("attempt_*.pt"))
    protected += sorted((root / "steps").glob("attempt_*.json"))
    incidents = sorted((root / "incidents").glob("*.json"))
    protected += incidents
    hashes = {path: c.sha(path) for path in protected if path.is_file()}
    count_before = failure_count(unit["name"])
    report.update(unit=unit, forensic_receipt_sha256=c.sha(args.forensic_report),
                  formal_failure_counter_before=count_before,
                  original_nonfinite_incidents=sum("NATIVE_NONFINITE_BATCH_LOSS" in c.read(path).get("message", "")
                                                   for path in incidents))
    checkpoint = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
    require(checkpoint["unit"] == unit and checkpoint["lock_sha256"] == c.sha(c.arm_lock_path(unit["arm"])),
            "CLONE_CHECKPOINT_IDENTITY_CHANGED")
    config = checkpoint["configuration"]
    require(config["precision"] == "FP32", "THIS_PROBE_REQUIRES_LOCKED_FP32")
    network = official.build(seed=0).to(args.device)
    network.arm = unit["arm"]
    network.load_state_dict(checkpoint["model"], strict=True)
    optimizer = official.build_optimizer(network.parameters())
    optimizer.pcsa_requires_closure = True
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    scaler.load_state_dict(checkpoint["scaler"])
    restore_rng(checkpoint["rng"])
    state = copy.deepcopy(checkpoint["state"])
    replays = []
    report["physical_recorded_replays"] = replays
    for path in sorted((root / "journal").glob("attempt_*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["next_state"]["attempt"] <= state["attempt"]:
            continue
        require(payload["unit"] == unit and payload["lock_sha256"] == checkpoint["lock_sha256"]
                and payload["previous_attempt"] == state["attempt"], "CLONE_JOURNAL_CHAIN_CHANGED")
        commit = c.read(root / "steps" / (path.stem + ".json"))
        require(commit["gradient_intent_sha256"] == c.sha(path), "CLONE_INTENT_HASH_CHANGED")
        state = engine.materialize_intent(network, optimizer, scaler, payload)
        exact = state_summary(network, optimizer) == commit["post_state_summary"]
        require(exact and scaler.state_dict() == commit["scaler_after"], "CLONE_REPLAY_POSTSTATE_CHANGED")
        replays.append({"attempt": state["attempt"], "post_state_summary_matches": exact,
                        "physical_recorded_optimizer_step": bool(payload["finite"]),
                        "new_logical_updates": 0, "new_gradients": 0})
    require(state["attempt"] == state["update"] == 311 and state["epoch"] == 12
            and state["cursor"] == 48 and state["phase"] == "TRAIN", "CLONE311_COORDINATES_CHANGED")
    report["recovered_state"] = {key: state[key] for key in ("attempt", "update", "epoch", "cursor", "phase")}
    for parameter in network.parameters():
        parameter.grad = None
    recovered_rng = rng_state()
    recovered_hash = state_hash(network.state_dict())
    recovered_summary = state_summary(network, optimizer)
    pack = c.load_data(unit["fold"], "train", include_reference=False,
                       include_capacity_state=False, include_aux_life=False)
    arrays = engine.source_arrays(pack, unit["arm"])
    order = np.random.default_rng(np.random.SeedSequence(
        [unit["seed"], state["epoch"], 20261108])).permutation(len(pack["raw"]))
    batch = order[state["cursor"]:state["cursor"] + int(config["effective_batch"])]
    index = batch[:int(config["microbatch"])]
    digest = hashlib.sha256(np.ascontiguousarray(index).tobytes()).hexdigest()
    require(digest == original_probe["source_indices_sha256"], "PROBE_SOURCE_MICROBATCH_CHANGED")
    denominators = engine.batch_denominators(arrays, batch)
    require(denominators == forensic["forward_diagnostics"]["FP32_train"]["full_effective_batch_denominators"],
            "PROBE_EFFECTIVE_BATCH_SUPPORT_CHANGED")
    arguments = io.inputs(pack, index, args.device)
    require(set(arguments) == {"raw", "point_mask"}, "PROBE_INPUT_INFORMATION_CHANGED")
    supervision = engine.source_supervision(arrays, index, args.device)
    network.train()
    original_norm = network.get_submodule(NORM_NAME)
    require(type(original_norm) is nn.LayerNorm, "ORIGINAL_EXACT_NATIVE_LAYER_NORM_REQUIRED")
    snapshots, hooks = capture_norm(original_norm, False)
    restore_rng(recovered_rng)
    try:
        # Forward only. Its graph is discarded without a derivative operation.
        original_output = network(**arguments)
        original_bad = not bool(torch.isfinite(original_output["queries"]).all())
        report["original_control"] = {
            "query_statistics": statistics(original_output["queries"]),
            "norm_input": statistics(snapshots["input_snapshot"]),
            "norm_output": statistics(snapshots["output_snapshot"])}
        require(original_bad and bool(torch.isfinite(snapshots["input_snapshot"]).all())
                and not bool(torch.isfinite(snapshots["output_snapshot"]).all()),
                "ORIGINAL_FAILED_FORWARD_DID_NOT_REPRODUCE")
        del original_output
    finally:
        for hook in hooks:
            hook.remove()
    require(all(parameter.grad is None for parameter in network.parameters()), "CONTROL_COMPUTED_UNAUTHORIZED_GRADIENT")
    parameter_ids = {name: id(parameter) for name, parameter in network.named_parameters()}
    installation = install_rul_layernorm_compat(network, module_names=(NORM_NAME,))
    require(parameter_ids == {name: id(parameter) for name, parameter in network.named_parameters()}
            and state_hash(network.state_dict()) == recovered_hash
            and state_summary(network, optimizer) == recovered_summary,
            "COMPAT_INSTALLATION_CHANGED_PARAMETERS_OR_OPTIMIZER_STATE")
    norm = network.get_submodule(NORM_NAME)
    counters_before = layernorm_compat_stats(network)
    captured, hooks = capture_norm(norm, True)
    restore_rng(recovered_rng)
    try:
        output = network(**arguments)
        require(torch.equal(captured["input_snapshot"], snapshots["input_snapshot"]),
                "COMPAT_PATH_CHANGED_PRE_NORMALIZATION_INPUT_OR_RNG")
        require(all(bool(torch.isfinite(output[key]).all()) for key in ("queries", "anchor")),
                "COMPAT_FORWARD_NONFINITE")
        with torch.no_grad():
            reference = F.layer_norm(captured["input_snapshot"].double(), norm.normalized_shape,
                                     norm.weight.double() if norm.weight is not None else None,
                                     norm.bias.double() if norm.bias is not None else None, norm.eps).float()
            require(torch.equal(captured["output_snapshot"], reference), "COMPAT_LOCAL_FP64_REFERENCE_DIFFERENCE")
        loss, sums, counts = engine.native_batch_objective(network, output, supervision, denominators)
        require(bool(torch.isfinite(loss)), "COMPAT_NATIVE_MSE_NONFINITE")
        report["diagnostic_backward_calls"] = 1
        loss.backward()
        gradients = [(name, parameter.grad) for name, parameter in network.named_parameters()]
        bad = [name for name, gradient in gradients if gradient is not None and not bool(torch.isfinite(gradient).all())]
        present = [(name, gradient) for name, gradient in gradients if gradient is not None]
        report["compatibility_probe"] = {
            "source_rows": len(index), "source_indices_sha256": digest,
            "effective_batch_denominators": denominators,
            "microbatch_support_counts": counts,
            "loss_native_masked_MSE": float(loss.detach().cpu()),
            "component_numerators": {name: float(value.detach().cpu()) for name, value in sums.items()},
            "norm_input_matches_original_bitwise": True,
            "norm_output_matches_local_FP64_reference_bitwise": True,
            "norm_input_gradient": statistics(captured["input_live"].grad),
            "parameters_with_gradient_numel": sum(gradient.numel() for _, gradient in present),
            "parameters_without_gradient": [name for name, gradient in gradients if gradient is None],
            "nonfinite_gradient_parameters": bad,
            "all_present_gradients_finite": not bad,
            "raw_gradient_norm_FP64": sum(float(gradient.double().square().sum())
                                            for _, gradient in present) ** 0.5 if not bad else None,
            "gradient_clipping_applied": False,
            "optimizer_steps_on_new_gradient": 0,
            "query_statistics": statistics(output["queries"]),
            "anchor_statistics": statistics(output["anchor"]),
        }
        require(bool(present) and not bad and bool(torch.isfinite(captured["input_live"].grad).all()),
                "COMPAT_BACKWARD_NONFINITE_OR_ABSENT")
    finally:
        for hook in hooks:
            hook.remove()
    counters_after = layernorm_compat_stats(network)
    require(counters_after["fallback_calls"] - counters_before["fallback_calls"] == 1,
            "EXPECTED_EXACTLY_ONE_DIAGNOSTIC_FALLBACK_CALL")
    report.update(installation=installation, compatibility_counters_before=counters_before,
                  compatibility_counters_after=counters_after,
                  model_state_unchanged=state_hash(network.state_dict()) == recovered_hash,
                  optimizer_state_unchanged=state_summary(network, optimizer) == recovered_summary,
                  protected_formal_files_unchanged=all(path.is_file() and c.sha(path) == digest for path, digest in hashes.items()),
                  formal_failure_counter_after=failure_count(unit["name"]))
    require(report["model_state_unchanged"] and report["optimizer_state_unchanged"]
            and report["protected_formal_files_unchanged"]
            and report["formal_failure_counter_after"] == count_before,
            "DIAGNOSTIC_CHANGED_MODEL_OPTIMIZER_OR_FORMAL_FAILURE_STATE")
    report["status"] = "SOURCE_CLONE311_COMPAT_FORWARD_BACKWARD_PASS"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forensic-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    require(args.output.suffix == ".json" and args.output.resolve().is_relative_to((c.PRIVATE / "forensics").resolve()),
            "PRIVATE_FORENSICS_JSON_OUTPUT_REQUIRED")
    require(not args.output.exists(), "KEEP_PRIOR_DIAGNOSTIC_ATTEMPTS_USE_NEW_OUTPUT_NAME")
    require(torch.device(args.device).type == "cuda" and torch.cuda.device_count() == 1
            and torch.device(args.device).index in (None, 0), "EXPOSE_ONE_AUTHORIZED_CUDA_DEVICE_FOR_EXACT_REPLAY")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"status": "STARTED", "new_logical_optimizer_updates": 0,
              "optimizer_steps_on_new_gradients": 0, "diagnostic_backward_calls": 0,
              "formal_training_resumed": False, "target_arrays_or_labels_opened": 0,
              "diagnostic_gradients_discarded": True,
              "precision_scope": NORM_NAME + " finite-input/nonfinite-native-output fallback only",
              "torch": str(torch.__version__), "probe_sha256": c.sha(Path(__file__)),
              "compatibility_module_sha256": c.sha(Path(__file__).with_name("layernorm_numerical_compat.py"))}
    started = time.perf_counter()
    try:
        run(args, report)
    except BaseException as error:
        report.update(status="FAILED_RETAINED_DIAGNOSTIC", error_type=type(error).__name__, message=str(error))
        raise
    finally:
        report["seconds"] = time.perf_counter() - started
        c.write(args.output, report)
    print("SOURCE_COMPATIBILITY_PROBE", report["status"], flush=True)


if __name__ == "__main__":
    main()
