"""Read-only-run, clone-only forensic replay for the stopped RUL source unit.

Recorded gradient intents may be physically materialized into a new in-memory
model. No new gradients are computed, no new logical updates are made, and no
fit/checkpoint/journal/failure-counter file is written. Forward diagnostics use
source-train inputs only. FP64 is a diagnostic same-equation reference.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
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
from scripts.mamba_flow_fair_confirmation.journal import state_summary
from scripts.signal_only_4lodo_epo.train import rng_state, restore_rng, state_hash


def require(value, message):
    if not value:
        raise ValueError(message)


def statistics(value):
    value = torch.as_tensor(value).detach()
    finite = torch.isfinite(value)
    clean = value[finite].double()
    result = {"shape": list(value.shape), "dtype": str(value.dtype), "elements": value.numel(),
              "finite": int(finite.sum()), "nan": int(torch.isnan(value).sum()),
              "positive_inf": int(torch.isposinf(value).sum()), "negative_inf": int(torch.isneginf(value).sum())}
    if clean.numel():
        # FP64 summary arithmetic avoids falsely attributing an overflowing
        # diagnostic sum-of-squares to the original forward operation.
        maximum = clean.abs().max()
        result.update(minimum=float(clean.min()), maximum=float(clean.max()),
                      finite_absmax=float(maximum),
                      scaled_FP64_rms=float(maximum * (clean / maximum.clamp_min(1e-300)).square().mean().sqrt()))
    return result


def loss_terms(output, supervision, denominators, dtype):
    parts = {}
    loss = torch.zeros((), dtype=dtype, device=output["queries"].device)
    for name, output_name in (("query", "queries"), ("anchor", "anchor")):
        difference = output[output_name].to(dtype) - supervision[name + "_target"].to(dtype)
        masked = torch.where(supervision[name + "_mask"], difference, 0.0)
        squared = masked.square()
        total = squared.sum()
        loss = loss + total / max(denominators[name], 1)
        parts[name] = {"legal_prediction": statistics(output[output_name][supervision[name + "_mask"]]),
                       "masked_difference": statistics(masked), "squared_terms": statistics(squared),
                       "sum": statistics(total), "denominator": denominators[name]}
    return {"loss": statistics(loss), "components": parts}, bool(torch.isfinite(loss))


def mamba_reference(module, values, dtype, trace=None):
    def observe(name, value):
        if trace is not None:
            trace[name] = statistics(value)

    projected = F.linear(values.to(dtype), module.in_proj.weight.to(dtype))
    observe("input", values)
    x, gate = projected.split([module.d_inner, module.d_inner], dim=-1)
    observe("in_projection", projected)
    x = F.conv1d(x.transpose(1, 2), module.conv1d.weight.to(dtype), module.conv1d.bias.to(dtype),
                 padding=module.conv1d.padding, groups=module.d_inner)[..., :values.shape[1]].transpose(1, 2)
    observe("depthwise_convolution", x)
    x = F.silu(x)
    observe("silu_content", x)
    # Original FP32 path explicitly casts A_log and D to float. The FP64
    # reference promotes these same recovered values without changing them.
    A = -torch.exp(module.A_log.to(dtype))
    D = module.D.to(dtype)
    observe("A", A)
    parameters = F.linear(x, module.x_proj.weight.to(dtype))
    delta, B, C = parameters.split([module.dt_rank, A.shape[1], A.shape[1]], dim=-1)
    delta = F.softplus(F.linear(delta, module.dt_proj.weight.to(dtype), module.dt_proj.bias.to(dtype)))
    observe("delta", delta)
    observe("B", B)
    observe("C", C)
    transition = torch.exp(official.einsum(delta, A, "b l d, d n -> b l d n"))
    injection = official.einsum(delta, B, x, "b l d, b l n, b l d -> b l d n")
    observe("transition_exp_delta_A", transition)
    observe("state_write_delta_B_x", injection)
    state = torch.zeros((len(values), module.d_inner, A.shape[1]), dtype=dtype, device=values.device)
    output = []
    first_bad = None
    for index in range(values.shape[1]):
        state = transition[:, index] * state + injection[:, index]
        read = official.einsum(state, C[:, index], "b d n, b n -> b d")
        if first_bad is None and (not bool(torch.isfinite(state).all()) or not bool(torch.isfinite(read).all())):
            first_bad = {"record_offset": index, "state": statistics(state), "readout": statistics(read)}
        output.append(read)
    output = torch.stack(output, dim=1) + x * D
    observe("linear_readout_plus_skip", output)
    output = output * F.silu(gate)
    observe("gated_readout", output)
    output = F.linear(output, module.out_proj.weight.to(dtype))
    observe("out_projection", output)
    if trace is not None:
        trace["first_nonfinite_recurrence"] = first_bad
    return output


def double_forward(network, arguments, traces):
    """Same fixed formulas with FP64 allocation/accumulation, no update."""
    raw, mask = arguments["raw"], arguments["point_mask"]
    clean = torch.where(mask[..., None], raw, 0.0)
    features = torch.cat((clean.flatten(2), mask.flatten(2).to(raw.dtype)), dim=-1).double()
    base = network.base
    # Upstream VarEncoder allocates its destination with the default FP32
    # dtype. Explicit stacking is necessary for a genuinely FP64 reference.
    embedded = torch.stack([layer(features[:, :, index:index + 1])
                            for index, layer in enumerate(base.emb_enc.layers)], dim=2)
    traces["variable_embedding"] = statistics(embedded)
    value = base.se_attention(embedded.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).sum(dim=-2)
    traces["feature_sum"] = statistics(value)
    traces["base.mamba_enc"] = {}
    value = mamba_reference(base.mamba_enc, value, torch.float64, traces["base.mamba_enc"])
    context = value[:, -1:]
    for index, decoder in enumerate(base.dec):
        trace = traces.setdefault("base.dec." + str(index) + ".mamba_dec", {})
        decoded = mamba_reference(decoder.mamba_dec, context, torch.float64, trace)
        decoded = decoder.grn(decoded, context)
    output = base.proj(decoded)[:, 0]
    return {"anchor": output[:, 0], "queries": output[:, 1:]}


def diagnostic_hooks(network, events, captured):
    hooks = []
    exact = {"base.emb_enc", "base.se_attention", "base.mamba_enc", "base.proj"}
    suffixes = (".in_proj", ".conv1d", ".x_proj", ".dt_proj", ".out_proj",
                ".mamba_dec", ".grn", ".grn.body", ".grn.norm")
    for name, module in network.named_modules():
        if name not in exact and not (name.startswith("base.") and name.endswith(suffixes)):
            continue

        def before(module, args, name=name):
            value = args[0]
            if name == "base.mamba_enc" or name.endswith(".mamba_dec"):
                captured[name] = value.detach().clone()
            if isinstance(module, nn.LayerNorm):
                events.append({"module": name, "point": "input", "values": statistics(value),
                               "variance_FP32": statistics(value.float().var(-1, unbiased=False)),
                               "variance_FP64": statistics(value.double().var(-1, unbiased=False))})

        def after(module, args, output, name=name):
            if torch.is_tensor(output):
                events.append({"module": name, "point": "output", "values": statistics(output)})

        hooks.append(module.register_forward_pre_hook(before))
        hooks.append(module.register_forward_hook(after))
    return hooks


def inspect_forward(network, pack, arrays, batch, config, device, training, double, saved_rng, maximum):
    network.train(training)
    restore_rng(saved_rng)
    before = state_hash(network.state_dict())
    rows = []
    microbatch = int(config["microbatch"])
    denominators = engine.batch_denominators(arrays, batch)
    for number, begin in enumerate(range(0, len(batch), microbatch), 1):
        if maximum and number > maximum:
            break
        index = batch[begin:begin + microbatch]
        arguments = io.inputs(pack, index, device)
        require(set(arguments) == {"raw", "point_mask"}, "FORENSIC_DEPLOYMENT_BOUNDARY_CHANGED")
        supervision = engine.source_supervision(arrays, index, device)
        events, captured = [], {}
        traces = {}
        row = {"microbatch": number, "source_rows": len(index),
               "source_indices_sha256": hashlib.sha256(np.ascontiguousarray(index).tobytes()).hexdigest(),
               "source_domains": sorted(set(str(pack["domains"][i]) for i in index)),
               "raw_allowed": statistics(arguments["raw"][arguments["point_mask"]]),
               "query_target_legal": statistics(supervision["query_target"][supervision["query_mask"]]),
               "anchor_target_legal": statistics(supervision["anchor_target"][supervision["anchor_mask"]])}
        rows.append(row)
        hooks = diagnostic_hooks(network, events, captured)
        try:
            with torch.no_grad():
                if double:
                    output = double_forward(network, arguments, traces)
                elif training:
                    # Match the registered train forward's autograd dispatch,
                    # then discard its graph without computing a derivative.
                    with torch.enable_grad():
                        linked = network(**arguments)
                    output = {key: value.detach() for key, value in linked.items()}
                    del linked
                else:
                    output = network(**arguments)
                objective32, finite32 = loss_terms(output, supervision, denominators, torch.float32)
                objective64, finite64 = loss_terms(output, supervision, denominators, torch.float64)
                if not finite32 or not finite64:
                    modules = dict(network.named_modules())
                    for name, values in captured.items():
                        trace = {}
                        mamba_reference(modules[name], values, torch.float64 if double else torch.float32, trace)
                        traces[name] = trace
                first = next((event for event in events if event["values"]["finite"] != event["values"]["elements"]), None)
                row.update(output_queries=statistics(output["queries"]), output_anchor=statistics(output["anchor"]),
                           FP32_masked_MSE=objective32, FP64_masked_MSE=objective64,
                           first_nonfinite_hook=first, ordered_hooks=events, mamba_traces=traces)
        except Exception as error:
            row.update(forward_exception_type=type(error).__name__, forward_exception_message=str(error),
                       ordered_hooks=events, mamba_traces=traces)
            break
        finally:
            for hook in hooks:
                hook.remove()
        if not (finite64 if double else finite32):
            break
    require(state_hash(network.state_dict()) == before, "FORENSIC_FORWARD_CHANGED_MODEL_STATE")
    require(all(parameter.grad is None for parameter in network.parameters()), "FORENSIC_UNEXPECTED_NEW_GRADIENT")
    return {"training_mode": training, "arithmetic": "FP64_same_equation_reference" if double else "locked_FP32",
            "diagnostic_source_forward_rows": sum(row["source_rows"] for row in rows),
            "full_effective_batch_denominators": denominators, "rows": rows,
            "state_unchanged": True, "FP32_train_forward_keeps_original_autograd_dispatch": training and not double,
            "backward_calls": 0, "new_gradients_computed": 0, "new_logical_updates": 0}


def run(args, report):
    unit = next(unit for unit in c.units() if unit["name"] == args.name)
    require(unit["arm"] == "RUL-Mamba-VIQ", "RUL_SOURCE_UNIT_REQUIRED")
    c.verify_lock(unit["arm"])
    root = c.PRIVATE / "fits" / unit["name"]
    require(not args.output.resolve().is_relative_to(root.resolve()), "FORENSIC_OUTPUT_MUST_BE_OUTSIDE_REAL_FIT")
    protected = [root / "last.pt", root / "selected.pt", root / "history.json", c.arm_lock_path(unit["arm"])]
    protected += sorted((root / "journal").glob("attempt_*.pt"))
    protected += sorted((root / "steps").glob("attempt_*.json"))
    hashes = {str(path): c.sha(path) for path in protected if path.is_file()}
    report["unit"] = unit
    checkpoint = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
    require(checkpoint["unit"] == unit and checkpoint["lock_sha256"] == c.sha(c.arm_lock_path(unit["arm"])),
            "FORENSIC_CHECKPOINT_IDENTITY_CHANGED")
    config = checkpoint["configuration"]
    require(config["precision"] == "FP32", "FORENSICS_EXPECTS_THE_LOCKED_FP32_UNIT")
    device = torch.device(args.device)
    network = official.build(seed=0).to(device)
    network.arm = unit["arm"]
    network.load_state_dict(checkpoint["model"], strict=True)
    optimizer = official.build_optimizer(network.parameters())
    optimizer.pcsa_requires_closure = True
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    scaler.load_state_dict(checkpoint["scaler"])
    restore_rng(checkpoint["rng"])
    state = copy.deepcopy(checkpoint["state"])
    report["checkpoint_state"] = {key: state[key] for key in ("epoch", "cursor", "update", "attempt", "phase")}
    report["optimizer_groups_restored"] = [{key: value for key, value in group.items() if key != "params"}
                                            for group in optimizer.param_groups]
    report["physical_recorded_gradient_replays"] = []
    for path in sorted((root / "journal").glob("attempt_*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if int(payload["next_state"]["attempt"]) <= state["attempt"]:
            continue
        require(payload["unit"] == unit and payload["lock_sha256"] == checkpoint["lock_sha256"]
                and payload["previous_attempt"] == state["attempt"], "FORENSIC_JOURNAL_CHAIN_CHANGED")
        step_path = root / "steps" / (path.stem + ".json")
        commit = c.read(step_path)
        require(commit["gradient_intent_sha256"] == c.sha(path), "FORENSIC_INTENT_HASH_CHANGED")
        gradient_values = [packed["value"] if packed["kind"] == "dense" else packed["values"]
                           for _, packed in payload["gradients"] if packed is not None]
        gradient_finite = all(bool(torch.isfinite(value).all()) for value in gradient_values)
        gradient_summary = {
            "tensors": len(gradient_values),
            "all_finite": gradient_finite,
            "norm_FP64": sum(float(value.double().square().sum()) for value in gradient_values) ** 0.5 if gradient_finite else None,
            "absolute_maximum": max((float(value.abs().max()) for value in gradient_values if value.numel()), default=0.0)
                                if gradient_finite else None,
        }
        state = engine.materialize_intent(network, optimizer, scaler, payload)
        summary = state_summary(network, optimizer)
        exact = summary == commit["post_state_summary"] and scaler.state_dict() == commit["scaler_after"]
        report["physical_recorded_gradient_replays"].append(
            {"attempt": state["attempt"], "finite_recorded_gradient": payload["finite"],
             "recorded_gradient_summary": gradient_summary,
             "post_state_summary_matches": exact, "post_state_summary": summary,
             "new_model_forwards": 0, "new_gradients": 0, "new_logical_updates": 0})
        require(exact, "FORENSIC_PHYSICAL_REPLAY_BIT_SUMMARY_MISMATCH_USE_ORIGINAL_COMPUTE_ENVIRONMENT")
    report["recovered_state"] = {key: state[key] for key in ("epoch", "cursor", "update", "attempt", "phase")}
    require(state["attempt"] == args.expected_attempt and state["cursor"] == args.expected_cursor
            and state["phase"] == "TRAIN", "FORENSIC_EXPECTED_NEXT_BATCH_STATE_CHANGED")
    report["recovered_parameters"] = {name: statistics(value) for name, value in network.named_parameters()
                                       if name.endswith("A_log") or not bool(torch.isfinite(value).all())}
    report["all_recovered_parameters_finite"] = all(bool(torch.isfinite(value).all()) for value in network.parameters())
    report["optimizer_state_tensors"] = {key: {"nonfinite_tensors": sum(
        not bool(torch.isfinite(values[key]).all()) for values in optimizer.state.values()
        if key in values and torch.is_tensor(values[key])),
        "tensor_count": sum(key in values and torch.is_tensor(values[key]) for values in optimizer.state.values())}
        for key in ("exp_avg", "exp_avg_sq", "slow_buffer")}
    report["optimizer_exp_avg_sq_minimum"] = (min(
        (float(values["exp_avg_sq"].min()) for values in optimizer.state.values() if "exp_avg_sq" in values), default=None)
        if report["optimizer_state_tensors"]["exp_avg_sq"]["nonfinite_tensors"] == 0 else None)
    for parameter in network.parameters():
        parameter.grad = None
    saved_rng = rng_state()
    pack = c.load_data(unit["fold"], "train", include_reference=False,
                       include_capacity_state=False, include_aux_life=False)
    arrays = engine.source_arrays(pack, unit["arm"])
    report["source_supervision"] = {
        "legal_query_targets": statistics(arrays["query_target"][arrays["query_mask"]]),
        "legal_anchor_targets": statistics(arrays["anchor_target"][arrays["anchor_mask"]]),
        "masked_query_targets_zero": bool((arrays["query_target"][~arrays["query_mask"]] == 0).all()),
        "masked_anchor_targets_zero": bool((arrays["anchor_target"][~arrays["anchor_mask"]] == 0).all()),
        "query_mask_matches_locked_loss_support": bool(np.array_equal(arrays["query_mask"], pack["loss_mask"][:, c.QUERY - 1])),
        "anchor_mask_matches_capacity_observation": bool(np.array_equal(arrays["anchor_mask"], pack["anchor_capacity_state"] == 1))}
    order = np.random.default_rng(np.random.SeedSequence(
        [int(unit["seed"]), int(state["epoch"]), 20261108])).permutation(len(pack["raw"]))
    batch = order[state["cursor"]:state["cursor"] + int(config["effective_batch"])]
    require(len(batch) == int(config["effective_batch"]), "FORENSIC_EXPECTED_FULL_NEXT_BATCH")
    report["next_batch"] = {"epoch": state["epoch"], "cursor": state["cursor"], "rows": len(batch),
                             "indices_sha256": hashlib.sha256(np.ascontiguousarray(batch).tobytes()).hexdigest()}
    report["forward_diagnostics"] = {}
    for training in (True, False):
        key = "FP32_train" if training else "FP32_eval"
        report["forward_diagnostics"][key] = inspect_forward(network, pack, arrays, batch, config, device,
                                                             training, False, saved_rng, args.max_microbatches)
    reference = copy.deepcopy(network).double()
    for training in (True, False):
        key = "FP64_train_reference" if training else "FP64_eval_reference"
        report["forward_diagnostics"][key] = inspect_forward(reference, pack, arrays, batch, config, device,
                                                             training, True, saved_rng, args.max_microbatches)
    report["protected_run_files_unchanged"] = all(path.is_file() and c.sha(path) == digest
                                                  for name, digest in hashes.items() for path in [Path(name)])
    require(report["protected_run_files_unchanged"], "REAL_FIT_FILES_CHANGED_DURING_FORENSICS")
    report["status"] = "FORENSIC_DIAGNOSTICS_COMPLETE"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="RUL_Mamba_VIQ__outer_Tongji__seed_31415")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-attempt", type=int, default=311)
    parser.add_argument("--expected-cursor", type=int, default=48)
    parser.add_argument("--max-microbatches", type=int, default=0,
                        help="0 checks the single next effective batch until the first nonfinite loss per mode")
    args = parser.parse_args()
    require(args.output.suffix == ".json" and args.output.resolve().is_relative_to((c.PRIVATE / "forensics").resolve()),
            "FORENSIC_JSON_OUTPUT_REQUIRED_UNDER_PRIVATE_FORENSICS_DIRECTORY")
    require(not args.output.exists(), "KEEP_PRIOR_FORENSIC_ATTEMPTS_USE_NEW_OUTPUT_NAME")
    if torch.device(args.device).type == "cuda":
        require(torch.cuda.device_count() == 1 and torch.device(args.device).index in (None, 0),
                "EXPOSE_EXACTLY_ONE_AUTHORIZED_GPU_WITH_CUDA_VISIBLE_DEVICES_FOR_EXACT_RNG_REPLAY")
    else:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                "CPU_FORENSICS_MUST_SET_CUDA_VISIBLE_DEVICES_EMPTY_TO_AVOID_TOUCHING_OTHER_GPUS")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"status": "STARTED", "new_logical_optimizer_updates": 0, "new_gradients_computed": 0,
              "new_training_jobs_started": 0, "target_arrays_or_labels_opened": 0,
              "diagnostic_forward_scope": "fixed next source batch; train/eval and same-equation FP64 reference",
              "hook_scope": "fixed selected modules and LayerNorm inputs; not exhaustive ATen operation tracing",
              "FP64_reference_changes": ["VarEncoder stack explicitly retains FP64 allocation",
                                           "Mamba A,D,scan zero-state and arithmetic promoted to FP64"],
              "diagnostics_choose_no_checkpoint_or_hyperparameter": True,
              "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda}
    started = time.perf_counter()
    try:
        run(args, report)
    except BaseException as error:
        report.update(status="FAILED_RETAINED_FORENSIC", error_type=type(error).__name__, message=str(error))
        raise
    finally:
        report["seconds"] = time.perf_counter() - started
        # Parent selects a private forensic output, never a formal fit path.
        require(args.output.resolve().is_relative_to(c.PRIVATE.resolve()), "PRIVATE_FORENSIC_OUTPUT_REQUIRED")
        c.write(args.output, report)
    print("RUL_ZERO_NEW_UPDATE_FORENSIC", report["status"], flush=True)


if __name__ == "__main__":
    main()
