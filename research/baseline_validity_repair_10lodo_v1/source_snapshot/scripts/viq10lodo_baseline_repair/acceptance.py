"""Finite source-only unit/gradient/restore acceptance, outside formal fits.

Default runs CPU synthetic arithmetic only. --arm additionally checks two
fixed source-train batteries and makes at most one disposable optimizer update
for that arm. A durable sentinel prevents repeating an uncertain physical step.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io as bytes_io
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import common as c
from . import io
from . import train_native as training
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import state_hash


DEBUG_ARMS = c.ARMS


class ConstantNative(nn.Module):
    native_output = True
    arm = "CPMLP-VIQ"

    def forward(self, raw, point_mask):
        return {"queries": torch.full((len(raw), 128), 0.9, dtype=torch.float32, device=raw.device),
                "anchor": torch.full((len(raw),), 0.9, dtype=torch.float32, device=raw.device)}


class ToyObjective(nn.Module):
    arm = "CPMLP-VIQ"

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.3))

    def forward(self, features):
        query = self.weight * features[:, :1] + features[:, 1:2]
        query = query + self.weight * torch.linspace(0, 1, 128)[None]
        return {"queries": query, "anchor": self.weight * features[:, 0]}

    def training_auxiliary(self, output, supervision):
        return {}


def synthetic_checks():
    pack = {"raw": np.zeros((2, 100, 2, 150, 3), np.float32),
            "point_mask": np.ones((2, 100, 2, 150), bool),
            "query_records": c.QUERY, "target_encoded": np.full((2, 5000), 0.5, np.float32),
            "score_mask": np.ones((2, 5000), bool),
            "domains": np.array(["SYNTHETIC", "SYNTHETIC"]),
            "ids": np.array(["arithmetic_fixture_0", "arithmetic_fixture_1"])}
    if set(io.inputs(pack, slice(0, 1), "cpu")) != {"raw", "point_mask"}:
        raise ValueError("DEPLOYMENT_INPUT_WHITELIST_CHANGED")
    output = io.predict(ConstantNative(), pack, device="cpu", microbatch=1)
    scores, _ = metrics.score(output["prediction"], pack["target_encoded"],
                              pack["score_mask"], pack["domains"], pack["ids"])
    if scores["full"]["MAE"] > 1e-7 or scores["full"]["MAPE"] > 1e-4:
        raise ValueError("NATIVE_09_SINGLE_BOUNDARY_ORACLE_FAILED")
    wrong, _ = metrics.score(np.full((2, 5000), 0.9), pack["target_encoded"],
                              pack["score_mask"], pack["domains"], pack["ids"])
    if wrong["full"]["MAPE"] < 8.0:
        raise ValueError("OLD_DOUBLE_SCALE_POSITIVE_CONTROL_FAILED")
    torch.manual_seed(20261110)
    features = torch.randn(4, 2)
    arrays = {"query_target": np.random.default_rng(7).normal(size=(4, 128)).astype(np.float32),
              "query_mask": np.zeros((4, 128), bool),
              "anchor_target": np.array([0.8, 0.9, 1.0, 0.7], np.float32),
              "anchor_mask": np.array([True, False, True, True])}
    for index, support in enumerate((128, 3, 0, 51)):
        arrays["query_mask"][index, :support] = True
    full = ToyObjective()
    denominators = training.batch_denominators(arrays, np.arange(4))
    supervision = training.source_supervision(arrays, np.arange(4), "cpu")
    loss, _, _ = training.native_batch_objective(full, full(features), supervision, denominators)
    full_gradient, = torch.autograd.grad(loss, (full.weight,))
    micro = ToyObjective()
    terms = []
    for start, end in ((0, 1), (1, 3), (3, 4)):
        index = np.arange(start, end)
        term, _, _ = training.native_batch_objective(
            micro, micro(features[start:end]), training.source_supervision(arrays, index, "cpu"),
            denominators)
        terms.append(term)
    accumulated = torch.stack(terms).sum()
    micro_gradient, = torch.autograd.grad(accumulated, (micro.weight,))
    torch.testing.assert_close(loss, accumulated, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(full_gradient, micro_gradient, atol=1e-6, rtol=1e-6)
    return {"status": "PASS", "real_model_optimizer_updates": 0,
            "native_09_single_boundary": scores["full"],
            "old_double_scale_positive_control_MAPE": wrong["full"]["MAPE"],
            "deployment_keys": ["raw", "point_mask"],
            "heterogeneous_support_denominators": denominators,
            "full_vs_micro_loss_absolute_difference": float((loss - accumulated).abs()),
            "full_vs_micro_gradient_absolute_difference": float((full_gradient - micro_gradient).abs()),
            "microbatch_equivalence_scope": "deterministic toy objective; excludes stochastic/dropout/BatchNorm differences"}


def source_check(arm, device, synthetic):
    if arm == 'RUL-Mamba-VIQ':
        from . import rul_train_native as engine
    else:
        engine = training
    from .model import initialized_model

    lock = c.verify_lock(arm)
    lock_sha = c.sha(c.arm_lock_path(arm))
    unit = next(unit for unit in c.units()
                if unit["arm"] == arm and unit["fold"] == "HUST" and unit["seed"] == 31415)
    public_path = c.PUBLIC / "acceptance" / (arm + ".json")
    private_path = c.PRIVATE / "debug_acceptance" / (arm + ".json")
    if public_path.exists():
        prior = c.read(public_path)
        if prior["status"] != "PASS" or prior["lock_sha256"] != lock_sha:
            raise ValueError("EXISTING_ACCEPTANCE_IDENTITY_OR_STATUS_CHANGED")
        return prior
    attempt = c.read(private_path) if private_path.exists() else {}
    if attempt.get("optimizer_step_invoked", False):
        raise ValueError("DEBUG_STEP_ALREADY_OR_POSSIBLY_EXECUTED_NO_REPEAT_AUTHORIZED")
    attempt.update(unit=unit, lock_sha256=lock_sha, status="STARTED",
                   attempts=int(attempt.get("attempts", 0)) + 1,
                   optimizer_step_invoked=False, optimizer_updates=0,
                   target_labels_read=False, debug_weights_discarded=True)
    c.write(private_path, attempt)
    began = time.perf_counter()
    try:
        pack = c.load_data("HUST", "train", include_reference=False,
                           include_capacity_state=False, include_aux_life=False)
        if len(pack["raw"]) < 2:
            raise ValueError("TWO_FIXED_SOURCE_TRAIN_BATTERIES_REQUIRED")
        order = sorted(range(len(pack["ids"])), key=lambda index:
                       hashlib.sha256(("pcsa_baseline_repair_debug_v1/" + str(pack["ids"][index])).encode()).hexdigest())[:2]
        index = np.array(order, dtype=np.int64)
        attempt["source_indices_sha256"] = hashlib.sha256(index.tobytes()).hexdigest()
        attempt["source_battery_identity_hashes"] = [hashlib.sha256(str(pack["ids"][i]).encode()).hexdigest()
                                                     for i in index]
        c.write(private_path, attempt)
        arrays = engine.source_arrays(pack, arm)
        denominators = engine.batch_denominators(arrays, index)
        network, metadata = initialized_model(unit)
        network.to(device).train()
        config = engine._configuration(arm)
        if config['optimizer'] == 'Ranger':
            from .official_models.rul_mamba import build_optimizer
            optimizer = build_optimizer(network.parameters())
            optimizer.pcsa_requires_closure = True
        else:
            optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[config["optimizer"]]
            optimizer = optimizer_class(network.parameters(), lr=float(config["learning_rate"]),
                                        betas=tuple(config["betas"]), eps=float(config["eps"]),
                                        weight_decay=float(config["weight_decay"]))
        observed_keys = []

        def input_guard(module, arguments, keywords):
            if arguments or set(keywords) != {"raw", "point_mask"}:
                raise ValueError("REAL_MODEL_DEPLOYMENT_INPUT_BOUNDARY_CHANGED")
            observed_keys.append(sorted(keywords))

        hook = network.register_forward_pre_hook(input_guard, with_kwargs=True)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for position in index:
            micro = np.array([position])
            result = network(**io.inputs(pack, micro, device))
            if result["queries"].shape != (1, 128) or result["anchor"].shape != (1,):
                raise ValueError("DEBUG_QUERY_ANCHOR_GEOMETRY")
            if any(not bool(torch.isfinite(result[key]).all()) for key in ("queries", "anchor")):
                raise ValueError("DEBUG_NONFINITE_FORWARD")
            supervision = engine.source_supervision(arrays, micro, device)
            loss, _, _ = engine.native_batch_objective(network, result, supervision, denominators)
            if not bool(torch.isfinite(loss)):
                raise ValueError("DEBUG_NONFINITE_OBJECTIVE")
            loss.backward()
            losses.append(float(loss.detach().cpu()))
        named = list(network.named_parameters())
        if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
               for _, parameter in named):
            raise ValueError("DEBUG_NONFINITE_GRADIENT")
        gradient_parameters = sum(parameter.numel() for _, parameter in named if parameter.grad is not None)
        nonzero_parameters = sum(parameter.numel() for _, parameter in named
                                 if parameter.grad is not None and bool(torch.count_nonzero(parameter.grad)))
        if nonzero_parameters == 0:
            raise ValueError("DEBUG_NO_ACTUAL_GRADIENT")
        if config.get("gradient_clip") is not None:
            torch.nn.utils.clip_grad_norm_(network.parameters(), float(config["gradient_clip"]))
        # Persist before calling step, so a process interruption cannot trigger
        # a second uncertain optimizer update on an automatic retry.
        attempt["optimizer_step_invoked"] = True
        c.write(private_path, attempt)
        engine._optimizer_step(optimizer)
        attempt["optimizer_updates"] = 1
        c.write(private_path, attempt)
        hook.remove()
        network.eval()
        small = dict(pack)
        for key in ("raw", "point_mask", "ids", "domains"):
            small[key] = pack[key][index]
        expected = io.predict(network, small, device=device, microbatch=1)
        state_after = state_hash(network.state_dict())
        checkpoint = bytes_io.BytesIO()
        torch.save(network.state_dict(), checkpoint)
        del optimizer, network, result, loss, named
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        checkpoint.seek(0)
        restored, _ = initialized_model(unit)
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        restored.to(device).eval()
        actual = io.predict(restored, small, device=device, microbatch=1)
        if state_hash(restored.state_dict()) != state_after:
            raise ValueError("DEBUG_SELECTED_LIKE_STATE_RESTORE_CHANGED")
        maximum = 0.0
        for key in ("queries", "learned_anchor", "prediction"):
            maximum = max(maximum, float(np.max(np.abs(expected[key] - actual[key]))))
            np.testing.assert_array_equal(expected[key], actual[key])
        del restored, checkpoint, actual, expected, pack, small, arrays
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        receipt = dict(status="PASS", unit=unit, lock_sha256=lock_sha,
                       acceptance_code_sha256=c.sha(Path(__file__)), synthetic=synthetic,
                       source_role="train", source_cells=2, real_microbatch=1,
                       source_indices_sha256=attempt["source_indices_sha256"],
                       native_forward_and_backward_finite=True,
                       gradient_path_parameters=gradient_parameters,
                       nonzero_gradient_parameter_tensors_numel=nonzero_parameters,
                       parameters=metadata["parameters"],
                       effective_batch_denominators=denominators, microbatch_loss_terms=losses,
                       observed_deployment_input_keys=observed_keys,
                       checkpoint_state_sha256=state_after,
                       maximum_restored_prediction_encoded_difference=maximum,
                       debug_optimizer_updates=1, formal_optimizer_updates=0,
                       debug_weights_discarded=True, debug_checkpoint_persisted=False,
                       target_labels_read=False, device=str(device), torch=str(torch.__version__),
                       seconds=time.perf_counter() - began)
        attempt.update(status="PASS", seconds=receipt["seconds"])
        c.write(private_path, attempt)
        c.write(public_path, receipt)
        return receipt
    except BaseException as error:
        attempt.update(status="FAILED_RETAINED", error_type=type(error).__name__, message=str(error))
        c.write(private_path, attempt)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=DEBUG_ARMS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    synthetic = synthetic_checks()
    if args.arm:
        receipt = source_check(args.arm, args.device, synthetic)
        print("SOURCE_ONLY_ACCEPTANCE", args.arm, receipt["status"], flush=True)
    else:
        c.write(c.PUBLIC / "acceptance" / "CPU_SYNTHETIC.json", synthetic)
        print("CPU_SYNTHETIC_ACCEPTANCE", synthetic["status"], flush=True)


if __name__ == "__main__":
    main()
