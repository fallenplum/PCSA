"""At most one discarded source-train debug update for each registered arm."""
from __future__ import annotations

import argparse
import gc
import hashlib
import io as bytes_io
from pathlib import Path
import time

import numpy as np
import torch

from . import common as c
from . import train as training
from .model import initialized_model
from scripts.viq10lodo_baseline_repair import io
from scripts.viq10lodo_baseline_repair.acceptance import synthetic_checks
from scripts.signal_only_4lodo_epo.train import seed_training, state_hash


def validate_receipt(receipt, arm, lock_sha):
    c.require(receipt.get("status") == "PASS" and receipt.get("arm") == arm
              and receipt.get("lock_sha256") == lock_sha
              and receipt.get("formal_optimizer_updates") == 0
              and receipt.get("debug_optimizer_updates") == 1
              and receipt.get("debug_weights_discarded") is True
              and receipt.get("target_labels_read") is False,
              "SOURCE_ADAPT_ACCEPTANCE_RECEIPT_CHANGED")


def source_check(arm, device):
    c.verify_lock()
    lock_sha = c.sha(c.lock_path())
    unit = next(unit for unit in c.units()
                if unit["arm"] == arm and unit["fold"] == "HUST" and unit["seed"] == 31415)
    public_path = c.PUBLIC / "acceptance" / (arm + ".json")
    private_path = c.PRIVATE / "debug_acceptance" / (arm + ".json")
    with c.process_lock(c.PRIVATE / "debug_acceptance" / (arm + ".lock")):
        if public_path.is_file():
            prior = c.read(public_path)
            validate_receipt(prior, arm, lock_sha)
            return prior
        prior = c.read(private_path) if private_path.is_file() else {}
        c.require(not prior.get("optimizer_step_invoked", False),
                  "DISCARDED_DEBUG_UPDATE_ALREADY_OR_POSSIBLY_SPENT_NO_REPEAT")
        attempt = dict(unit=unit, arm=arm, lock_sha256=lock_sha, status="STARTED",
                       attempts=prior.get("attempts", 0) + 1, optimizer_step_invoked=False,
                       optimizer_updates=0, target_labels_read=False, debug_weights_discarded=True)
        c.write(private_path, attempt)
        started = time.perf_counter()
        try:
            synthetic = synthetic_checks()
            pack = c.load_source("HUST", "train")
            c.require(len(pack["raw"]) >= 2, "TWO_SOURCE_TRAIN_BATTERIES_REQUIRED")
            order = sorted(range(len(pack["ids"])), key=lambda index: hashlib.sha256(
                ("pcsa_source_adaptation_debug_v1/" + str(pack["ids"][index])).encode()).hexdigest())[:2]
            index = np.asarray(order, dtype=np.int64)
            attempt["source_indices_sha256"] = hashlib.sha256(index.tobytes()).hexdigest()
            c.write(private_path, attempt)
            arrays = training.source_arrays(pack, arm)
            denominator = training.batch_denominators(arrays, index)
            config = c.configuration(arm)
            model, metadata = initialized_model(unit)
            initial_sha = state_hash(model.state_dict())
            c.require(initial_sha == metadata["initial_state_sha256"], "DEBUG_INITIAL_HASH_CHANGED")
            model.to(device)
            c.require(all(parameter.dtype == torch.float32 for parameter in model.parameters()), "DEBUG_FP32_REQUIRED")
            optimizer = training.build_optimizer(model, config)
            seen = []

            def input_guard(module, positional, keywords):
                c.require(not positional and set(keywords) == {"raw", "point_mask"}, "DEBUG_DEPLOYMENT_INFORMATION_CHANGED")
                seen.append(sorted(keywords))

            def output_guard(module, positional, output):
                c.require(output["queries"].shape[1:] == (128,) and output["anchor"].shape == (len(output["queries"]),)
                          and all(output[key].dtype == torch.float32 and bool(torch.isfinite(output[key]).all())
                                  for key in ("queries", "anchor")), "DEBUG_NATIVE_OUTPUT_NONFINITE_OR_GEOMETRY")

            before_hook = model.register_forward_pre_hook(input_guard, with_kwargs=True)
            after_hook = model.register_forward_hook(output_guard)
            seed_training(unit["seed"])
            optimizer.zero_grad(set_to_none=True)
            sums, counts = training.compute_gradients(model, arrays, index, device, config, pack=pack)
            c.require(counts == denominator and all(np.isfinite(value) for value in sums.values()),
                      "DEBUG_GLOBAL_DENOMINATOR_OR_LOSS_CHANGED")
            gradient_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.grad is not None)
            nonzero_parameters = sum(parameter.numel() for parameter in model.parameters()
                                     if parameter.grad is not None and bool(torch.count_nonzero(parameter.grad)))
            c.require(nonzero_parameters > 0, "DEBUG_NO_ACTUAL_GRADIENT_PATH")
            # A durable pre-step flag forbids repeating an interrupted update.
            attempt["optimizer_step_invoked"] = True
            c.write(private_path, attempt)
            optimizer.step()
            attempt["optimizer_updates"] = 1
            c.write(private_path, attempt)
            before_hook.remove()
            after_hook.remove()
            c.require(all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()), "DEBUG_NONFINITE_PARAMETER_AFTER_STEP")
            small = dict(pack)
            for key in ("raw", "point_mask", "ids", "domains"):
                small[key] = pack[key][index]
            expected = io.predict(model, small, device, microbatch=1)
            post_sha = state_hash(model.state_dict())
            checkpoint = bytes_io.BytesIO()
            torch.save(model.state_dict(), checkpoint)
            transport_sha = hashlib.sha256(checkpoint.getbuffer()).hexdigest()
            del model, optimizer
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            restored, restored_metadata = initialized_model(unit)
            c.require(restored_metadata["initial_state_sha256"] == initial_sha, "DEBUG_FRESH_INITIALIZATION_CHANGED")
            checkpoint.seek(0)
            restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
            restored.to(device).eval()
            actual = io.predict(restored, small, device, microbatch=1)
            maximum = 0.0
            c.require(state_hash(restored.state_dict()) == post_sha, "DEBUG_RESTORED_STATE_CHANGED")
            for key in ("queries", "learned_anchor", "prediction"):
                maximum = max(maximum, float(np.max(np.abs(expected[key] - actual[key]))))
                np.testing.assert_array_equal(expected[key], actual[key])
            receipt = dict(status="PASS", arm=arm, unit=unit, lock_sha256=lock_sha,
                formal_optimizer_updates=0, debug_optimizer_updates=1, debug_weights_discarded=True,
                target_labels_read=False, source_role="HUST/train", source_batteries=2,
                initial_state_sha256=initial_sha, original_fit_receipt_sha256=metadata["original_fit_receipt_sha256"],
                optimizer="AdamW", configuration=config, global_denominators=denominator,
                native_loss_sums=sums, gradient_parameters=gradient_parameters, nonzero_gradient_parameters=nonzero_parameters,
                fresh_restore_maximum_difference=maximum, serialized_debug_state_sha256=transport_sha,
                deployment_keys=["raw", "point_mask"], observed_forward_calls=len(seen), synthetic=synthetic,
                acceptance_code_sha256=c.sha(Path(__file__)), seconds=time.perf_counter() - started)
            validate_receipt(receipt, arm, lock_sha)
            del restored, checkpoint, actual, expected, pack, small, arrays
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            c.write(public_path, receipt)
            attempt.update(status="PASS", debug_weights_discarded=True, acceptance_receipt_sha256=c.sha(public_path))
            c.write(private_path, attempt)
            return receipt
        except BaseException as error:
            attempt.update(status="FAILED", error_type=type(error).__name__, error=str(error))
            c.write(private_path, attempt)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=c.ARMS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.synthetic_only:
        print("SYNTHETIC_ACCEPTANCE", synthetic_checks()["status"], flush=True)
        return
    c.require(args.arm is not None, "EXPLICIT_ARM_REQUIRED_FOR_DISCARDED_DEBUG_UPDATE")
    receipt = source_check(args.arm, args.device)
    print("SOURCE_ADAPT_ACCEPTANCE", args.arm, receipt["status"], receipt["debug_optimizer_updates"], flush=True)


if __name__ == "__main__":
    main()
