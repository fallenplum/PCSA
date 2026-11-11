"""One discarded source32/micro8 update before formal TimeV2 fits."""
from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import common as c
from .model import initialized_model
from scripts.viq10lodo_source_adaptation import train as original_training
from scripts.viq10lodo_baseline_repair import io
from scripts.signal_only_4lodo_epo.train import seed_training, state_hash


def run(device):
    c.base.verify_lock()
    unit = next(unit for unit in c.units() if unit["fold"] == "CALCE" and unit["seed"] == 31415)
    receipt_path = c.PUBLIC / "SOURCE_PROBE.json"
    sentinel_path = c.PRIVATE / "probe" / "ATTEMPT.json"
    with c.process_lock(c.PRIVATE / "probe" / "probe.lock"):
        if receipt_path.is_file():
            prior = c.read(receipt_path)
            c.require(prior["status"] == "PASS_SOURCE_ONLY_DISCARDED_UPDATE"
                      and prior["configuration"] == c.configuration(unit["arm"])
                      and prior["model_adapter_sha256"] == c.sha(Path(__file__).with_name("model.py")),
                      "EXISTING_TIME_V2_PROBE_CHANGED")
            return prior
        prior = c.read(sentinel_path) if sentinel_path.is_file() else {}
        c.require(not prior.get("optimizer_step_invoked", False), "TIME_V2_DEBUG_STEP_ALREADY_OR_POSSIBLY_SPENT")
        attempt = dict(unit=unit, status="STARTED", optimizer_step_invoked=False,
                       optimizer_updates=0, target_inputs_read=False, target_labels_read=False)
        c.write(sentinel_path, attempt)
        try:
            pack = c.load_source("CALCE", "train")
            c.require(len(pack["raw"]) >= 32, "32_SOURCE_TRAIN_BATTERIES_REQUIRED")
            order = sorted(range(len(pack["ids"])), key=lambda index: hashlib.sha256(
                ("pcsa_time_batched_v2_probe/" + str(pack["ids"][index])).encode()).hexdigest())[:32]
            index = np.asarray(order, dtype=np.int64)
            arrays = original_training.source_arrays(pack, unit["arm"])
            model, metadata = initialized_model(unit)
            initial_sha = state_hash(model.state_dict())
            model.to(device)
            config = c.configuration(unit["arm"])
            optimizer = original_training.build_optimizer(model, config)
            seed_training(unit["seed"])
            if device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(device))
                torch.cuda.reset_peak_memory_stats(torch.device(device))
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            sums, counts = original_training.compute_gradients(model, arrays, index, device, config, pack=pack)
            if device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(device))
            forward_backward_seconds = time.perf_counter() - started
            attempt["optimizer_step_invoked"] = True
            c.write(sentinel_path, attempt)
            step_started = time.perf_counter()
            optimizer.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(device))
            step_seconds = time.perf_counter() - step_started
            attempt["optimizer_updates"] = 1
            c.write(sentinel_path, attempt)
            peak_allocated = torch.cuda.max_memory_allocated(torch.device(device)) if device.startswith("cuda") else 0
            peak_reserved = torch.cuda.max_memory_reserved(torch.device(device)) if device.startswith("cuda") else 0
            c.require(all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()), "TIME_V2_NONFINITE_POSTSTEP_PARAMETERS")
            small = dict(pack)
            for key in ("raw", "point_mask", "ids", "domains"):
                small[key] = pack[key][index[:2]]
            first = io.predict(model, small, device, microbatch=1)
            grouped = io.predict(model, small, device, microbatch=2)
            maximum = 0.0
            for key in ("queries", "learned_anchor", "prediction"):
                maximum = max(maximum, float(np.max(np.abs(first[key] - grouped[key]))))
                np.testing.assert_array_equal(first[key], grouped[key])
            receipt = dict(status="PASS_SOURCE_ONLY_DISCARDED_UPDATE", unit=unit, configuration=config,
                base_v1_lock_sha256=c.sha(c.base.lock_path()), model_adapter_sha256=c.sha(Path(__file__).with_name("model.py")),
                probe_code_sha256=c.sha(Path(__file__)), initial_state_sha256=initial_sha,
                original_fit_receipt_sha256=metadata["original_fit_receipt_sha256"], parameters=metadata["parameters"],
                new_parameters=0, source_batteries=32, source_indices_sha256=hashlib.sha256(index.tobytes()).hexdigest(),
                effective_batch=32, microbatch=8, source_loss_sums=sums, legal_denominators=counts,
                forward_backward_seconds=forward_backward_seconds, optimizer_step_seconds=step_seconds,
                update_seconds=forward_backward_seconds + step_seconds, peak_gpu_allocated_bytes=peak_allocated,
                timing_scope="single_cold_discarded_update_includes_first_kernel_setup_excludes_data_and_constructor",
                peak_gpu_reserved_bytes=peak_reserved, evaluation_batch_invariance_maximum_difference=maximum,
                training_period_routing="official_batch_mean_per_microbatch8", evaluation_period_routing="per_cell_batch1",
                batchnorm_modules=0, debug_optimizer_updates=1, formal_optimizer_updates=0,
                debug_weights_discarded=True, target_inputs_read=False, target_labels_read=False)
            c.write(receipt_path, receipt)
            attempt.update(status="PASS", receipt_sha256=c.sha(receipt_path))
            c.write(sentinel_path, attempt)
            del model, optimizer, pack, arrays
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            return receipt
        except BaseException as error:
            attempt.update(status="FAILED", error_type=type(error).__name__, error=str(error))
            c.write(sentinel_path, attempt)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    receipt = run(args.device)
    print("TIME_V2_SOURCE_PROBE", receipt["status"], receipt["update_seconds"], receipt["peak_gpu_allocated_bytes"], flush=True)


if __name__ == "__main__":
    main()
