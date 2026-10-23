"""Bounded 44-update P1 execution; never a formal P2 fit or val reader."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for value in (ROOT / "compat", ROOT / "src", ROOT):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))
import numpy as np
import torch
from src.models.hcr_v1 import HCRConfig, HCRModel
from src.models.hcr_v1.losses import loss_sums, reduce_loss_sums
from scripts.hcr_v1 import data, source_batches

PRIVATE = ROOT / "outputs/hcr_v1/P1"
PUBLIC = ROOT / "results/hcr_v1/P1"
LOCK = ROOT / "configs/hcr_v1/p1_execution_lock.json"
BOUND = ("scripts/hcr_v1/qualify_training.py", "scripts/hcr_v1/source_batches.py",
         "scripts/hcr_v1/data.py", "src/models/hcr_v1/model.py", "src/models/hcr_v1/losses.py",
         "src/models/hcr_v1/__init__.py", "research/hcr_v1/P1_PROTOCOL.md",
         "tests/test_hcr_v1_model.py", "tests/test_hcr_v1_losses.py", "tests/test_hcr_v1_source_batches.py")
ARMS = ("A00", "A10", "A01", "A11", "A_native_anchor")


def write(path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8", newline="\n")
        temporary.replace(path)


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        item = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((tuple(item.shape), str(item.dtype))).encode())
        digest.update(item.numpy().tobytes())
    return digest.hexdigest()


def seed(value=42):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def objective(model, batch, arm, chunk=1000, *, training=True):
    model.train(training)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(batch["X"], batch["S"], batch["M"], batch["K"],
                    query_chunk_size=chunk, use_checkpoint=training)
    data.need(out["prediction"].dtype == torch.float32 and
              all(q.dtype == torch.float32 for q in out["intermediates"]), "Q_MUST_REMAIN_FP32")
    mid = out["intermediates"][:-1] if arm != "A_native_anchor" else None
    sums = loss_sums(out["prediction"], mid, batch["Y"], batch["V"], batch["K"])
    values = reduce_loss_sums(sums, eta_mid=.1, lambda_delta=.1 if arm in ("A01", "A11") else 0.)
    return out, values


def plan():
    p0 = data.json_read(ROOT / "results/hcr_v1/P0/MASK_QUALIFICATION.json")
    data.need(p0["status"] == "PASS_SOURCE_STORED_MASK_CONTRACT", "P0_SOURCE_MASK_PASS_REQUIRED")
    write(LOCK, {"status": "FROZEN_HCR_P1_MAX_200_UPDATES", "max_optimizer_step_attempts": 200,
        "planned_optimizer_step_attempts": 44, "source_sha256": {p: data.sha(ROOT / p) for p in BOUND},
        "p0_mask_result_sha256": data.sha(ROOT / "results/hcr_v1/P0/MASK_QUALIFICATION.json"),
        "p0_profile_sha256": data.sha(ROOT / "outputs/hcr_v1/P0/READ_PROFILE.json"),
        "corpus_sha256": p0["corpus_sha256"], "split_sha256": p0["split_sha256"],
        "model_config": asdict(HCRConfig()), "microbatch_candidates": [32, 64, 128, 256],
        "query_chunk_size": 1000, "peak_reserved_limit_GiB": 4.5,
        "source_train_batteries": 4, "prefixes": [1, 10, 50, 100],
        "source_train_subset": "HUST_original_train_first_four_in_corpus_order",
        "arms": list(ARMS), "initial_updates_per_arm": 2, "A11_additional_overfit_updates": 32,
        "checkpoint_successor_updates": 2, "selected_P1_weights_reusable_for_P2": False,
        "new_formal_fits": 0, "outer_evaluations_allowed": 0}, exclusive=True)
    print(json.dumps({"status": "FROZEN_HCR_P1_MAX_200_UPDATES", "sha256": data.sha(LOCK)}))


class Counter:
    def __init__(self):
        self.path = PRIVATE / "STEP_LEDGER.json"
        self.value = {"maximum": 200, "planned": 44, "attempts": 0, "completed": 0, "skipped": 0, "failed": 0,
                      "new_formal_fits": 0, "events": []}
        write(self.path, self.value, exclusive=True)

    def attach(self, optimizer, label):
        original = optimizer.step

        def counted(*args, **kwargs):
            result = original(*args, **kwargs)
            self.value["completed"] += 1
            write(self.path, self.value)
            return result
        optimizer.step = counted
        return label

    def step(self, scaler, optimizer, label):
        data.need(self.value["attempts"] < self.value["maximum"], "P1_GLOBAL_BUDGET_EXHAUSTED")
        self.value["attempts"] += 1
        before = self.value["completed"]
        self.value["events"].append({"attempt": self.value["attempts"], "label": label})
        write(self.path, self.value)
        try:
            scaler.step(optimizer)
            scaler.update()
        except BaseException as error:
            self.value["failed"] += 1
            self.value["events"][-1].update(status="FAILED", error_type=type(error).__name__)
            write(self.path, self.value)
            raise
        if before == self.value["completed"]:
            self.value["skipped"] += 1
        write(self.path, self.value)


def gradients(model):
    selected = {"history": model.intra_embed.weight,
                "attention": model.encoder.attn_layers[0].attention.query_projection.weight}
    if not model.bridge:
        selected.update({f"state_{i}": b.state_projection.weight for i, b in enumerate(model.blocks)})
        selected.update({f"q_head_{i}": b.update_head.weight for i, b in enumerate(model.blocks)})
    else:
        selected["native_head"] = model.output_projection.weight
    result = {}
    for key, param in selected.items():
        data.need(param.grad is not None and bool(torch.isfinite(param.grad).all()), "NONFINITE_OR_MISSING_GRADIENT")
        norm = float(param.grad.detach().double().norm())
        data.need(norm > 0, "UNEXPLAINED_ZERO_GRADIENT")
        result[key] = norm
    return result


def successor_snapshot(model, optimizer, scaler, prediction):
    optimizer_state = optimizer.state_dict()
    numpy_rng = np.random.get_state()
    return {"model_sha256": state_hash(model.state_dict()),
            "prediction_sha256": state_hash({"prediction": prediction}),
            "scaler": scaler.state_dict(),
            "optimizer_tensors_sha256": state_hash({f"{key}_{name}": v for key, state in
                optimizer_state["state"].items() for name, v in state.items() if torch.is_tensor(v)}),
            "optimizer_parameter_groups": optimizer_state["param_groups"],
            "optimizer_nontensor_state": {str(key): {name: v for name, v in state.items() if not torch.is_tensor(v)}
                                           for key, state in optimizer_state["state"].items()},
            "cpu_rng_sha256": state_hash({"rng": torch.get_rng_state()}),
            "cuda_rng_sha256": state_hash({str(i): v for i, v in enumerate(torch.cuda.get_rng_state_all())}),
            "python_rng_sha256": hashlib.sha256(json.dumps(random.getstate()).encode()).hexdigest(),
            "numpy_rng_array_sha256": hashlib.sha256(numpy_rng[1].tobytes()).hexdigest(),
            "numpy_rng_metadata": [numpy_rng[0], *numpy_rng[2:]]}


def run():
    lock = data.json_read(LOCK)
    data.need(lock["status"] == "FROZEN_HCR_P1_MAX_200_UPDATES" and
              all(data.sha(ROOT / p) == s for p, s in lock["source_sha256"].items()), "P1_FROZEN_SOURCE_CHANGED")
    data.need(data.sha(ROOT / "results/hcr_v1/P0/MASK_QUALIFICATION.json") == lock["p0_mask_result_sha256"] and
              data.sha(ROOT / "outputs/hcr_v1/P0/READ_PROFILE.json") == lock["p0_profile_sha256"], "P0_IDENTITY_CHANGED")
    profile = data.json_read(ROOT / "outputs/hcr_v1/P0/READ_PROFILE.json")
    data.need(data.sha(profile["corpus"]) == lock["corpus_sha256"] and
              data.sha(profile["splits"]["HUST"]) == lock["split_sha256"]["HUST"], "P1_INPUT_BYTES_CHANGED")
    data.need(torch.cuda.is_available(), "CUDA_HARDWARE_QUALIFICATION_REQUIRED")
    torch.set_num_threads(1)
    write(PRIVATE / "EXECUTION_CLAIM.json", {"lock_sha256": data.sha(LOCK), "status": "ONE_SHOT_NO_AUTO_RETRY"}, exclusive=True)
    counter = Counter()
    roles = data.source_roles(profile["corpus"], profile["splits"]["HUST"])
    rows = roles.train[:4]
    arrays = source_batches.load_source(profile["corpus"], roles, rows=rows)
    indices = [i * 100 + k - 1 for i, k in enumerate((1, 10, 50, 100))]
    small = source_batches.sample_batch(arrays, indices, device="cuda")
    write(PRIVATE / "FIXED_BATCH_IDENTITY.json", {"rows": list(rows), "names": list(arrays.names),
          "sample_indices": indices, "K": [1, 10, 50, 100]}, exclusive=True)
    # Four fixed physical source batteries repeated for a hardware-only probe.
    probes = []
    for size in lock["microbatch_candidates"]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        row = {"microbatch": size, "optimizer_updates": 0}
        model = batch = out = value = probe_scaler = None
        try:
            seed()
            model = HCRModel(HCRConfig(), "dynamic").cuda()
            batch = {k: small[k].repeat((size // 4,) + (1,) * (small[k].ndim - 1))
                     for k in ("X", "S", "M", "K", "Y", "V")}
            out, value = objective(model, batch, "A11")
            probe_scaler = torch.amp.GradScaler("cuda")
            probe_scaler.scale(value["total"]).backward()
            gradients(model)
            torch.cuda.synchronize()
            row.update(status="PASS", gradient_check="scaled_FP16_backward_no_optimizer_or_scaler_update",
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
            row["acceptable"] = row["peak_reserved_bytes"] <= lock["peak_reserved_limit_GiB"] * 1024**3
        except torch.cuda.OutOfMemoryError:
            row.update(status="RESOURCE_OOM", acceptable=False)
        finally:
            row["wall_seconds"] = time.perf_counter() - started
            probes.append(row)
            write(PRIVATE / "RESOURCE_PROBES.json", probes)
            del model, batch, out, value, probe_scaler
            gc.collect()
            torch.cuda.empty_cache()
    usable = [row["microbatch"] for row in probes if row["acceptable"]]
    data.need(usable, "NO_UNIFORM_MICROBATCH_QUALIFIED_REPORT_ALTERNATIVE_BEFORE_P2")
    micro = max(usable)
    init_hashes, common_hashes, results = {}, {}, {}
    saved = None
    successor = []
    for arm in ARMS:
        seed()
        model = HCRModel(HCRConfig(), "dynamic" if arm in ("A10", "A11") else "static",
                         bridge=arm == "A_native_anchor").cuda()
        init_hashes[arm] = state_hash(model.state_dict())
        common_hashes[arm] = state_hash({key: value for key, value in model.state_dict().items()
            if key.startswith(("intra_", "encoder.", "pe.", "soh_fusion."))})
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.01)
        scaler = torch.amp.GradScaler("cuda")
        counter.attach(optimizer, arm)
        batch = {k: small[k].repeat((micro // 4,) + (1,) * (small[k].ndim - 1))
                 for k in ("X", "S", "M", "K", "Y", "V")}
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            first_out, values = objective(model, small, arm, training=False)
            initial = float(values["total"])
            future = small["V"] & (torch.arange(5000, device="cuda")[None, :] >= small["K"][:, None])
            old_prediction = (first_out["prediction"] - .8) / .2
            old_target = (small["Y"] - .8) / .2
            old_point = ((old_prediction * future - old_target * future).square().sum() / future.sum())
            reduction_difference = float((old_point - values["point"]).abs())
            data.need(torch.isclose(old_point, values["point"], rtol=1e-6, atol=1e-6),
                      "OLD_FIRST_BATCH_POOLED_REDUCTION_NOT_MATCHED")
            roundtrip = float((.8 + .2 * old_prediction - first_out["prediction"]).abs().max())
            data.need(roundtrip < 1e-6, "NATIVE_ENCODED_ROUNDTRIP_FAILED")
        gradient_trace = []
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            out, values = objective(model, batch, arm)
            scaler.scale(values["total"]).backward()
            scaler.unscale_(optimizer)
            grad = gradients(model)
            counter.step(scaler, optimizer, arm + "_initial_" + str(step + 1))
            gradient_trace.append({"gradient_computed_after_arm_updates": step,
                                   "gradients_before_next_step": grad,
                                   "global_actual_completed_after_step": counter.value["completed"]})
            if arm != "A_native_anchor":
                for q in out["intermediates"]:
                    data.need(torch.equal(q[torch.arange(micro, device="cuda"), batch["K"] - 1], out["anchor"]),
                              "PER_LAYER_ANCHOR_NOT_EXACT")
            del out, values
        peak = torch.cuda.max_memory_reserved()
        data.need(peak <= lock["peak_reserved_limit_GiB"] * 1024**3, "SHARED_MICROBATCH_FAILED_WITH_ACTUAL_OPTIMIZER")
        results[arm] = {"parameters": sum(p.numel() for p in model.parameters()), "two_update_gradient_trace": gradient_trace,
                       "peak_reserved_bytes": peak, "initial_eval_loss": initial,
                       "first_batch_old_reencoded_formula_point_difference": reduction_difference,
                       "first_batch_prediction_roundtrip_max_difference": roundtrip}
        if arm == "A11":
            for step in range(32):
                optimizer.zero_grad(set_to_none=True)
                _, value = objective(model, small, arm)
                scaler.scale(value["total"]).backward()
                scaler.unscale_(optimizer)
                gradients(model)
                counter.step(scaler, optimizer, "A11_overfit_" + str(step + 1))
                del value
            with torch.no_grad():
                _, value = objective(model, small, arm, training=False)
                final = float(value["total"])
            data.need(final < initial, "FIXED_SOURCE_BATCH_DID_NOT_DECREASE_NO_EXTRA_STEPS")
            results[arm]["final_fixed_batch_eval_loss"] = final
            saved = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                     "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}
            torch.save(saved, PRIVATE / "P1_OWN_CHECKPOINT.pt")
            saved = {"sha256": data.sha(PRIVATE / "P1_OWN_CHECKPOINT.pt")}
            optimizer.zero_grad(set_to_none=True)
            _, value = objective(model, small, "A11")
            scaler.scale(value["total"]).backward();scaler.unscale_(optimizer)
            gradients(model);counter.step(scaler, optimizer, "A11_continuous_successor")
            with torch.no_grad():
                continuous_out, _ = objective(model, small, "A11", training=False)
            successor.append(successor_snapshot(model, optimizer, scaler, continuous_out["prediction"]))
            del continuous_out
        del model, optimizer, scaler, batch
        gc.collect()
        torch.cuda.empty_cache()
    data.need(len(set(init_hashes[a] for a in ARMS[:4])) == 1 and len(set(common_hashes.values())) == 1,
              "MATCHED_INITIALIZATION_FAILED")
    # Match a disk-restored successor to the real preceding in-memory successor.
    for label in ("A11_restored_copy",):
        data.need(data.sha(PRIVATE / "P1_OWN_CHECKPOINT.pt") == saved["sha256"], "OWN_CHECKPOINT_BYTES_CHANGED")
        checkpoint = torch.load(PRIVATE / "P1_OWN_CHECKPOINT.pt", map_location="cuda", weights_only=False)
        model = HCRModel(HCRConfig(), "dynamic").cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.01)
        scaler = torch.amp.GradScaler("cuda")
        model.load_state_dict(checkpoint["model"]);optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["cpu_rng"].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint["cuda_rng"]])
        np.random.set_state(checkpoint["numpy_rng"]);random.setstate(checkpoint["python_rng"])
        counter.attach(optimizer, label)
        optimizer.zero_grad(set_to_none=True)
        _, value = objective(model, small, "A11")
        scaler.scale(value["total"]).backward();scaler.unscale_(optimizer)
        gradients(model);counter.step(scaler, optimizer, label)
        with torch.no_grad():
            output, _ = objective(model, small, "A11", training=False)
        successor.append(successor_snapshot(model, optimizer, scaler, output["prediction"]))
        del model, optimizer, scaler, checkpoint, output, value
        gc.collect();torch.cuda.empty_cache()
    data.need(successor[0] == successor[1], "FIXED_CHECKPOINT_SUCCESSOR_NOT_IDENTICAL")
    data.need(counter.value["attempts"] == counter.value["completed"] == 44 and counter.value["skipped"] == 0,
              "P1_EXPECTED_ACTUAL_UPDATE_ACCOUNTING_FAILED")
    result = {"status": "PASS_HCR_P1_FUNCTIONAL_SOURCE_AND_HARDWARE", "lock_sha256": data.sha(LOCK),
              "microbatch": micro, "query_chunk_size": 1000, "effective_batch": 512,
              "use_checkpoint": True, "amp_fp16": True, "device": "cuda", "model_weights_dtype": "FP32",
              "source_train_unique_batteries": 4, "val_numeric_rows_decoded": 0, "outer_numeric_rows_decoded": 0,
              "raw_curve_rows_decoded": 4, "source_target_rows_decoded": 4,
              "optimizer_step_attempts": counter.value["attempts"], "optimizer_steps": counter.value["completed"],
              "P1_maximum_steps": 200, "P1_unspent_steps": 156, "new_formal_fits": 0,
              "initial_state_sha256": init_hashes, "common_history_sha256": common_hashes,
              "arms": results, "resource_probes": probes, "checkpoint_successor_equal": True,
              "checkpoint_check_scope": "one fixed in_memory_continuous_successor_vs_own_disk_restored_successor",
              "checkpoint_reads_of_own_debug_state": 1, "P1_weights_reusable_for_formal": False,
              "P2_authorized_by_this_file_alone": False}
    write(PUBLIC / "QUALIFICATION.json", result, exclusive=True)
    write(PRIVATE / "DONE.json", {"status": result["status"], "result_sha256": data.sha(PUBLIC / "QUALIFICATION.json"),
                                   "ledger_sha256": data.sha(counter.path)}, exclusive=True)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "run"))
    args = parser.parse_args()
    (plan if args.mode == "plan" else run)()
