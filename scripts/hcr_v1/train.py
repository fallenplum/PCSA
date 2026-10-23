"""Locked HCR P2 source-only fitting API; deliberately no command-line entry.

No old runner, dataset loader, test role, automatic retry, or continuation is
used. An independently published P2 authorization lock is required by callers.
Private checkpoints contain complete selected training state. Exports contain
source validation predictions only and must not be added to public Git.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
import traceback

import numpy as np
import torch

from scripts.hcr_v1.data import SourceRoles, need, sha
from scripts.hcr_v1.source_batches import SourceArrays, sample_batch
from src.models.hcr_v1.model import HCRConfig, HCRModel
from src.models.hcr_v1.losses import (
    DEFAULT_SCALES, LossDenominators, loss_denominators, loss_sums, reduce_loss_sums,
)


ROOT = Path(__file__).resolve().parents[2]
BASE_SHA = "0d7ced3792f555cec10cda69c512bce9ad008246"
ARMS = ("A00", "A10", "A01", "A11", "A_native_anchor")
FOLDS = ("HUST", "Stanford_2")
SEEDS = (42, 2024)
REQUIRED_SOURCE_FILES = frozenset({
    "scripts/hcr_v1/train.py", "scripts/hcr_v1/data.py", "scripts/hcr_v1/source_batches.py",
    "src/models/hcr_v1/model.py", "src/models/hcr_v1/losses.py",
    "scripts/hcr_v1/pipeline.py", "scripts/hcr_v1/prepare_formal.py",
    "scripts/hcr_v1/frozen_diagnostics.py", "scripts/hcr_v1/finalize.py", "scripts/hcr_v1/analysis.py",
})
OPTIMIZER_CONFIG = {"name": "AdamW", "learning_rate": 5e-5, "weight_decay": 0.01,
                    "max_epochs": 250, "patience": 50, "least_epochs": 1,
                    "gradient_clipping": False, "selection": "all_K_pooled_native_MAPE_percent",
                    "selection_tie": "less_or_equal", "eta_mid": 0.1}


@dataclass(frozen=True)
class FitAuthorization:
    protocol_lock_path: Path
    protocol_lock_sha256: str
    unit_id: str


@dataclass(frozen=True)
class TrainingOptions:
    microbatch: int
    query_chunk_size: int = 1000
    effective_batch: int = 512
    use_checkpoint: bool = True
    device: str = "cuda:0"
    amp_fp16: bool = True

    def __post_init__(self):
        need(type(self.microbatch) is int and self.microbatch in (32, 64, 128, 256),
             "P1_QUALIFIED_MICROBATCH_REQUIRED")
        need(self.effective_batch == 512 and self.effective_batch % self.microbatch == 0,
             "EFFECTIVE_BATCH_512_REQUIRED")
        need(self.query_chunk_size == 1000 and self.use_checkpoint is True,
             "SHARED_QUERY1000_CHECKPOINT_RUNTIME_REQUIRED")
        need(self.device in ("cuda", "cuda:0") and self.amp_fp16 is True,
             "LOCKED_FP16_CUDA_RUNTIME_REQUIRED_NO_AUTOMATIC_FALLBACK")


def _json_write(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _hash_array(digest, name, value):
    array = np.ascontiguousarray(value)
    need(not array.dtype.hasobject, "OBJECT_ARRAY_NOT_ALLOWED")
    descriptor = json.dumps([name, array.dtype.str, list(array.shape)], separators=(",", ":"))
    digest.update(descriptor.encode("utf-8") + b"\n")
    digest.update(memoryview(array).cast("B"))


def source_arrays_fingerprint(arrays: SourceArrays) -> str:
    """Bind the already loaded source values, without opening another corpus."""
    digest = hashlib.sha256()
    identity = {"rows": list(arrays.rows), "names": list(arrays.names), "domains": list(arrays.domains)}
    digest.update(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name in ("X", "S", "Y", "valid", "ends"):
        _hash_array(digest, name, getattr(arrays, name))
    return digest.hexdigest()


def state_fingerprint(model, *, common_history=False):
    digest = hashlib.sha256()
    common = ("intra_embed.", "intra_MLP.", "pe.", "encoder.", "soh_fusion.")
    for name, value in sorted(model.state_dict().items()):
        if not common_history or name.startswith(common):
            _hash_array(digest, name, value.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def forward_matrix_cost(*, bridge=False):
    """Analytic matmul MAC lower bound per sample; not measured total FLOPs."""
    n, d, ff, t, layers, chunks = 100, 128, 256, 5000, 3, 5
    history = n * 900 * d + 6 * n * (2 * d * ff) + n * 2 * d
    history += 4 * n * d * d + 2 * n * n * d + 2 * n * d * ff
    future = n * d * t if bridge else (
        d * d + t * 12 * d + layers * (t * (3 * d + 2 * d * ff + d) + chunks * d * d))
    macs = history + future
    return {"forward_matrix_MACs_per_sample": macs,
            "forward_matrix_FLOPs_per_sample_multiply_add_equal_2": 2 * macs,
            "status": "analytic_dense_matmul_lower_bound_not_profiled_total",
            "scope": "fixed_100_history_slots_5000_queries; excludes_bias_LN_GELU_softmax_mask_loss_optimizer_and_checkpoint_recomputation"}


def source_sample_pool(arrays: SourceArrays, roles: SourceRoles, role: str) -> np.ndarray:
    """Map global battery roles to SourceArrays-local battery-major K indices."""
    need(role in ("train", "val"), "ONLY_TRAIN_VAL_ROLES_ALLOWED")
    need(len(arrays.rows) == len(set(arrays.rows)) and set(arrays.rows) == set(roles.source),
         "EXACT_SOURCE_ARRAY_MEMBERSHIP_REQUIRED")
    need(set(roles.source) == set(roles.train) | set(roles.val) and
         not set(roles.train) & set(roles.val), "DISJOINT_SOURCE_TRAIN_VAL_REQUIRED")
    allowed = set(getattr(roles, role))
    local = [index for index, row in enumerate(arrays.rows) if row in allowed]
    need(local and len(local) == len(allowed), "ALL_DECLARED_ROLE_BATTERIES_REQUIRED")
    return (np.asarray(local, dtype=np.int64)[:, None] * 100 +
            np.arange(100, dtype=np.int64)[None, :]).reshape(-1)


def _validate_source(arrays, roles):
    source_sample_pool(arrays, roles, "train")
    source_sample_pool(arrays, roles, "val")
    n = len(arrays.rows)
    need(arrays.X.shape == (n, 100, 3, 300) and arrays.S.shape == (n, 100, 1) and
         arrays.Y.shape == arrays.valid.shape == (n, 5000) and arrays.ends.shape == (n,),
         "FORMAL_SOURCE_SHAPES_REQUIRED")
    need(all(getattr(arrays, name).dtype == np.float32 for name in ("X", "S", "Y")) and
         arrays.valid.dtype == np.bool_, "FORMAL_NATIVE_FLOAT32_AND_BOOLEAN_MASK_REQUIRED")
    need(tuple(arrays.names) == tuple(roles.names[row] for row in arrays.rows) and
         tuple(arrays.domains) == tuple(roles.domains[row] for row in arrays.rows) and
         all(domain != roles.fold for domain in arrays.domains), "SOURCE_IDENTITIES_CHANGED_OR_OUTER_ROLE")
    need(np.array_equal(arrays.valid, np.arange(5000)[None, :] < arrays.ends[:, None]) and
         (arrays.ends > 100).all(), "QUALIFIED_LEGACY_CONTIGUOUS_SUPPORT_REQUIRED")
    need(np.isfinite(arrays.X).all() and np.isfinite(arrays.S).all() and
         np.isfinite(arrays.Y[arrays.valid]).all(), "NONFINITE_SOURCE_VALUES")
    need(np.array_equal(arrays.S[..., 0], arrays.Y[:, :100]), "EARLY_NATIVE_SOH_TARGET_MISMATCH")


def _locked_path(relative):
    need(isinstance(relative, str) and relative and "\\" not in relative,
         "LOCKED_REPO_RELATIVE_PATH_REQUIRED")
    path = ROOT / relative
    need(not Path(relative).is_absolute() and path.resolve().is_relative_to(ROOT.resolve()),
         "LOCKED_PATH_ESCAPES_WORKTREE")
    return path


def validate_authorization(arrays, roles, output_dir, authorization, options):
    """Fail before model/optimizer construction or any training side effect."""
    need(isinstance(authorization, FitAuthorization) and isinstance(options, TrainingOptions),
         "EXPLICIT_FORMAL_FIT_AUTHORIZATION_REQUIRED")
    need(re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", authorization.unit_id) is not None,
         "SAFE_UNIT_ID_REQUIRED")
    lock_path = Path(authorization.protocol_lock_path)
    need(lock_path.is_file() and sha(lock_path) == authorization.protocol_lock_sha256,
         "FROZEN_PROTOCOL_LOCK_BYTES_CHANGED")
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    need(lock.get("status") == "FROZEN_HCR_P2_SOURCE_ONLY" and lock.get("base_sha") == BASE_SHA and
         lock.get("p1_status") == "PASS" and lock.get("source_only") is True and
         lock.get("outer_allowed") is False and lock.get("max_formal_fits") == 20,
         "P1_PASS_AND_FROZEN_P2_SOURCE_ONLY_REQUIRED")
    need(lock.get("runtime") == asdict(options), "FROZEN_RUNTIME_CHANGED")
    units = lock.get("units", [])
    expected = {(fold, arm, seed) for fold in FOLDS for arm in ARMS for seed in SEEDS}
    need(len(units) == 20 and len({item["unit_id"] for item in units}) == 20 and
         {(item["fold"], item["arm"], item["seed"]) for item in units} == expected,
         "EXACT_20_FIT_MATRIX_REQUIRED")
    matches = [item for item in units if item["unit_id"] == authorization.unit_id]
    need(len(matches) == 1 and matches[0]["fold"] == roles.fold,
         "UNIT_NOT_AUTHORIZED_FOR_SOURCE_FOLD")
    unit = matches[0]
    expected_output = _locked_path(unit.get("output", f"outputs/hcr_v1/P2/{unit['unit_id']}"))
    need(expected_output.resolve() == Path(output_dir).resolve() and
         expected_output.resolve().is_relative_to((ROOT / "outputs/hcr_v1/P2").resolve()),
         "EXACT_PRIVATE_UNIT_OUTPUT_REQUIRED")
    sources = lock.get("source_sha256", {})
    need(REQUIRED_SOURCE_FILES <= set(sources) and
         all(sha(_locked_path(path)) == expected_hash for path, expected_hash in sources.items()),
         "FROZEN_IMPLEMENTATION_BYTES_CHANGED")
    need(lock.get("split_sha256", {}).get(roles.fold) == roles.split_sha256 and
         isinstance(lock.get("corpus_sha256"), str) and len(lock["corpus_sha256"]) == 64,
         "FROZEN_SOURCE_PROVENANCE_REQUIRED")
    _validate_source(arrays, roles)
    need(lock.get("source_arrays_sha256", {}).get(roles.fold) == source_arrays_fingerprint(arrays),
         "FROZEN_IN_MEMORY_SOURCE_ARRAYS_CHANGED")
    return lock, unit


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _rng_snapshot(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all(),
            "sample_order_generator": generator.get_state()}


def _effective_denominators(arrays, indices, *, mid_layers, device):
    indices = np.asarray(indices, dtype=np.int64)
    valid = torch.from_numpy(np.ascontiguousarray(arrays.valid[indices // 100]))
    K = torch.from_numpy(np.ascontiguousarray(indices % 100 + 1))
    counts = loss_denominators(valid, K, mid_layers=mid_layers)
    return LossDenominators(counts.point_count.to(device), counts.delta_counts.to(device),
                            counts.mid_layers, counts.scales)


def _metric_sums(prediction, target, valid, K):
    """Native FP32 elementwise/per-sample sums, then FP64 epoch accumulation."""
    need(prediction.shape == target.shape == valid.shape and prediction.ndim == 2,
         "EXACT_METRIC_SHAPES_REQUIRED")
    positions = torch.arange(prediction.shape[1], device=prediction.device)
    support = valid & (positions[None, :] >= K[:, None])
    need(bool(torch.isfinite(prediction[support]).all()) and
         bool(torch.isfinite(target[support]).all()), "NONFINITE_VALIDATION_PREDICTION_OR_TARGET")
    pred = torch.where(support, prediction.float(), torch.zeros_like(prediction, dtype=torch.float32))
    truth = torch.where(support, target.float(), torch.zeros_like(target, dtype=torch.float32))
    error = pred - truth
    absolute = error.abs()
    mape_support = support & (truth > .01)
    safe_truth = torch.where(mape_support, truth, torch.ones_like(truth))
    rows = torch.stack((absolute.sum(dim=1), error.square().sum(dim=1),
        torch.where(mape_support, absolute / safe_truth, torch.zeros_like(absolute)).sum(dim=1),
        support.sum(dim=1).float(), mape_support.sum(dim=1).float()), dim=1)
    return rows.double().sum(dim=0)


def _metrics(totals):
    absolute, square, ape, count, ape_count = (float(value) for value in totals.cpu())
    need(count > 0 and ape_count > 0, "NONEMPTY_VALIDATION_AND_MAPE_SUPPORT_REQUIRED")
    result = {"mape_percent": 100.0 * ape / ape_count, "mae": absolute / count,
              "rmse": math.sqrt(square / count), "valid_points": int(count),
              "mape_points": int(ape_count)}
    need(all(math.isfinite(result[key]) for key in ("mape_percent", "mae", "rmse")),
         "NONFINITE_SELECTION_METRIC")
    return result


def _evaluate(model, arrays, pool, options, *, keep_predictions=False):
    model.eval()
    totals = torch.zeros(5, dtype=torch.float64, device=options.device)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(pool), options.microbatch):
            batch = sample_batch(arrays, pool[start:start + options.microbatch], device=options.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=options.amp_fp16):
                output = model(batch["X"], batch["S"], batch["M"], batch["K"],
                               query_chunk_size=options.query_chunk_size, use_checkpoint=options.use_checkpoint)
            totals += _metric_sums(output["prediction"], batch["Y"], batch["V"], batch["K"])
            if keep_predictions:
                predictions.append(output["prediction"].detach().float().cpu().numpy())
    return _metrics(totals), np.concatenate(predictions) if keep_predictions else None


def _scaled_optimizer_step(scaler, optimizer):
    """Return whether GradScaler performed the attempted optimizer update."""
    previous = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= previous


def _gradient_observation(model, scaler):
    """Observe unscaled first-batch state gradients without modifying them."""
    scale = float(scaler.get_scale())
    result = {}
    for name, parameter in model.named_parameters():
        if ".state_projection." in name:
            gradient = parameter.grad
            finite = gradient is not None and bool(torch.isfinite(gradient).all())
            result[name] = (None if gradient is None else {
                "finite": finite,
                "unscaled_l2": float(torch.linalg.vector_norm(gradient.detach().float() / scale)) if finite else None,
                "unscaled_maxabs": float((gradient.detach().float() / scale).abs().max()) if finite else None})
    return result


def observe_optimizer_steps(optimizer, counters):
    """Wrap a completed call; rejected/skipped/raising calls never increment."""
    observation = {"completed": 0}
    original = optimizer.step
    def observed(*args, **kwargs):
        value = original(*args, **kwargs)
        observation["completed"] += 1
        counters["actual_optimizer_step_calls_completed"] += 1
        return value
    optimizer.step = observed
    return observation


def _write_checkpoint(path, model, optimizer, scaler, generator, metadata):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "grad_scaler": scaler.state_dict(), "rng": _rng_snapshot(generator),
                "metadata": metadata}, temporary)
    temporary.replace(path)
    return sha(path)


def _export_validation(directory, arrays, pool, predictions, checkpoint_hash):
    directory.mkdir(parents=True, exist_ok=False)
    local = pool // 100
    contexts = pool % 100 + 1
    future = arrays.valid[local] & (np.arange(5000)[None, :] >= contexts[:, None])
    np.savez_compressed(directory / "prediction_arrays.npz",
        prediction_native=np.asarray(predictions, dtype=np.float32),
        target_native=np.asarray(arrays.Y[local], dtype=np.float32),
        mask=future.astype(np.uint8), file_name=np.asarray(arrays.names)[local],
        canonical_dataset_id=np.asarray(arrays.domains)[local], context_cycles=contexts,
        absolute_index=np.arange(5000, dtype=np.int64),
        checkpoint_sha256=np.asarray(checkpoint_hash))
    manifest = {"prediction_unit": "native_SOH_float32", "target_unit": "native_SOH_float32",
                "encoded_conversion": "encoded=(native-0.8)/0.2; arrays are native, not encoded",
                "mask": "original_qualified_contiguous_validity AND absolute_index>=context_cycles",
                "row_order": "SourceArrays local battery-major then K1..100", "sample_count": len(pool),
                "battery_count": len(set(local.tolist())), "source_validation_only": True,
                "outer_numeric_rows": 0, "checkpoint_sha256": checkpoint_hash,
                "arrays_sha256": sha(directory / "prediction_arrays.npz")}
    _json_write(directory / "manifest.json", manifest)
    return manifest


def fit_unit(arrays: SourceArrays, roles: SourceRoles, output_dir, *,
             authorization: FitAuthorization, options: TrainingOptions):
    """Exactly one authorized, nonresumable formal source-only unit.

    Callers first qualify P1, freeze/publish the complete 20-unit lock, then
    create the matching authorization. Exceptions leave CLAIM/FAILED receipts;
    a later invocation cannot silently restart or overwrite that attempt.
    """
    output_dir = Path(output_dir)
    lock, unit = validate_authorization(arrays, roles, output_dir, authorization, options)
    need(torch.cuda.is_available(), "QUALIFIED_CUDA_UNAVAILABLE_NO_FALLBACK")
    need(not output_dir.exists() or not any(output_dir.iterdir()),
         "UNIT_OUTPUT_NOT_EMPTY_NO_OVERWRITE_OR_AUTOMATIC_RETRY")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump({"status": "CLAIMED_NO_AUTOMATIC_RETRY", "unit_id": unit["unit_id"],
                   "protocol_lock_sha256": authorization.protocol_lock_sha256}, stream)
    started = time.perf_counter()
    counters = {"attempted_optimizer_updates": 0, "successful_optimizer_updates": 0,
                "actual_optimizer_step_calls_completed": 0,
                "grad_scaler_skipped_updates": 0, "microbatch_backwards": 0,
                "completed_epochs": 0}
    history = []
    try:
        _seed_all(unit["seed"])
        generator = torch.Generator(device="cpu").manual_seed(unit["seed"])
        bridge = unit["arm"] == "A_native_anchor"
        mode = "dynamic" if unit["arm"] in ("A10", "A11") else "static"
        lambda_delta = .1 if unit["arm"] in ("A01", "A11") else 0.0
        model = HCRModel(HCRConfig(), mode, bridge=bridge)
        initial_hash = state_fingerprint(model)
        common_hash = state_fingerprint(model, common_history=True)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        need(initial_hash == lock["initial_state_sha256"][str(unit["seed"])][unit["arm"]] and
             common_hash == lock["common_history_initial_state_sha256"][str(unit["seed"])] and
             parameters == lock["parameter_counts"][unit["arm"]], "FROZEN_INITIAL_STATE_OR_PARAMETER_COUNT_CHANGED")
        model.to(options.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.01)
        actual_step_observation = observe_optimizer_steps(optimizer, counters)
        scaler = torch.amp.GradScaler("cuda", enabled=options.amp_fp16)
        train_pool = source_sample_pool(arrays, roles, "train")
        val_pool = source_sample_pool(arrays, roles, "val")
        sample_order_digest = hashlib.sha256()
        manifest = {"status": "RUNNING_SOURCE_ONLY", "unit": unit,
            "protocol_lock_sha256": authorization.protocol_lock_sha256,
            "corpus_sha256": lock["corpus_sha256"], "split_sha256": roles.split_sha256,
            "source_arrays_sha256": lock["source_arrays_sha256"][roles.fold],
            "runtime": asdict(options), "optimizer": OPTIMIZER_CONFIG,
            "model": asdict(HCRConfig()), "initial_state_hash": initial_hash,
            "common_history_initial_state_hash": common_hash, "parameters": parameters,
            "train_batteries": len(roles.train), "validation_batteries": len(roles.val),
            "train_prefix_samples": len(train_pool), "validation_prefix_samples": len(val_pool),
            "lambda_delta": lambda_delta, "eta_mid": 0.0 if bridge else .1,
            "native_SOH_model_and_target": True, "outer_loader_constructed": False,
            "outer_numerical_rows_decoded": 0, "automatic_resume_allowed": False,
            "dropout_rng": "shared microbatch/query schedule; independent CPU sample generator; checkpoint preserves RNG",
            "gradient_accumulation": "global effective-batch denominators; no extra division by accumulation",
            "tail_effective_batch": "actual remaining sample/support counts, drop_last=False",
            "flops_estimate": forward_matrix_cost(bridge=bridge)}
        _json_write(output_dir / "run_manifest.json", manifest)
        torch.cuda.reset_peak_memory_stats(options.device)
        best = None
        best_epoch = None
        patience_counter = 0
        checkpoint_hash = None
        checkpoint_path = output_dir / "selected_checkpoint.pt"
        for epoch in range(1, 251):
            epoch_start = time.perf_counter()
            permutation = torch.randperm(len(train_pool), generator=generator).numpy()
            order = train_pool[permutation]
            order_hash = hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()
            sample_order_digest.update(epoch.to_bytes(4, "little"))
            sample_order_digest.update(order.astype("<i8", copy=False).tobytes())
            model.train()
            objective_sum = np.zeros(4, dtype=np.float64)
            effective_batches = 0
            point_support = 0
            pair_support = np.zeros(len(DEFAULT_SCALES), dtype=np.int64)
            mid_layers = 0 if bridge else HCRConfig().depth - 1
            first_batch_state_gradients = {}
            for effective_start in range(0, len(order), options.effective_batch):
                effective = order[effective_start:effective_start + options.effective_batch]
                denominators = _effective_denominators(arrays, effective, mid_layers=mid_layers,
                                                       device=options.device)
                need(int(denominators.point_count) > 0, "EMPTY_EFFECTIVE_BATCH_SUPERVISION")
                point_support += int(denominators.point_count)
                pair_support += denominators.delta_counts.cpu().numpy()
                optimizer.zero_grad(set_to_none=True)
                for micro_start in range(0, len(effective), options.microbatch):
                    batch = sample_batch(arrays, effective[micro_start:micro_start + options.microbatch],
                                         device=options.device)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=options.amp_fp16):
                        output = model(batch["X"], batch["S"], batch["M"], batch["K"],
                            query_chunk_size=options.query_chunk_size, use_checkpoint=options.use_checkpoint)
                    sums = loss_sums(output["prediction"], () if bridge else output["intermediates"][:-1],
                                     batch["Y"], batch["V"], batch["K"])
                    reduced = reduce_loss_sums(sums, denominators=denominators,
                        eta_mid=0.0 if bridge else .1, lambda_delta=lambda_delta)
                    loss = reduced["total"]
                    need(bool(torch.isfinite(loss)), "NONFINITE_TRAINING_LOSS")
                    scaler.scale(loss).backward()
                    counters["microbatch_backwards"] += 1
                    objective_sum += np.asarray([float(reduced[key].detach())
                        for key in ("total", "point", "mid", "delta")])
                if effective_batches == 0:
                    first_batch_state_gradients = _gradient_observation(model, scaler)
                counters["attempted_optimizer_updates"] += 1
                actual_before = actual_step_observation["completed"]
                scaler_reports_success = _scaled_optimizer_step(scaler, optimizer)
                actual_after = actual_step_observation["completed"]
                need(actual_after - actual_before in (0, 1) and
                     scaler_reports_success == (actual_after > actual_before), "ACTUAL_OPTIMIZER_CALL_AND_SCALER_STATE_DISAGREE")
                if actual_after > actual_before:
                    counters["successful_optimizer_updates"] += 1
                else:
                    counters["grad_scaler_skipped_updates"] += 1
                effective_batches += 1
            validation, _ = _evaluate(model, arrays, val_pool, options)
            counters["completed_epochs"] = epoch
            improved = best is None or validation["mape_percent"] <= best
            if improved:
                best = validation["mape_percent"]
                best_epoch = epoch
                patience_counter = 0
                metadata = {"unit": unit, "epoch": epoch, "validation_all_K": validation,
                    "protocol_lock_sha256": authorization.protocol_lock_sha256,
                    "initial_state_hash": initial_hash, "sample_order_hash": sample_order_digest.hexdigest(),
                    "runtime": asdict(options), "counters": dict(counters)}
                checkpoint_hash = _write_checkpoint(checkpoint_path, model, optimizer, scaler, generator, metadata)
            elif epoch > 1:
                patience_counter += 1
            history.append({"epoch": epoch, "train_objective_mean_effective_batches":
                dict(zip(("total", "point", "mid", "delta"), (objective_sum / effective_batches).tolist())),
                "validation_all_K": validation, "selected_this_epoch": improved,
                "selected_epoch": best_epoch, "selected_mape_percent": best,
                "patience_counter": patience_counter, "sample_order_hash": order_hash,
                "effective_batches": effective_batches, "point_support": point_support,
                "first_effective_batch_state_projection_gradients": first_batch_state_gradients,
                "pair_support_by_scale": dict(zip(map(str, DEFAULT_SCALES), pair_support.tolist())),
                "counters": dict(counters), "walltime_seconds": time.perf_counter() - epoch_start,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(options.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(options.device)})
            _json_write(output_dir / "history.json", history)
            with (output_dir / "stdout.log").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(history[-1], allow_nan=False) + "\n")
            manifest.update({"counters": dict(counters), "best_epoch": best_epoch,
                "selected_checkpoint_sha256": checkpoint_hash, "sample_order_hash": sample_order_digest.hexdigest()})
            _json_write(output_dir / "run_manifest.json", manifest)
            if patience_counter >= 50:
                break
        # No resumed training follows this restore. The complete saved optimizer,
        # scaler and RNG remain available for audit in the private checkpoint.
        need(checkpoint_hash is not None and sha(checkpoint_path) == checkpoint_hash,
             "SELECTED_CHECKPOINT_BYTES_CHANGED")
        selected = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        need(selected["metadata"]["unit"] == unit and selected["metadata"]["epoch"] == best_epoch and
             selected["metadata"]["protocol_lock_sha256"] == authorization.protocol_lock_sha256,
             "SELECTED_CHECKPOINT_IDENTITY_CHANGED")
        model.load_state_dict(selected["model"], strict=True)
        validation_replay, predictions = _evaluate(model, arrays, val_pool, options, keep_predictions=True)
        need(validation_replay == selected["metadata"]["validation_all_K"],
             "SELECTED_CHECKPOINT_REPLAY_DIFFERS")
        validate_authorization(arrays, roles, output_dir, authorization, options)
        export = _export_validation(output_dir / "validation_predictions", arrays, val_pool,
                                    predictions, checkpoint_hash)
        from scripts.hcr_v1.frozen_diagnostics import capture
        diagnostics = capture(model, arrays, roles, options, output_dir / "frozen_diagnostics",
                              reference_prediction_native=predictions[val_pool % 100 == 99])
        manifest.update({"status": "COMPLETE_SOURCE_ONLY_SELECTED_CHECKPOINT_REPLAYED",
            "counters": dict(counters), "completed_epochs": len(history), "best_epoch": best_epoch,
            "early_stopped": patience_counter >= 50, "patience_counter": patience_counter,
            "selection_all_K": validation_replay, "checkpoint_restore_matches_selection": True,
            "selected_checkpoint_sha256": checkpoint_hash, "validation_export": export,
            "frozen_diagnostics": diagnostics,
            "sample_order_hash": sample_order_digest.hexdigest(), "walltime_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(options.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(options.device),
            "K100_gate_evaluated": False, "outer_evaluated": False})
        _json_write(output_dir / "run_manifest.json", manifest)
        _json_write(output_dir / "DONE.json", {"status": manifest["status"], "unit_id": unit["unit_id"],
            "protocol_lock_sha256": authorization.protocol_lock_sha256,
            "manifest_sha256": sha(output_dir / "run_manifest.json"),
            "history_sha256": sha(output_dir / "history.json"),
            "checkpoint_sha256": checkpoint_hash, "counters": dict(counters)})
        return manifest
    except BaseException as error:
        _json_write(output_dir / "FAILED.json", {"status": "FAILED_RETAINED_NO_AUTOMATIC_RETRY",
            "unit_id": unit["unit_id"], "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "counters": dict(counters),
            "completed_epoch_records": len(history), "walltime_seconds": time.perf_counter() - started,
            "protocol_lock_sha256": authorization.protocol_lock_sha256})
        raise
