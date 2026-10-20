"""Locked artificial-only TabPFN qualification. Importing performs no I/O.

TabPFN/torch/joblib are imported only inside TabPFNRuntime. The default CLI
prints a plan; prepare makes synthetic products and metadata locks, and actual
qualification requires the explicit published public-lock SHA. No research
products or actual capacity labels are accepted by any function here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import socket
import time
from unittest.mock import patch
import urllib.request

import numpy as np


REPO = Path(__file__).resolve().parents[1]
NAMESPACE = "autonomous_research_20261020/kim_tabpfn_source_v1"
ASSETS = REPO / ".cache" / NAMESPACE / "assets"
MODEL_PATH = ASSETS / "tabpfn-v2-regressor.ckpt"
SOURCE_ROOT = ASSETS / "source"
DEFAULT_PRIVATE = REPO / ".cache" / NAMESPACE / "qualification_v2"
DEFAULT_PUBLIC = REPO / "results" / NAMESPACE / "qualification_v2"
PROTOCOL = REPO / "report" / NAMESPACE / "QUALIFICATION_PROTOCOL.md"
MODEL_BYTES = 44390977
MODEL_SHA = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"
PYPROJECT_SHA = "02564e01bfb9c9be81bab371b46d9edcd49291ccdec449ebb3677ea6547411da"
INFOS = ("HF", "HP", "HC", "HO")
GENERATOR_SEED = 20261021
TOLERANCE_AH = 1e-5
Q_SCALE = 3.2
CONTRACT = dict(n_estimators=8, random_state=42, device="cuda", inference_precision="torch.float32",
                fit_mode="fit_preprocessors", n_jobs=1, memory_saving_mode="auto", output_type="mean",
                context_rows=960, feature_columns=133, batch_query_rows=480,
                context_fit_budget=4, predict_call_budget=17, optimizer_update_budget=0,
                companion_capacity_multiplier=100.0, companion_recipe_transform="cyclic_rotate_order_right_one",
                generator_seed=GENERATOR_SEED, tolerance_Ah=TOLERANCE_AH)


class QualificationBlocked(ValueError):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def identity():
    names = ("scripts/qualify_kim_tabpfn.py", "tests/test_qualify_kim_tabpfn.py",
             "scripts/kim_information_features.py", "scripts/kim_operation_baseline_core.py")
    return {name: sha(REPO / name) for name in names} | {PROTOCOL.relative_to(REPO).as_posix(): sha(PROTOCOL)}


def check_assets(checkpoint_path=MODEL_PATH, source_root=SOURCE_ROOT):
    checkpoint_path, source_root = Path(checkpoint_path), Path(source_root)
    if checkpoint_path.stat().st_size != MODEL_BYTES or sha(checkpoint_path) != MODEL_SHA:
        raise QualificationBlocked("FIXED_CHECKPOINT_SIZE_OR_SHA_MISMATCH")
    if sha(source_root / "pyproject.toml") != PYPROJECT_SHA:
        raise QualificationBlocked("FIXED_SOURCE_PYPROJECT_SHA_MISMATCH")
    sources = {p.relative_to(source_root).as_posix(): sha(p)
               for p in sorted((source_root / "src/tabpfn").rglob("*.py"))}
    if not sources:
        raise QualificationBlocked("FIXED_SOURCE_TREE_MISSING")
    return dict(checkpoint_bytes=MODEL_BYTES, checkpoint_sha256=MODEL_SHA,
                pyproject_sha256=PYPROJECT_SHA, source_file_sha256=sources)


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(json.dumps([str(a.dtype), list(a.shape)], separators=(",", ":")).encode()
                          + a.tobytes()).hexdigest()


def synthetic_fixtures():
    """Pure artificial algebra plus the frozen information feature builder.

    No scaler estimator fit: moments are computed directly on 48 artificial
    context rows. Recipes mimic the registered four-by-six layout without
    reading the actual recipe table, metadata, cells or any cached products.
    """
    import kim_information_features as features

    rng = np.random.default_rng(GENERATOR_SEED)
    orders = np.repeat(np.array(list(itertools.permutations(range(4))), dtype=np.int64), 3, axis=0)
    groups = np.repeat(np.arange(24), 3)
    train = np.flatnonzero(groups % 3 != 2)
    query = np.flatnonzero(groups % 3 == 2)
    q0 = 3.05 + rng.uniform(-.08, .08, (72, 1))
    q = q0 - rng.uniform(.003, .012, (72, 1)) * np.arange(5)[None]
    q += rng.uniform(-.0005, .0005, (72, 5))
    means = (q[train] / Q_SCALE).mean(axis=0)
    scales = (q[train] / Q_SCALE).std(axis=0)
    if not (scales > 0).all():
        raise QualificationBlocked("ARTIFICIAL_STATIC_SCALE_DEGENERATE")

    def plans(recipe):
        return np.repeat(recipe[:, :1], 4, axis=1), np.concatenate(
            (np.repeat(recipe[:, :1], 2, axis=1), np.repeat(recipe[:, 1:], 6, axis=1)), axis=1)

    def static(history, past):
        return np.concatenate(((history / Q_SCALE - means) / scales, np.ones((len(history), 5)),
                               np.zeros((len(history), 10)), np.ones((len(history), 10)),
                               np.eye(4)[past].reshape(len(history), 16)), axis=1).astype(np.float32)

    past, future = plans(orders)
    xstatic = static(q, past)
    anchors = (q[:, -1] / Q_SCALE).astype(np.float32)
    target = q[:, -1, None] - np.cumsum(.0015 + .0003 * future, axis=1)
    residual = target / Q_SCALE - anchors[:, None]
    stress_order = np.roll(orders[query], 1, axis=1)
    stress_past, stress_future = plans(stress_order)
    stress_q = q[query] * CONTRACT["companion_capacity_multiplier"]
    stress_static = static(stress_q, stress_past)
    stress_anchor = (stress_q[:, -1] / Q_SCALE).astype(np.float32)
    fixtures, invariants = {}, {}
    alternate_static = static(q, np.repeat(((orders[:, :1] + 1) % 4), 4, axis=1))
    alternate_future = (future + 1) % 4
    invariants["HF_past_and_future_plan_invariant"] = np.array_equal(
        features.build_query_features(xstatic, future, "HF"),
        features.build_query_features(alternate_static, alternate_future, "HF"))
    invariants["HP_future_plan_invariant"] = np.array_equal(
        features.build_query_features(xstatic, future, "HP"),
        features.build_query_features(xstatic, alternate_future, "HP"))
    swapped = orders.copy()
    swapped[:, [1, 2]] = swapped[:, [2, 1]]
    _, swapped_future = plans(swapped)
    invariants["HC_equal_counts_current_reordered_prefix_invariant_15_20"] = np.array_equal(
        features.build_query_features(xstatic, future, "HC")[:, 14:],
        features.build_query_features(xstatic, swapped_future, "HC")[:, 14:])
    ho = features.build_query_features(xstatic, future, "HO")
    suffix_checks = []
    for h in range(20):
        changed = future.copy()
        changed[:, h + 1:] = (changed[:, h + 1:] + 1) % 4
        suffix_checks.append(np.array_equal(ho[:, :h + 1], features.build_query_features(xstatic, changed, "HO")[:, :h + 1]))
    invariants["HO_all_query_future_suffixes_invariant"] = all(suffix_checks)
    for information in INFOS:
        all_features = features.build_query_features(xstatic, future, information)
        pressure = features.build_query_features(stress_static, stress_future, information).reshape(480, 133)
        batch = all_features[query].reshape(480, 133)
        pressure[0] = batch[0]
        pressure_anchors = np.repeat(stress_anchor, 20).astype(np.float64)
        batch_anchors = np.repeat(anchors[query], 20).astype(np.float64)
        pressure_anchors[0] = batch_anchors[0]
        fixtures[information] = dict(context_features=all_features[train].reshape(960, 133),
                                     context_residuals=residual[train].reshape(960),
                                     batch_features=batch.copy(), batch_anchor_scaled=batch_anchors,
                                     pressure_features=pressure.copy(), pressure_anchor_scaled=pressure_anchors)
        invariants[information + "_inspected_query_bitwise_unchanged"] = np.array_equal(pressure[0], batch[0])
    if not all(invariants.values()):
        raise QualificationBlocked("ARTIFICIAL_FEATURE_INVARIANT_FAILED")
    return fixtures, invariants


@contextmanager
def network_disabled(audit):
    """Block AF_INET/AF_INET6 construction, connects, DNS and urllib.urlopen."""
    original = socket.socket

    def denied(*args, **kwargs):
        audit["blocked_network_attempts"] = audit.get("blocked_network_attempts", 0) + 1
        raise QualificationBlocked("RUNTIME_NETWORK_FORBIDDEN")

    class OfflineSocket(original):
        def __init__(self, family=socket.AF_INET, type=socket.SOCK_STREAM, proto=0, fileno=None):
            if family in (socket.AF_INET, socket.AF_INET6):
                denied()
            super().__init__(family, type, proto, fileno)

    with ExitStack() as stack:
        stack.enter_context(patch.object(original, "connect", denied))
        stack.enter_context(patch.object(original, "connect_ex", denied))
        stack.enter_context(patch.object(original, "sendto", denied))
        stack.enter_context(patch.object(socket, "socket", OfflineSocket))
        stack.enter_context(patch.object(socket, "create_connection", denied))
        stack.enter_context(patch.object(socket, "getaddrinfo", denied))
        stack.enter_context(patch.object(urllib.request, "urlopen", denied))
        yield


def _root_model(module):
    return type(module).__name__ == "PerFeatureTransformer" and type(module).__module__ == "tabpfn.model.transformer"


class TabPFNRuntime:
    """Reusable offline frozen-inference backend; entering never calls fit."""

    def __init__(self, checkpoint_path=MODEL_PATH, source_root=SOURCE_ROOT):
        self.checkpoint_path, self.source_root = Path(checkpoint_path), Path(source_root)
        self.audit = dict(context_fit_attempts=0, context_fits_completed=0, predict_attempts=0,
                          predicts_completed=0, model_forward_attempts=0, model_forwards_completed=0,
                          blocked_network_attempts=0, forbidden_learning_attempts=0,
                          optimizer_updates=0, parameter_load_observations=0,
                          parameter_freezes_completed=0)
        self.phase = "runtime_import"
        self.calls, self.loaded_parameters, self.observed = [], {}, []
        self.checkpoint_configurations = []

    def __enter__(self):
        self.assets = check_assets(self.checkpoint_path, self.source_root)
        self.started = time.perf_counter()
        self.stack = ExitStack()
        try:
            self.stack.enter_context(network_disabled(self.audit))
            import torch
            import joblib
            import tabpfn
            from tabpfn import TabPFNRegressor
            self.torch, self.joblib, self.regressor = torch, joblib, TabPFNRegressor
            installed = Path(tabpfn.__file__).resolve().parent
            for relative, expected in self.assets["source_file_sha256"].items():
                rel = Path(relative).relative_to("src/tabpfn")
                if sha(installed / rel) != expected:
                    raise QualificationBlocked("INSTALLED_OFFICIAL_SOURCE_SHA_MISMATCH")
            self.versions = {name: importlib.metadata.version(name)
                             for name in ("tabpfn", "torch", "numpy", "scikit-learn", "huggingface-hub", "joblib")}
            if self.versions["tabpfn"] != "2.0.9":
                raise QualificationBlocked("FIXED_TABPFN_PACKAGE_VERSION_MISMATCH")
            if not torch.cuda.is_available():
                raise QualificationBlocked("CUDA_REQUIRED_NO_FALLBACK")
            torch.set_num_threads(1)
            torch.cuda.reset_peak_memory_stats()
            self.device_name = torch.cuda.get_device_name(0)
            original_load = torch.nn.Module.load_state_dict
            runtime = self

            def observed_load(module, *args, **kwargs):
                result = original_load(module, *args, **kwargs)
                if _root_model(module):
                    runtime.loaded_parameters[id(module)] = runtime._parameter_sha(module)
                    runtime.audit["parameter_load_observations"] += 1
                return result

            def no_learning(*args, **kwargs):
                self.audit["forbidden_learning_attempts"] += 1
                raise QualificationBlocked("OPTIMIZER_OR_BACKWARD_FORBIDDEN")

            self.stack.enter_context(patch.object(torch.nn.Module, "load_state_dict", observed_load))
            self.stack.enter_context(patch.object(torch.optim.Optimizer, "__init__", no_learning))
            self.stack.enter_context(patch.object(torch.Tensor, "backward", no_learning))
            self.stack.enter_context(patch.object(torch.autograd, "backward", no_learning))

            def before(module, args):
                if _root_model(module):
                    self.audit["model_forward_attempts"] += 1
                    parameter_dtypes = sorted({str(p.dtype) for p in module.parameters()})
                    tensors = []

                    def collect(value):
                        if isinstance(value, torch.Tensor) and value.is_floating_point():
                            tensors.append(value)
                        elif isinstance(value, (list, tuple)):
                            for v in value:
                                collect(v)
                        elif isinstance(value, dict):
                            for v in value.values():
                                collect(v)

                    collect(args)
                    dtypes = sorted({str(v.dtype) for v in tensors})
                    row = dict(phase=self.phase, parameter_dtypes=parameter_dtypes,
                               floating_input_dtypes=dtypes, autocast_enabled=bool(torch.is_autocast_enabled()),
                               grad_enabled=bool(torch.is_grad_enabled()))
                    self.observed.append(row)
                    if parameter_dtypes != ["torch.float32"] or dtypes != ["torch.float32"] or row["autocast_enabled"] or row["grad_enabled"]:
                        raise QualificationBlocked("ACTUAL_FORWARD_PRECISION_OR_GRADIENT_CONTRACT")

            def after(module, args, output):
                if _root_model(module):
                    self.audit["model_forwards_completed"] += 1

            pre = torch.nn.modules.module.register_module_forward_pre_hook(before)
            post = torch.nn.modules.module.register_module_forward_hook(after)
            self.stack.callback(pre.remove)
            self.stack.callback(post.remove)
            return self
        except Exception:
            self.stack.close()
            raise

    def __exit__(self, *args):
        self.stack.close()

    def _parameter_sha(self, module):
        digest = hashlib.sha256()
        for name, value in sorted(module.named_parameters()):
            a = value.detach().cpu().contiguous()
            digest.update(json.dumps([name, str(a.dtype), list(a.shape)], separators=(",", ":")).encode())
            digest.update(a.numpy().tobytes())
        return digest.hexdigest()

    def parameter_sha(self, estimator):
        return self._parameter_sha(estimator.model_)

    def make_estimator(self):
        return self.regressor(n_estimators=8, random_state=42, device="cuda",
                              inference_precision=self.torch.float32, fit_mode="fit_preprocessors", n_jobs=1,
                              model_path=self.checkpoint_path, memory_saving_mode="auto")

    def fit(self, estimator, X, y, phase):
        self.phase = phase
        self.audit["context_fit_attempts"] += 1
        started, before = time.perf_counter(), self.audit["model_forward_attempts"]
        estimator.fit(X, y)
        self.audit["context_fits_completed"] += 1
        if (estimator.use_autocast_ is not False or estimator.forced_inference_dtype_ != self.torch.float32
                or estimator.device_.type != "cuda" or estimator.fit_mode != "fit_preprocessors"):
            raise QualificationBlocked("FITTED_RUNTIME_CONFIGURATION_MISMATCH")
        loaded = self.loaded_parameters.get(id(estimator.model_))
        if loaded is None or loaded != self.parameter_sha(estimator):
            raise QualificationBlocked("PARAMETERS_CHANGED_DURING_CONTEXT_FIT")
        configuration = {k: getattr(estimator.config_, k, None) for k in
                         ("features_per_group", "normalize_on_train_only", "normalize_by_used_features")}
        self.checkpoint_configurations.append(dict(phase=phase, **configuration))
        estimator.model_.requires_grad_(False)
        if any(p.requires_grad for p in estimator.model_.parameters()):
            raise QualificationBlocked("FROZEN_PARAMETERS_REQUIRED")
        self.audit["parameter_freezes_completed"] += 1
        if self.audit["model_forward_attempts"] != before:
            raise QualificationBlocked("UNEXPECTED_FORWARD_IN_FIT_PREPROCESSORS")
        self.calls.append(dict(phase=phase, kind="fit", seconds=time.perf_counter() - started, forward_attempts=0))
        return estimator

    def predict(self, estimator, X, phase):
        self.phase = phase
        self.audit["predict_attempts"] += 1
        self.torch.cuda.synchronize()
        started, before = time.perf_counter(), self.audit["model_forward_attempts"]
        result = np.asarray(estimator.predict(X, output_type="mean"), dtype=np.float64)
        self.torch.cuda.synchronize()
        self.audit["predicts_completed"] += 1
        forwards = self.audit["model_forward_attempts"] - before
        self.calls.append(dict(phase=phase, kind="predict", rows=len(X), seconds=time.perf_counter() - started,
                               forward_attempts=forwards))
        if forwards != 8 or result.shape != (len(X),) or not np.isfinite(result).all():
            raise QualificationBlocked("PREDICTION_SHAPE_FINITE_OR_ENSEMBLE_FORWARD_COUNT")
        return result

    def dump(self, estimator, destination):
        self.joblib.dump(estimator, destination, compress=3)

    def load(self, source):
        return self.joblib.load(source)

    def release(self):
        gc.collect()
        self.torch.cuda.empty_cache()

    def snapshot(self):
        result = dict(self.audit)
        if hasattr(self, "torch") and self.torch.cuda.is_available():
            result.update(gpu_peak_allocated_bytes=int(self.torch.cuda.max_memory_allocated()),
                          gpu_peak_reserved_bytes=int(self.torch.cuda.max_memory_reserved()))
        result.update(elapsed_seconds=time.perf_counter() - getattr(self, "started", time.perf_counter()),
                      observed_forward_precision=list(self.observed), call_ledger=list(self.calls),
                      checkpoint_configurations=list(self.checkpoint_configurations),
                      parameter_freeze_applied_after_fit=self.audit["parameter_freezes_completed"] > 0,
                      versions=getattr(self, "versions", {}), device_name=getattr(self, "device_name", None))
        return result


def restore_ah(residual, anchor_scaled):
    return (np.asarray(anchor_scaled, dtype=np.float64) + np.asarray(residual, dtype=np.float64)) * Q_SCALE


def exercise_contexts(fixtures, directory, runtime):
    """Dependency-injected engine: artificial mock tests never enter TabPFNRuntime."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ledger, differences = [], {}
    for information in INFOS:
        data = fixtures[information]
        model = runtime.make_estimator()
        ledger.append(dict(phase=information + ":fit", operation="fit", status="ATTEMPT"))
        try:
            runtime.fit(model, data["context_features"], data["context_residuals"], information + ":fit")
        except Exception:
            new_json(directory / (information + "_CALL_LEDGER.json"), ledger)
            raise
        ledger[-1]["status"] = "COMPLETE"
        original_sha = runtime.parameter_sha(model)
        results = {}
        calls = (("single", data["batch_features"][:1], data["batch_anchor_scaled"][:1]),
                 ("batch", data["batch_features"], data["batch_anchor_scaled"]),
                 ("reverse", data["batch_features"][::-1].copy(), data["batch_anchor_scaled"][::-1].copy()),
                 ("pressure", data["pressure_features"], data["pressure_anchor_scaled"]))
        try:
            for name, X, anchors in calls:
                phase = information + ":" + name
                ledger.append(dict(phase=phase, operation="predict", rows=len(X), status="ATTEMPT"))
                results[name] = restore_ah(runtime.predict(model, X, phase), anchors)
                if results[name].shape != (len(X),) or not np.isfinite(results[name]).all():
                    raise QualificationBlocked("NONFINITE_OR_MALFORMED_ARTIFICIAL_OUTPUT")
                ledger[-1]["status"] = "COMPLETE"
                if name != "single":
                    inspected = results[name][-1] if name == "reverse" else results[name][0]
                    delta = abs(float(inspected) - float(results["single"][0]))
                    differences[information + ":" + name] = delta
                    if delta > TOLERANCE_AH:
                        raise QualificationBlocked("INSPECTED_QUERY_COMPANION_OR_ORDER_SENSITIVITY")
            if runtime.parameter_sha(model) != original_sha:
                raise QualificationBlocked("PARAMETERS_CHANGED_DURING_INFERENCE")
            np.savez_compressed(directory / (information + "_OUTPUTS.npz"), **results)
            if information == "HO":
                runtime.dump(model, directory / "HO_FITTED.joblib")
                restored = runtime.load(directory / "HO_FITTED.joblib")
                if runtime.parameter_sha(restored) != original_sha:
                    raise QualificationBlocked("PERSISTED_PARAMETERS_MISMATCH")
                # Re-read the saved artificial context rather than reuse its X tensor.
                with np.load(directory / "HO_CONTEXT.npz", allow_pickle=False) as pack:
                    X = np.asarray(pack["batch_features"])
                    anchors = np.asarray(pack["batch_anchor_scaled"])
                ledger.append(dict(phase="HO:persisted_replay", operation="predict", rows=480, status="ATTEMPT"))
                replay = restore_ah(runtime.predict(restored, X, "HO:persisted_replay"), anchors)
                ledger[-1]["status"] = "COMPLETE"
                delta = float(np.max(np.abs(replay - results["batch"])))
                differences["HO:persisted_replay"] = delta
                if delta > TOLERANCE_AH or not np.isfinite(replay).all() or runtime.parameter_sha(restored) != original_sha:
                    raise QualificationBlocked("PERSISTED_FULL_BATCH_REPLAY_MISMATCH")
                np.savez_compressed(directory / "HO_PERSISTED_REPLAY.npz", prediction_Ah=replay)
                del restored
        finally:
            new_json(directory / (information + "_CALL_LEDGER.json"), ledger)
        del model
        runtime.release()
    return dict(comparison_max_absolute_Ah=differences,
                maximum_absolute_Ah=max(differences.values(), default=0.),
                context_fits=sum(r["operation"] == "fit" and r["status"] == "COMPLETE" for r in ledger),
                predict_calls=sum(r["operation"] == "predict" and r["status"] == "COMPLETE" for r in ledger),
                call_ledger=ledger, parameters_unchanged=True)


def prepare(private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC):
    p, u = Path(private_root).resolve(), Path(public_root).resolve()
    p.mkdir(parents=True, exist_ok=True)
    u.mkdir(parents=True, exist_ok=True)
    new_json(p / "PREPARE_CLAIM.json", dict(artificial_only=True, tabpfn_fits=0, model_forwards=0))
    assets = check_assets()
    fixtures, invariants = synthetic_fixtures()
    fixture_files = {}
    for information, data in fixtures.items():
        relative = information + "_CONTEXT.npz"
        np.savez_compressed(p / relative, **data)
        fixture_files[relative] = sha(p / relative)
    lock = dict(schema="KIM_TABPFN_ARTIFICIAL_QUALIFICATION_LOCK_V1", identity=identity(), contract=CONTRACT,
                assets=assets, checkpoint_path=str(MODEL_PATH.resolve()), source_root=str(SOURCE_ROOT.resolve()),
                fixture_files=fixture_files, feature_invariants=invariants,
                synthetic_array_sha256={i: {k: array_sha(v) for k, v in data.items()} for i, data in fixtures.items()},
                actual_source_products_read=0, actual_capacity_labels_read=0)
    new_json(p / "LOCK.json", lock)
    public = {k: v for k, v in lock.items() if k not in ("checkpoint_path", "source_root")}
    public.update(status="PREPARED_ARTIFICIAL_ONLY_NOT_EXECUTED", private_lock_sha256=sha(p / "LOCK.json"))
    new_json(u / "QUALIFICATION_LOCK.json", public)
    return public


def run(private_root, public_root, *, published_lock_sha256):
    p, u = Path(private_root).resolve(), Path(public_root).resolve()
    if sha(u / "QUALIFICATION_LOCK.json") != published_lock_sha256:
        raise QualificationBlocked("EXPLICIT_PUBLISHED_QUALIFICATION_LOCK_SHA_REQUIRED")
    lock, public = read_json(p / "LOCK.json"), read_json(u / "QUALIFICATION_LOCK.json")
    if (lock["identity"] != identity() or lock["contract"] != CONTRACT
            or public["private_lock_sha256"] != sha(p / "LOCK.json")
            or lock["assets"] != check_assets(lock["checkpoint_path"], lock["source_root"])):
        raise QualificationBlocked("ARTIFICIAL_QUALIFICATION_IDENTITY_DRIFT")
    new_json(p / "CLAIM.json", dict(single_attempt=True, published_lock_sha256=published_lock_sha256))
    runtime, stage = None, "FIXED_ARTIFICIAL_CONTEXT_LOAD"
    try:
        fixtures = {}
        for info in INFOS:
            name = info + "_CONTEXT.npz"
            if sha(p / name) != lock["fixture_files"][name]:
                raise QualificationBlocked("ARTIFICIAL_CONTEXT_HASH_DRIFT")
            with np.load(p / name, allow_pickle=False) as pack:
                fixtures[info] = {k: np.asarray(pack[k]) for k in pack.files}
        stage = "OFFLINE_FIXED_RUNTIME_AND_FOUR_CONTEXT_EXERCISE"
        runtime = TabPFNRuntime(lock["checkpoint_path"], lock["source_root"])
        with runtime:
            result = exercise_contexts(fixtures, p, runtime)
            observed = runtime.snapshot()
        if (result["context_fits"] != 4 or result["predict_calls"] != 17
                or observed["model_forward_attempts"] != 136 or observed["model_forwards_completed"] != 136
                or observed["blocked_network_attempts"] != 0 or observed["forbidden_learning_attempts"] != 0):
            raise QualificationBlocked("QUALIFICATION_FINAL_CALL_BUDGET_OR_RUNTIME_GUARD")
        receipt = dict(schema="KIM_TABPFN_ARTIFICIAL_QUALIFICATION_RESULT_V1", status="PASS_ARTIFICIAL_QUALIFICATION",
                       result=result, runtime=observed, feature_invariants=lock["feature_invariants"],
                       qualification_lock_sha256=sha(u / "QUALIFICATION_LOCK.json"), private_lock_sha256=sha(p / "LOCK.json"),
                       checkpoint_sha256=MODEL_SHA, script_sha256=sha(__file__), actual_source_products_read=0,
                       actual_capacity_labels_read=0, formal_contexts_started=0, optimizer_updates=0,
                       scope="finite artificial interface/query/persistence qualification, not model quality or universal independence")
        new_json(p / "DONE.json", receipt)
        new_json(u / "QUALIFICATION_RESULT.json", receipt)
        return receipt
    except Exception as exc:
        observed = runtime.snapshot() if runtime is not None else {}
        new_json(p / "FAILURE.json", dict(status="HALT_NO_AUTOMATIC_RETRY", stage=stage,
                                         error_class=type(exc).__name__, error=str(exc), runtime=observed))
        new_json(u / "QUALIFICATION_FAILURE.json", dict(status="HALT_NO_AUTOMATIC_RETRY", stage=stage,
                 error_class=type(exc).__name__, reason=str(exc) if isinstance(exc, QualificationBlocked) else "RUNTIME_FAILURE_PRIVATE_DETAILS_RETAINED",
                 runtime=observed, formal_contexts_started=0, actual_capacity_labels_read=0,
                 qualification_lock_sha256=published_lock_sha256))
        raise


def verify_pass(private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC):
    """Read only qualification JSON/hash bindings, never arrays or models."""
    p, u = Path(private_root), Path(public_root)
    lock = read_json(p / "LOCK.json")
    public_lock = read_json(u / "QUALIFICATION_LOCK.json")
    result, done = read_json(u / "QUALIFICATION_RESULT.json"), read_json(p / "DONE.json")
    runtime = result.get("runtime", {})
    if (result != done or result.get("status") != "PASS_ARTIFICIAL_QUALIFICATION"
            or lock.get("identity") != identity() or lock.get("contract") != CONTRACT
            or public_lock.get("private_lock_sha256") != sha(p / "LOCK.json")
            or result.get("qualification_lock_sha256") != sha(u / "QUALIFICATION_LOCK.json")
            or result.get("private_lock_sha256") != sha(p / "LOCK.json")
            or result.get("checkpoint_sha256") != MODEL_SHA
            or result.get("result", {}).get("context_fits") != 4
            or result.get("result", {}).get("predict_calls") != 17
            or result.get("result", {}).get("maximum_absolute_Ah", float("inf")) > TOLERANCE_AH
            or result.get("result", {}).get("parameters_unchanged") is not True
            or runtime.get("model_forward_attempts") != 136 or runtime.get("model_forwards_completed") != 136
            or runtime.get("blocked_network_attempts") != 0 or runtime.get("forbidden_learning_attempts") != 0
            or runtime.get("context_fits_completed") != 4 or runtime.get("predicts_completed") != 17
            or result.get("formal_contexts_started") != 0 or result.get("actual_capacity_labels_read") != 0):
        raise QualificationBlocked("COMPLETED_ARTIFICIAL_QUALIFICATION_REQUIRED")
    return dict(qualification_public_lock_sha256=sha(u / "QUALIFICATION_LOCK.json"),
                qualification_result_sha256=sha(u / "QUALIFICATION_RESULT.json"),
                qualification_private_done_sha256=sha(p / "DONE.json"),
                qualification_private_lock_sha256=sha(p / "LOCK.json"),
                fixed_checkpoint_sha256=MODEL_SHA, constructor_contract=CONTRACT,
                runtime_versions=runtime.get("versions", {}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--execute-once", action="store_true")
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--public-root", type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument("--published-lock-sha256")
    args = parser.parse_args(argv)
    if args.prepare:
        result = prepare(args.private_root, args.public_root)
    elif args.execute_once:
        result = run(args.private_root, args.public_root, published_lock_sha256=args.published_lock_sha256)
    else:
        result = dict(status="PLAN_ONLY_ZERO_FIT_FORWARD", contract=CONTRACT)
    print(json.dumps({k: v for k, v in result.items() if k in ("status", "contract", "optimizer_updates")}))


if __name__ == "__main__":
    main()
