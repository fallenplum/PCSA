"""One-shot, source-only Kim baseline scheduler. Importing performs no data I/O.

prepare fits nothing. A unit decodes only its outer fitting-side TARGETS files.
This entry exports a prediction-freeze manifest, never scores outer-held labels.
Git publication and the later scoring barrier are supervised by the controller.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
from typing import Any

import numpy as np
import sklearn
import torch

import kim_operation_baseline_core as core
import kim_operation_training as training

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PRIVATE = REPO / ".cache/autonomous_research_20261020/kim_operation_source_v1/baselines"
DEFAULT_PUBLIC = REPO / "results/autonomous_research_20261020/kim_operation_source_v1/baselines"
PROTOCOL = REPO / "report/autonomous_research_20261020/kim_operation_source_v1/PROTOCOL.md"
OUTER_SALT = "PCSA_KIM_ORDER_OOF_V1_20261021"
INNER_SALT = "PCSA_KIM_ORDER_INNER_V1_20261021"
INPUT_KEYS = ("q_history", "q_mask", "di", "di_mask", "past_plan", "future_plan")
EXPECTED_SHARED_FITS = 144


def sha(path: Path) -> str:
    return training.sha(path)


def digest_object(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def new_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def replace_json(path: Path, value: Any) -> None:
    # Only private evolving execution ledgers use replacement, never locks/receipts.
    training.write_json(path, value)


def identity() -> dict[str, str]:
    paths = [Path(__file__), REPO / "scripts/kim_operation_baseline_core.py",
             REPO / "scripts/kim_operation_training.py", PROTOCOL,
             REPO / "tests/test_kim_operation_source_runner.py",
             REPO / "scripts/kim_operation_metrics.py",
             REPO / "scripts/score_kim_operation_source_baselines.py",
             REPO / "scripts/orchestrate_kim_operation_source_baselines.py",
             REPO / "tests/test_kim_operation_metrics.py",
             REPO / "tests/test_kim_operation_source_scorer.py"]
    return {str(p.relative_to(REPO)).replace("\\", "/"): sha(p) for p in paths}


def execution_environment() -> dict[str, Any]:
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, sklearn=sklearn.__version__,
                torch_cpu_threads_at_prepare=torch.get_num_threads(),
                registered_training_cpu_threads=1)


def safe_product_path(root: Path, relative: str) -> Path:
    p = Path(relative)
    if p.is_absolute() or not relative or ".." in p.parts:
        raise ValueError("PRODUCT_PATH_MUST_BE_SAFE_RELATIVE")
    resolved = (root / p).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("PRODUCT_PATH_ESCAPES_ROOT")
    return resolved


def checked_cases(cases: Any) -> list[dict[str, Any]]:
    if not isinstance(cases, list) or len(cases) != 72:
        raise ValueError("REQUIRE_ALL_72_SOURCE_CASES")
    result, seen = [], set()
    for raw in cases:
        c = dict(raw)
        for key in ("uid", "group", "first_category", "order", "prefix_input_path", "target_path",
                    "input_sha256", "target_sha256"):
            if not isinstance(c.get(key), str) or not c[key]:
                raise ValueError("INVALID_CASE_METADATA")
        if c["uid"] in seen or c["order"] not in set(map("".join, itertools.permutations("LMFH"))):
            raise ValueError("DUPLICATE_CASE_OR_INVALID_ORDER")
        if c["first_category"] != c["order"][0] or type(c.get("rep")) is not int or c["rep"] not in (1, 2, 3):
            raise ValueError("INVALID_FIRST_CATEGORY_OR_REPLICATE")
        for key in ("input_sha256", "target_sha256"):
            if len(c[key]) != 64 or any(x not in "0123456789abcdef" for x in c[key]):
                raise ValueError("INVALID_CASE_ARTIFACT_SHA")
        seen.add(c["uid"])
        result.append(c)
    groups = defaultdict(list)
    for c in result:
        groups[c["group"]].append(c)
    if len(groups) != 24 or {x["order"] for x in result} != set(map("".join, itertools.permutations("LMFH"))):
        raise ValueError("REQUIRE_24_COMPLETE_ORDERS")
    for values in groups.values():
        if len(values) != 3 or len({x["order"] for x in values}) != 1 or {x["rep"] for x in values} != {1, 2, 3}:
            raise ValueError("ORDER_GROUP_NOT_COMPLETE_TRIPLICATE")
    if len({c["prefix_input_path"] for c in result}) != 72 or len({c["target_path"] for c in result}) != 72:
        raise ValueError("CASE_ARTIFACT_PATHS_NOT_UNIQUE")
    return sorted(result, key=lambda c: c["uid"])


def split_groups(cases: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    orders = {c["group"]: c["order"] for c in cases}
    outer = {}
    for letter in "LMFH":
        groups = [g for g, order in orders.items() if order[0] == letter]
        groups.sort(key=lambda g: hashlib.sha256(f"{OUTER_SALT}|{orders[g]}".encode()).hexdigest())
        if len(groups) != 6:
            raise ValueError("FIRST_CATEGORY_REQUIRES_SIX_ORIGINAL_GROUPS")
        outer.update({g: rank % 3 for rank, g in enumerate(groups)})
    inner = {}
    for fold in range(3):
        mapping = {}
        for letter in "LMFH":
            groups = [g for g, order in orders.items() if order[0] == letter and outer[g] != fold]
            groups.sort(key=lambda g: hashlib.sha256(
                f"{INNER_SALT}|{fold}|{orders[g]}".encode()).hexdigest())
            if len(groups) != 4:
                raise ValueError("INNER_FIRST_CATEGORY_REQUIRES_FOUR_GROUPS")
            mapping.update({g: rank % 2 for rank, g in enumerate(groups)})
        inner[str(fold)] = mapping
    return outer, inner


def make_units() -> list[dict[str, Any]]:
    units = []
    settings = [("RIDGE", 2024), ("ET", 2024), ("MLP", 42), ("MLP", 3407), ("GRU", 42), ("GRU", 3407)]
    for fold in range(3):
        for information in ("H", "HDI"):
            for family, seed in settings:
                units.append(dict(unit=f"U{len(units)+1:03d}", fold=fold, information=information,
                                  family=family, seed=seed,
                                  expected_fits={"RIDGE": 7, "ET": 5, "MLP": 3, "GRU": 3}[family]))
    if len(units) != 36 or sum(u["expected_fits"] for u in units) != EXPECTED_SHARED_FITS:
        raise ValueError("REGISTERED_UNIT_BUDGET_BROKEN")
    return units


def expected_job_tags(family: str) -> list[str]:
    if family in ("RIDGE", "ET"):
        n_candidates = 3 if family == "RIDGE" else 2
        return [f"C{ci}_I{inf}" for ci in range(n_candidates) for inf in range(2)] + ["FINAL"]
    if family in ("MLP", "GRU"):
        return ["I0", "I1", "FINAL"]
    raise ValueError("UNREGISTERED_JOB_FAMILY")


def load_inputs(cases: list[dict[str, Any]], product_root: Path) -> core.PrefixInputs:
    values = {k: [] for k in INPUT_KEYS}
    for c in cases:
        path = safe_product_path(product_root, c["prefix_input_path"])
        if sha(path) != c["input_sha256"]:
            raise ValueError("INPUT_PRODUCT_HASH_MISMATCH")
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(INPUT_KEYS):
                raise ValueError("INPUT_KEYS_MUST_EXCLUDE_TARGETS")
            for k in INPUT_KEYS:
                a = np.asarray(data[k])
                if a.shape[0:1] != (1,):
                    raise ValueError("INPUT_PRODUCT_REQUIRES_SINGLE_CELL_BATCH")
                values[k].append(a)
    return core.PrefixInputs(**{k: np.concatenate(v, axis=0) for k, v in values.items()})


def load_targets(cases: list[dict[str, Any]], product_root: Path, *, allowed_ids: set[str]) -> tuple[np.ndarray, np.ndarray]:
    # Role check MUST happen for the complete requested set before np.load.
    if not cases or not {c["uid"] for c in cases}.issubset(allowed_ids):
        raise ValueError("HELDOUT_TARGET_ROLE_REFUSED_BEFORE_OPEN")
    targets, masks = [], []
    for c in cases:
        path = safe_product_path(product_root, c["target_path"])
        if sha(path) != c["target_sha256"]:
            raise ValueError("TARGET_PRODUCT_HASH_MISMATCH")
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"capacity_Ah", "mask"}:
                raise ValueError("TARGET_PRODUCT_KEYS")
            y, mask = np.asarray(data["capacity_Ah"], dtype=np.float64), np.asarray(data["mask"])
            if y.shape != (1, 20) or mask.shape != y.shape or mask.dtype != np.bool_:
                raise ValueError("TARGET_PRODUCT_SHAPE_OR_MASK_DTYPE")
            if not np.isfinite(y[mask]).all() or (y[mask] <= 0).any():
                raise ValueError("INVALID_SUPPORTED_TARGET_PRODUCT")
            targets.append(np.where(mask, y, 0.0))
            masks.append(mask)
    return np.concatenate(targets), np.concatenate(masks)


def _verify_products(cases: list[dict[str, Any]], product_root: Path) -> None:
    for c in cases:
        for path_key, sha_key in (("prefix_input_path", "input_sha256"), ("target_path", "target_sha256")):
            if sha(safe_product_path(product_root, c[path_key])) != c[sha_key]:
                raise ValueError("OPAQUE_PRODUCT_SHA_MISMATCH")


def prepare(product_root: Path, private_root: Path, public_root: Path) -> dict[str, Any]:
    product_root, private_root, public_root = map(lambda p: Path(p).resolve(), (product_root, private_root, public_root))
    private_root.mkdir(parents=True, exist_ok=True)
    public_root.mkdir(parents=True, exist_ok=True)
    new_json(private_root / "PREPARE_CLAIM.json", {"single_attempt": True, "scaler_fits": 0, "shared_fits": 0})
    try:
        cases_path = product_root / "CASES.json"
        completion_path = product_root / "PRODUCTS_COMPLETION.json"
        completion = read_json(completion_path)
        if (completion.get("status") != "PASS" or completion.get("source_cells") != 72
                or completion.get("source_groups") != 24 or completion.get("cases_sha256") != sha(cases_path)):
            raise ValueError("ALL_SOURCE_PRODUCTS_REQUIRE_COMPLETION_QUALIFICATION")
        cases = checked_cases(read_json(cases_path))
        _verify_products(cases, product_root)
        inputs = load_inputs(cases, product_root)
        # Independent planned-recipe check, no target decoding or fitted statistics.
        plans = np.concatenate((inputs.past_plan, inputs.future_plan), axis=1)
        mapping = {}
        for c, plan in zip(cases, plans):
            for j, index in enumerate(plan):
                letter = c["order"][j // 6]
                if letter in mapping and mapping[letter] != int(index):
                    raise ValueError("CASE_PLAN_RECIPE_OR_IDENTITY_MISMATCH")
                mapping[letter] = int(index)
        if set(mapping) != set("LMFH") or set(mapping.values()) != {0, 1, 2, 3}:
            raise ValueError("PLAN_CATEGORY_MAPPING_NOT_BIJECTIVE")
        outer, inner = split_groups(cases)
        units = make_units()
        for c in cases:
            c["fold"] = outer[c["group"]]
        inits = {}
        for family in ("MLP", "GRU"):
            for seed in (42, 3407):
                model = core.build_model(family, seed)
                inits[f"{family}_{seed}"] = {"parameter_count": core.parameter_count(model),
                                              "complete_initial_state_sha256": core.state_dict_sha256(model)}
        lock = {"schema": "KIM_SOURCE_BASELINE_LOCK_V1", "identity": identity(),
                "execution_environment": execution_environment(),
                "real_debug_optimizer_updates": 0,
                "product_root": str(product_root), "cases_sha256": sha(cases_path),
                "completion_sha256": sha(completion_path), "cases": cases,
                "source_coordinate_contract": {"clock_policy": completion.get("clock_policy", "unspecified"),
                     "physical_chronology_certified": False,
                     "source_scope_sha256": completion.get("source_scope_sha256"),
                     "claim_scope": "provided_record_order_capacity_forecast_only"},
                "outer_group_folds": outer, "inner_group_folds": inner,
                "outer_salt": OUTER_SALT, "inner_salt": INNER_SALT,
                "plan_category_mapping": mapping, "units": units, "initializations": inits,
                "shared_fit_budget": 144, "scaler_fit_budget": 144,
                "inner_fit_budget": 108, "final_fit_budget": 36,
                "prepare_shared_fits": 0, "prepare_scaler_fits": 0,
                "target_decodes_during_prepare": 0,
                "architectures": {"MLP": "133->173 ReLU->173 ReLU->1 linear zero head",
                                  "GRU": "initial46->64 ReLU->128 linear; 2x64 GRU; embedding4x16; token23; linear zero head"},
                "neural_fit_parameters": {"device": "CPU", "dtype": "FP32", "threads": 1,
                     "optimizer": "AdamW", "learning_rate": .001, "weight_decay": .0001,
                     "batch_size": 16, "max_epochs": 300, "patience": 30, "clip_norm": 1.,
                     "batch_loss": "sum(per_cell_masked_MSE*global_group_cell_weights)*Ntotal/Nbatch",
                     "scheduler": None, "dropout": 0., "selection": "source-group-MAE-Ah"},
                "classical_parameters": {"RIDGE": {"alpha": [.01, 1., 100.], "solver": "svd"},
                     "ET": {"trees": 256, "max_features": 1., "max_depth": 12,
                            "min_samples_leaf": [3, 10], "seed": 2024, "jobs": 1}},
                "synthetic_fixture_optimizer_updates": 0}
        new_json(private_root / "LOCK.json", lock)
        public = {k: lock[k] for k in ("schema", "identity", "units", "initializations", "shared_fit_budget",
                                      "scaler_fit_budget", "inner_fit_budget", "final_fit_budget",
                                      "prepare_shared_fits", "prepare_scaler_fits", "target_decodes_during_prepare",
                                      "architectures", "neural_fit_parameters", "classical_parameters",
                                      "outer_salt", "inner_salt", "execution_environment",
                                      "real_debug_optimizer_updates")}
        public.update(status="PREPARED_NOT_TRAINED", source_cells=72, source_groups=24,
                      source_coordinate_contract=lock["source_coordinate_contract"],
                      outer_folds=3, inner_folds=2, per_outer_held_cells=24,
                      cases_metadata_sha256=lock["cases_sha256"],
                      source_completion_sha256=lock["completion_sha256"],
                      private_lock_sha256=sha(private_root / "LOCK.json"))
        new_json(public_root / "EXECUTION_LOCK.json", public)
        return public
    except Exception as exc:
        new_json(private_root / "PREPARE_FAILURE.json", {"error_class": type(exc).__name__, "error": str(exc)})
        raise


def verified_lock(private_root: Path, public_root: Path) -> dict[str, Any]:
    lock_path = private_root / "LOCK.json"
    lock, public = read_json(lock_path), read_json(public_root / "EXECUTION_LOCK.json")
    if public.get("private_lock_sha256") != sha(lock_path) or lock.get("identity") != identity():
        raise ValueError("EXECUTION_IDENTITY_DRIFT")
    environment = execution_environment()
    if any(lock.get("execution_environment", {}).get(key) != environment[key]
           for key in ("python", "torch", "numpy", "sklearn")):
        raise ValueError("EXECUTION_SOFTWARE_VERSION_DRIFT")
    root = Path(lock["product_root"])
    if sha(root / "CASES.json") != lock["cases_sha256"] or sha(root / "PRODUCTS_COMPLETION.json") != lock["completion_sha256"]:
        raise ValueError("SOURCE_PRODUCT_METADATA_DRIFT")
    _verify_products(lock["cases"], root)  # Opaque bytes only, including held target files.
    if lock["units"] != make_units():
        raise ValueError("FROZEN_UNIT_LIST_DRIFT")
    return lock


def verify_completed(unit: dict[str, Any], private_root: Path, public_root: Path) -> dict[str, Any]:
    directory = private_root / "units" / unit["unit"]
    done_path = directory / "DONE.json"
    receipt_path = public_root / "units" / f"{unit['unit']}.json"
    done, receipt = read_json(done_path), read_json(receipt_path)
    if (receipt.get("private_done_sha256") != sha(done_path) or done.get("unit_spec") != unit
            or done.get("private_lock_sha256") != sha(private_root / "LOCK.json")
            or done.get("status") != "COMPLETE" or receipt.get("status") != "COMPLETE"):
        raise ValueError("COMPLETED_UNIT_RECEIPT_MISMATCH")
    for relative, expected in done["artifacts"].items():
        if sha(safe_product_path(directory, relative)) != expected:
            raise ValueError("COMPLETED_UNIT_ARTIFACT_DRIFT")
    if done["completed_shared_fits"] != unit["expected_fits"] or done["scaler_fits"] != unit["expected_fits"]:
        raise ValueError("COMPLETED_UNIT_BUDGET_MISMATCH")
    ledger = read_json(directory / "FIT_LEDGER.json")
    if [j.get("job") for j in ledger] != expected_job_tags(unit["family"]):
        raise ValueError("COMPLETED_UNIT_JOB_LIST_MISMATCH")
    for job in ledger:
        fit_done = directory / "fits" / job["job"] / "FIT_DONE.json"
        if (job.get("status") != "COMPLETE" or job.get("fit_done_sha256") != sha(fit_done)
                or job.get("result") != read_json(fit_done)
                or job["result"].get("shared_predictor_fit_attempts") != 1
                or job["result"].get("completed_shared_predictor_fits") != 1
                or job["result"].get("scaler_fits") != 1):
            raise ValueError("COMPLETED_FIT_LEDGER_MISMATCH")
    for key in ("optimizer_updates", "completed_epochs"):
        if done.get(key) != sum(j["result"].get(key, 0) for j in ledger):
            raise ValueError("COMPLETED_FIT_ACCOUNTING_MISMATCH")
    if receipt.get("predictions_sha256") != sha(directory / "PREDICTIONS.npz"):
        raise ValueError("PUBLIC_GRID_HASH_MISMATCH")
    for key in ("completed_shared_fits", "attempted_shared_fits", "scaler_fits", "optimizer_updates",
                "completed_epochs", "heldout_target_decodes", "prediction_cells", "prediction_slots",
                "final_model_parameter_count", "initial_state_sha256"):
        if receipt.get(key) != done.get(key):
            raise ValueError("PUBLIC_PRIVATE_ACCOUNTING_MISMATCH")
    return receipt


def _selected_groups_score(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray,
                           cases: list[dict[str, Any]]) -> dict[str, float]:
    _, groups = training.validation_mae(prediction, target, mask, [c["group"] for c in cases])
    if set(groups) != {c["group"] for c in cases}:
        raise ValueError("EMPTY_INNER_GROUP_SUPPORT_NO_REBALANCING")
    return groups


def run_unit(unit_id: str, private_root: Path, public_root: Path, *, published_lock_sha256: str) -> dict[str, Any]:
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    if published_lock_sha256 != sha(public_root / "EXECUTION_LOCK.json"):
        raise ValueError("EXPLICIT_PUBLISHED_EXECUTION_LOCK_SHA_REQUIRED")
    lock = verified_lock(private_root, public_root)
    registered = [u for u in lock["units"] if u["unit"] == unit_id]
    if len(registered) != 1:
        raise ValueError("UNREGISTERED_UNIT")
    unit = registered[0]
    directory = private_root / "units" / unit_id
    if (directory / "DONE.json").exists():
        receipt = verify_completed(unit, private_root, public_root)
        return {"status": "VERIFIED_COMPLETION_SKIPPED", "receipt": receipt, "new_fit_attempts": 0}
    directory.mkdir(parents=True, exist_ok=True)
    new_json(directory / "CLAIM.json", {"unit_spec": unit, "private_lock_sha256": sha(private_root / "LOCK.json"),
                                         "automatic_retry": False})
    ledger, stage = [], "ROLE_PARTITION"
    try:
        product_root = Path(lock["product_root"])
        fitting = [c for c in lock["cases"] if c["fold"] != unit["fold"]]
        held = [c for c in lock["cases"] if c["fold"] == unit["fold"]]
        allowed_ids = {c["uid"] for c in fitting}
        if len(fitting) != 48 or len(held) != 24 or allowed_ids.intersection(c["uid"] for c in held):
            raise ValueError("OUTER_SPLIT_IDENTITY_OR_SUPPORT")
        stage = "FITTING_ROLE_TARGET_DECODE"
        y, mask = load_targets(fitting, product_root, allowed_ids=allowed_ids)
        all_inputs = load_inputs(fitting, product_root)
        held_inputs = load_inputs(held, product_root)
        inner = lock["inner_group_folds"][str(unit["fold"])]

        def fit_one(tag: str, train_indices: list[int], prediction_indices: list[int] | None,
                    *, candidate=None, inner_selection=False, fixed_epochs=None):
            nonlocal stage
            stage = "FIT_" + tag
            train_cases = [fitting[i] for i in train_indices]
            kwargs = dict(family=unit["family"], information=unit["information"], seed=unit["seed"],
                          candidate=candidate, train_inputs=all_inputs.subset(train_indices),
                          train_target=y[train_indices], train_mask=mask[train_indices],
                          train_groups=[c["group"] for c in train_cases], train_ids=[c["uid"] for c in train_cases],
                          predict_inputs=held_inputs if prediction_indices is None else all_inputs.subset(prediction_indices),
                          directory=directory / "fits" / tag)
            if inner_selection:
                kwargs.update(validation_inputs=all_inputs.subset(prediction_indices),
                              validation_target=y[prediction_indices], validation_mask=mask[prediction_indices],
                              validation_groups=[fitting[i]["group"] for i in prediction_indices])
            if fixed_epochs is not None:
                kwargs["fixed_epochs"] = fixed_epochs
            ledger.append(dict(job=tag, status="ATTEMPT_STARTED", fitting_cells=len(train_cases),
                               prediction_cells=24 if prediction_indices is None else len(prediction_indices)))
            replace_json(directory / "FIT_LEDGER.json", ledger)
            result, prediction = training.fit_job(**kwargs)
            if result.get("shared_predictor_fit_attempts") != 1 or result.get("completed_shared_predictor_fits") != 1:
                raise ValueError("FIT_JOB_ACCOUNTING_MISMATCH")
            if result.get("scaler_fits") != 1:
                raise ValueError("ONE_SCALER_FIT_PER_JOB_REQUIRED")
            if result.get("exact_checkpoint_replay") is not True:
                raise ValueError("FIT_JOB_REPLAY_REQUIRED")
            if unit["family"] in ("MLP", "GRU"):
                expected = lock["initializations"][f"{unit['family']}_{unit['seed']}"]
                if (result.get("parameter_count") != expected["parameter_count"]
                        or result.get("initial_state_sha256") != expected["complete_initial_state_sha256"]):
                    raise ValueError("COMPLETE_NEURAL_INITIALIZATION_DRIFT")
            ledger[-1].update(status="COMPLETE", result=result,
                              fit_done_sha256=sha(directory / "fits" / tag / "FIT_DONE.json"))
            replace_json(directory / "FIT_LEDGER.json", ledger)
            return result, np.asarray(prediction, dtype=np.float64)

        splits = []
        for inner_fold in range(2):
            ti = [i for i, c in enumerate(fitting) if inner[c["group"]] != inner_fold]
            vi = [i for i, c in enumerate(fitting) if inner[c["group"]] == inner_fold]
            if len(ti) != 24 or len(vi) != 24:
                raise ValueError("FIXED_INNER_SPLIT_NOT_24_AND_24")
            splits.append((ti, vi))
        if unit["family"] in ("RIDGE", "ET"):
            candidates = [0.01, 1.0, 100.0] if unit["family"] == "RIDGE" else [3, 10]
            scores = []
            for ci, candidate in enumerate(candidates):
                by_group = {}
                for inf, (ti, vi) in enumerate(splits):
                    _, prediction = fit_one(f"C{ci}_I{inf}", ti, vi, candidate=candidate)
                    groups = _selected_groups_score(prediction, y[vi], mask[vi], [fitting[i] for i in vi])
                    if set(by_group).intersection(groups):
                        raise ValueError("INNER_GROUP_REPEATED")
                    by_group.update(groups)
                if len(by_group) != 16:
                    raise ValueError("INNER_GROUP_COUNT_DRIFT")
                scores.append(float(np.mean(list(by_group.values()))))
            best = min(range(len(candidates)), key=lambda i: (scores[i], i))
            selection = dict(candidate=candidates[best], candidate_group_mae_Ah=scores,
                             tie_break="registered_candidate_order", selected_epochs=None)
            final_result, prediction = fit_one("FINAL", list(range(48)), None, candidate=candidates[best])
        else:
            epochs = []
            inner_mae = []
            for inf, (ti, vi) in enumerate(splits):
                result, _ = fit_one(f"I{inf}", ti, vi, inner_selection=True)
                epoch = result.get("best_epoch")
                if type(epoch) is not int or not 1 <= epoch <= 300:
                    raise ValueError("INVALID_INNER_SELECTED_EPOCH")
                epochs.append(epoch)
                history = read_json(directory / "fits" / f"I{inf}" / "HISTORY.json")
                selected = [row for row in history if row.get("epoch") == epoch]
                if len(selected) != 1 or not np.isfinite(selected[0].get("source_validation_mae_Ah", np.nan)):
                    raise ValueError("SELECTED_INNER_VALIDATION_HISTORY_REQUIRED")
                inner_mae.append(float(selected[0]["source_validation_mae_Ah"]))
            fixed_epochs = math.ceil(sum(epochs) / 2)
            selection = dict(candidate=None, inner_best_epochs=epochs, selected_epochs=fixed_epochs,
                             inner_source_validation_mae_Ah=inner_mae,
                             selection_rule="ceil_mean_of_two_inner_best_epochs")
            final_result, prediction = fit_one("FINAL", list(range(48)), None, fixed_epochs=fixed_epochs)
        stage = "FINAL_PREDICTION_FREEZE"
        if prediction.shape != (24, 20) or not np.isfinite(prediction).all():
            raise ValueError("FINAL_GRID_SHAPE_OR_NONFINITE")
        if ([j["job"] for j in ledger] != expected_job_tags(unit["family"])
                or len(ledger) != unit["expected_fits"] or any(j["status"] != "COMPLETE" for j in ledger)):
            raise ValueError("UNIT_SHARED_FIT_BUDGET_MISMATCH")
        new_json(directory / "SELECTION.json", selection)
        new_json(directory / "HELDOUT_CASES.json", [{k: c[k] for k in
                  ("uid", "group", "first_category", "fold", "rep", "order")} for c in held])
        np.savez_compressed(directory / "PREDICTIONS.npz", prediction_Ah=prediction)
        artifacts = {str(p.relative_to(directory)).replace("\\", "/"): sha(p)
                     for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "DONE.json"}
        done = dict(status="COMPLETE", unit_spec=unit, private_lock_sha256=sha(private_root / "LOCK.json"),
                    completed_shared_fits=len(ledger), attempted_shared_fits=len(ledger),
                    scaler_fits=sum(j["result"].get("scaler_fits", 0) for j in ledger),
                    optimizer_updates=sum(j["result"].get("optimizer_updates", 0) for j in ledger),
                    completed_epochs=sum(j["result"].get("completed_epochs", 0) for j in ledger),
                    final_model_parameter_count=final_result.get("parameter_count"),
                    initial_state_sha256=final_result.get("initial_state_sha256"),
                    heldout_target_decodes=0, prediction_cells=24, prediction_slots=20,
                    artifacts=artifacts)
        new_json(directory / "DONE.json", done)
        receipt = {k: done[k] for k in ("status", "completed_shared_fits", "attempted_shared_fits", "scaler_fits",
                    "optimizer_updates", "completed_epochs", "final_model_parameter_count", "initial_state_sha256",
                    "heldout_target_decodes", "prediction_cells", "prediction_slots")}
        receipt.update(unit_spec=unit, selected_candidate=selection["candidate"],
                       selected_epochs=selection["selected_epochs"],
                       selected_source_validation_mae_Ah=(scores[best] if unit["family"] in ("RIDGE", "ET")
                                                         else float(np.mean(inner_mae))),
                       private_done_sha256=sha(directory / "DONE.json"),
                       predictions_sha256=sha(directory / "PREDICTIONS.npz"),
                       private_lock_sha256=done["private_lock_sha256"])
        new_json(public_root / "units" / f"{unit_id}.json", receipt)
        return receipt
    except Exception as exc:
        failure = {"status": "HALT_NO_AUTOMATIC_RETRY", "stage": stage,
                   "error_class": type(exc).__name__, "error": str(exc),
                   "attempted_fit_jobs": len(ledger), "completed_fit_jobs": sum(j["status"] == "COMPLETE" for j in ledger)}
        new_json(directory / "FAILURE.json", failure)
        new_json(public_root / "failures" / f"{unit_id}.json", {k: failure[k] for k in
                  ("status", "stage", "error_class", "attempted_fit_jobs", "completed_fit_jobs")})
        raise


def verify_complete(private_root: Path, public_root: Path) -> dict[str, Any]:
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    lock = verified_lock(private_root, public_root)
    receipts = []
    for unit in lock["units"]:
        receipts.append(verify_completed(unit, private_root, public_root))
    if sum(r["completed_shared_fits"] for r in receipts) != 144 or sum(r["scaler_fits"] for r in receipts) != 144:
        raise ValueError("TOTAL_SHARED_FIT_BUDGET_MISMATCH")
    manifest = {"schema": "KIM_SOURCE_PREDICTION_FREEZE_V1", "status": "ALL_36_GRIDS_FROZEN_NOT_SCORED",
                "private_lock_sha256": sha(private_root / "LOCK.json"),
                "public_execution_lock_sha256": sha(public_root / "EXECUTION_LOCK.json"),
                "completed_final_units": 36, "completed_shared_fits": 144,
                "heldout_target_decodes_for_scoring": 0, "outer_test_evaluations": 0,
                "unit_receipt_sha256": {u["unit"]: sha(public_root / "units" / f"{u['unit']}.json") for u in lock["units"]},
                "grid_sha256": {u["unit"]: r["predictions_sha256"] for u, r in zip(lock["units"], receipts)},
                "publication_attestation_required_before_separate_scoring": True}
    path = public_root / "PREDICTION_FREEZE.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("EXISTING_PREDICTION_FREEZE_MISMATCH")
    else:
        new_json(path, manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--run-unit")
    group.add_argument("--plan-only", action="store_true")
    group.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--products-root", type=Path)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--public-root", type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument("--published-lock-sha256")
    args = parser.parse_args(argv)
    if args.plan_only:
        result = {"status": "PLAN_ONLY_ZERO_FITS", "units": make_units(), "shared_fit_budget": 144}
    elif args.prepare:
        if args.products_root is None:
            parser.error("--products-root is required with --prepare")
        result = prepare(args.products_root, args.private_root, args.public_root)
    elif args.run_unit:
        if args.published_lock_sha256 is None:
            parser.error("--published-lock-sha256 is required with --run-unit")
        if (args.products_root is not None and args.products_root.resolve()
                != Path(read_json(args.private_root / "LOCK.json")["product_root"]).resolve()):
            raise ValueError("CLI_PRODUCT_ROOT_DOES_NOT_MATCH_FROZEN_LOCK")
        result = run_unit(args.run_unit, args.private_root, args.public_root,
                          published_lock_sha256=args.published_lock_sha256)
    else:
        result = verify_complete(args.private_root, args.public_root)
    # Public summaries contain no case IDs, target values, or private locators.
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "HALT_NO_AUTOMATIC_RETRY", "error_class": type(exc).__name__}))
        raise SystemExit(1)
