"""Locked, one-shot K100 diagnosis of four existing source-validation exports.

No model, corpus numerical payload, outer prediction or checkpoint is loaded.
The original export's file_name/context_cycles queue is qualified in full before
ANY prediction, target or mask row is converted to a numerical array.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "outputs/hcr_v1/legacy_validation_audit"
PUBLIC = ROOT / "results/hcr_v1/P0/legacy_validation_audit"
LOCK = ROOT / "configs/hcr_v1/legacy_validation_read_lock.json"
BOUND = ("scripts/hcr_v1/legacy_validation_audit.py", "tests/test_hcr_v1_legacy_audit.py")
UNITS = (("HUST", 42), ("HUST", 2024), ("Stanford_2", 42), ("Stanford_2", 2024))
IDENTITY_FIELDS = frozenset({"file_name", "context_cycles"})
NUMERIC_FIELDS = frozenset({"prediction_normalized", "target_normalized", "mask"})
FIELDS = IDENTITY_FIELDS | NUMERIC_FIELDS
CORPUS_SHA = "431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d"
CONFIG_SHA = "7c3a85d67ee706051e332c6cebda0819e2e5179aceccb8f1f33a50c0bc0b9dbd"
FOLD_SHA = {
    "HUST": "468294f3e4f65a8e0b23dd5951b185f2cbff15303c68e9d1797b3f3f508605ee",
    "Stanford_2": "9dfdce5eee1e810c2bd76ddb72ea0662e8093b2a31385604cca4c2302270c8a8",
}
# tau=j-99 for the observed K100 anchor. j<=4999 implies tau<=4900.
WINDOWS = (
    ("full", 100, 5000, 1, 4900),
    ("tau_1_100", 100, 200, 1, 100),
    ("tau_101_500", 200, 600, 101, 500),
    ("tau_501_1000", 600, 1100, 501, 1000),
    ("tau_1001_2500", 1100, 2600, 1001, 2500),
    ("tau_2501_4999", 2600, 5000, 2501, 4999),
)
METRICS = ("mape_percent", "mae", "rmse", "bias", "mse", "level_mse",
           "centered_mse", "centered_rmse")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _header(stream):
    version = np.lib.format.read_magic(stream)
    need(version in {(1, 0), (2, 0)}, "UNSUPPORTED_NUMPY_HEADER_VERSION")
    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
              else np.lib.format.read_array_header_2_0)
    shape, fortran, dtype = reader(stream)
    need(bool(shape) and all(type(n) is int and n >= 0 for n in shape)
         and not fortran and not dtype.hasobject, "C_ORDER_NONOBJECT_ARRAY_REQUIRED")
    return tuple(shape), dtype, stream.tell()


def export_headers(path, expected_rows):
    """Only NPY headers are interpreted here; payload conversion remains zero."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        need(len(members) == len(set(members)) and
             set(members) == {field + ".npy" for field in FIELDS}, "EXACT_EXPORT_MEMBERS_REQUIRED")
        for field in sorted(FIELDS):
            with archive.open(field + ".npy") as stream:
                shape, dtype, offset = _header(stream)
            expected = (expected_rows,) if field in IDENTITY_FIELDS else (expected_rows, 5000)
            need(shape == expected, "ORIGINAL_EXPORT_SHAPE_CHANGED")
            if field == "file_name":
                need(dtype.kind in "US", "STRING_FILE_NAME_REQUIRED")
            elif field == "context_cycles":
                need(dtype.kind in "iu", "INTEGER_CONTEXT_REQUIRED")
            elif field == "mask":
                need(dtype.kind in "bu" and dtype.itemsize == 1, "ORIGINAL_BINARY_MASK_STORAGE_REQUIRED")
            else:
                need(dtype.kind == "f" and dtype.itemsize == 4, "ORIGINAL_FLOAT32_EXPORT_REQUIRED")
            result[field] = {"shape": list(shape), "dtype": dtype.str, "offset": offset}
    return result


def selected_rows(path, field, rows, headers, *, identity, ledger=None):
    """Seek/decompression may traverse skipped bytes; only chosen rows decode."""
    need(field in (IDENTITY_FIELDS if identity else NUMERIC_FIELDS), "FIELD_PHASE_NOT_ALLOWED")
    rows = list(rows)
    shape = tuple(headers[field]["shape"])
    need(len(rows) == len(set(rows)) and all(type(i) is int and 0 <= i < shape[0] for i in rows),
         "UNIQUE_IN_BOUNDS_ROWS_REQUIRED")
    values = {}
    with zipfile.ZipFile(path) as archive, archive.open(field + ".npy") as stream:
        actual_shape, dtype, offset = _header(stream)
        need(actual_shape == shape and dtype.str == headers[field]["dtype"]
             and offset == headers[field]["offset"], "HEADER_IDENTITY_CHANGED")
        row_shape = shape[1:]
        row_bytes = math.prod(row_shape) * dtype.itemsize
        if ledger is not None:
            ledger["payload_member_reads"][field] += 1
        for index in sorted(rows):
            stream.seek(offset + index * row_bytes)
            body = stream.read(row_bytes)
            need(len(body) == row_bytes, "TRUNCATED_SELECTED_EXPORT_ROW")
            values[index] = np.frombuffer(body, dtype=dtype).copy().reshape(row_shape)
            if ledger is not None:
                ledger["decoded_rows"][field] += 1
    return (np.stack([values[index] for index in rows]) if rows
            else np.empty((0, *shape[1:]), dtype=np.dtype(headers[field]["dtype"])))


def qualify_queue(names, contexts, val_names, train_names, outer_names):
    """Require exactly one row per (source-val battery,K), all K=1..100."""
    need(names.ndim == contexts.ndim == 1 and len(names) == len(contexts), "IDENTITY_VECTOR_SHAPE_CHANGED")
    need(contexts.dtype.kind in "iu", "INTEGER_CONTEXT_REQUIRED")
    ids = [str(value) for value in names.astype(str)]
    val, train, outer = set(val_names), set(train_names), set(outer_names)
    need(not (val & train or val & outer or train & outer), "OVERLAPPING_DECLARED_ROLES")
    need(len(ids) == 100 * len(val) and set(ids) == val
         and not (set(ids) & (train | outer)), "SOURCE_VALIDATION_QUEUE_MEMBERSHIP_CHANGED")
    pairs = [(name, int(k)) for name, k in zip(ids, contexts)]
    need(len(pairs) == len(set(pairs)) and
         set(pairs) == {(name, k) for name in val for k in range(1, 101)},
         "EXACT_ALL_K_QUEUE_REQUIRED")
    selected = [index for index, (_, k) in enumerate(pairs) if k == 100]
    return selected, [ids[index] for index in selected]


def validate_split(split, membership, fold):
    need(split.get("outer_test_dataset") == fold and split.get("hash_seed") == 20260908
         and split.get("optimization_seeds_share_this_split") == [42, 2024, 3407],
         "ORIGINAL_SPLIT_CONTRACT_REQUIRED")
    roles = {key: set(split[key]) for key in ("train", "val", "test")}
    need(all(len(split[key]) == len(roles[key]) for key in roles)
         and not (roles["train"] & roles["val"] or roles["train"] & roles["test"]
                  or roles["val"] & roles["test"]), "OVERLAPPING_OR_DUPLICATE_SPLIT_ROLES")
    names, domains = membership["names"], membership["domains"]
    need(len(names) == len(set(names)) == len(domains), "P0_MEMBERSHIP_IDENTITY_CHANGED")
    domain_map = dict(zip(names, domains))
    need(set.union(*roles.values()) <= set(domain_map), "UNKNOWN_SPLIT_MEMBER")
    need({names[i] for i in membership["train"]} == roles["train"]
         and {names[i] for i in membership["val"]} == roles["val"]
         and set(membership["source"]) == set(membership["train"]) | set(membership["val"]),
         "P0_SOURCE_ROLES_CHANGED")
    li = set.union(*roles.values())
    need(roles["test"] == {name for name in li if domain_map[name] == fold}, "OUTER_METADATA_ROLE_CHANGED")
    for domain in sorted({domain_map[name] for name in li} - {fold}):
        candidates = sorted(name for name in li if domain_map[name] == domain)
        count = max(1, int(math.floor(len(candidates) * .1 + .5))) if len(candidates) >= 10 else 0
        ranked = sorted(candidates, key=lambda name: hashlib.sha256(
            f"20260908\t{domain}\t{name}".encode()).hexdigest())
        need(roles["val"] & set(candidates) == set(ranked[:count]), "HASH_VALIDATION_MEMBERS_CHANGED")
    return roles, domain_map


def validate_metadata(fold, seed, split, manifest, done, validation_lock, args,
                      repair_audit, *, split_sha, done_sha, backup=None, backup_sha=None):
    """No arrays/weights are opened to check the retained provenance evidence."""
    need((fold, seed) in UNITS, "ONLY_FOUR_OLD_UNITS_ALLOWED")
    for meta in (manifest, done):
        need(meta.get("dataset") == fold and meta.get("model") == "CPTransformer"
             and meta.get("seed") == seed, "OLD_RUN_IDENTITY_CHANGED")
    need(done.get("status") == "complete" and done.get("formal_table_eligible") is True
         and manifest.get("epochs_override_smoke_only") is None, "FORMAL_COMPLETED_OLD_RUN_REQUIRED")
    need(done.get("data_sha256") == manifest.get("locks", {}).get("data_sha256") == FOLD_SHA[fold]
         and done.get("config_sha256") == manifest["locks"].get("config_sha256") == CONFIG_SHA,
         "OLD_DATA_OR_CONFIG_DECLARATION_CHANGED")
    need(done.get("split_sha256") == split_sha, "CURRENT_DONE_SPLIT_BINDING_CHANGED")
    need(validation_lock.get("status") == "VALIDATION_LOCKED"
         and validation_lock.get("test_accessed") is False
         and type(validation_lock.get("best_epoch")) is int
         and validation_lock["best_epoch"] >= 0
         and isinstance(validation_lock.get("checkpoint_sha256"), str)
         and len(validation_lock["checkpoint_sha256"]) == 64,
         "SOURCE_SELECTION_CHECKPOINT_DECLARATION_REQUIRED")
    expected = {"model": "CPTransformer", "dataset": "Li_ion", "input_mode": "current_voltage",
                "pred_len": 5000, "early_cycle_threshold": 100, "context": 100, "d_model": 128,
                "d_ff": 256, "e_layers": 6, "dropout": .2, "batch_size": 512,
                "learning_rate": .00005, "weight_decay": .01, "train_epochs": 250,
                "patience": 50, "seal_test_during_training": True}
    need(all(args.get(key) == value for key, value in expected.items())
         and args.get("physical_feature_mode", "none") == "none"
         and Path(args.get("split_json_path", "").replace("\\", "/")).name == fold + ".json"
         and Path(args.get("corpus_path", "").replace("\\", "/")).name == fold + ".npz",
         "OLD_EXECUTION_ARGS_CHANGED")
    prior_split = manifest["locks"].get("split_sha256")
    rebound = prior_split != split_sha
    if rebound:
        repair = done.get("provenance_repair", {})
        need(repair.get("type") == "legacy_split_rebind" and repair.get("role_sets_verified") is True
             and repair.get("legacy_split_sha256") == prior_split == done.get("legacy_split_sha256")
             and repair.get("current_split_sha256") == split_sha, "LEGACY_REBIND_DECLARATION_REQUIRED")
        need(repair_audit.get("status") == "APPLIED", "LEGACY_REPAIR_AUDIT_REQUIRED")
        matches = [entry for entry in repair_audit.get("cells", [])
                   if entry.get("stage") == "li_lodo" and entry.get("dataset") == fold
                   and entry.get("model") == "CPTransformer" and entry.get("seed") == seed]
        need(len(matches) == 1, "UNIQUE_LEGACY_REPAIR_ENTRY_REQUIRED")
        entry = matches[0]
        need(entry.get("test_validation_sets_match") is True
             and entry.get("validation_count") == len(split["val"])
             and entry.get("test_count") == len(split["test"])
             and entry.get("legacy_split_sha256") == prior_split
             and entry.get("current_split_sha256") == split_sha
             and entry.get("repaired_done_sha256") == done_sha
             and entry.get("original_done_sha256") == repair.get("original_done_sha256") == backup_sha,
             "LEGACY_REPAIR_IDENTITY_CHANGED")
        need(isinstance(backup, dict) and backup.get("dataset") == fold
             and backup.get("model") == "CPTransformer" and backup.get("seed") == seed
             and backup.get("status") == "complete" and backup.get("split_sha256") == prior_split
             and backup.get("data_sha256") == FOLD_SHA[fold]
             and backup.get("config_sha256") == CONFIG_SHA, "LEGACY_BACKUP_BINDING_CHANGED")
    return {"fold": fold, "seed": seed, "source_selection_declared": True,
            "legacy_split_rebound": rebound, "checkpoint_weight_bytes_checked": False,
            "historical_generation_replayed": False,
            "lineage_scope": "retained_metadata_plus_actual_validation_identity_queue_not_model_replay"}


def battery_windows(prediction, target, mask, *, battery_id, domain, fold, seed):
    need(prediction.shape == target.shape == mask.shape == (5000,), "K100_TRAJECTORY_SHAPE_CHANGED")
    need(np.isfinite(mask).all() and np.isin(mask, (0, 1)).all(), "NONBINARY_VALIDATION_MASK")
    valid = mask.astype(bool)
    end = int(np.flatnonzero(valid)[-1] + 1) if valid.any() else 0
    expected = (np.arange(5000) >= 100) & (np.arange(5000) < end)
    need(end > 100 and np.array_equal(valid, expected), "K100_FUTURE_MASK_CONTRACT_CHANGED")
    need(np.isfinite(prediction[valid]).all() and np.isfinite(target[valid]).all(),
         "NONFINITE_SUPPORTED_OLD_PREDICTION_OR_TARGET")
    # Mirror the original export evaluator's Float32 native-unit conversion,
    # then aggregate in Float64. Do not claim exact old Float32 reduction replay.
    p = (prediction.astype(np.float32) * np.float32(.2) + np.float32(.8)).astype(np.float64)
    y = (target.astype(np.float32) * np.float32(.2) + np.float32(.8)).astype(np.float64)
    result = []
    for name, start, stop, tau_start, requested_tau_stop in WINDOWS:
        use = valid.copy()
        use[:start] = False
        use[stop:] = False
        errors, truths = p[use] - y[use], y[use]
        count = len(errors)
        ape = truths > .01
        ape_count = int(ape.sum())
        record = {"battery_id": battery_id, "domain": domain, "fold": fold, "seed": seed,
                  "window": name, "valid_points": count, "ape_points": ape_count,
                  "requested_tau_start": tau_start, "requested_tau_stop": requested_tau_stop,
                  "available_grid_tau_stop": min(requested_tau_stop, 4900),
                  "centered_shape_supported": count >= 2}
        record.update({key: None for key in METRICS})
        if count:
            bias = math.fsum(map(float, errors)) / count
            mse = math.fsum(float(error) ** 2 for error in errors) / count
            centered = math.fsum((float(error) - bias) ** 2 for error in errors) / count
            need(math.isclose(mse, bias * bias + centered, rel_tol=1e-12, abs_tol=1e-12),
                 "CENTERED_L2_IDENTITY_FAILED")
            record.update(mae=math.fsum(map(float, np.abs(errors))) / count, rmse=math.sqrt(mse),
                          bias=bias, mse=mse, level_mse=bias * bias,
                          centered_mse=centered, centered_rmse=math.sqrt(centered))
            if ape_count:
                record["mape_percent"] = 100 * math.fsum(
                    float(value) for value in np.abs(errors[ape]) / truths[ape]) / ape_count
        result.append(record)
    return result


def _mean(values):
    numbers = [float(value) for value in values if value is not None]
    return math.fsum(numbers) / len(numbers) if numbers else None


def aggregate(records):
    """Per-unit domain means and equal-domain means on each fixed window."""
    out = []
    units = sorted({(r["fold"], r["seed"]) for r in records})
    for fold, seed in units:
        unit = [r for r in records if r["fold"] == fold and r["seed"] == seed]
        possible_domains = sorted({r["domain"] for r in unit})
        for window, *_ in WINDOWS:
            rows = [r for r in unit if r["window"] == window]
            means = {}
            for domain in possible_domains:
                current = [r for r in rows if r["domain"] == domain]
                means[domain] = {key: _mean(r[key] for r in current) for key in METRICS}
                out.append({"fold": fold, "seed": seed, "window": window, "scope": domain,
                            "aggregation": "battery_macro", **means[domain],
                            "possible_batteries": len(current),
                            "supported_batteries": sum(r["valid_points"] > 0 for r in current),
                            "ape_supported_batteries": sum(r["ape_points"] > 0 for r in current),
                            "shape_supported_batteries": sum(r["centered_shape_supported"] for r in current),
                            "valid_point_occurrences": sum(r["valid_points"] for r in current),
                            "ape_point_occurrences": sum(r["ape_points"] for r in current)})
            out.append({"fold": fold, "seed": seed, "window": window, "scope": "ALL",
                        "aggregation": "equal_source_domain_macro_after_battery_macro",
                        **{key: _mean(means[d][key] for d in possible_domains) for key in METRICS},
                        "possible_domains": len(possible_domains),
                        "supported_domains": sum(means[d]["mae"] is not None for d in possible_domains),
                        "possible_batteries": len(rows),
                        "supported_batteries": sum(r["valid_points"] > 0 for r in rows),
                        "ape_supported_batteries": sum(r["ape_points"] > 0 for r in rows),
                        "shape_supported_batteries": sum(r["centered_shape_supported"] for r in rows),
                        "valid_point_occurrences": sum(r["valid_points"] for r in rows),
                        "ape_point_occurrences": sum(r["ape_points"] for r in rows)})
    return out


def seed_average(records):
    groups = defaultdict(list)
    for record in records:
        groups[(record["fold"], record["battery_id"], record["window"])].append(record)
    result = []
    for entries in groups.values():
        need(len(entries) == 2 and {r["seed"] for r in entries} == {42, 2024}, "TWO_SEED_BATTERY_PAIR_REQUIRED")
        first = entries[0]
        need(all(r["domain"] == first["domain"] and r["valid_points"] == first["valid_points"]
                 and r["ape_points"] == first["ape_points"] for r in entries), "SEED_SUPPORT_CHANGED")
        result.append({**first, "seed": "paired_seed_mean",
                       **{key: _mean(r[key] for r in entries) for key in METRICS}})
    return result


def _paths(profile):
    need(set(profile) == {"legacy_root", "splits", "repair_audit"}, "EXACT_PRIVATE_PROFILE_KEYS_REQUIRED")
    legacy = Path(profile["legacy_root"]).resolve()
    need(legacy == (ROOT.parent / "battery-tsfm-bdtf-paper").resolve(), "FIXED_LOCAL_LEGACY_ROOT_REQUIRED")
    need(set(profile["splits"]) == {"HUST", "Stanford_2"}, "ONLY_TWO_FIXED_SPLITS_ALLOWED")
    refs = {
        "profile": PRIVATE / "READ_PROFILE.json",
        "membership": ROOT / "outputs/hcr_v1/P0/SOURCE_MEMBERSHIP.json",
        "source_mask_done": ROOT / "outputs/hcr_v1/P0/DONE.json",
        "source_mask_result": ROOT / "results/hcr_v1/P0/MASK_QUALIFICATION.json",
        "source_mask_lock": ROOT / "configs/hcr_v1/p0_read_lock.json",
        "repair_audit": Path(profile["repair_audit"]),
    }
    need(refs["repair_audit"].resolve() == (legacy / "results/baseline_split_provenance_repair_20260924/audit.json").resolve(),
         "FIXED_LEGACY_REPAIR_AUDIT_REQUIRED")
    for fold in ("HUST", "Stanford_2"):
        refs["split_" + fold] = Path(profile["splits"][fold])
        need(refs["split_" + fold].resolve() == (legacy / f"data/paper_canonical_data_v1/splits/li_lodo/{fold}.json").resolve(),
             "FIXED_LEGACY_SPLIT_PATH_REQUIRED")
    for fold, seed in UNITS:
        alias = f"{fold}_seed{seed}"
        unit = legacy / f"outputs/li_lodo/{fold}/CPTransformer/seed{seed}"
        for key, relative in (("manifest", "run_manifest.json"), ("done", "DONE.json"),
                              ("selection", "VALIDATION_LOCK.json"), ("args", "checkpoints/args.json"),
                              ("array", "validation_predictions/prediction_arrays.npz")):
            refs[f"{alias}_{key}"] = unit / relative
        if fold == "HUST":
            refs[alias + "_backup"] = legacy / (
                "results/baseline_split_provenance_repair_20260924/original_done/"
                f"li_lodo__{fold}__CPTransformer__seed{seed}.DONE.json")
    return refs


def _preflight(refs):
    done, result, prior_lock = [read_json(refs[key]) for key in
                                ("source_mask_done", "source_mask_result", "source_mask_lock")]
    need(done["status"] == result["status"] == "PASS_SOURCE_STORED_MASK_CONTRACT"
         and done["membership_sha256"] == sha(refs["membership"])
         and done["result_sha256"] == sha(refs["source_mask_result"])
         and done["read_lock_sha256"] == result["read_lock_sha256"] == sha(refs["source_mask_lock"])
         and prior_lock["corpus_sha256"] == result["corpus_sha256"] == CORPUS_SHA,
         "SUCCESSFUL_FROZEN_SOURCE_MASK_QUALIFICATION_REQUIRED")
    membership, audit = read_json(refs["membership"]), read_json(refs["repair_audit"])
    contexts = {}
    li_cohorts = []
    for fold in ("HUST", "Stanford_2"):
        split = read_json(refs["split_" + fold])
        split_sha = sha(refs["split_" + fold])
        need(prior_lock["split_sha256"][fold] == split_sha, "P0_SPLIT_BYTES_CHANGED")
        roles, domain_map = validate_split(split, membership[fold], fold)
        li_cohorts.append(set.union(*roles.values()))
        for this_fold, seed in UNITS:
            if this_fold != fold:
                continue
            alias = f"{fold}_seed{seed}"
            provenance = validate_metadata(fold, seed, split,
                *[read_json(refs[alias + "_" + key]) for key in ("manifest", "done", "selection", "args")],
                audit, split_sha=split_sha, done_sha=sha(refs[alias + "_done"]),
                backup=read_json(refs[alias + "_backup"]) if alias + "_backup" in refs else None,
                backup_sha=sha(refs[alias + "_backup"]) if alias + "_backup" in refs else None)
            contexts[alias] = {"roles": roles, "domains": domain_map, "provenance": provenance}
    need(len(li_cohorts[0]) == 576 and li_cohorts[0] == li_cohorts[1], "FIXED_LI_COHORT_CHANGED")
    return contexts


def plan():
    refs = _paths(read_json(PRIVATE / "READ_PROFILE.json"))
    _preflight(refs)
    inventory = {key: {"path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}
                 for key, path in sorted(refs.items())}
    write_new(PRIVATE / "PLAN_INVENTORY.json", inventory)
    lock = {"status": "FROZEN_FOUR_OLD_SOURCE_VALIDATION_EXPORTS", "base_sha": "0d7ced3792f555cec10cda69c512bce9ad008246",
            "private_inventory_sha256": sha(PRIVATE / "PLAN_INVENTORY.json"),
            "inputs": {key: {k: v for k, v in value.items() if k != "path"} for key, value in inventory.items()},
            "source_sha256": {name: sha(ROOT / name) for name in BOUND},
            "units": [{"fold": f, "seed": s} for f, s in UNITS],
            "identity_before_any_numerical_payload": True,
            "identity_fields": sorted(IDENTITY_FIELDS), "numeric_fields": sorted(NUMERIC_FIELDS),
            "numeric_contexts_allowed": [100], "numeric_roles_allowed": ["source_validation"],
            "windows": [{"name": n, "index_start": a, "index_stop": b,
                         "requested_tau_start": t, "requested_tau_stop": u,
                         "available_grid_tau_stop": min(u, 4900)} for n, a, b, t, u in WINDOWS],
            "tau_definition": "absolute_zero_based_index_minus_99; maximum_available_tau_4900",
            "native_units": "Float32(.2)*encoded+Float32(.8), then Float64 aggregation",
            "mae_rmse_support": "all original mask points; finite supported predictions/targets required",
            "mape_support": "original mask AND native target>.01; retain separate denominator",
            "centered_definition": "subtract each battery's own mean error within the same window; posthoc only",
            "aggregation": "battery macro then equal supported source-domain macro; paired seed mean per battery also reported",
            "absent_support": "None metrics, explicit zero support; no fabricated zero errors",
            "new_training": 0, "new_forwards": 0, "checkpoint_deserializations": 0,
            "outer_numeric_decodes": 0, "original_L_causal_status": "NOT_ESTABLISHED_WITH_REACHABLE_COUNTEREXAMPLE",
            "claims_excluded": ["new_model_gain", "single_factor_HCR_attribution", "physical_causality", "independent_generalization"],
            "no_auto_reread": True}
    write_new(LOCK, lock)
    print(json.dumps({"status": lock["status"], "lock_sha256": sha(LOCK), "array_payload_decodes": 0}))


def run():
    lock = read_json(LOCK)
    need(lock["status"] == "FROZEN_FOUR_OLD_SOURCE_VALIDATION_EXPORTS"
         and all(sha(ROOT / name) == value for name, value in lock["source_sha256"].items()), "FROZEN_READER_CHANGED")
    need(sha(PRIVATE / "PLAN_INVENTORY.json") == lock["private_inventory_sha256"], "PRIVATE_INVENTORY_CHANGED")
    inventory = read_json(PRIVATE / "PLAN_INVENTORY.json")
    refs = _paths(read_json(PRIVATE / "READ_PROFILE.json"))
    need(set(inventory) == set(refs) == set(lock["inputs"]), "FROZEN_INPUT_ROSTER_CHANGED")
    for key, path in refs.items():
        need(str(path.resolve()) == inventory[key]["path"] and sha(path) == inventory[key]["sha256"]
             == lock["inputs"][key]["sha256"] and path.stat().st_size == inventory[key]["bytes"]
             == lock["inputs"][key]["bytes"], "FROZEN_INPUT_BYTES_CHANGED")
    contexts = _preflight(refs)
    write_new(PRIVATE / "READ_CLAIM.json", {"status": "CLAIMED_NO_AUTOMATIC_REREAD", "lock_sha256": sha(LOCK)})
    ledger = {"decoded_rows": {field: 0 for field in sorted(FIELDS)},
              "payload_member_reads": {field: 0 for field in sorted(FIELDS)},
              "outer_numeric_rows_decoded": 0, "weight_deserializations": 0, "model_forwards": 0,
              "optimizer_updates": 0, "phase": "identity_qualification"}
    try:
        queues = {}
        for fold, seed in UNITS:
            alias = f"{fold}_seed{seed}"
            ledger["unit"] = alias
            role = contexts[alias]["roles"]
            headers = export_headers(refs[alias + "_array"], 100 * len(role["val"]))
            all_rows = list(range(100 * len(role["val"])))
            names = selected_rows(refs[alias + "_array"], "file_name", all_rows, headers, identity=True, ledger=ledger)
            ks = selected_rows(refs[alias + "_array"], "context_cycles", all_rows, headers, identity=True, ledger=ledger)
            rows, names100 = qualify_queue(names, ks, role["val"], role["train"], role["test"])
            queues[alias] = {"rows": rows, "names": names100, "headers": headers}
        # The uniform identity barrier above precedes every numeric conversion.
        ledger["phase"] = "K100_source_validation_numeric_rows"
        records = []
        selected_masks = {}
        selected_targets = {}
        for fold, seed in UNITS:
            alias = f"{fold}_seed{seed}"
            ledger["unit"] = alias
            q = queues[alias]
            prediction, target, mask = [selected_rows(refs[alias + "_array"], field,
                q["rows"], q["headers"], identity=False, ledger=ledger)
                for field in ("prediction_normalized", "target_normalized", "mask")]
            for i, name in enumerate(q["names"]):
                key = (fold, name)
                if seed == 42:
                    selected_masks[key] = mask[i].copy()
                    selected_targets[key] = target[i].copy()
                else:
                    need(np.array_equal(mask[i], selected_masks[key]) and
                         np.array_equal(target[i], selected_targets[key], equal_nan=True),
                         "PAIRED_SEED_LABEL_OR_MASK_CHANGED")
                records.extend(battery_windows(prediction[i], target[i], mask[i], battery_id=name,
                    domain=contexts[alias]["domains"][name], fold=fold, seed=seed))
        summary = aggregate(records)
        paired_summary = aggregate(seed_average(records))
        unique_ids = {r["battery_id"] for r in records}
        fold_appearances = {(r["fold"], r["battery_id"]) for r in records}
        ledger["phase"] = "COMPLETE"
        public = {"status": "COMPLETE_OLD_VALIDATION_DESCRIPTION_ONLY", "read_lock_sha256": sha(LOCK),
                  "summary": summary, "paired_seed_summary": paired_summary,
                  "unique_validation_batteries": len(unique_ids),
                  "validation_battery_fold_appearances": len(fold_appearances),
                  "source_validation_overlap_is_not_independence": True,
                  "read_ledger": ledger, "new_formal_fits": 0,
                  "scoring_arithmetic": lock["native_units"],
                  "limitations": ["Old benchmark has different SOH information/head from HCR; not a single-factor control.",
                      "Retained metadata and exact validation IDs do not replay historical training or authenticate old numerical exports against weights.",
                      "Centered errors use labels for offline diagnosis, never deployment correction.",
                      "Macro RMSE and centered RMSE are means of per-battery roots, not roots of macro MSE.",
                      "A one-point window has algebraic centered RMSE zero, not shape evidence.",
                      "L upstream causal risk and overlapping development exposure remain.",
                      "Requested last window ends at tau4999, while fixed output grid supports at most tau4900.",
                      "Container hashing/ZIP seeks can read/decompress skipped bytes; outer numerical conversion remains zero."]}
        write_new(PRIVATE / "PER_BATTERY_WINDOWS.json", records)
        write_new(PRIVATE / "IDENTITY_AUDIT.json", {key: {
            "selected_K100_rows": value["rows"], "selected_battery_ids": value["names"],
            "headers": value["headers"], "provenance": contexts[key]["provenance"]}
            for key, value in queues.items()})
        write_new(PUBLIC / "AGGREGATES.json", public)
        write_new(PRIVATE / "DONE.json", {"status": public["status"], "read_lock_sha256": sha(LOCK),
            "aggregate_sha256": sha(PUBLIC / "AGGREGATES.json"),
            "per_battery_sha256": sha(PRIVATE / "PER_BATTERY_WINDOWS.json"),
            "identity_audit_sha256": sha(PRIVATE / "IDENTITY_AUDIT.json"), "read_ledger": ledger})
        print(json.dumps({"status": public["status"], "aggregate_sha256": sha(PUBLIC / "AGGREGATES.json"),
                          "unique_validation_batteries": len(unique_ids), "read_ledger": ledger}))
    except Exception as error:
        write_new(PRIVATE / "FAILURE.json", {"status": "FAILED_NO_AUTOMATIC_REREAD",
            "exception_type": type(error).__name__, "reason": str(error), "read_ledger": ledger,
            "read_lock_sha256": sha(LOCK)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "run"))
    args = parser.parse_args()
    (plan if args.mode == "plan" else run)()
