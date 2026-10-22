"""Independent saved-input verification; no original curves, targets or fits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = "reference_context_qualification_v1"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
INPUT_FIELDS = {"S", "features400", "soh_encoded", "z100", "ids", "domains"}
ARTIFACTS = {"source_scaler.json", "derived_scaler.npz", "fit_inputs.npz",
             "selection_inputs.npz", "held_inputs.npz"}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_fold(directory, item, fold, cells):
    directory = Path(directory)
    need(re.fullmatch(r"F\d{3}", fold["fold_id"]) is not None, "INVALID_FOLD_ID")
    need(item["fold_id"] == fold["fold_id"] and item["task"] == fold["task"] and
         item["held_domain"] == fold["held_domain"], "FOLD_IDENTITY_CHANGED")
    need(set(item["artifacts_sha256"]) == ARTIFACTS, "WRONG_INPUT_ARTIFACT_SET")
    for name, expected in item["artifacts_sha256"].items():
        need(sha(directory / name) == expected, "SAVED_INPUT_ARTIFACT_CHANGED")
    groups = fold["roles"]
    need(set(groups) == {"fit", "selection", "held"}, "WRONG_ROLE_SET")
    flat = [uid for role in groups for uid in groups[role]]
    need(all(groups.values()) and len(flat) == len(set(flat)), "EMPTY_OR_OVERLAPPING_ROLES")
    for role, ids in groups.items():
        need(all(uid in cells and ((cells[uid]["domain"] == fold["held_domain"]) == (role == "held"))
                 for uid in ids), "HELD_DOMAIN_IN_FIT_OR_SELECTION")
    need(item["membership_sha256"] == digest(groups) and
         item["statistic_fit_membership_sha256"] == digest(groups["fit"]), "ROLE_MEMBERSHIP_HASH_CHANGED")
    source = read(directory / "source_scaler.json")
    fit_id_hash = hashlib.sha256("\n".join(sorted(groups["fit"])).encode()).hexdigest()
    need(source["fit_role"] == "train" and source["train_ids_sha256"] == fit_id_hash ==
         item["source_scaler_fit_ids_sha256"], "SOURCE_SCALER_FIT_MEMBERSHIP_CHANGED")
    with np.load(directory / "derived_scaler.npz", allow_pickle=False) as archive:
        need(set(archive.files) == {"derived_mean", "derived_std", "keep"}, "WRONG_DERIVED_SCALER_SCHEMA")
        mean, std, keep = (archive[name].copy() for name in ("derived_mean", "derived_std", "keep"))
    need(mean.shape == std.shape == keep.shape == (400,) and mean.dtype == std.dtype == np.float64
         and keep.dtype == np.bool_, "WRONG_DERIVED_SCALER_SHAPE_OR_DTYPE")
    need(np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(), "NONFINITE_DERIVED_SCALER")
    need(np.array_equal(mean[:100], np.zeros(100)) and np.array_equal(std[:100], np.ones(100))
         and (std[~keep] == 1.).all(), "H_RESTANDARDIZED_OR_CONSTANT_SCALE_CHANGED")
    need(item["keep_sha256"] == hashlib.sha256(keep.tobytes()).hexdigest(), "KEEP_HASH_CHANGED")
    columns = {group: np.flatnonzero(keep[:width]).tolist() for group, width in (("HM", 310), ("HMR", 400))}
    need(item["group_columns"] == columns, "PUBLISHED_COLUMNS_DISAGREE")
    need(item["retained_columns"] == {group: int(keep[:width].sum()) for group, width in
                                     (("H", 100), ("HM", 310), ("HMR", 400))}, "RETAINED_COUNTS_DISAGREE")
    role_rows = {}
    for role, ids in groups.items():
        with np.load(directory / f"{role}_inputs.npz", allow_pickle=False) as archive:
            need(set(archive.files) == INPUT_FIELDS, "FUTURE_OR_UNREGISTERED_INPUT_FIELD")
            values = {key: archive[key].copy() for key in INPUT_FIELDS}
        n = len(ids)
        shapes = {"S": (n, 100), "features400": (n, 400), "soh_encoded": (n, 100), "z100": (n,)}
        need(all(values[key].shape == shape and values[key].dtype == np.float32
                 and np.isfinite(values[key]).all() for key, shape in shapes.items()), "INVALID_INPUT_SHAPE_DTYPE_OR_FINITE")
        need(values["ids"].shape == values["domains"].shape == (n,) and
             values["ids"].dtype.kind in "US" and values["domains"].dtype.kind in "US", "INVALID_MANAGEMENT_FIELDS")
        need(values["ids"].tolist() == ids and values["domains"].tolist() == [cells[uid]["domain"] for uid in ids],
             "SAVED_INPUT_ORDER_OR_DOMAIN_CHANGED")
        need(item["role_counts"][role] == n, "ROLE_COUNT_CHANGED")
        need(np.array_equal(values["S"], values["features400"][:, :100]), "H_FEATURES_DISAGREE")
        need(np.array_equal(values["z100"], values["soh_encoded"][:, 99]), "ANCHOR_DISAGREES")
        if role == "fit":
            extra = values["features400"][:, 100:]
            active = keep[100:]
            need(not active.any() or (np.allclose(extra[:, active].astype(np.float64).mean(0), 0., atol=1e-5, rtol=0.)
                 and np.allclose(extra[:, active].astype(np.float64).std(0), 1., atol=1e-5, rtol=0.)),
                 "FIT_DERIVED_NORMALIZATION_DISAGREES")
            # keep uses std > 1e-8; rejected columns can be near-constant,
            # not exactly constant. They remain stored but are not selected.
            inactive = extra[:, ~active].astype(np.float64)
            need(not (~active).any() or (np.allclose(inactive.mean(0), 0., atol=1e-8, rtol=0.)
                 and (inactive.std(0) <= 1.0001e-8).all()), "FIT_INACTIVE_COLUMNS_NOT_NEAR_CONSTANT")
        role_rows[role] = n
    return {"fold_id": fold["fold_id"], "task": fold["task"], "held_domain": fold["held_domain"],
            "role_counts": role_rows, "artifacts_verified": 5, "saved_input_packs_decoded": 3,
            "role_exclusion_and_H_anchor_checks": True}


def verify(root=ROOT):
    root = Path(root).resolve()
    public = root / "results/autonomous_research_20261020" / NAME
    private = root / ".cache/autonomous_research_20261020" / NAME
    need(not (public / "INPUT_VERIFICATION.json").exists(), "DO_NOT_OVERWRITE_INPUT_VERIFICATION")
    ready, lock = read(public / "INPUTS_READY.json"), read(public / "READ_LOCK.json")
    need(ready["status"] == "COMPLETE_32_FOLD_PREFIX_INPUT_QUALIFICATION", "INPUT_QUALIFICATION_NOT_COMPLETE")
    need(sha(public / "READ_LOCK.json") == ready["read_lock_sha256"], "READ_LOCK_CHANGED")
    need(sha(private / "READ_MANIFEST.json") == lock["private_read_manifest_sha256"], "PRIVATE_READ_MANIFEST_CHANGED")
    need(ready["identity"] == lock["identity"] and ready["parent_lock_sha256"] == lock["parent_lock_sha256"],
         "READY_IDENTITY_CHANGED")
    for name, expected in lock["identity"]["source_sha256"].items():
        path = root.parent / "_hcld_observation_dynamics_worktree" / name.removeprefix("HCLD_WORKTREE/") if name.startswith("HCLD_WORKTREE/") else root / name
        need(sha(path) == expected, "BOUND_IMPLEMENTATION_CHANGED")
    report = root / "report/autonomous_research_20261020" / NAME
    for name, expected in lock["identity"]["scientific_reference_sha256"].items():
        need(sha(report / name) == expected, "BOUND_SCIENTIFIC_REFERENCE_CHANGED")
    need(sha(report / "ENGINEERING_ACCEPTANCE.json") == lock["identity"]["acceptance_sha256"], "ACCEPTANCE_CHANGED")
    need(sha(private / "ARTIFACT_MANIFEST.json") == ready["private_artifact_manifest_sha256"], "PRIVATE_ARTIFACT_MANIFEST_CHANGED")
    done = read(private / "DONE.json")
    need(done["read_lock_sha256"] == ready["read_lock_sha256"] and
         done["inputs_ready_sha256"] == sha(public / "INPUTS_READY.json") and
         done["artifact_manifest_sha256"] == ready["private_artifact_manifest_sha256"], "PRIVATE_DONE_DISAGREES")
    manifest = read(private / "READ_MANIFEST.json")
    details = read(private / "ARTIFACT_MANIFEST.json")
    need(details["consumption"] == ready["consumption"], "CONSUMPTION_CHANGED")
    folds = manifest["folds"]
    need(len(folds) == ready["fold_count"] == 32 and len({fold["fold_id"] for fold in folds}) == 32,
         "EXACT_32_INPUT_FOLDS_REQUIRED")
    need(set(manifest["source_roles"]) == set(TASKS), "WRONG_ORIGINAL_SOURCE_TASKS")
    for task in TASKS:
        selected = [fold["held_domain"] for fold in folds if fold["task"] == task]
        original_domains = set(manifest["source_roles"][task]["train"]["domains"])
        need(len(selected) == len(set(selected)) == len(original_domains) == 8 and
             set(selected) == original_domains, "EIGHT_HELD_DOMAINS_PER_TASK_REQUIRED")
    summaries = {fold["fold_id"]: fold for fold in ready["folds"]}
    need(len(summaries) == 32 and [fold["fold_id"] for fold in folds] == [f"F{i:03d}" for i in range(1, 33)],
         "FOLD_SEQUENCE_CHANGED")
    for fold in folds:
        original = manifest["source_roles"][fold["task"]]
        domain = fold["held_domain"]
        expected = {"fit": [uid for uid, d in zip(original["train"]["ids"], original["train"]["domains"]) if d != domain],
                    "selection": [uid for uid, d in zip(original["val"]["ids"], original["val"]["domains"]) if d != domain],
                    "held": [uid for uid, d in zip(original["train"]["ids"], original["train"]["domains"]) if d == domain]}
        need(fold["roles"] == expected, "FOLD_DOES_NOT_MATCH_ORIGINAL_SOURCE_ROLES")
    consumption = ready["consumption"]
    need(all(consumption[key] == 0 for key in ("future_target_arrays_decoded", "formal_model_fits",
             "model_forward_calls", "optimizer_updates", "inner_outer_array_reads")), "UNREGISTERED_MODEL_OR_FUTURE_ACCESS")
    n = len(manifest["source_cells"])
    need(consumption["unique_prefix_files_decoded"] == consumption["prefix_file_open_attempts"] ==
         consumption["RAW_arrays_decoded"] == n and all(count == n for count in consumption["prefix_array_decodes"].values()),
         "PREFIX_DECODE_ACCOUNTING_DISAGREES")
    need(consumption["fold_statistic_fit_attempts"] == consumption["fold_statistic_fits_completed"] == 32,
         "FOLD_STATISTIC_FIT_ACCOUNTING_DISAGREES")
    ledger = read(private / "PREPARATION_LEDGER.json")
    need(ledger["status"] == "COMPLETE" and ledger["consumption"] == consumption and
         ledger["completed_folds"] == [fold["fold_id"] for fold in folds], "FINAL_LEDGER_DISAGREES")
    checked = [verify_fold(private / "data" / fold["fold_id"], summaries[fold["fold_id"]], fold,
                           manifest["source_cells"]) for fold in folds]
    result = {"status": "PASS_SAVED_PREFIX_INPUT_VERIFICATION", "read_lock_sha256": ready["read_lock_sha256"],
              "inputs_ready_sha256": sha(public / "INPUTS_READY.json"), "verified_folds": 32,
              "verified_artifact_hashes": 160, "saved_input_packs_decoded": 96,
              "native_RAW_arrays_decoded": 0, "future_target_arrays_decoded": 0,
              "new_statistic_fits": 0, "model_fits": 0, "model_forwards": 0, "optimizer_updates": 0,
              "scope": "saved schema, identities, hashes, role exclusions and normalization checks; not original instrument provenance or OOD performance",
              "folds": checked, "verifier_sha256": sha(Path(__file__))}
    path = public / "INPUT_VERIFICATION.json"
    need(not path.exists(), "DO_NOT_OVERWRITE_INPUT_VERIFICATION")
    path.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify",))
    args = parser.parse_args()
    result = verify()
    print(json.dumps({key: result[key] for key in ("status", "verified_folds", "verified_artifact_hashes")}))
