"""Saved-product verifier tests use artificial arrays and identities only."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/verify_reference_context_inputs.py"
SPEC = importlib.util.spec_from_file_location("reference_context_input_verifier_tested", PATH)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def synthetic_product(tmp_path, *, fold_id="F001", task="artificial_task", held_domain="held_domain", roles=None, cells=None):
    roles = roles or {"fit": ["fit_a", "fit_b"], "selection": ["val_a"], "held": ["held_a"]}
    fold = {"fold_id": fold_id, "task": task, "held_domain": held_domain, "roles": roles}
    cells = cells or {uid: {"domain": held_domain if role == "held" else "fit_domain"}
                      for role, ids in roles.items() for uid in ids}
    fit_hash = hashlib.sha256("\n".join(sorted(roles["fit"])).encode()).hexdigest()
    (tmp_path / "source_scaler.json").write_text(json.dumps({"fit_role": "train", "train_ids_sha256": fit_hash}), encoding="utf-8")
    keep = np.ones(400, bool)
    np.savez(tmp_path / "derived_scaler.npz", derived_mean=np.zeros(400, np.float64),
             derived_std=np.ones(400, np.float64), keep=keep)
    for role, ids in roles.items():
        features = np.tile(np.where(np.arange(len(ids)) % 2, 1., -1.).astype(np.float32)[:, None], (1, 400)) if role == "fit" else np.ones((len(ids), 400), np.float32)
        history = features[:, :100].copy()
        np.savez(tmp_path / f"{role}_inputs.npz", S=history, features400=features,
                 soh_encoded=history, z100=history[:, 99].copy(), ids=np.array(ids),
                 domains=np.array([cells[uid]["domain"] for uid in ids]))
    item = {"fold_id": fold["fold_id"], "task": fold["task"], "held_domain": fold["held_domain"],
            "membership_sha256": v.digest(roles), "statistic_fit_membership_sha256": v.digest(roles["fit"]),
            "source_scaler_fit_ids_sha256": fit_hash, "keep_sha256": hashlib.sha256(keep.tobytes()).hexdigest(),
            "group_columns": {"HM": list(range(310)), "HMR": list(range(400))},
            "retained_columns": {"H": 100, "HM": 310, "HMR": 400},
            "role_counts": {role: len(ids) for role, ids in roles.items()},
            "artifacts_sha256": {name: v.sha(tmp_path / name) for name in v.ARTIFACTS}}
    return item, fold, cells


def test_artificial_saved_fold_verifies_without_opening_native_or_targets(tmp_path):
    item, fold, cells = synthetic_product(tmp_path)
    result = v.verify_fold(tmp_path, item, fold, cells)
    assert result["artifacts_verified"] == 5 and result["saved_input_packs_decoded"] == 3
    assert result["role_exclusion_and_H_anchor_checks"]
    assert "fit_a" not in json.dumps(result)


def test_future_payload_is_rejected_even_if_artifact_hash_updated(tmp_path):
    item, fold, cells = synthetic_product(tmp_path)
    path = tmp_path / "held_inputs.npz"
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    np.savez(path, **values, target=np.zeros((1, 5000), np.float32))
    item["artifacts_sha256"][path.name] = v.sha(path)
    with pytest.raises(RuntimeError, match="FUTURE_OR_UNREGISTERED"):
        v.verify_fold(tmp_path, item, fold, cells)


def test_held_domain_in_fit_is_rejected(tmp_path):
    item, fold, cells = synthetic_product(tmp_path)
    cells["fit_a"]["domain"] = fold["held_domain"]
    with pytest.raises(RuntimeError, match="HELD_DOMAIN_IN_FIT"):
        v.verify_fold(tmp_path, item, fold, cells)


def test_wrong_statistic_membership_is_rejected(tmp_path):
    item, fold, cells = synthetic_product(tmp_path)
    path = tmp_path / "source_scaler.json"
    source = json.loads(path.read_text(encoding="utf-8"))
    source["train_ids_sha256"] = "0" * 64
    path.write_text(json.dumps(source), encoding="utf-8")
    item["artifacts_sha256"][path.name] = v.sha(path)
    with pytest.raises(RuntimeError, match="SOURCE_SCALER_FIT_MEMBERSHIP"):
        v.verify_fold(tmp_path, item, fold, cells)


def test_anchor_disagreement_is_rejected(tmp_path):
    item, fold, cells = synthetic_product(tmp_path)
    path = tmp_path / "held_inputs.npz"
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    values["z100"] += np.float32(.25)
    np.savez(path, **values)
    item["artifacts_sha256"][path.name] = v.sha(path)
    with pytest.raises(RuntimeError, match="ANCHOR_DISAGREES"):
        v.verify_fold(tmp_path, item, fold, cells)


def test_inactive_near_constant_columns_follow_keep_threshold(tmp_path):
    item, fold, cells = synthetic_product(tmp_path)
    keep = np.ones(400, bool)
    keep[399] = False
    np.savez(tmp_path / "derived_scaler.npz", derived_mean=np.zeros(400, np.float64),
             derived_std=np.ones(400, np.float64), keep=keep)
    item["keep_sha256"] = hashlib.sha256(keep.tobytes()).hexdigest()
    item["group_columns"]["HMR"] = list(range(399))
    item["retained_columns"]["HMR"] = 399
    path = tmp_path / "fit_inputs.npz"
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    values["features400"][:, 399] = np.array([-5e-9, 5e-9], np.float32)
    np.savez(path, **values)
    item["artifacts_sha256"] = {name: v.sha(tmp_path / name) for name in v.ARTIFACTS}
    assert v.verify_fold(tmp_path, item, fold, cells)["artifacts_verified"] == 5
    values["features400"][:, 399] *= 100
    np.savez(path, **values)
    item["artifacts_sha256"][path.name] = v.sha(path)
    with pytest.raises(RuntimeError, match="FIT_INACTIVE_COLUMNS_NOT_NEAR_CONSTANT"):
        v.verify_fold(tmp_path, item, fold, cells)


def test_complete_artificial_32_fold_input_verification_and_no_overwrite(tmp_path):
    public = tmp_path / "results/autonomous_research_20261020" / v.NAME
    private = tmp_path / ".cache/autonomous_research_20261020" / v.NAME
    report = tmp_path / "report/autonomous_research_20261020" / v.NAME
    for path in (public, private, report): path.mkdir(parents=True)
    def write(path, value): path.write_bytes((json.dumps(value) + "\n").encode())
    train_ids = [f"train_{d}_{j}" for d in range(8) for j in range(2)]
    train_domains = [f"domain_{d}" for d in range(8) for j in range(2)]
    val_ids = [f"val_{d}" for d in range(8)]
    val_domains = [f"domain_{d}" for d in range(8)]
    cells = {uid: {"domain": d} for uid, d in zip(train_ids + val_ids, train_domains + val_domains)}
    source_roles = {task: {"train": {"ids": train_ids, "domains": train_domains},
                           "val": {"ids": val_ids, "domains": val_domains}} for task in v.TASKS}
    folds, items = [], []
    for task in v.TASKS:
        for domain in sorted(set(train_domains)):
            roles = {"fit": [uid for uid in train_ids if cells[uid]["domain"] != domain],
                     "selection": [uid for uid in val_ids if cells[uid]["domain"] != domain],
                     "held": [uid for uid in train_ids if cells[uid]["domain"] == domain]}
            fid = f"F{len(folds)+1:03d}"
            directory = private / "data" / fid
            directory.mkdir(parents=True)
            item, fold, _ = synthetic_product(directory, fold_id=fid, task=task, held_domain=domain, roles=roles, cells=cells)
            folds.append(fold)
            items.append(item)
    write(private / "READ_MANIFEST.json", {"folds": folds, "source_roles": source_roles, "source_cells": cells})
    (tmp_path / "bound.py").write_text("# artificial bound source\n", encoding="utf-8")
    write(report / "ENGINEERING_ACCEPTANCE.json", {"status": "ARTIFICIAL_TEST_ONLY"})
    identity = {"source_sha256": {"bound.py": v.sha(tmp_path / "bound.py")}, "scientific_reference_sha256": {},
                "acceptance_sha256": v.sha(report / "ENGINEERING_ACCEPTANCE.json")}
    write(public / "READ_LOCK.json", {"identity": identity, "parent_lock_sha256": "0" * 64,
                                      "private_read_manifest_sha256": v.sha(private / "READ_MANIFEST.json")})
    consumption = {"future_target_arrays_decoded": 0, "formal_model_fits": 0, "model_forward_calls": 0,
                   "optimizer_updates": 0, "inner_outer_array_reads": 0, "unique_prefix_files_decoded": len(cells),
                   "prefix_file_open_attempts": len(cells), "RAW_arrays_decoded": len(cells),
                   "prefix_array_decodes": {name: len(cells) for name in ("RAW", "point_valid", "coverage", "soh_real", "soh_encoded")},
                   "fold_statistic_fit_attempts": 32, "fold_statistic_fits_completed": 32}
    write(private / "ARTIFACT_MANIFEST.json", {"folds": items, "consumption": consumption})
    ready = {"status": "COMPLETE_32_FOLD_PREFIX_INPUT_QUALIFICATION", "identity": identity,
             "read_lock_sha256": v.sha(public / "READ_LOCK.json"), "parent_lock_sha256": "0" * 64,
             "private_artifact_manifest_sha256": v.sha(private / "ARTIFACT_MANIFEST.json"),
             "fold_count": 32, "folds": items, "consumption": consumption}
    write(public / "INPUTS_READY.json", ready)
    write(private / "DONE.json", {"read_lock_sha256": ready["read_lock_sha256"],
                                  "inputs_ready_sha256": v.sha(public / "INPUTS_READY.json"),
                                  "artifact_manifest_sha256": ready["private_artifact_manifest_sha256"]})
    write(private / "PREPARATION_LEDGER.json", {"status": "COMPLETE", "consumption": consumption,
                                               "completed_folds": [fold["fold_id"] for fold in folds]})
    result = v.verify(tmp_path)
    assert result["verified_artifact_hashes"] == 160 and result["saved_input_packs_decoded"] == 96
    assert result["future_target_arrays_decoded"] == result["native_RAW_arrays_decoded"] == result["model_fits"] == 0
    with pytest.raises(RuntimeError, match="DO_NOT_OVERWRITE"):
        v.verify(tmp_path)
