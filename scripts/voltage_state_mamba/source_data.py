"""Read-only access to frozen VIQ and legal SOH support for the voltage assay."""

import hashlib
from pathlib import Path

import numpy as np

from scripts.shared_degradation_state_v1.data import (
    PRIVATE,
    array_sha,
    load_physical,
    read,
    sha,
)


WORKSPACE = PRIVATE.parents[2]
VIEW_ROOT = WORKSPACE / "_sr111_physical_observable_record100_v1"
VIEW_DATA = VIEW_ROOT / ".cache/sr111_physical_view_v1/data"
VIEW_CERT = VIEW_ROOT / "research/sr111_physical_view_v1/report/SOURCE_DATA_CERTIFICATION.json"
SR_ROOT = WORKSPACE / "_self_reference_selection_worktree"
LINUX_ROOT = WORKSPACE / "_common_flow_linux_confirmation_worktree"
FOLDS = ("ISU_ILCC", "MATR", "HUST")
CUTOFFS = (40, 60, 80, 100)
QUERY_RECORDS = np.linspace(101, 5000, 128).round().astype(np.int64)
ROLE_FIELDS = (
    "raw", "point_mask", "ids", "domains", "query_records", "scaler_sha256",
    "target_encoded", "original_target_mask", "loss_mask", "score_mask", "legacy_score_mask",
    "capacity_state", "anchor_label_encoded", "anchor_capacity_state",
)


def verify_source_seal(source_seal, lock_path, fits_dir):
    """Check the complete committed source selection before touching a target pack."""
    if source_seal is None or lock_path is None or fits_dir is None:
        raise PermissionError("A complete source selection seal and its locked run are required")
    lock_path, fits_dir = Path(lock_path), Path(fits_dir)
    lock = read(lock_path)
    if not isinstance(source_seal, dict):
        source_seal = read(source_seal)
    lock_sha = sha(lock_path)
    selected = source_seal.get("selected", {})
    expected = {unit["name"] for unit in lock["units"]}
    if (not expected or set(selected) != expected
            or source_seal.get("status") != "ALL_SOURCE_SELECTED"
            or source_seal.get("lock_sha256") != lock_sha):
        raise PermissionError("Incomplete or mismatched source selection seal")
    for name, choice in selected.items():
        run = fits_dir / name
        receipt_path = run / "fit.json"
        receipt = read(receipt_path)
        digest = choice["checkpoint_sha256"]
        if (receipt.get("status") != "COMPLETE"
                or receipt.get("lock_sha256") != lock_sha
                or receipt.get("selected_checkpoint_sha256") != digest
                or sha(receipt_path) != choice.get("fit_receipt_sha256")
                or sha(run / "selected.pt") != digest):
            raise PermissionError(f"Source selection changed for {name}")
    return lock_sha


def _verify_label_support(pack):
    target = pack["target_encoded"]
    state = pack["capacity_state"]
    old_mask = pack["original_target_mask"]
    loss = old_mask & (state == 1)
    native = np.float32(.8) + np.float32(.2) * target
    score = loss & np.isfinite(native) & (native > np.float32(.01))
    legacy_score = old_mask & (native > np.float32(.01))
    if (target.shape != state.shape or target.ndim != 2 or target.shape[1] != 5000
            or old_mask.dtype != np.bool_ or old_mask[:, :100].any()
            or not np.isfinite(target[loss]).all() or not score.any(1).all()
            or not np.array_equal(loss, pack["loss_mask"])
            or not np.array_equal(score, pack["score_mask"])
            or not np.array_equal(legacy_score, pack["legacy_score_mask"])
            or not np.array_equal(state[:, 99], pack["anchor_capacity_state"])
            or not np.array_equal(target[:, 99], pack["anchor_label_encoded"], equal_nan=True)):
        raise ValueError("Frozen legal label support changed")
    cutoff_indices = np.asarray(CUTOFFS) - 1
    anchor_mask = state[:, cutoff_indices] == 1
    anchors = target[:, cutoff_indices]
    if not np.isfinite(anchors[anchor_mask]).all():
        raise ValueError("Nonfinite observed capacity at a registered cutoff")
    pack["anchor_targets"] = np.where(anchor_mask, anchors, 0.)
    pack["anchor_mask"] = anchor_mask
    query_indices = QUERY_RECORDS - 1
    pack["query_loss_mask"] = loss[:, query_indices]
    pack["query_targets"] = np.where(pack["query_loss_mask"], target[:, query_indices], 0.)


def load_role(fold, role, *, include_physical=True, source_seal=None, lock_path=None, fits_dir=None):
    """Return frozen arrays in the original source/target role order for one fold.

    `raw` is the original standardized input; `physical` holds original V/A/Ah.
    Both tensors use `point_mask`. Labels are encoded. The four columns of
    `anchor_targets` and `anchor_mask` correspond to `CUTOFFS`.
    """
    if role == "target":
        role = "test"
    if fold not in FOLDS or role not in ("train", "val", "test"):
        raise ValueError("Unregistered local data fold or role")
    selection_lock = (verify_source_seal(source_seal, lock_path, fits_dir)
                      if role == "test" else None)
    binding_path = PRIVATE / "BINDING_PRIVATE.json"
    binding = read(binding_path)
    registered = binding["folds"][fold]
    split_path = Path(registered["split_path"])
    split = read(split_path)
    split_digest = sha(split_path)
    role_key = {"train": "source_train_ids", "val": "source_validation_ids", "test": "target_ids"}[role]
    names = registered[role_key]
    if (split_digest != registered["split_sha256"] or split[role] != names
            or split["outer_test_dataset"] != fold):
        raise ValueError("Frozen ordered split changed")
    scaler_binding = registered["existing_local_scalers"]["raw"]
    scaler = read(scaler_binding["path"])
    scaler_digest = sha(scaler_binding["path"])
    if scaler_digest != scaler_binding["sha256"] or scaler["fit_role"] != "source_train_only":
        raise ValueError("Frozen source scaler changed")
    archive_path = VIEW_DATA / fold / f"{role}.npz"
    receipt_path = archive_path.with_suffix(".json")
    receipt = read(receipt_path)
    role_identity = receipt["identity"]
    if role != "test":
        certified = read(VIEW_CERT)["roles"][f"{fold}/{role}"]
        original_sha = registered["local_source_archives"][role]["sha256"]
        if receipt != certified or receipt["original_reuse"]["archive_sha256"] != original_sha:
            raise ValueError("Frozen source role certification changed")
    archive_digest = sha(archive_path)
    ids_digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
    if (receipt["status"] != "AUTHENTICATED_ROLE_READY" or receipt["cells"] != len(names)
            or receipt["ordered_ID_sha256"] != ids_digest or receipt["archive_sha256"] != archive_digest
            or role_identity["fold"] != fold or role_identity["role"] != role
            or role_identity["split_sha256"] != split_digest):
        raise ValueError("Frozen role archive changed")
    with np.load(archive_path, allow_pickle=False) as stored:
        pack = {name: stored[name] for name in ROLE_FIELDS}
    raw, point_mask = pack["raw"], pack["point_mask"]
    domains = [binding["cells"][name]["domain"] for name in names]
    if (pack["ids"].astype(str).tolist() != names or pack["domains"].astype(str).tolist() != domains
            or str(pack["scaler_sha256"]) != scaler_digest
            or not np.array_equal(pack["query_records"], QUERY_RECORDS)
            or raw.shape != (len(names), 100, 2, 150, 3) or raw.dtype != np.float32
            or point_mask.shape != raw.shape[:-1] or point_mask.dtype != np.bool_
            or not np.isfinite(raw).all()):
        raise ValueError("Frozen input geometry, order, scaler or query coordinates changed")
    _verify_label_support(pack)
    if include_physical:
        physical = np.empty_like(raw)
        mean = np.asarray(scaler["mean"], dtype=np.float64)
        scale = np.asarray(scaler["scale"], dtype=np.float64)
        for index, name in enumerate(names):
            voltage_current_capacity, mask = load_physical(name, binding["cells"][name])
            if not np.array_equal(point_mask[index], mask):
                raise ValueError("Raw and physical masks differ")
            valid_values = voltage_current_capacity[mask]
            standardized = ((valid_values - mean) / scale).astype(np.float32)
            if not np.array_equal(raw[index][mask], standardized):
                raise ValueError("Original physical and standardized VIQ differ")
            physical[index] = np.where(mask[..., None], voltage_current_capacity, 0.)
        pack["physical"] = physical
    pack["identity"] = dict(
        fold=fold, role=role, cells=len(names), ordered_id_sha256=ids_digest,
        split_sha256=split_digest, scaler_sha256=scaler_digest, archive_sha256=archive_digest,
        receipt_sha256=sha(receipt_path), binding_sha256=sha(binding_path),
        point_mask_sha256=array_sha(point_mask), loss_mask_sha256=array_sha(pack["loss_mask"]),
        score_mask_sha256=array_sha(pack["score_mask"]), query_sha256=array_sha(QUERY_RECORDS),
        selection_lock_sha256=selection_lock,
    )
    return pack


def input_batch(pack, indices, device):
    """Construct tensor inputs without labels, dataset identity or future support."""
    import torch

    result = {key: torch.as_tensor(pack[key][indices], device=device)
              for key in ("raw", "physical", "point_mask") if key in pack}
    result["query_records"] = torch.as_tensor(pack["query_records"], device=device)
    return result


def authenticate_frontend(fold, seed, roles):
    """Return the original plain PM16 checkpoint after source-only identity checks."""
    if fold not in FOLDS or seed not in (2024, 3407):
        raise ValueError("Unregistered frozen PM16 weight identity")
    train, val = roles["train"], roles["val"]
    sr_dir = SR_ROOT / ".cache/self_reference_selection_factorial_v1"
    sr_lock = read(SR_ROOT / "report/self_reference_selection_factorial_v1/EXPERIMENT_LOCK.json")
    bindings_path = sr_dir / "BASE_BINDINGS.json"
    if sha(bindings_path) != sr_lock["artifact_sha256"][bindings_path.relative_to(SR_ROOT).as_posix()]:
        raise ValueError("Historical PM16 checkpoint registry changed")
    row = read(bindings_path)[f"{fold}_PM16_seed{seed}"]
    selected = SR_ROOT / row["selected_path"]
    fit_path = SR_ROOT / row["fit_receipt_path"]
    fit = read(fit_path)
    selected_digest = sha(selected)
    if (selected_digest != row["selected_checkpoint_sha256"]
            or selected_digest != sr_lock["artifact_sha256"][row["selected_path"]]
            or selected_digest != fit["selected_checkpoint_sha256"]):
        raise ValueError("Historical PM16 selection changed")
    linux_dir = LINUX_ROOT / "results/common_flow_linux_confirmation_v1"
    original_lock_path = LINUX_ROOT / "report/common_flow_linux_confirmation_v1/EXPERIMENT_LOCK.json"
    original_lock = read(original_lock_path)
    original_lock_digest = sha(original_lock_path)
    seal = read(linux_dir / "SOURCE_SELECTIONS_SEALED.json")
    unit = fit["unit"]
    cfg = fit["configuration"]
    if (seal["status"] != "ALL_11_NEW_SOURCE_SELECTIONS_SEALED"
            or not seal["no_new_target_evaluation_before_source_seal"]
            or not original_lock_digest == fit["lock_sha256"] == seal["lock_sha256"]
            or not sha(fit_path) == row["fit_receipt_sha256"] == seal["new_fit_receipt_sha256"][unit["name"]]
            or unit not in original_lock["units"] or unit["fold"] != fold or unit["arm"] != "PM16"
            or unit["seed"] != seed or fit["status"] != "COMPLETE"
            or cfg["source_selection"] != "full_K100_native_point_weighted_MAPE"
            or cfg["auxiliary_cutoffs"] != list(CUTOFFS[:-1])
            or fit["build"]["observed_soh_input"] or fit["build"]["metadata_input"]
            or fit["build"]["parameters"] != 100525):
        raise ValueError("Historical PM16 source-only selection identity changed")
    original_auth_path = linux_dir / "INPUT_REUSE_AUTHENTICATION.json"
    original_auth_digest = sha(original_auth_path)
    if original_auth_digest != original_lock["input_authentication_sha256"]:
        raise ValueError("Historical PM16 data manifest changed")
    original_auth = read(original_auth_path)
    original_fold = original_auth["folds"][fold]
    local_sources = read(PRIVATE / "BINDING_PRIVATE.json")["folds"][fold]["local_source_archives"]
    source_digests = {}
    for role, pack in (("train", train), ("val", val)):
        source = local_sources[role]
        registered = original_auth["archives"][f"{fold}/{role}"]["sha256"]
        actual = sha(source["path"])
        if (not actual == source["sha256"] == registered
                or pack["identity"]["fold"] != fold or pack["identity"]["role"] != role
                or not fit["scaler_sha256"] == str(pack["scaler_sha256"]) == original_fold["scaler_sha256"]):
            raise ValueError("Historical PM16 source inputs changed")
        with np.load(source["path"], allow_pickle=False) as archive:
            for key in ROLE_FIELDS:
                if key == "capacity_state":
                    continue
                value = archive[key]
                if not np.array_equal(pack[key], value, equal_nan=value.dtype.kind == "f"):
                    raise ValueError(f"Historical PM16 {role} source field changed: {key}")
        source_digests[role] = registered
    auxiliary = local_sources["auxiliary_support"]
    aux_digest = sha(auxiliary["path"])
    if not aux_digest == auxiliary["sha256"] == original_fold["aux_support_sha256"]:
        raise ValueError("Historical PM16 auxiliary support archive changed")
    with np.load(auxiliary["path"], allow_pickle=False) as archive:
        if not np.array_equal(train["capacity_state"], archive["capacity_state"]):
            raise ValueError("Historical PM16 auxiliary cutoff support changed")
    replay = SR_ROOT / row["source_archive"]
    if not sha(replay) == row["source_archive_sha256"] == fit["validation_archive_sha256"]:
        raise ValueError("Historical PM16 source-validation replay changed")
    with np.load(replay, allow_pickle=False) as archive:
        for key in ("ids", "domains", "query_records", "scaler_sha256", "target_encoded",
                    "score_mask", "loss_mask", "legacy_score_mask",
                    "anchor_capacity_state", "anchor_label_encoded"):
            value = archive[key]
            if not np.array_equal(val[key], value, equal_nan=value.dtype.kind == "f"):
                raise ValueError(f"Historical PM16 source-validation field changed: {key}")
    return selected, dict(
        fold=fold, seed=int(seed), arm="PM16", checkpoint_sha256=selected_digest,
        selected_state_sha256=row["base_state_sha256"], fit_receipt_sha256=row["fit_receipt_sha256"],
        original_lock_sha256=original_lock_digest, original_source_archive_sha256=source_digests,
        original_input_authentication_sha256=original_auth_digest,
        scaler_sha256=fit["scaler_sha256"], auxiliary_support_sha256=aux_digest,
        selected_update=fit["selected_update"], original_successful_updates=fit["successful_updates"],
        target_rows_read=0,
    )
