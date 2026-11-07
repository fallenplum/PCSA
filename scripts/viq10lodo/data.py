"""Authenticated provided-record VIQ-only data for the frozen ten-domain cohort.

Existing data products are read only. New manifests, numerical caches and
source-role arrays live under this experiment's private root. Model inputs
contain VIQ and point masks. Source-only labels are returned separately.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import hashlib
import numpy as np

from . import common as c
from scripts.signal_only_4lodo_epo.data import (
    signal_inputs, signal_statistics, scaler_from_statistics, target_masks,
    _array_sha,
)
from scripts.self_reference_selection.views import reference_scale, construct_views

CORPUS_SHA = "431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d"
SIGNAL_MANIFEST_SHA = "0df7371ca38551815bf75c479bf48253d251f196410501853696f7ff052d90ae"
DOMAIN_COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30,
    RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
SPLIT_SHAS = {
    "CALCE": "8bf570e8a3a928913d8fa2c111694391b2637e68a03bdca6e1cdbb83f12274f9",
    "HUST": "34a21b759c927f786484b3fb96aeda7d987759e2402657b8601832e56ab838c6",
    "ISU_ILCC": "6f4493ab125507730101ccd23d70c28e3ab97f93a05446106441af1b47e59640",
    "MATR": "603a654838cf6bd1f071e9853a9c7187b2a7913bcb69c34520d15574e82b8089",
    "MICH": "d024c0e83600857dbb106f78d0a89100af07561c27f94f24dde48b7ae94a9d36",
    "RWTH": "ab0a2aae6ff4d05b27f81587fa80d913714d5d9838e3932849b40be679b9731e",
    "SNL": "f51330f1fa0a6be4236ecb0aea3ca852e94ff39543a386429526ffba10f859b4",
    "Stanford_2": "6e8ed8a4375858d4eb0924c8a0315c9a7a2daeb8c27892302b9f4dac30f35f9c",
    "Tongji": "72a0486f4db674c654225690f741eee237b13c181fa3cb2fb2ed25efb07ade85",
    "UL_PUR": "c95ddf571977633c1d50193e81e6f5cda0643362906c4513a1c43c342c3afd8c",
}
REUSE_FOLDS = ("HUST", "RWTH", "ISU_ILCC", "MATR")
PACK_FIELDS = ("raw", "point_mask", "ids", "domains", "query_records", "scaler_sha256",
    "target_encoded", "loss_mask", "score_mask", "legacy_score_mask",
    "anchor_label_encoded", "anchor_capacity_state", "original_target_mask")


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _bindings():
    return c.read(c.PRIVATE / "SOURCE_BINDINGS.json")


def _manifest():
    bindings = _bindings()
    path = Path(bindings["signal_manifest"])
    _require(c.sha(path) == SIGNAL_MANIFEST_SHA, "SIGNAL_MANIFEST_IDENTITY_CHANGED")
    result = c.read(path)
    _require(Counter(row["domain"] for row in result["cells"].values()) == DOMAIN_COUNTS,
        "ORIGINAL_576_COHORT_CHANGED")
    _require(set(c.FOLDS) == set(DOMAIN_COUNTS), "TEN_ORIGINAL_DOMAINS_REQUIRED")
    return result


def _record(path):
    path = Path(path)
    return dict(path=path.relative_to(c.PRIVATE).as_posix(), sha256=c.sha(path))


def _authenticated(record):
    path = (c.PRIVATE / record["path"]).resolve()
    _require(path.is_relative_to(c.PRIVATE.resolve()) and c.sha(path) == record["sha256"],
        "PRIVATE_DATA_ARTIFACT_CHANGED")
    return path


def _cell_path(name):
    key = hashlib.sha256(str(name).encode()).hexdigest()
    return c.PRIVATE / "data" / "physical_cells" / (key + ".npz")


def _physical(name, manifest):
    path = _cell_path(name)
    entry = manifest["cells"][name]
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            physical, mask = archive["physical_viq"].copy(), archive["point_mask"].copy()
    else:
        original = Path(entry["prefix_absolute_path"])
        _require(c.sha(original) == entry["prefix_sha256"], "C_PREFIX_CHANGED")
        with np.load(original, allow_pickle=False) as archive:
            physical, mask = signal_inputs({"RAW": archive["RAW"], "point_valid": archive["point_valid"]})
        c.save_npz(path, physical_viq=physical, point_mask=mask)
    _require(_array_sha(physical) == entry["input_array_sha256"] and
        _array_sha(mask) == entry["mask_array_sha256"], "PHYSICAL_VIQ_OR_MASK_CHANGED")
    return physical, mask


def _states(manifest):
    source_root = Path(_bindings()["signal_manifest"]).parent
    record = manifest["folds"]["HUST"]["capacity_states"]
    path = source_root / record["path"]
    _require(c.sha(path) == record["sha256"], "ORIGINAL_PROJECTED_CAPACITY_SUPPORT_CHANGED")
    with np.load(path, allow_pickle=False) as archive:
        names = archive["names"].astype(str)
        values = archive["capacity_state"].copy()
    result = dict(zip(names, values))
    _require(set(result) == set(manifest["cells"]), "PROJECTED_SUPPORT_COHORT_CHANGED")
    for name, value in result.items():
        _require(_array_sha(value) == manifest["cells"][name]["capacity_state_sha256"],
            "PROJECTED_SUPPORT_ARRAY_CHANGED")
    return result


def _split(fold, manifest):
    path = Path(_bindings()["split_directory"]) / (fold + ".json")
    _require(c.sha(path) == SPLIT_SHAS[fold], "FROZEN_TEN_LODO_SPLIT_CHANGED")
    split = c.read(path)
    roles = {role: list(split[role]) for role in ("train", "val", "test")}
    groups = [set(roles[role]) for role in roles]
    _require(split["outer_test_dataset"] == fold and split["hash_seed"] == 20260908,
        "LODO_SPLIT_METADATA_CHANGED")
    _require(all(len(roles[r]) == len(set(roles[r])) for r in roles) and
        set.union(*groups) == set(manifest["cells"]) and
        all(not (a & b) for i, a in enumerate(groups) for b in groups[i + 1:]),
        "TEN_LODO_COHORT_OR_ROLE_DISJOINTNESS_CHANGED")
    _require(all(manifest["cells"][n]["domain"] == fold for n in roles["test"]) and
        all(manifest["cells"][n]["domain"] != fold for n in roles["train"] + roles["val"]),
        "SOURCE_HELDOUT_ROLE_MISMATCH")
    _require(len({manifest["cells"][n]["domain"] for n in roles["train"]}) == 9,
        "NINE_SOURCE_DOMAINS_REQUIRED")
    raw_groups = {}
    for name, row in manifest["cells"].items():
        raw_groups.setdefault(row["raw_file_declared_sha256"], []).append(name)
    for duplicate in raw_groups.values():
        _require(sum(bool(set(duplicate) & g) for g in groups) <= 1,
            "IDENTICAL_RAW_PRODUCT_ACROSS_ROLES")
    return roles


def _reference_statistics(manifest):
    path = c.PRIVATE / "data" / "REFERENCE_CELL_STATISTICS.json"
    if path.exists():
        result = c.read(path)
        _require(result["signal_manifest_sha256"] == SIGNAL_MANIFEST_SHA and
            set(result["cells"]) == set(manifest["cells"]), "REFERENCE_STATISTICS_IDENTITY_CHANGED")
        return result["cells"]
    rows = {}
    for name in manifest["cells"]:
        physical, mask = _physical(name, manifest)
        info = reference_scale(physical, mask)
        row = dict(reference=info, physical_cache=_record(_cell_path(name)))
        if info["valid"]:
            quotient = np.where(mask[..., None], physical, 0.).astype(np.float64)
            quotient[..., 1:3] /= info["scale"]
            row["statistics"] = signal_statistics(quotient, mask)
        rows[name] = row
    c.write(path, dict(status="COMPLETE", signal_manifest_sha256=SIGNAL_MANIFEST_SHA,
        cells=rows, reference_records=[1, 20], statistics_role="per_cell_inputs_only"))
    return rows


def _fit_scalers(fold, roles, statistics, reference_rows):
    raw = scaler_from_statistics([statistics[name] for name in roles["train"]])
    ref_stats = [reference_rows[name]["statistics"] for name in roles["train"]
        if reference_rows[name]["reference"]["valid"]]
    _require(bool(ref_stats), "NO_VALID_SOURCE_TRAIN_REFERENCE")
    reference = scaler_from_statistics(ref_stats)
    reference.update(view="physical_I_Q_divided_by_early_Q_span",
        voltage_channel="uses_original_R_directly;reference_V_statistics_unused",
        reference_valid_train_cells=len(ref_stats), total_train_cells=len(roles["train"]),
        reference_records=[1, 20], quantile_method="linear_FP64", original_data_role="train")
    root = c.PRIVATE / "data" / "folds" / fold
    c.write(root / "roles.json", roles)
    c.write(root / "scaler.json", raw)
    c.write(root / "reference_scaler.json", reference)
    if fold in REUSE_FOLDS:
        old_root = Path(_bindings()["signal_manifest"]).parent / "folds" / fold
        old_reference = Path(_bindings()["sr_root"]) / ".cache/self_reference_selection_factorial_v1/reference_scalers" / (fold + ".json")
        _require(c.sha(root / "roles.json") == c.sha(old_root / "roles.json"), "REUSE_ROLE_BYTES_CHANGED")
        _require(c.sha(root / "scaler.json") == c.sha(old_root / "scaler.json"), "REUSE_RAW_SCALER_CHANGED")
        _require(c.sha(root / "reference_scaler.json") == c.sha(old_reference), "REUSE_REFERENCE_SCALER_CHANGED")
    return raw, reference


def _labels(names, manifest, states):
    path = Path(_bindings()["corpus"])
    _require(c.sha(path) == CORPUS_SHA, "ORIGINAL_LABEL_CORPUS_CHANGED")
    rows = np.asarray([manifest["cells"][n]["row"] for n in names], np.int64)
    with np.load(path, allow_pickle=False) as archive:
        _require(np.array_equal(archive["battery_id"][rows].astype(str), np.asarray(names)),
            "ORIGINAL_LABEL_ROW_IDENTITIES_CHANGED")
        values = archive["soh_trajectory"][rows].copy()
        original_mask = archive["trajectory_mask"][rows].astype(bool, copy=True)
    support = np.stack([states[n] for n in names])
    masks = [target_masks(y, m, s) for y, m, s in zip(values, original_mask, support)]
    return dict(target_encoded=values, original_target_mask=original_mask,
        loss_mask=np.stack([v[0] for v in masks]), score_mask=np.stack([v[1] for v in masks]),
        legacy_score_mask=np.stack([v[2] for v in masks]),
        anchor_label_encoded=values[:, 99].copy(), anchor_capacity_state=support[:, 99].copy(),
        capacity_state=support)


def _check_old_source(fold, role, pack):
    old_signal = Path(_bindings()["signal_manifest"]).parent
    old_path = old_signal / "features" / fold / (role + ".npz")
    with np.load(old_path, allow_pickle=False) as archive:
        for field in PACK_FIELDS:
            np.testing.assert_array_equal(pack[field], archive[field], err_msg="REUSE_FIELD_CHANGED/" + field)
    old_sr = Path(_bindings()["sr_root"]) / ".cache/self_reference_selection_factorial_v1"
    with np.load(old_sr / "views" / fold / (role + ".npz"), allow_pickle=False) as archive:
        for field in ("ids", "reference", "reference_valid", "reference_scale", "reference_phase"):
            np.testing.assert_array_equal(pack[field], archive[field], err_msg="REUSE_REFERENCE_CHANGED/" + field)
    auxiliary_exact = None
    if role == "train":
        auxiliary = c.read(old_sr / "AUXILIARY_BINDINGS.json")[fold]
        with np.load(auxiliary, allow_pickle=False) as archive:
            np.testing.assert_array_equal(pack["capacity_state"], archive["capacity_state"])
        auxiliary_exact = True
    return dict(original_R_labels_masks_queries_exact=True, original_reference_exact=True,
        original_auxiliary_capacity_support_exact=auxiliary_exact,
        original_role_archive_sha256=c.sha(old_path))


def _prepare_role(fold, role, manifest, states, raw_scaler, reference_scaler):
    if role == "test":
        c.verify_source_seal()
    directory = c.PRIVATE / "data" / "folds" / fold
    path, receipt_path = directory / (role + ".npz"), directory / (role + ".json")
    if receipt_path.exists():
        old = c.read(receipt_path)
        _authenticated(old["archive"])
        _require(old["signal_manifest_sha256"] == SIGNAL_MANIFEST_SHA and
            old["split_sha256"] == SPLIT_SHAS[fold] and
            old["scaler_sha256"] == c.sha(directory / "scaler.json") and
            old["reference_scaler_sha256"] == c.sha(directory / "reference_scaler.json"),
            "EXISTING_ROLE_CACHE_IDENTITY_CHANGED")
        return old
    names = c.read(directory / "roles.json")[role]
    raw = np.empty((len(names), 100, 2, 150, 3), np.float32)
    reference = np.empty_like(raw)
    point_mask = np.empty(raw.shape[:-1], bool)
    refs = []
    for index, name in enumerate(names):
        physical, mask = _physical(name, manifest)
        R, N, info = construct_views(physical, mask, raw_scaler, reference_scaler)
        raw[index], reference[index], point_mask[index] = R, N, mask
        refs.append(info)
    pack = dict(raw=raw, point_mask=point_mask, reference=reference,
        ids=np.asarray(names), domains=np.asarray([manifest["cells"][n]["domain"] for n in names]),
        query_records=c.QUERY.copy(), scaler_sha256=np.asarray(c.sha(directory / "scaler.json")),
        reference_valid=np.asarray([r["valid"] for r in refs], bool),
        reference_scale=np.asarray([r["scale"] for r in refs], np.float64),
        reference_phase=np.asarray([r["phase"] for r in refs], np.int64))
    pack.update(_labels(names, manifest, states))
    reuse = _check_old_source(fold, role, pack) if fold in REUSE_FOLDS and role in ("train", "val") else None
    c.save_npz(path, **pack)
    valid = pack["reference_valid"]
    receipt = dict(status="COMPLETE", fold=fold, role=role, cells=len(names),
        archive=_record(path), signal_manifest_sha256=SIGNAL_MANIFEST_SHA,
        split_sha256=SPLIT_SHAS[fold], scaler_sha256=c.sha(directory / "scaler.json"),
        reference_scaler_sha256=c.sha(directory / "reference_scaler.json"),
        reference_valid_cells=int(valid.sum()), fallback_cells=int((~valid).sum()),
        phase0_cells=int((pack["reference_phase"] == 0).sum()),
        phase1_cells=int((pack["reference_phase"] == 1).sum()),
        legal_dense_loss_points=int(pack["loss_mask"].sum()),
        legal_dense_score_points=int(pack["score_mask"].sum()),
        legal_fixed_query_loss_points=int(pack["loss_mask"][:, c.QUERY - 1].sum()),
        prefix_capacity_state1=[int((pack["capacity_state"][:, k - 1] == 1).sum()) for k in (40, 60, 80, 100)],
        reference_standardized_minimum=reference[point_mask].min(0).tolist(),
        reference_standardized_maximum=reference[point_mask].max(0).tolist(),
        field_array_sha256={key: _array_sha(value) for key, value in pack.items()},
        old_source_reuse_authentication=reuse, source_only_scaler=True,
        model_input_fields=["raw", "point_mask", "reference"],
        true_SOH_is_input=False, future_support_is_input=False)
    c.write(receipt_path, receipt)
    public = {key: value for key, value in receipt.items() if key not in ("archive", "field_array_sha256")}
    public["archive_sha256"] = receipt["archive"]["sha256"]
    c.write(c.PUBLIC / "data_receipts" / (fold + "_" + role + ".json"), public)
    print("DATA_ROLE_READY", fold, role, len(names), flush=True)
    return receipt


def prepare_sources():
    """Create only source train/validation numerical packs for every frozen fold."""
    manifest = _manifest()
    bindings = _bindings()
    stats_path = Path(bindings["signal_statistics"])
    stats = c.read(stats_path)
    _require(set(stats) == set(manifest["cells"]), "SIGNAL_STATISTICS_COHORT_CHANGED")
    refs = _reference_statistics(manifest)
    states = _states(manifest)
    records, folds = [], {}
    for fold in c.FOLDS:
        roles = _split(fold, manifest)
        raw_scaler, reference_scaler = _fit_scalers(fold, roles, stats, refs)
        for role in ("train", "val"):
            records.append(_prepare_role(fold, role, manifest, states, raw_scaler, reference_scaler))
        directory = c.PRIVATE / "data" / "folds" / fold
        folds[fold] = dict(split_sha256=SPLIT_SHAS[fold], roles=_record(directory / "roles.json"),
            scaler=_record(directory / "scaler.json"), reference_scaler=_record(directory / "reference_scaler.json"),
            source_train=_record(directory / "train.npz"), source_validation=_record(directory / "val.npz"))
    private = dict(status="ALL_TEN_SOURCE_DATA_PREPARED", task_id="K100_PROVIDED_RECORDS_VIQ_ONLY",
        cells=manifest["cells"], folds=folds, cohort_batteries=576, domain_counts=DOMAIN_COUNTS,
        original_signal_manifest_sha256=SIGNAL_MANIFEST_SHA, corpus_sha256=CORPUS_SHA,
        cell_signal_statistics_sha256=c.sha(stats_path), source_label_access="only_authenticated_source_rows_used;NPZ_member_decompression_can_materialize_other_rows",
        heldout_label_packs_created=False, original_cohort_and_ordered_splits_preserved=True)
    c.write(c.PRIVATE / "data" / "DATA_MANIFEST.json", private)
    public = dict(status="ALL_TEN_SOURCE_DATA_PREPARED", cohort_batteries=576,
        domain_counts=DOMAIN_COUNTS, source_contexts_overlap=True,
        provided_records_not_certified_physical_cycles=True,
        physical_units="V_A_Ah_before_frozen_channel_standardization",
        old_labels_and_V1_1_projected_support_unchanged=True,
        static_nominal_capacity_threshold_in_upstream_phase_mask_disclosed=True,
        original_signal_manifest_sha256=SIGNAL_MANIFEST_SHA, corpus_sha256=CORPUS_SHA,
        fold_rows=[dict(fold=f, source_train=len(_split(f, manifest)["train"]),
            source_validation=len(_split(f, manifest)["val"]), heldout_batteries=DOMAIN_COUNTS[f],
            split_sha256=SPLIT_SHAS[f], scaler_sha256=folds[f]["scaler"]["sha256"],
            reference_scaler_sha256=folds[f]["reference_scaler"]["sha256"]) for f in c.FOLDS],
        original_four_fold_source_array_equivalence=all(r["old_source_reuse_authentication"] is not None
            for r in records if r["fold"] in REUSE_FOLDS),
        preexisting_scalar_life_labels_not_exposed_to_models=True,
        original_support_not_interpreted_as_RUL=True,
        source_label_byte_access_disclosure=private["source_label_access"],
        new_optimizer_updates=0, heldout_scoring_started=False)
    c.write(c.PUBLIC / "SOURCE_DATA_PREPARATION.json", public)
    return public


def _cached_role_receipt(fold, role):
    """Authenticate a portable role using only files inside this private root."""
    directory = c.PRIVATE / "data" / "folds" / fold
    receipt = c.read(directory / (role + ".json"))
    _require(receipt.get("status") == "COMPLETE" and receipt.get("fold") == fold and
        receipt.get("role") == role and receipt.get("split_sha256") == SPLIT_SHAS[fold] and
        receipt.get("signal_manifest_sha256") == SIGNAL_MANIFEST_SHA,
        "PORTABLE_ROLE_RECEIPT_IDENTITY_CHANGED")
    path = _authenticated(receipt["archive"])
    _require(path == (directory / (role + ".npz")).resolve(), "PORTABLE_ROLE_ARCHIVE_LOCATION_CHANGED")
    scaler_sha = c.sha(directory / "scaler.json")
    _require(receipt["scaler_sha256"] == scaler_sha and
        receipt["reference_scaler_sha256"] == c.sha(directory / "reference_scaler.json"),
        "PORTABLE_ROLE_SCALER_CHANGED")
    roles = c.read(directory / "roles.json")
    with np.load(path, allow_pickle=False) as archive:
        _require(set(PACK_FIELDS) <= set(archive.files), "PORTABLE_ROLE_REQUIRED_FIELDS_MISSING")
        _require(np.array_equal(archive["query_records"], c.QUERY), "QUERY_GRID_CHANGED")
        _require(str(archive["scaler_sha256"].item()) == scaler_sha,
            "PORTABLE_ROLE_EMBEDDED_SCALER_CHANGED")
        _require(np.array_equal(archive["ids"].astype(str), np.asarray(roles[role])) and
            len(archive["ids"]) == receipt["cells"], "PORTABLE_ROLE_ORDERED_IDENTITIES_CHANGED")
        _require(_array_sha(archive["query_records"]) == receipt["field_array_sha256"]["query_records"],
            "PORTABLE_ROLE_QUERY_FIELD_CHANGED")
    return receipt


def prepare_target(fold):
    """Authenticate a transported held-out pack, or create it after source seal."""
    c.verify_source_seal()
    _require(fold in c.FOLDS, "UNKNOWN_LODO_FOLD")
    directory = c.PRIVATE / "data" / "folds" / fold
    if (directory / "test.json").exists():
        return _cached_role_receipt(fold, "test")
    manifest = _manifest()
    return _prepare_role(fold, "test", manifest, _states(manifest),
        c.read(directory / "scaler.json"), c.read(directory / "reference_scaler.json"))


def verify_portable_source_caches():
    """Read-only source cache verification with no historical-path dependency."""
    manifest = c.read(c.PRIVATE / "data" / "DATA_MANIFEST.json")
    _require(manifest.get("status") == "ALL_TEN_SOURCE_DATA_PREPARED" and
        manifest.get("cohort_batteries") == 576 and set(manifest["folds"]) == set(c.FOLDS),
        "PORTABLE_SOURCE_MANIFEST_CHANGED")
    rows = []
    for fold in c.FOLDS:
        record = manifest["folds"][fold]
        _require(record["split_sha256"] == SPLIT_SHAS[fold], "PORTABLE_SOURCE_SPLIT_CHANGED")
        roles_path = _authenticated(record["roles"])
        scaler_path = _authenticated(record["scaler"])
        reference_path = _authenticated(record["reference_scaler"])
        roles = c.read(roles_path)
        directory = c.PRIVATE / "data" / "folds" / fold
        _require(roles_path == (directory / "roles.json").resolve() and
            scaler_path == (directory / "scaler.json").resolve() and
            reference_path == (directory / "reference_scaler.json").resolve(),
            "PORTABLE_SOURCE_LOCAL_METADATA_LOCATION_CHANGED")
        for role, field in (("train", "source_train"), ("val", "source_validation")):
            receipt = _cached_role_receipt(fold, role)
            _require(receipt["archive"] == record[field], "PORTABLE_SOURCE_ARCHIVE_BINDING_CHANGED")
            rows.append(dict(fold=fold, role=role, cells=receipt["cells"],
                archive_sha256=receipt["archive"]["sha256"],
                scaler_sha256=receipt["scaler_sha256"],
                reference_scaler_sha256=receipt["reference_scaler_sha256"]))
        auxiliary = c.read(directory / "source_aux_life.json")
        _require(auxiliary["status"] == "COMPLETE" and auxiliary["fold"] == fold and
            auxiliary["role"] == "source_train_only" and auxiliary["unit_records"] == 100,
            "PORTABLE_SOURCE_AUXILIARY_RECEIPT_CHANGED")
        path = _authenticated(auxiliary["archive"])
        _require(path == (directory / "source_aux_life.npz").resolve(),
            "PORTABLE_SOURCE_AUXILIARY_LOCATION_CHANGED")
        with np.load(path, allow_pickle=False) as archive:
            mask = archive["aux_life_mask"]
            values = archive["aux_life_remaining"]
            _require(np.array_equal(archive["ids"].astype(str), np.asarray(roles["train"])) and
                mask.dtype == np.bool_ and values.dtype == np.float32 and
                mask.shape == values.shape == (len(roles["train"]),) and
                np.isfinite(values).all() and bool((values[mask] >= 0).all()) and
                bool((values[~mask] == 0).all()) and int(mask.sum()) == auxiliary["enabled_batteries"] and
                float(archive["aux_life_unit_records"].item()) == 100.,
                "PORTABLE_SOURCE_AUXILIARY_FIELDS_CHANGED")
    return dict(status="ALL_PORTABLE_SOURCE_CACHES_VERIFIED", source_packs=len(rows),
        scaler_pairs=len(c.FOLDS), source_auxiliary_packs=len(c.FOLDS), rows=rows,
        historical_source_paths_opened=0, heldout_artifacts_opened=0,
        source_data_arrays_modified=False, optimizer_updates=0)


def load_pack(fold, role, *, include_reference=False, include_capacity_state=False, include_aux_life=False):
    _require(fold in c.FOLDS and role in ("train", "val", "test"), "UNKNOWN_LODO_ROLE")
    _require(not include_aux_life or role == "train", "OFFICIAL_LIFE_AUXILIARY_SOURCE_TRAIN_ONLY")
    if role == "test":
        c.verify_source_seal()
        prepare_target(fold)
    directory = c.PRIVATE / "data" / "folds" / fold
    receipt = c.read(directory / (role + ".json"))
    path = _authenticated(receipt["archive"])
    fields = list(PACK_FIELDS)
    if include_reference:
        fields += ["reference", "reference_valid", "reference_scale", "reference_phase"]
    if include_capacity_state:
        fields += ["capacity_state"]
    with np.load(path, allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in fields}
    _require(np.array_equal(pack["query_records"], c.QUERY), "QUERY_GRID_CHANGED")
    if include_aux_life:
        item = c.read(directory / "source_aux_life.json")
        with np.load(_authenticated(item["archive"]), allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"], pack["ids"])
            for field in ("aux_life_remaining", "aux_life_mask", "aux_life_unit_records"):
                pack[field] = archive[field].copy()
    return pack


def prepare_source_aux_life():
    """Register an original scalar auxiliary using a frozen source-only mask."""
    audit_path = c.PRIVATE / "data" / "OFFICIAL_LIFE_LABEL_AUDIT.json"
    audit = c.read(audit_path)
    evidence = "supported_capacity_at_official_scalar_at_or_below_0p8"
    eligible = {name: bool(row["coordinate_certified_official_scalar_candidate"] and
        row["capacity_evidence_classification"] == evidence) for name,row in audit["cells"].items()}
    _require(len(eligible) == 576 and sum(eligible.values()) == 428,
        "FROZEN_OFFICIAL_LIFE_SUPPORT_POLICY_CHANGED")
    for item in audit["official_label_files"].values():
        _require(c.sha(Path(item["absolute_path"])) == item["sha256"], "OFFICIAL_LIFE_LABEL_FILE_CHANGED")
    rows = []
    for fold in c.FOLDS:
        directory = c.PRIVATE / "data" / "folds" / fold
        names = c.read(directory / "roles.json")["train"]
        mask = np.asarray([eligible[name] for name in names], bool)
        values = np.asarray([(audit["cells"][name]["official_life_provided_record"] - 100.) / 100.
            if eligible[name] else 0. for name in names], np.float32)
        path = directory / "source_aux_life.npz"
        c.save_npz(path, ids=np.asarray(names), aux_life_remaining=values,
            aux_life_mask=mask, aux_life_unit_records=np.asarray(100., np.float32))
        record = dict(status="COMPLETE", fold=fold, role="source_train_only", source_cells=len(names),
            enabled_batteries=int(mask.sum()), disabled_batteries=int((~mask).sum()),
            archive=_record(path), official_life_audit_sha256=c.sha(audit_path),
            rule="coordinate_certified_official_scalar_and_confirmed_capacity_at_same_official_record_ratio_le_0p8",
            formula="float32((official_provided_record_life-100)/100);disabled_targets_zero_mask_false",
            unit_records=100, no_new_scalar_label_values=True,
            legacy_trajectory_endpoint_not_used=True)
        c.write(directory / "source_aux_life.json", record)
        rows.append({key:value for key,value in record.items() if key != "archive"})
    public = dict(status="FROZEN_SOURCE_ONLY_OFFICIAL_LIFE_AUXILIARY_READY",
        cohort_batteries=576, evidence_supported_cells=428, auxiliary_masked_cells=148,
        main_cohort_or_trajectory_support_changed=False,
        label_file_sha256={domain:item["sha256"] for domain,item in audit["official_label_files"].items()},
        rule="coordinate_certified_official_scalar_and_confirmed_capacity_at_same_official_record_ratio_le_0p8",
        formula="float32((official_provided_record_life-100)/100);disabled_targets_zero_mask_false",
        permitted_role="source_train_only", unit_records=100,
        deployable_input_fields_added=False, independent_physical_RUL_claim=False,
        original_scalar_values_redefined=False, future_support_length_used_as_life=False,
        observed_vs_extrapolated_original_flags_available=False, folds=rows)
    c.write(c.PUBLIC / "SOURCE_AUX_LIFE_CONTRACT.json", public)
    return public


def audit_input_statistics():
    """Replay all statistics, separating scaler inputs from unused totals."""
    manifest = _manifest()
    recorded = c.read(Path(_bindings()["signal_statistics"]))
    reference_rows = c.read(c.PRIVATE / "data" / "REFERENCE_CELL_STATISTICS.json")["cells"]
    active_fields = ("count", "mean", "M2", "minimum", "maximum")
    total_differences = {key: dict(nonidentical_cells=0, maximum_absolute_difference=0.,
        maximum_relative_difference=0.) for key in ("sum", "square")}
    for name in manifest["cells"]:
        physical, mask = _physical(name, manifest)
        computed = signal_statistics(physical, mask)
        for field in active_fields:
            _require(computed[field] == recorded[name][field], "ACTIVE_CELL_STATISTICS_REPLAY_CHANGED/" + field)
        for field in total_differences:
            old, new = np.asarray(recorded[name][field]), np.asarray(computed[field])
            np.testing.assert_allclose(new, old, rtol=1e-10, atol=1e-8,
                err_msg="UNUSED_FP64_TOTAL_REPLAY_EXCEEDS_SUMMATION_TOLERANCE")
            difference = np.abs(new - old)
            details = total_differences[field]
            details["nonidentical_cells"] += int(not np.array_equal(old, new))
            details["maximum_absolute_difference"] = max(details["maximum_absolute_difference"], float(difference.max()))
            relative = difference / np.maximum(np.abs(old), np.finfo(np.float64).tiny)
            details["maximum_relative_difference"] = max(details["maximum_relative_difference"], float(relative.max()))
        info = reference_scale(physical, mask)
        _require(info == reference_rows[name]["reference"], "EARLY_REFERENCE_REPLAY_CHANGED")
    result = dict(status="ALL_576_SCALER_ACTIVE_STATISTICS_REPLAY_EXACT", checked_cells=len(recorded),
        source_statistic_algorithm="STABLE_WITHIN_CELL_M2_PARALLEL_COMBINE_V1",
        exact_scaler_active_fields=list(active_fields), unused_FP64_totals=total_differences,
        unused_total_tolerance=dict(relative=1e-10, absolute=1e-8),
        initial_all_fields_bitwise_attempt_passed=False,
        initial_failure_cause="NPZ_memory_layout_changes_FP64_sum_square_reduction_order;scaler_uses_count_mean_M2_min_max",
        original_statistics_and_scalers_modified=False,
        physical_arrays_authenticated=True, point_masks_authenticated=True,
        first20_reference_replay_exact=True,
        channel_statistics_sha256=c.sha(Path(_bindings()["signal_statistics"])),
        early_reference_statistics_sha256=c.sha(c.PRIVATE / "data" / "REFERENCE_CELL_STATISTICS.json"),
        labels_used_for_scalers=False, new_optimizer_updates=0)
    c.write(c.PUBLIC / "INPUT_STATISTICS_REPLAY.json", result)
    return result


def audit_query_support():
    """Expose source supervision coverage without modifying any output or cell."""
    rows, summaries = [], []
    for fold in c.FOLDS:
        for role in ("train", "val"):
            directory = c.PRIVATE / "data" / "folds" / fold
            receipt = c.read(directory / (role + ".json"))
            with np.load(_authenticated(receipt["archive"]), allow_pickle=False) as archive:
                masks = archive["loss_mask"][:, c.QUERY - 1]
                domains = archive["domains"].astype(str)
                support = archive["capacity_state"]
            present_domains = sorted(set(domains))
            counts = masks.sum(0)
            for q, count, column in zip(c.QUERY, counts, masks.T):
                by_domain = {domain: int(column[domains == domain].sum()) for domain in present_domains}
                rows.append(dict(fold=fold, role=role, query_record=int(q),
                    supervised_batteries=int(count), supervised_source_domains=sum(v > 0 for v in by_domain.values()),
                    source_domain_batteries=by_domain))
            anchors = []
            for cutoff in (40, 60, 80, 100):
                column = support[:, cutoff - 1] == 1
                by_domain = {domain: int(column[domains == domain].sum()) for domain in present_domains}
                anchors.append(dict(prefix_record=cutoff, supervised_batteries=int(column.sum()),
                    supervised_source_domains=sum(v > 0 for v in by_domain.values()),
                    source_domain_batteries=by_domain))
            summaries.append(dict(fold=fold, role=role, fixed_query_rows=len(c.QUERY),
                query_rows_with_zero_supervision=c.QUERY[counts == 0].tolist(),
                first_unsupported_query_record=int(c.QUERY[counts == 0][0]) if (counts == 0).any() else None,
                total_supervised_query_battery_pairs=int(counts.sum()),
                source_domains_present=present_domains, anchors=anchors))
    result = dict(status="SOURCE_QUERY_AND_ANCHOR_SUPPORT_AUDITED", rows=rows, summaries=summaries,
        output_rows_removed=False, heldout_cells_or_queries_removed=False,
        future_support_not_supplied_as_deployment_input=True,
        unsupported_query_rows_receive_no_direct_loss_but_may_share_network_parameters=True,
        score_and_loss_masks_unchanged=True, new_optimizer_updates=0)
    c.write(c.PUBLIC / "SOURCE_QUERY_ANCHOR_SUPPORT.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-sources", action="store_true")
    args = parser.parse_args()
    if args.prepare_sources:
        prepare_sources()
