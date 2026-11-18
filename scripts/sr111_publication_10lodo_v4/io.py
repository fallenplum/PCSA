"""Authenticate benchmark role packs and attach the original physical observables."""
from functools import lru_cache
from hashlib import sha256

import numpy as np

from scripts.signal_only_4lodo_epo.data import _array_sha
from scripts.sr111_physical_view_v1 import io as inherited, views
from . import common as c

inputs = inherited.inputs
predict = inherited.predict
SIGNAL_DIR = ".cache/viq_only_10lodo_v1/data"
V1_DIR = ".cache/sr111_physical_view_v1"
FEATURE_KEYS = ("bin_features", "bin_valid", "physical_mask", "point_bin_ids")


@lru_cache(maxsize=1)
def original_bindings():
    original = c.path_setting("PCSA_V4_ORIGINAL")
    return c.read(original / V1_DIR / "DATA_DISCOVERY_PRIVATE.json")


@lru_cache(maxsize=1)
def benchmark_metadata():
    rows = c.read(c.REPORT / "BENCHMARK_SOURCE_AUTHENTICATION.json")["source_metadata_files"]
    return {(row["fold"], row["file"]): row["sha256"] for row in rows}


def role_directory(fold):
    return c.path_setting("PCSA_V4_BENCHMARK") / SIGNAL_DIR / "folds" / fold


def read_role_inputs(fold, role):
    if role == "test":
        c.verify_source_seal()
    directory = role_directory(fold)
    for name in ("roles.json", "scaler.json", "reference_scaler.json"):
        if c.sha(directory / name) != benchmark_metadata()[fold, name]:
            raise ValueError(f"Historical {name} identity mismatch: {fold}")
    roles = c.read(directory / "roles.json")
    names = roles[role]
    all_cells = original_bindings()["cells"]
    role_names = [name for items in roles.values() for name in items]
    if (len(role_names) != 576 or set(role_names) != set(all_cells)
            or len(roles["test"]) != c.DOMAIN_COUNTS[fold]
            or any((all_cells[name]["domain"] == fold) != (key == "test")
                   for key, items in roles.items() for name in items)):
        raise ValueError(f"Frozen split or cohort changed: {fold}")
    receipt_path = directory / f"{role}.json"
    if role != "test" and c.sha(receipt_path) != benchmark_metadata()[fold, f"{role}.json"]:
        raise ValueError(f"Historical role receipt differs: {fold}/{role}")
    receipt = c.read(receipt_path)
    path = receipt_path.with_suffix(".npz")
    if c.sha(path) != receipt["archive"]["sha256"]:
        raise ValueError(f"Historical role archive differs: {fold}/{role}")
    return directory, roles, names, path, receipt


def _physical(name):
    expected = original_bindings()["cells"][name]
    key = sha256(name.encode()).hexdigest()
    directory = c.path_setting("PCSA_V4_BENCHMARK") / SIGNAL_DIR / "physical_cells"
    with np.load(directory / f"{key}.npz", allow_pickle=False) as archive:
        raw, mask = archive["physical_viq"], archive["point_mask"]
    if (_array_sha(raw) != expected["input_array_sha256"]
            or _array_sha(mask) != expected["mask_array_sha256"]):
        raise ValueError("Physical VIQ or support array differs from the V1 input binding")
    return raw, mask


def read_observable(name):
    key = sha256(name.encode()).hexdigest()
    folder = c.PRIVATE / "observables"
    path = folder / f"{key}.npz"
    raw, mask = _physical(name)
    identity = (_array_sha(raw), _array_sha(mask), c.sha(c.ROOT / "scripts/sr111_physical_view_v1/views.py"))
    if path.exists() and path.with_suffix(".json").exists():
        if c.read(path.with_suffix(".json")) != dict(input=list(identity), archive_sha256=c.sha(path)):
            raise ValueError("Observable work cache identity changed")
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    observable = views.construct_physical_view(raw, mask)
    result = {key: observable[key] for key in FEATURE_KEYS}
    result.update(reference_records=observable["reference"]["support_count"])
    store_pack(path, result)
    c.write(path.with_suffix(".json"), dict(input=list(identity), archive_sha256=c.sha(path)))
    return result


def store_pack(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temp.replace(path)


def physical_scaler(fold, roles=None):
    path = c.PRIVATE / "scalers" / f"{fold}.json"
    if path.exists():
        return c.read(path)
    if roles is None:
        raise ValueError("A source role binding is required to fit a physical scaler")
    if fold in c.OLD_FOLDS:
        original = c.path_setting("PCSA_V4_ORIGINAL")
        original_lock = c.read(original / "research/sr111_physical_view_v1/report/EXPERIMENT_LOCK.json")
        source = original / V1_DIR / "scalers" / fold / "physical_scaler.json"
        if c.sha(source) != original_lock["artifact_sha256"][source.relative_to(original).as_posix()]:
            raise ValueError("V1 physical scaler hash differs")
        scaler = c.read(source)
    else:
        scaler = views.fit_physical_scaler(read_observable(name) for name in roles["train"])
    c.write(path, scaler)
    return scaler


def prepare_role(fold, role):
    directory, roles, names, old_path, old_receipt = read_role_inputs(fold, role)
    path = c.PRIVATE / "data" / fold / f"{role}.npz"
    receipt_path = path.with_suffix(".json")
    if receipt_path.exists():
        result = c.read(receipt_path)
        if (result["archive_sha256"] != c.sha(path)
                or result["historical_archive_sha256"] != old_receipt["archive"]["sha256"]):
            raise ValueError("Prepared role cache identity changed")
        return result
    keys = inherited.PACK_FIELDS + ("reference",)
    if role == "train":
        keys += ("capacity_state",)
    with np.load(old_path, allow_pickle=False) as archive:
        pack = {name: archive[name] for name in keys}
    np.testing.assert_array_equal(pack["ids"].astype(str), names)
    np.testing.assert_array_equal(pack["query_records"], c.QUERY)
    if str(pack["scaler_sha256"]) != benchmark_metadata()[fold, "scaler.json"]:
        raise ValueError("Role archive scaler mismatch")
    if role == "train":
        for name, value in zip(names, pack["capacity_state"]):
            if _array_sha(value) != signal_binding()[name]["capacity_state_sha256"]:
                raise ValueError("Capacity support differs from the frozen label manifest")
    scaler = physical_scaler(fold, roles if role != "test" else None)
    features, masks, valid_bins, reference_records = [], [], [], []
    reuse = fold in c.OLD_FOLDS
    if reuse:
        original = c.path_setting("PCSA_V4_ORIGINAL")
        old = original / V1_DIR / "data" / fold / f"{role}.npz"
        old_certificate = (c.read(original / "research/sr111_physical_view_v1/report/EXPERIMENT_LOCK.json")
                           ["artifact_sha256"].get(old.relative_to(original).as_posix()))
        if role == "test":
            old_certificate = c.read(old.with_suffix(".json"))["archive_sha256"] if old.is_file() else None
        reuse = old_certificate is not None and old.is_file()
    if reuse:
        if c.sha(old) != old_certificate:
            raise ValueError("V1 pack does not match its certificate")
        with np.load(old, allow_pickle=False) as archive:
            for key in ("ids", "point_mask", "target_encoded", "score_mask", "loss_mask",
                        "anchor_capacity_state"):
                np.testing.assert_array_equal(archive[key], pack[key])
            pack.update(physical_features=archive["physical_features"], physical_mask=archive["physical_mask"])
    for name in names if role == "test" or not reuse else ():
        observable = read_observable(name)
        if not reuse:
            values, mask = views.apply_physical_scaler(observable, scaler)
            features.append(values)
            masks.append(mask)
        valid_bins.append(int(observable["bin_valid"].sum()))
        reference_records.append(observable["reference_records"])
    if not reuse:
        pack.update(physical_features=np.stack(features), physical_mask=np.stack(masks))
    if np.any(pack["physical_mask"] & ~pack["point_mask"]):
        raise ValueError("Physical branch exceeds the original point support")
    if role == "test":
        pack.update(valid_bins=np.asarray(valid_bins), reference_records=np.asarray(reference_records))
    store_pack(path, pack)
    result = dict(fold=fold, role=role, cells=len(names), v1_physical_pack_reused=reuse,
                  archive_sha256=c.sha(path), benchmark_role_receipt_sha256=c.sha(old_path.with_suffix(".json")),
                  historical_archive_sha256=old_receipt["archive"]["sha256"],
                  raw_scaler_sha256=benchmark_metadata()[fold, "scaler.json"],
                  reference_scaler_sha256=benchmark_metadata()[fold, "reference_scaler.json"],
                  physical_scaler_sha256=c.sha(c.PRIVATE / "scalers" / f"{fold}.json"))
    c.write(receipt_path, result)
    return result


@lru_cache(maxsize=1)
def signal_binding():
    path = c.path_setting("PCSA_V4_SIGNAL_MANIFEST")
    if c.sha(path) != original_bindings()["signal_manifest_sha256"]:
        raise ValueError("Original signal manifest differs")
    return c.read(path)["cells"]


def load_data(fold, role):
    if role == "test":
        c.verify_source_seal()
        prepare_role(fold, role)
    path = c.PRIVATE / "data" / fold / f"{role}.npz"
    receipt = c.read(path.with_suffix(".json"))
    if (role != "test" and c.verify_lock()["source_roles"][f"{fold}/{role}"] != receipt
            or c.sha(path) != receipt["archive_sha256"]):
        raise ValueError("Role-pack lock mismatch")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
