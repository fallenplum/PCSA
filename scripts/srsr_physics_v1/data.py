"""Source-only nested datasets and unchanged complete LODO datasets."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .features import fit_scaler, transform

KEYS = ("raw", "point_mask", "reference", "ids", "domains", "query_records",
        "target_encoded", "loss_mask", "score_mask", "legacy_score_mask",
        "anchor_label_encoded", "anchor_capacity_state", "capacity_state")
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def load_existing(binding, fold, role):
    path = Path(binding["existing_root"]) / ".cache/viq_only_10lodo_v1/data/folds" / fold / (role+".npz")
    certificate = read(path.with_suffix(".json"))
    digest = sha(path)
    assert digest == certificate["archive"]["sha256"], "ORIGINAL_PACK_SHA_MISMATCH"
    with np.load(path, allow_pickle=False) as archive:
        pack = {key: archive[key] for key in KEYS}
    assert np.array_equal(pack["query_records"], QUERY)
    return pack, dict(path=str(path), sha256=digest)


def _statistics(physical, mask):
    from scripts.signal_only_4lodo_epo.data import signal_statistics, scaler_from_statistics
    return scaler_from_statistics([signal_statistics(x, m) for x, m in zip(physical, mask)])


def _reference_scaler(physical, mask):
    from scripts.self_reference_selection.views import reference_scale
    transformed, observed = [], []
    for x, m in zip(physical, mask):
        reference = reference_scale(x, m)
        if reference["valid"]:
            normalized = x.astype(np.float64).copy()
            normalized[..., 1:] /= reference["scale"]
            transformed.append(normalized)
            observed.append(m)
    if not transformed:
        raise RuntimeError("NO_VALID_SOURCE_REFERENCE")
    return _statistics(transformed, observed)


def prepare(binding_path, spec_path):
    binding, spec = read(binding_path), read(spec_path)
    output = Path(binding["private_root"]) / "data"
    output.mkdir(parents=True, exist_ok=True)
    prefix_path = Path(binding["prefix_features"])
    assert sha(prefix_path) == binding["prefix_features_sha256"]
    with np.load(prefix_path, allow_pickle=False) as archive:
        ids = archive["ids"].astype(str)
        physical = archive["physical_viq"]
        mask = archive["point_mask"]
        features = archive["features"]
    positions = {name: i for i, name in enumerate(ids)}
    contracts = read(binding["nested_contracts"])
    receipts = {}
    for context in spec["source_inner_contexts"]:
        name, fold = context["name"], context["outer"]
        destination = output / name
        destination.mkdir(parents=True, exist_ok=True)
        if (destination / "MANIFEST.json").exists():
            receipts[name] = read(destination / "MANIFEST.json")
            continue
        train, train_source = load_existing(binding, fold, "train")
        val, val_source = load_existing(binding, fold, "val")
        joined = {key: (train[key] if key == "query_records" else np.concatenate((train[key], val[key]), 0)) for key in KEYS}
        lookup = {str(value): i for i, value in enumerate(joined["ids"])}
        contract = contracts[name]
        role_sets = {role: set(contract["ids"][role]) for role in ("train", "val", "inner")}
        assert not role_sets["train"] & role_sets["val"]
        assert not role_sets["train"] & role_sets["inner"]
        assert not role_sets["val"] & role_sets["inner"]
        assert set(lookup) == set.union(*role_sets.values())
        assert not np.any(joined["domains"].astype(str) == fold)
        ptrain = np.array([positions[v] for v in contract["ids"]["train"]])
        original_scaler = _statistics(physical[ptrain], mask[ptrain])
        reference_scaler = _reference_scaler(physical[ptrain], mask[ptrain])
        feature_scaler = fit_scaler(features[ptrain])
        from scripts.self_reference_selection.views import construct_views
        rows = {}
        for role in ("train", "val", "inner"):
            wanted = contract["ids"][role]
            index = np.array([lookup[value] for value in wanted])
            pi = np.array([positions[value] for value in wanted])
            pack = {key: (joined[key] if key == "query_records" else joined[key][index]) for key in KEYS}
            assert np.array_equal(pack["point_mask"], mask[pi])
            R, N, info = construct_views(physical[pi], mask[pi], original_scaler, reference_scaler)
            pack.update(raw=R, reference=N, features=transform(features[pi], feature_scaler))
            directory = destination / role
            directory.mkdir(parents=True, exist_ok=True)
            members = {}
            for key, value in pack.items():
                path = directory / (key+".npy")
                np.save(path, value, allow_pickle=False)
                members[key] = dict(sha256=sha(path), shape=list(value.shape), dtype=str(value.dtype))
            rows[role] = dict(cells=len(index), member_identities=members,
                reference_valid=sum(v["valid"] for v in info), outer_target_used=False)
        identity = dict(status="DONE_WITH_EVIDENCE", name=name, source_archives=[train_source,val_source],
            original_scaler=original_scaler, reference_scaler=reference_scaler, feature_scaler=feature_scaler,
            roles=rows, original_L_labels_reused=False, current_V11_labels_reused=True,
            outer_target_array_decodes=0, split_redrawn=False)
        write(destination / "MANIFEST.json", identity)
        receipts[name] = identity
    for fold in spec["folds"]:
        destination = output / fold
        destination.mkdir(parents=True, exist_ok=True)
        if (destination / "MANIFEST.json").exists():
            receipts[fold] = read(destination / "MANIFEST.json")
            continue
        roles = read(Path(binding["existing_root"])/".cache/viq_only_10lodo_v1/data/folds"/fold/"roles.json")
        train_ids = roles["train"]
        # Some historical manifests wrap role members in a names/ids field.
        if isinstance(train_ids, dict):
            train_ids = train_ids.get("ids", train_ids.get("names"))
        ptrain = np.array([positions[value] for value in train_ids])
        scaler = fit_scaler(features[ptrain])
        identity = dict(status="DONE_WITH_EVIDENCE", name=fold, feature_scaler=scaler,
                        original_R_N_processing="unchanged_existing_authenticated_fold_packs",
                        prefix_features_sha256=binding["prefix_features_sha256"], target_arrays_decoded=0)
        write(destination / "MANIFEST.json", identity)
        receipts[fold] = identity
    write(output / "PREPARATION_COMPLETE.json", dict(status="DONE_WITH_EVIDENCE", contexts=receipts,
                                                    target_arrays_decoded=0))
    return receipts


def load(binding, context, fold, role, *, target_allowed=False):
    if role == "test" and not target_allowed:
        raise RuntimeError("TARGET_NOT_YET_SEALED_FOR_EVALUATION")
    directory = Path(binding["private_root"]) / "data" / context
    manifest = read(directory / "MANIFEST.json")
    lock_path = Path(binding["execution_lock"])
    if lock_path.exists():
        lock = read(lock_path)
        assert sha(directory / "MANIFEST.json") == lock["data_manifest_sha256"][context]
    if context.startswith("outer_"):
        for key in (*KEYS, "features"):
            expected = manifest["roles"][role]["member_identities"][key]["sha256"]
            assert sha(directory / role / (key+".npy")) == expected, ("NESTED_DATA_MEMBER_SHA", context,role,key)
        return {key: np.load(directory / role / (key+".npy"), mmap_mode="r", allow_pickle=False)
                for key in (*KEYS, "features")}
    pack, _ = load_existing(binding, fold, role)
    if lock_path.exists() and role != "test":
        parent = Path(binding["existing_root"])/".cache/viq_only_10lodo_v1/data/folds"/fold
        assert sha(parent/(role+".json")) == lock["original_source_certificate_sha256"][fold][role]
    assert sha(binding["prefix_features"]) == binding["prefix_features_sha256"]
    with np.load(binding["prefix_features"], allow_pickle=False) as archive:
        ids, values = archive["ids"].astype(str), archive["features"]
    lookup = {name: i for i, name in enumerate(ids)}
    index = np.array([lookup[str(value)] for value in pack["ids"]])
    pack["features"] = transform(values[index], manifest["feature_scaler"])
    return pack


def negative_features(pack, train, arm):
    """Preregistered input-only donor controls, with explicit failures."""
    if arm not in ("N1", "N2"):
        return pack, dict(changed=0, cells=len(pack["ids"]))
    result = dict(pack)
    f = np.array(pack["features"], copy=True)
    original = f.copy()
    rng = np.random.default_rng(20261114)
    changed = 0
    if arm == "N1":
        for domain in sorted(set(pack["domains"].astype(str))):
            indices = np.flatnonzero(pack["domains"].astype(str) == domain)
            indices = sorted(indices, key=lambda i: hashlib.sha256(str(pack["ids"][i]).encode()).hexdigest())
            for step, recipient in enumerate(indices):
                changed_records = 0
                mask_columns = np.array([6,7,8,9,10,11,18,19,20,21,22,23,30,31,32,33,34,35,42,43,44,45,46,47])
                for record in range(100):
                    need = original[recipient, record, mask_columns] > 0
                    for offset in range(1, len(indices)):
                        donor = indices[(step + offset) % len(indices)]
                        support = original[donor, record, mask_columns] > 0
                        if np.all(~need | support):
                            f[recipient, record] = original[donor, record]
                            for group in range(4):
                                left = group*12
                                f[recipient, record, left+6:left+12] = original[recipient, record, left+6:left+12]
                                f[recipient, record, left:left+6] *= original[recipient, record, left+6:left+12]
                            changed_records += 1
                            break
                changed += int(changed_records > 0)
    else:
        for group in range(4):
            for column in range(6):
                source = train["features"][..., group*12+column]
                available = train["features"][..., group*12+6+column] > 0
                values = source[available]
                if len(values):
                    shape = f[..., group*12+column].shape
                    sample = rng.choice(values, size=shape, replace=True)
                    f[..., group*12+column] = np.where(f[..., group*12+6+column]>0, sample, 0.)
        changed = len(f)
    result["features"] = f
    return result, dict(changed=changed, cells=len(f), labels_used_for_donor_or_random=False)
