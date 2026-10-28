"""Explicit old/new artifact roots and NumPy-only audit utilities."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD_ROOT = ROOT.parent / "_causal_delta_bridge_20261028_worktree"
OLD_PRIVATE = OLD_ROOT / ".cache/causal_delta_bridge_20261028"
STAGE = "target_observation_validity_20261028"
PRIVATE = ROOT / ".cache" / STAGE
REPORT = ROOT / "report" / STAGE
PUBLIC = ROOT / "results" / STAGE
C_DATA = ROOT.parent / "_hcld_observation_dynamics_worktree/dataset/hcld_causal_v1"
PROCESSED = ROOT.parent / "experiments/bdtf_v1/local_official_preprocess_v1/processed_SOH"
BASE = "8a1cf83c795ce5bf89fb33e8103f6f4a7ebc1780"
BRANCH = "codex/target-observation-validity-20261028"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
SEEDS = (42, 3407, 2024)
ARMS = ("N", "A", "D")
RIDGES = ("S", "A", "D")
STATE = {"missing": 0, "supported": 1, "invalid": 2, "uncertain": 3}

def require(ok, why):
    if not ok:
        raise RuntimeError(why)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not exclusive or not path.exists(), "EXCLUSIVE_FILE_ALREADY_EXISTS")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    temporary.replace(path)

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def array_sha(arrays):
    if not isinstance(arrays, dict):
        arrays = {"array": arrays}
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        a = np.ascontiguousarray(value)
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as a:
        if keys is not None:
            require(set(keys) <= set(a.files), "MISSING_ARRAY_KEYS")
        return {k: a[k].copy() for k in (a.files if keys is None else keys)}

def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)

def query_cycles():
    return np.rint(np.linspace(101., 5000., 128, dtype=np.float64)).astype(np.int64)

def query_indices():
    return query_cycles() - 1

def task_manifest(task):
    index = read(OLD_PRIVATE / "P0_DATA_MANIFEST.json")
    rec = index["tasks"][task]
    path = OLD_PRIVATE / rec["path"]
    require(sha(path) == rec["sha256"], "OLD_TASK_MANIFEST_HASH_CHANGED")
    return read(path)

def verify_rule_lock():
    path = REPORT / "OBSERVATION_RULES_V1.json"
    rules = read(path)
    for relative, digest in rules["classification_code_sha256"].items():
        require(sha(ROOT / relative) == digest, "FROZEN_CLASSIFICATION_CODE_CHANGED:" + relative)
    return rules
