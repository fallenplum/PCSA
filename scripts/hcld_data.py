"""Prefix-first, role-checked HCLD data primitives; not the missing C contract.

No legacy cache reader, interpolation, life filtering, future repair, or implicit
capacity override is provided here.  The scientific choices in package 01 must
be supplied and locked before materialising a C cohort or training data.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

RECORD_FIELDS = (
    "cycle_number", "time_in_s", "voltage_in_V", "current_in_A",
    "charge_capacity_in_Ah", "discharge_capacity_in_Ah",
)
NUMERIC_FIELDS = RECORD_FIELDS[1:]
METADATA_FIELDS = ("nominal_capacity_in_Ah", "SOC_interval")
EXPECTED_TASKS = (
    "outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
    "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji",
)


class DataContractBlocked(ValueError):
    """Missing scientific data rule; do not substitute a legacy definition."""


def file_sha256(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def ids_sha256(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


@dataclass(frozen=True)
class PrefixRecords:
    """Owned copies of allowed metadata and at most K observed records.

    The original whole-object pickle may already contain future bytes when
    deserialised by a caller. This object claims only a dependency boundary:
    downstream prefix calculations cannot inspect records outside ``records``.
    """

    metadata: dict[str, Any]
    records: tuple[dict[str, Any], ...]
    record_index: np.ndarray
    requested_k: int


def extract_prefix_records(raw: Mapping[str, Any], k: int = 100) -> PrefixRecords:
    """Slice the record list *before* processing/copying any observation.

    Identity, domain, material, temperature, EOL, life length and processed SOH
    are intentionally absent. Metadata must be static supplied quantities.
    No assertion about upstream construction of the provided PKL is implied.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    sequence = raw.get("cycle_data")
    if not isinstance(sequence, (list, tuple)):
        raise DataContractBlocked("cycle_data must be an explicit ordered record list")
    selected = sequence[:k]  # No iteration, repair, fit or sorting over the tail.
    records = tuple({name: copy.deepcopy(record[name]) for name in RECORD_FIELDS if name in record}
                    for record in selected)
    metadata = {name: copy.deepcopy(raw[name]) for name in METADATA_FIELDS if name in raw}
    return PrefixRecords(metadata, records, np.arange(len(records), dtype=np.int64), k)


def numeric_record(record: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Keep supplied units and a per-channel finite-measurement mask.

    NaNs are not turned into observations. Missing values are replaced only in
    the returned numerical arrays and always accompanied by a false mask.
    Array length disagreement raises; no time sorting/interpolation is hidden.
    """
    arrays: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    lengths = set()
    for name in NUMERIC_FIELDS:
        if name not in record or record[name] is None:
            raise DataContractBlocked(f"Missing record field {name}; no imputation rule registered")
        value = np.asarray(record[name], dtype=np.float32)
        if value.ndim != 1:
            raise ValueError(f"{name} must be a 1-D sequence")
        valid = np.isfinite(value)
        arrays[name] = np.where(valid, value, np.float32(0))
        masks[name] = valid
        lengths.add(value.size)
    if len(lengths) != 1:
        raise ValueError("Per-record VIQ/time arrays have inconsistent lengths")
    return arrays, masks


def nominal_capacity_and_dod(prefix: PrefixRecords) -> tuple[float, float]:
    """Read explicit supplied Ah capacity and SOC interval; never infer them."""
    try:
        nominal = float(prefix.metadata["nominal_capacity_in_Ah"])
        interval = np.asarray(prefix.metadata["SOC_interval"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise DataContractBlocked("Nominal Ah capacity and static SOC_interval are required") from exc
    if not np.isfinite(nominal) or nominal <= 0:
        raise DataContractBlocked("Nominal Ah capacity must be finite and strictly positive")
    if interval.shape != (2,) or not np.isfinite(interval).all():
        raise DataContractBlocked("SOC_interval must contain two finite values")
    dod = float(interval[1] - interval[0])
    if not 0 <= interval[0] < interval[1] <= 1:
        raise DataContractBlocked("SOC_interval must be increasing within [0,1]; no fallback DoD=1")
    return nominal, dod


def observed_prefix_soh(prefix: PrefixRecords) -> tuple[np.ndarray, np.ndarray]:
    """Unrepaired supplied-record SOH=max(Qd)/(nominal_Ah*DoD).

    A nonfinite/empty Qd or a nonpositive maximum invalidates that record.
    Missing K entries are not filled. These diagnostics do not yet define
    C's acceptance, source scaling, target masks or quality thresholds.
    """
    nominal, dod = nominal_capacity_and_dod(prefix)
    values = np.zeros(len(prefix.records), dtype=np.float32)
    valid = np.zeros(len(prefix.records), dtype=bool)
    for i, record in enumerate(prefix.records):
        supplied = record.get("discharge_capacity_in_Ah")
        if supplied is None:
            continue
        qd = np.asarray(supplied, dtype=np.float64)
        if qd.ndim != 1 or not qd.size or not np.isfinite(qd).all() or qd.max() <= 0:
            continue
        soh = float(qd.max()) / nominal / dod
        values[i] = np.float32(soh)
        valid[i] = bool(np.isfinite(values[i]))
    return values, valid


def record_coordinates(prefix: PrefixRecords) -> dict[str, Any]:
    """Keep record index, supplied cycle number and supplied start seconds apart."""
    cycle_numbers: list[Any] = []
    start_seconds: list[float | None] = []
    for record in prefix.records:
        cycle_numbers.append(copy.deepcopy(record.get("cycle_number")))
        supplied = record.get("time_in_s")
        if supplied is None:
            start_seconds.append(None)
            continue
        value = np.asarray(supplied, dtype=np.float64)
        start_seconds.append(float(value[0]) if value.ndim == 1 and value.size and np.isfinite(value[0]) else None)
    return {"record_index_zero_based": prefix.record_index.tolist(),
            "supplied_cycle_number": cycle_numbers,
            "supplied_record_start_seconds": start_seconds,
            "time_semantics": "Supplied PKL seconds; no assumption of monotonic wall-clock time"}


def phase_sign_candidates(record: Mapping[str, Any], *, current_epsilon_a: float) -> dict[str, np.ndarray]:
    """Return explicit sign candidates; do not invent segmentation/resampling.

    Caller must register epsilon in A. Rest points are in neither phase;
    disjoint runs, missing channels, time support, Q choice and 150-point grid
    still require the absent data contract. Output must not be called C RAW.
    """
    if not np.isfinite(current_epsilon_a) or current_epsilon_a < 0:
        raise ValueError("Current epsilon must be an explicit nonnegative number of A")
    current = np.asarray(record.get("current_in_A"), dtype=np.float32)
    if current.ndim != 1:
        raise DataContractBlocked("Current must be a supplied 1-D ampere sequence")
    valid = np.isfinite(current)
    safe = np.where(valid, current, np.float32(0))
    return {"charge_indices": np.flatnonzero(valid & (safe > current_epsilon_a)),
            "discharge_indices": np.flatnonzero(valid & (safe < -current_epsilon_a)),
            "current_valid": valid}


class RoleRegistry:
    """Fixed historical ID roles from metadata only; no NPZ arrays are loaded."""

    def __init__(self, lock: Mapping[str, Any]):
        contracts = lock.get("source_contracts", {})
        if set(contracts) != set(EXPECTED_TASKS):
            raise DataContractBlocked("Exactly the four registered historical tasks are required")
        self.roles: dict[str, dict[str, tuple[str, ...]]] = {}
        for task, contract in contracts.items():
            role_map = {}
            for role in ("train", "val", "inner"):
                entry = contract["roles"][role]
                ids = tuple(entry["ids"])
                if not ids or len(ids) != len(set(ids)) or ids != tuple(sorted(ids)):
                    raise ValueError(f"Invalid or non-unique {task}/{role} identity list")
                if int(entry["count"]) != len(ids):
                    raise ValueError(f"Role count mismatch: {task}/{role}")
                if "id_sha256" in entry and entry["id_sha256"] != ids_sha256(ids):
                    raise ValueError(f"Role identity digest mismatch: {task}/{role}")
                if any(Path(name).name != name or not name.endswith(".pkl") for name in ids):
                    raise ValueError("Battery identities must be literal basename PKL names")
                role_map[role] = ids
            groups = [set(role_map[role]) for role in role_map]
            if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
                raise ValueError(f"Overlapping physical battery roles in {task}")
            self.roles[task] = role_map

    @classmethod
    def from_file(cls, path: str | Path) -> "RoleRegistry":
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def assert_access(self, task: str, role: str, battery_id: str, *, purpose: str = "prefix") -> None:
        if task not in self.roles or role not in self.roles[task] or battery_id not in self.roles[task][role]:
            raise PermissionError("Identity is not in the registered task role; no outer/test access")
        if purpose not in ("prefix", "source_future"):
            raise PermissionError("No generic future/evaluation access is implemented by this primitive")
        if purpose == "source_future" and role not in ("train", "val"):
            raise PermissionError("Inner future is sealed; use a separately registered all-selection barrier")


def index_supplied_pkls(root: str | Path) -> dict[str, list[Path]]:
    """Index top-level dataset PKL filenames only, without reading contents."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    result: dict[str, list[Path]] = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.pkl")):
            result.setdefault(path.name, []).append(path)
    return result


def resolve_registered_path(index: Mapping[str, Sequence[Path]], battery_id: str) -> Path:
    """Exact identity first; an explicit recorded Tongji naming alias second."""
    choices = list(index.get(battery_id, ()))
    if not choices and battery_id.startswith("Tongji"):
        alias = battery_id.replace("--", "-#")
        if alias != battery_id:
            choices = list(index.get(alias, ()))
    if len(choices) != 1:
        raise DataContractBlocked(f"Raw filename match must be unique: {battery_id}, found {len(choices)}")
    return Path(choices[0])


def require_c_contract(package_dir: str | Path) -> dict[str, Any]:
    """Fail closed rather than making this utility a substitute scientific spec."""
    package_dir = Path(package_dir)
    required = ("01_DATA_CONTRACT.md", "05_TEST_MATRIX.md", "protocol_proposal.json")
    missing = [name for name in required if not (package_dir / name).is_file()]
    if missing:
        raise DataContractBlocked("Missing C data/engineering contract: " + ", ".join(missing))
    proposal = json.loads((package_dir / "protocol_proposal.json").read_text(encoding="utf-8-sig"))
    raise DataContractBlocked("Package files are present but C scientific rule binding has not been implemented and reviewed")
