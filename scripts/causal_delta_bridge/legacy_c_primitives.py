"""HCLD C-v1: prefix-first, record-local, explicitly traced observations.

The supplied BatteryLife product is not instrument-level raw data. Whole-pickle
deserialisation reads future bytes; only the independent prefix function, its
traces and registered interventions establish the downstream dependency limit.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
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
    """Bind the actual supplied package, never the earlier missing-file names."""
    package_dir = Path(package_dir)
    required = ("01_STUDY_AND_DATA.md", "05_LITERATURE_AND_PROVENANCE.md", "protocol_proposal.json")
    missing = [name for name in required if not (package_dir / name).is_file()]
    if missing:
        raise DataContractBlocked("Missing C data/engineering contract: " + ", ".join(missing))
    proposal = json.loads((package_dir / "protocol_proposal.json").read_text(encoding="utf-8-sig"))
    if proposal['data']['history_records'] != 100 or proposal['data']['points_per_phase'] != 150:
        raise DataContractBlocked('Unsupported C dimensions; require a new explicit version')
    return proposal


C_RULES = {
    'version': 'hcld_causal_v1_rules_20261018_01',
    'history_records': 100, 'phase_points': 150,
    'soh': 'max(all finite nonnegative record Qd)/(static nominal_Ah*static DoD)',
    'soh_acceptance': 'all first100 record values finite and >0.01; no upper SOH filter',
    'capacity_overrides': {},
    'current_unit': 'A', 'current_threshold_C': 0.01,
    'voltage_unit': 'V', 'capacity_unit': 'Ah', 'time_unit': 's',
    'phase_rule': 'charge I>nominal_Ah*.01A; discharge I<-nominal_Ah*.01A; rest excluded',
    'raw_valid': 'time,V,I,Qphase finite; V>0; Qphase>=0; correct phase sign',
    'time_rule': 'original record order; strictly increasing runs; no cross-run interpolation',
    'gap_rule': 'break when dt>10*median positive dt of adjacent valid same-phase source points',
    'duplicate_time': 'break run at nonpositive dt; never sort or merge across record order',
    'resampling': 'linear at150 evenly spaced times from first to last valid phase sample; no extrapolation',
    'singleton': 'only exact-time grid hits are valid; all other points missing',
    'point_mask': 'common to V,I,Q; true only with an explicit supporting source point/bracket',
    'scaling': 'source-train pooled real SOH scalar and per-phase/channel VIQ affine mean/std; floor1e-6',
    'targets': 'same record-local SOH at retained ordinal index0..4999; valid realSOH>0.01; no repair/tail',
    'endpoint': 'last actual accepted record label; termination reason unknown; not certified EOL',
    'legacy_labels_used': False, 'whole_pickle_future_bytes_deserialised': True,
}


def domain_from_id(battery_id: str) -> str:
    """Domain is evaluation metadata only; it is never a model input."""
    mapping = (('ISU-ILCC_', 'ISU_ILCC'), ('Stanford_', 'Stanford_2'),
               ('Tongji', 'Tongji'), ('UL-PUR_', 'UL_PUR'))
    for prefix, domain in mapping:
        if battery_id.startswith(prefix):
            return domain
    return battery_id.split('_')[0]


def record_soh(record: Mapping[str, Any], denominator: float) -> tuple[float, bool, int]:
    """Accepted supplied-record capacity and its exact maximum source index."""
    qd = np.asarray(record.get('discharge_capacity_in_Ah', []), dtype=np.float64)
    if qd.ndim != 1 or not qd.size or not np.isfinite(qd).all() or np.any(qd < 0):
        return 0., False, -1
    index = int(np.argmax(qd))
    soh = float(qd[index] / denominator)
    if not np.isfinite(soh) or soh <= .01:
        return 0., False, index
    return soh, True, index


def resample_record(record: Mapping[str, Any], nominal: float) -> dict[str, np.ndarray]:
    """Time-resample disjoint record-local phases and retain pointwise brackets."""
    values = np.zeros((2, 3, 150), dtype=np.float32)
    valid = np.zeros((2, 150), dtype=bool)
    left = np.full((2, 150), -1, dtype=np.int32)
    right = left.copy()
    weight = np.zeros((2, 150), dtype=np.float32)
    grid_time = np.zeros((2, 150), dtype=np.float64)
    fields = ('time_in_s', 'voltage_in_V', 'current_in_A',
              'charge_capacity_in_Ah', 'discharge_capacity_in_Ah')
    arrays = [np.asarray(record.get(k, []), dtype=np.float64) for k in fields]
    if any(a.ndim != 1 for a in arrays) or len({len(a) for a in arrays}) != 1:
        return dict(RAW=values, point_valid=valid, left=left, right=right,
                    weight=weight, grid_time=grid_time)
    t, voltage, current, qc, qd = arrays
    for phase, capacity in enumerate((qc, qd)):
        sign = current > nominal * .01 if phase == 0 else current < -nominal * .01
        keep = (sign & np.isfinite(t) & np.isfinite(voltage) & np.isfinite(current)
                & np.isfinite(capacity) & (voltage > 0) & (capacity >= 0))
        indices = np.flatnonzero(keep)
        if not len(indices):
            continue
        positive_edges = ((np.diff(indices) == 1) & (np.diff(t[indices]) > 0))
        positive_dt = np.diff(t[indices])[positive_edges]
        gap = float(10 * np.median(positive_dt)) if len(positive_dt) else 0.
        # A reversed global span cannot define a coherent phase-time grid.
        if t[indices[-1]] < t[indices[0]]:
            continue
        grid = np.linspace(t[indices[0]], t[indices[-1]], 150, dtype=np.float64)
        grid_time[phase] = grid
        edge = ((np.diff(indices) == 1) & (np.diff(t[indices]) > 0)
                & (np.diff(t[indices]) <= gap))
        bounds = np.r_[0, np.flatnonzero(~edge) + 1, len(indices)]
        for start, stop in zip(bounds[:-1], bounds[1:]):
            source = indices[start:stop]
            if len(source) == 1:
                output = np.flatnonzero(np.isclose(grid, t[source[0]], rtol=0, atol=1e-9))
                lo = hi = np.full(len(output), source[0], dtype=np.int64)
                alpha = np.zeros(len(output))
            else:
                output = np.flatnonzero((grid >= t[source[0]]) & (grid <= t[source[-1]]))
                if not len(output):
                    continue
                place = np.searchsorted(t[source], grid[output], side='right')
                place = np.clip(place, 1, len(source) - 1)
                lo, hi = source[place - 1], source[place]
                alpha = (grid[output] - t[lo]) / (t[hi] - t[lo])
            if not len(output):
                continue
            channels = np.stack((voltage, current, capacity))
            values[phase, :, output] = (channels[:, lo] * (1 - alpha) + channels[:, hi] * alpha).T.astype(np.float32)
            valid[phase, output] = True
            left[phase, output], right[phase, output] = lo, hi
            weight[phase, output] = alpha.astype(np.float32)
    return dict(RAW=values, point_valid=valid, left=left, right=right,
                weight=weight, grid_time=grid_time)


def prefix_features(raw: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Only this independent prefix object enters SOH/RAW transformations."""
    prefix = extract_prefix_records(raw, 100)
    if len(prefix.records) != 100:
        raise DataContractBlocked('FEWER_THAN_100_RECORDS')
    nominal, dod = nominal_capacity_and_dod(prefix)
    soh = [record_soh(record, nominal * dod) for record in prefix.records]
    bad = [i for i, (_, good, _) in enumerate(soh) if not good]
    if bad:
        raise DataContractBlocked('INCOMPLETE_SOH100_AT_' + ','.join(map(str, bad)))
    phases = [resample_record(record, nominal) for record in prefix.records]
    real = np.asarray([v[0] for v in soh], dtype=np.float32)
    result = {key: np.stack([p[key] for p in phases]) for key in phases[0]}
    result.update(soh_real=real, soh_encoded=((real - np.float32(.8)) / np.float32(.2)).astype(np.float32),
                  soh_capacity_index=np.asarray([v[2] for v in soh], dtype=np.int32))
    result['coverage'] = result['point_valid'].reshape(100, 2, 15, 10).mean(-1).astype(np.float32)
    if not np.isfinite(result['RAW']).all():
        raise ValueError('Nonfinite C RAW after explicit source masking')
    return result


def source_targets(raw: Mapping[str, Any], *, task: str, role: str,
                   battery_id: str, registry: RoleRegistry) -> dict[str, np.ndarray]:
    """Future supervision is role-authorised and separate from prefix_features."""
    registry.assert_access(task, role, battery_id, purpose='source_future')
    nominal, dod = nominal_capacity_and_dod(extract_prefix_records(raw, 100))
    target = np.zeros(5000, dtype=np.float32)
    mask = np.zeros(5000, dtype=bool)
    source_index = np.full(5000, -1, dtype=np.int32)
    cycle_number = np.full(5000, '', dtype='<U64')
    start_seconds = np.zeros(5000, dtype=np.float64)
    start_valid = np.zeros(5000, dtype=bool)
    supplied_record = np.zeros(5000, dtype=bool)
    for i, record in enumerate(raw['cycle_data'][:5000]):
        supplied_record[i] = True
        cycle_number[i] = str(record.get('cycle_number', ''))
        supplied_time = np.asarray(record.get('time_in_s', []), dtype=np.float64)
        if supplied_time.ndim == 1 and supplied_time.size and np.isfinite(supplied_time[0]):
            start_seconds[i], start_valid[i] = supplied_time[0], True
        value, good, index = record_soh(record, nominal * dod)
        if good:
            target[i] = np.float32((value - .8) / .2)
            mask[i] = True
            source_index[i] = index
    return dict(target=target, mask=mask, target_capacity_index=source_index,
                retained_record_index=np.arange(5000, dtype=np.int32),
                supplied_record=supplied_record, supplied_cycle_number=cycle_number,
                supplied_record_start_seconds=start_seconds, supplied_start_time_valid=start_valid)


def fit_source_scaler(rows: Sequence[Mapping[str, np.ndarray]], train_ids: Sequence[str]) -> dict[str, Any]:
    """One pooled SOH scalar and phase/channel VIQ statistics from train only."""
    if len(rows) != len(train_ids) or not rows:
        raise ValueError('Scaler requires nonempty source-train rows and exact identities')
    s = np.concatenate([r['soh_real'] for r in rows]).astype(np.float64)
    count = np.zeros((2, 3), dtype=np.int64)
    total = np.zeros((2, 3), dtype=np.float64)
    square = np.zeros((2, 3), dtype=np.float64)
    for row in rows:
        raw = np.asarray(row['RAW'], dtype=np.float64)
        mask = np.broadcast_to(row['point_valid'][:, :, None, :], raw.shape)
        safe = np.where(mask, raw, 0.)
        count += mask.sum((0, 3))
        total += safe.sum((0, 3))
        square += np.square(safe).sum((0, 3))
    mean = total / np.maximum(count, 1)
    std = np.sqrt(np.maximum(square / np.maximum(count, 1) - mean * mean, 0.))
    return dict(fit_role='train', train_ids_sha256=ids_sha256(train_ids),
                soh_mean=float(s.mean()), soh_std=max(float(s.std()), 1e-6),
                raw_mean=mean.tolist(), raw_std=np.maximum(std, 1e-6).tolist(),
                raw_count=count.tolist(), std_floor=1e-6, rules=C_RULES['version'])


def apply_source_scaler(row: Mapping[str, np.ndarray], scaler: Mapping[str, Any]) -> dict[str, np.ndarray]:
    point = np.asarray(row['point_valid'], dtype=bool)
    observed = np.broadcast_to(point[:, :, None, :], (100, 2, 3, 150)).copy()
    raw = np.asarray(row['RAW'], dtype=np.float32)
    safe = np.where(observed, raw, np.float32(0))
    mean = np.asarray(scaler['raw_mean'], dtype=np.float32)[None, :, :, None]
    std = np.asarray(scaler['raw_std'], dtype=np.float32)[None, :, :, None]
    standard = np.where(observed, (safe - mean) / std, np.float32(0)).astype(np.float32)
    encoded = np.asarray(row['soh_encoded'], dtype=np.float32)
    return dict(S=((row['soh_real'] - scaler['soh_mean']) / scaler['soh_std']).astype(np.float32),
                z100=np.asarray(encoded[-1], dtype=np.float32), soh_encoded=encoded,
                RAW=standard, observed=observed, point_valid=point, coverage=np.asarray(row['coverage'], dtype=np.float32))


def prefix_digest(row: Mapping[str, np.ndarray]) -> str:
    value = hashlib.sha256()
    for name in sorted(row):
        array = np.ascontiguousarray(row[name])
        value.update(name.encode()); value.update(str(array.dtype).encode()); value.update(array.tobytes())
    return value.hexdigest()


def verify_inner_barrier(root: str | Path, execution_lock_sha256: str) -> dict[str, Any]:
    """Fail closed before any inner future computation; 56 exact selected cells."""
    root = Path(root)
    lock_path = root / 'configs/HCLD_EXECUTION_LOCK.json'
    if not lock_path.is_file() or file_sha256(lock_path) != execution_lock_sha256:
        raise PermissionError('Inner future sealed: execution lock identity mismatch')
    cells = [(task, variant, seed) for task in EXPECTED_TASKS
             for variant in ('B_S', 'B_R', 'B_CAT', 'H_FIXED', 'H_ALIGN', 'H_FULL', 'B_BMF')
             for seed in (42, 2024)]
    barrier = root / 'report/hcld_v1/ALL_SOURCE_SELECTIONS_COMPLETE.json'
    if not barrier.is_file():
        raise PermissionError('Inner future sealed: missing 56-selected barrier')
    receipt = json.loads(barrier.read_text(encoding='utf-8-sig'))
    if receipt.get('status') != 'PASS' or receipt.get('selected_count') != len(cells):
        raise PermissionError('Inner future sealed: incomplete selected count')
    if receipt.get('execution_lock_sha256') != execution_lock_sha256:
        raise PermissionError('Inner future sealed: barrier execution identity mismatch')
    entries = receipt.get('cells', [])
    if len(entries) != len(cells):
        raise PermissionError('Inner future sealed: duplicate or missing selected entries')
    actual = {(e.get('task'), e.get('variant'), int(e.get('seed', -1))) for e in entries}
    if actual != set(cells):
        raise PermissionError('Inner future sealed: selected cell identities mismatch')
    for entry in entries:
        path = (root / entry['selected_path']).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_sha256(path) != entry['selected_sha256']:
            raise PermissionError('Inner future sealed: selected checkpoint hash mismatch')
    return receipt
