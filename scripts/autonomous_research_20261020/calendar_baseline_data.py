"""Bound calendar prefix/label access. No fitting models, raw members or test access."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.cache/autonomous_research_20261020/calendar_provided_product_v1'
PUBLIC = ROOT / 'results/autonomous_research_20261020/calendar_provided_product_v1'
VERIFICATION = ROOT / 'report/autonomous_research_20261020/calendar_provided_product_v1/SOURCE_LEDGER_VERIFICATION.json'
EXPECTED_LOCK_SHA = '697e7d385e4174049e634786f62495e66ff535407c52807e1a43eaa9d8b90f85'
EXPECTED_QUALIFICATION_SHA = 'ef12b24c54d95da8b33b1f16b2855f6e5951a8479904cd246e3253b68b8c62bc'
EXPECTED_VERIFICATION_SHA = 'bfb37029050e13123138d0170b1fab5eb294ddd2a902301759e876ce660fdfc7'
GRID_DAYS = np.arange(7306, dtype=np.int64)
GRID_WEEKS = GRID_DAYS.astype(np.float64) / 7.0
VALIDATION_PURPOSES = {'source_validation_checkpoint_selection', 'frozen_source_validation_reporting'}


class DataContractError(ValueError): pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_bytes())


@dataclass
class BoundSource:
    private_root: Path
    registry: dict
    eligible: set
    artifacts: dict
    source_binding: dict
    access_log: list = field(default_factory=list)


@dataclass(frozen=True)
class PrefixRecord:
    uid: str
    condition: tuple[str, str, str]
    role: str
    q_ratio: np.ndarray
    elapsed_days: np.ndarray
    cell_type: str
    soc: float
    temperature: float


@dataclass(frozen=True)
class TargetRecord:
    uid: str
    indices: np.ndarray
    ratio: np.ndarray
    mask: np.ndarray
    purpose: str


def bind_source(private_root=PRIVATE, public_root=PUBLIC, verification_path=VERIFICATION):
    """Saved metadata and opaque hashes only; does not decode INPUT/TARGETS."""
    private_root, public_root, verification_path = map(Path, (private_root, public_root, verification_path))
    if sha(public_root / 'EXECUTION_LOCK.json') != EXPECTED_LOCK_SHA or sha(public_root / 'SOURCE_QUALIFICATION.json') != EXPECTED_QUALIFICATION_SHA or sha(verification_path) != EXPECTED_VERIFICATION_SHA:
        raise DataContractError('QUALIFIED_SOURCE_PUBLIC_IDENTITY_CHANGED')
    published = json_read(public_root / 'EXECUTION_LOCK.json'); result = json_read(public_root / 'SOURCE_QUALIFICATION.json'); proof = json_read(verification_path)
    if proof['status'] != 'PASS_SAVED_LEDGER_AND_OPAQUE_ARTIFACT_VERIFICATION' or len(proof['checks']) != 21 or not all(proof['checks'].values()):
        raise DataContractError('INDEPENDENT_21_CHECK_SOURCE_PROOF_REQUIRED')
    if result['status'] != 'COMPLETE_SOURCE_QUALIFICATION_NO_TRAINING' or result['counters']['fit_calls'] != 0:
        raise DataContractError('WRONG_SOURCE_PRODUCT_STAGE')
    if sha(private_root / 'PRIVATE_LOCK.json') != published['private_lock_sha256'] or sha(private_root / 'REGISTRY.json') != result['registry_sha256'] or sha(private_root / 'CELL_LEDGERS.json') != result['private_cell_ledgers_sha256']:
        raise DataContractError('PRIVATE_SOURCE_METADATA_BINDING_CHANGED')
    private_proof = private_root / 'SOURCE_LEDGER_VERIFICATION_PRIVATE.json'
    if sha(private_proof) != proof['private_verification_sha256']: raise DataContractError('PRIVATE_VERIFICATION_CHANGED')
    saved = json_read(private_proof); registry = json_read(private_root / 'REGISTRY.json'); ledgers = json_read(private_root / 'CELL_LEDGERS.json')
    if len(registry) != 259 or len(ledgers) != 259: raise DataContractError('FULL_REGISTERED_COHORT_REQUIRED')
    by_uid = {}; eligible = set(); artifact_hashes = {}; artifacts_checked = 0; ledgers_checked = 0
    for record, ledger in zip(registry, ledgers):
        uid = record['alias']
        if uid in by_uid or Path(uid).name != uid: raise DataContractError('NONUNIQUE_OR_UNSAFE_ALIAS')
        if any(record[k] != ledger[k] for k in ('index', 'role', 'condition_index')): raise DataContractError('ROLE_OR_INDEX_MISMATCH')
        by_uid[uid] = record
        if record['role'] not in ('train', 'val'):
            if (private_root / uid).exists(): raise DataContractError('SEALED_OR_PENDING_PAYLOAD_DIRECTORY_EXISTS')
            continue
        hashes = saved['unit_artifacts'][uid]
        if hashes != ledger['artifact_sha256']: raise DataContractError('ARTIFACT_LEDGER_DISAGREEMENT')
        for name, expected in hashes.items():
            if Path(name).name != name or sha(private_root / uid / name) != expected: raise DataContractError('REGISTERED_SOURCE_ARTIFACT_CHANGED')
            artifacts_checked += 1
        if sha(private_root / uid / 'LEDGER.json') != saved['unit_ledgers_sha256'][uid]: raise DataContractError('UNIT_LEDGER_CHANGED')
        ledgers_checked += 1; artifact_hashes[uid] = hashes
        if ledger.get('prefix_eligible'): eligible.add(uid)
    if (artifacts_checked, ledgers_checked) != (744, 186): raise DataContractError('SOURCE_ARTIFACT_CHECK_COUNT')
    if sum(by_uid[u]['role'] == 'train' for u in eligible) != 120 or sum(by_uid[u]['role'] == 'val' for u in eligible) != 41:
        raise DataContractError('FIXED_ELIGIBLE_PREFIX_COHORT')
    return BoundSource(private_root, by_uid, eligible, artifact_hashes,
         dict(public_lock_sha256=EXPECTED_LOCK_SHA, qualification_sha256=EXPECTED_QUALIFICATION_SHA,
              verification_sha256=EXPECTED_VERIFICATION_SHA, artifact_hash_checks=artifacts_checked, ledger_hash_checks=ledgers_checked))


def checked_artifact(source, uid, name, expected_role):
    record = source.registry.get(uid)
    if record is None or record['role'] != expected_role or expected_role not in ('train', 'val') or uid not in source.eligible:
        raise DataContractError('SEALED_PENDING_WRONG_ROLE_OR_INELIGIBLE_ACCESS')
    if name not in ('INPUT.json', 'TARGETS.json'): raise DataContractError('BASELINES_MAY_NOT_DECODE_RAW_OR_FOUR_COLUMNS')
    body = (source.private_root / uid / name).read_bytes()
    if hashlib.sha256(body).hexdigest() != source.artifacts[uid][name]: raise DataContractError('PREFIX_OR_LABEL_BYTES_CHANGED')
    source.access_log.append(dict(uid=uid, role=expected_role, decoded_artifact=name))
    return json.loads(body)


def validate_prefix(record):
    q, times = np.asarray(record.q_ratio), np.asarray(record.elapsed_days)
    if q.shape != (4,) or times.shape != (4,) or not np.isfinite(q).all() or np.any(q <= 0) or q[0] != 1 or not np.isfinite(times).all() or times[0] != 0 or not np.all(np.diff(times) > 0):
        raise DataContractError('FOUR_ELIGIBLE_RATIO_AND_DAY_COORDINATES_REQUIRED')
    if not np.isfinite([record.soc, record.temperature]).all() or not isinstance(record.cell_type, str): raise DataContractError('INVALID_NOMINAL_METADATA')


def load_prefixes(source, role):
    if role not in ('train', 'val'): raise DataContractError('SEALED_TEST_OR_PENDING_PREFIX_READ_FORBIDDEN')
    records = []
    for uid, metadata in source.registry.items():
        if metadata['role'] != role or uid not in source.eligible: continue
        values = checked_artifact(source, uid, 'INPUT.json', role)
        if values['prefix_eligible'] is not True or values['fixed_prefix_rows'] != 4 or values['history_capacity_mask'] != [True] * 4:
            raise DataContractError('QUALIFIED_PREFIX_INPUT_CHANGED')
        static = metadata['metadata']; condition = (static['Cell_type'], static['SOC'], static['Temperature'])
        row = PrefixRecord(uid, condition, role, np.asarray(values['capacity_history_ratio'], np.float64),
                           np.asarray(values['history_elapsed_days'], np.float64), static['Cell_type'], float(static['SOC']), float(static['Temperature']))
        validate_prefix(row)
        if values['anchor_ratio'] != row.q_ratio[-1]: raise DataContractError('FOURTH_RECORD_ANCHOR_CHANGED')
        records.append(row)
    return records


def target_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)): return np.nan
    return float(value)


def _load_targets(source, prefixes, role, purpose):
    if role not in ('train', 'val') or any(p.role != role for p in prefixes): raise DataContractError('WRONG_TARGET_ROLE')
    out = {}
    for prefix in prefixes:
        content = checked_artifact(source, prefix.uid, 'TARGETS.json', role)
        rows = content['records']; indices = np.full(len(rows), -1, np.int64); ratios = np.full(len(rows), np.nan); masks = np.zeros(len(rows), bool)
        for k, row in enumerate(rows):
            h, ratio = target_number(row['elapsed_days']), target_number(row['capacity_ratio'])
            if np.isfinite(h) and h == round(h): indices[k] = int(h)
            ratios[k] = ratio
            if not isinstance(row['mask'], bool): raise DataContractError('TARGET_MASK_MUST_BE_BOOLEAN')
            masks[k] = row['mask']
            if masks[k] and (not 0 < indices[k] <= 7305 or not np.isfinite(ratio) or ratio <= 0):
                raise DataContractError('SUPPORTED_TARGET_NOT_FIXED_INTEGER_DAY_FINITE_RATIO')
        out[prefix.uid] = TargetRecord(prefix.uid, indices, ratios, masks, purpose)
    return out


def load_train_targets(source, prefixes):
    """Source supervised fitting legitimately uses its target values and indices."""
    return _load_targets(source, prefixes, 'train', 'source_supervised_fitting')


def load_validation_targets(source, prefixes, *, purpose):
    """Explicit source-validation selection/reporting, never test labels."""
    if purpose not in VALIDATION_PURPOSES: raise DataContractError('EXPLICIT_VALIDATION_PURPOSE_REQUIRED')
    return _load_targets(source, prefixes, 'val', purpose)


def canonical_condition_aliases(source):
    """Static registered condition indices; identical public aliases across phases."""
    aliases = {}
    reverse = {}
    for record in source.registry.values():
        static = record['metadata']
        condition = (static['Cell_type'], static['SOC'], static['Temperature'])
        index = record['condition_index']
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise DataContractError('INVALID_REGISTERED_CONDITION_INDEX')
        alias = f'G{index:03d}'
        if condition in aliases and aliases[condition] != alias or alias in reverse and reverse[alias] != condition:
            raise DataContractError('REGISTERED_CONDITION_INDEX_NOT_ONE_TO_ONE')
        aliases[condition] = alias
        reverse[alias] = condition
    return aliases


@dataclass(frozen=True)
class PrefixScaler:
    mean: np.ndarray
    scale: np.ndarray
    cell_types: tuple[str, ...]
    fitted_prefixes: int

    @property
    def dimension(self): return 10 + 1 + len(self.cell_types)

    def to_dict(self):
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(), cell_types=list(self.cell_types),
                    fitted_prefixes=self.fitted_prefixes, unknown_type_index=0,
                    numeric_order=['ratio0..3', 'elapsed_days0..3', 'nominal_SOC', 'nominal_Temperature'])

    @classmethod
    def from_dict(cls, data):
        out = cls(np.asarray(data['mean'], np.float64), np.asarray(data['scale'], np.float64), tuple(data['cell_types']), int(data['fitted_prefixes']))
        if out.mean.shape != (10,) or out.scale.shape != (10,) or not np.isfinite(out.mean).all() or not np.isfinite(out.scale).all() or np.any(out.scale <= 0): raise DataContractError('INVALID_SAVED_PREFIX_SCALER')
        return out


def numeric_prefix(prefix):
    validate_prefix(prefix)
    return np.concatenate((prefix.q_ratio, prefix.elapsed_days, [prefix.soc, prefix.temperature])).astype(np.float64)


def fit_prefix_scaler(train_prefixes):
    if not train_prefixes or any(x.role != 'train' for x in train_prefixes) or len({x.uid for x in train_prefixes}) != len(train_prefixes):
        raise DataContractError('PREPROCESSOR_TRAIN_PREFIXES_ONLY')
    x = np.stack([numeric_prefix(p) for p in train_prefixes]); mean = x.mean(axis=0); scale = x.std(axis=0, ddof=0); scale[scale == 0] = 1
    return PrefixScaler(mean, scale, tuple(sorted({p.cell_type for p in train_prefixes})), len(train_prefixes))


def transform_prefix(prefix, scaler):
    value = (numeric_prefix(prefix) - scaler.mean) / scaler.scale
    onehot = np.zeros(len(scaler.cell_types) + 1)
    index = scaler.cell_types.index(prefix.cell_type) + 1 if prefix.cell_type in scaler.cell_types else 0
    onehot[index] = 1
    return np.concatenate((value, onehot))


@dataclass(frozen=True)
class QueryFeatures:
    static: np.ndarray
    h_days: np.ndarray
    weeks: np.ndarray
    anchor_ratio: float
    history_q: np.ndarray
    history_weeks: np.ndarray


def make_query(prefix, h_days, scaler):
    """Each query is the same function alone or in any query set. No labels."""
    h = np.asarray(h_days, np.float64).reshape(-1)
    if not np.isfinite(h).all() or np.any(h != np.rint(h)) or np.any(h < 0) or np.any(h > 7305): raise DataContractError('FIXED_INTEGER_DAY_QUERY_RANGE')
    return QueryFeatures(static=transform_prefix(prefix, scaler), h_days=h.astype(np.int64), weeks=h / 7.,
                         anchor_ratio=float(prefix.q_ratio[-1]), history_q=prefix.q_ratio.copy(),
                         history_weeks=prefix.elapsed_days.copy() / 7.)
