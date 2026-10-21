"""Source-only, fold-local interface for calendar within-diagnostic OOF controls."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.autonomous_research_20261020 import calendar_baseline_data as old
from scripts.autonomous_research_20261020 import qualify_calendar_within_diagnostic as qualified

QUAL_PRIVATE = ROOT / '.cache/autonomous_research_20261020/calendar_within_diagnostic_qualification_v1'
QUAL_PUBLIC = ROOT / 'results/autonomous_research_20261020/calendar_within_diagnostic_qualification_v1'
SCOPE = 'CALENDAR_WITHIN_DIAGNOSTIC_SOURCE_INTERNAL_INFORMATION_OOF_V1'
SALT = 'PCSA_CAL_WITHIN_INFO_20261021'
ARMS = ('H', 'HR')
RESPONSE_ORDER = ('d02', 'd12', 'cv0', 'cv1', 'cv2')
EXPECTED_CELLS = 120
EXPECTED_LOCK_SHA = 'e5c19bd2fd9f7320e31a78efb54c8957934aa1f530f3b821d099475e5b6c312d'
EXPECTED_QUALIFICATION_SHA = '4c5bc6cecf8ec81e44e93a7be3695602dd9d88e83a4af1e1128fa0dd3d313de0'
EXPECTED_VERIFICATION_SHA = 'd23bae2a73012278e1dcec1e91d3861b13d5ed653e110feaff5921ca36556f4d'
DEPENDENCIES = {
    'scripts/autonomous_research_20261020/calendar_baseline_data.py': '2d3357fbd0c928dd9e2f99b4f860e872104e692a2c24ae77bdf402f444906e8e',
    'scripts/autonomous_research_20261020/qualify_calendar_within_diagnostic.py': '73f534e4e3d9690061c5307e36314e6b2e3f5891fffb61a15d21a346e995eaa6',
    'scripts/autonomous_research_20261020/qualify_calendar_provided_product.py': '987ab926e979a2dd58c1c1fae22f11e998fa42923588e991764803bd6cff87ea',
}


class InformationDataError(ValueError): pass


def require(test, message):
    if not test: raise InformationDataError(message)


def cohort_sha256(prefixes):
    """Private alias order identity, never a model feature."""
    return hashlib.sha256(json.dumps([p.uid for p in prefixes], ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def make_folds(prefixes, condition_aliasmap):
    uids = [p.uid for p in prefixes]
    require(len(uids) == len(set(uids)) and set(condition_aliasmap) == set(uids)
            and all(p.role == 'train' for p in prefixes), 'EXACT_SOURCE_TRAIN_PREFIX_AND_CONDITION_MAP')
    groups, condition_aliases, reverse = {}, {}, {}
    for p in prefixes:
        alias = condition_aliasmap[p.uid]; condition = tuple(p.condition)
        require(isinstance(alias, str) and re.fullmatch(r'G[0-9]{3,}', alias) is not None, 'REGISTERED_CONDITION_ALIAS_REQUIRED')
        require(condition not in condition_aliases or condition_aliases[condition] == alias, 'CONDITION_ALIAS_CHANGED')
        require(alias not in reverse or reverse[alias] == condition, 'CONDITION_ALIAS_COLLISION')
        condition_aliases[condition] = alias; reverse[alias] = condition
        groups.setdefault(alias, []).append(p.uid)
    out = {}
    for alias, members in groups.items():
        ordered = sorted(members, key=lambda uid: hashlib.sha256((SALT + '|' + uid).encode('utf-8')).hexdigest())
        offset = int(hashlib.sha256((SALT + '|COND|' + alias).encode('utf-8')).hexdigest(), 16) % 5
        out.update({uid: (offset + rank) % 5 for rank, uid in enumerate(ordered)})
    return {uid: out[uid] for uid in uids}


@dataclass
class BoundInformationSource:
    outer_source: old.BoundSource
    prefixes: tuple
    feature_response_by_uid: dict
    feature_mask_by_uid: dict
    condition_alias_by_uid: dict
    uidfold: dict
    qualification_binding: dict
    access_log: list

    @property
    def cohort_sha256(self): return cohort_sha256(self.prefixes)


def parse_response_only(body):
    """Only top-level responses is value-decoded; raw Ah/selection remain byte spans."""
    selected = None
    for name, start, stop in qualified.object_spans(body):
        if name == 'responses':
            selected = json.loads(body[start:stop], object_pairs_hook=qualified.old.reject_duplicate_keys)
    require(isinstance(selected, dict) and set(selected) == set(RESPONSE_ORDER), 'EXACT_FIVE_RESPONSE_OBJECT_REQUIRED')
    values = np.zeros(20, np.float64); mask = np.zeros(20, bool)
    for j, name in enumerate(RESPONSE_ORDER):
        seq = selected[name]
        require(isinstance(seq, list) and len(seq) == 4, 'FOUR_FIXED_RESPONSE_SLOTS_REQUIRED')
        for k, value in enumerate(seq):
            if value is None: continue
            require(not isinstance(value, bool) and isinstance(value, (int, float)) and np.isfinite(value), 'FINITE_NUMBER_OR_NULL_RESPONSE_REQUIRED')
            values[4*j+k] = value; mask[4*j+k] = True
    return values, mask


def verify_qualification_metadata(private_root, public_root):
    """Metadata decoding and opaque hashes only; no SELECTED_SLOTS value decoding."""
    private_root, public_root = Path(private_root), Path(public_root)
    expected = {'EXECUTION_LOCK.json': EXPECTED_LOCK_SHA, 'QUALIFICATION.json': EXPECTED_QUALIFICATION_SHA,
                'DELIVERY_VERIFICATION.json': EXPECTED_VERIFICATION_SHA}
    require(all(old.sha(public_root / name) == digest for name, digest in expected.items()), 'EXACT_QUALIFICATION_PUBLIC_IDENTITIES_REQUIRED')
    require(all(old.sha(ROOT / name) == digest for name, digest in DEPENDENCIES.items()), 'FROZEN_BOUND_PARSER_MODULE_CHANGED')
    lock, result, proof = [old.json_read(public_root / name) for name in expected]
    require(result['status'] == 'COMPLETE_TRAIN_FIXED_PREFIX_PROVIDED_RPT_INTERFACE_NO_TRAINING'
            and result['lock_sha256'] == EXPECTED_LOCK_SHA and result['cells_completed'] == EXPECTED_CELLS,
            'COMPLETE_FIXED_TRAIN_QUALIFICATION_REQUIRED')
    require(proof['status'] == 'PASS_METADATA_AND_OPAQUE_HASH_ONLY' and proof['checks_passed'] == len(proof['checks']) == 73
            and all(proof['checks'].values()) and proof['expected_public_lock_sha256'] == EXPECTED_LOCK_SHA
            and proof['qualification_sha256'] == EXPECTED_QUALIFICATION_SHA, 'INDEPENDENT_73_CHECK_QUALIFICATION_PROOF_REQUIRED')
    require(old.sha(private_root / 'LOCK.json') == lock['private_lock_sha256']
            and old.sha(private_root / 'ARTIFACTS.json') == result['private_artifacts_sha256'] == proof['artifact_manifest_sha256']
            and old.sha(private_root / 'DONE.json') == proof['private_done_sha256'], 'QUALIFICATION_PRIVATE_COMPLETION_BINDING_CHANGED')
    private_lock, done, manifest = [old.json_read(private_root / name) for name in ('LOCK.json', 'DONE.json', 'ARTIFACTS.json')]
    require(done['status'] == result['status'] and done['qualification_sha256'] == EXPECTED_QUALIFICATION_SHA
            and done['artifact_manifest_sha256'] == result['private_artifacts_sha256'], 'QUALIFICATION_DONE_HASH_CHAIN_CHANGED')
    require(private_lock['source_binding'] == lock['source_binding'] == result['source_binding'], 'QUALIFICATION_ORIGINAL_SOURCE_BINDING_CHANGED')
    for name, digest in manifest.items():
        path = private_root / name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and path.resolve().is_relative_to(private_root.resolve()), 'UNSAFE_QUALIFICATION_ARTIFACT_PATH')
        require(old.sha(path) == digest, 'QUALIFIED_RESPONSE_ARTIFACT_CHANGED')
    require(len(manifest) == proof['new_manifest_artifacts'] == 245, 'EXACT_QUALIFICATION_245_ARTIFACTS_REQUIRED')
    binding = dict(qualification_lock_sha256=EXPECTED_LOCK_SHA, qualification_sha256=EXPECTED_QUALIFICATION_SHA,
                   qualification_metadata_verification_sha256=EXPECTED_VERIFICATION_SHA,
                   qualification_manifest_sha256=result['private_artifacts_sha256'], qualification_private_done_sha256=proof['private_done_sha256'],
                   metadata_json_decodes=6, opaque_qualification_artifact_checks=len(manifest))
    return lock, manifest, binding


def build_source_features(qualification_private=QUAL_PRIVATE, qualification_public=QUAL_PUBLIC):
    """Deployment history only; no new RAW, val prefix or TARGETS read."""
    lock, manifest, binding = verify_qualification_metadata(qualification_private, qualification_public)
    source = old.bind_source()
    require(source.source_binding == lock['source_binding'], 'ORIGINAL_SOURCE_BINDING_CHANGED')
    prefixes = tuple(old.load_prefixes(source, 'train'))
    require(len(prefixes) == EXPECTED_CELLS and len({p.uid for p in prefixes}) == EXPECTED_CELLS, 'ALL_FIXED_120_TRAIN_PREFIXES_REQUIRED')
    aliases = {p.uid: f"G{source.registry[p.uid]['condition_index']:03d}" for p in prefixes}
    values, masks = {}, {}
    for p in prefixes:
        require(p.role == source.registry[p.uid]['role'] == 'train' and p.uid in source.eligible, 'SOURCE_TRAIN_ONLY_FEATURE_READ')
        name = f'{p.uid}/SELECTED_SLOTS.json'; require(name in manifest, 'QUALIFIED_PREFIX_RESPONSE_FILE_REQUIRED')
        body = (Path(qualification_private) / name).read_bytes()
        require(hashlib.sha256(body).hexdigest() == manifest[name], 'RESPONSE_BYTES_CHANGED_BEFORE_DECODE')
        values[p.uid], masks[p.uid] = parse_response_only(body)
        source.access_log.append(dict(uid=p.uid, role='train', decoded_artifact='WITHIN_RESPONSES_ONLY',
            response_object_decodes=1, response_scalar_slots_materialized=20, selected_slot_raw_Ah_decodes=0))
    binding.update(original_source_binding=source.source_binding, fixed_prefix_count=len(prefixes),
        response_order=list(RESPONSE_ORDER), response_object_decodes=len(prefixes), response_scalar_slots_materialized=20*len(prefixes),
        selected_slot_raw_Ah_numeric_decodes=0, TARGETS_decodes_in_feature_preparation=0)
    return BoundInformationSource(source, prefixes, values, masks, aliases, make_folds(prefixes, aliases), binding, source.access_log)


def validate_fold(fold):
    require(isinstance(fold, int) and not isinstance(fold, bool) and 0 <= fold < 5, 'FIXED_FIVE_FOLD_INDEX_REQUIRED')


def fold_training_prefixes(source, fold):
    validate_fold(fold)
    return tuple(p for p in source.prefixes if source.uidfold[p.uid] != fold)


def check_source_prefix(prefix, source):
    registered = {p.uid: p for p in source.prefixes}
    require(prefix.uid in registered and prefix.role == 'train', 'ONLY_FIXED_SOURCE_TRAIN_PREFIX_ALLOWED')
    original = registered[prefix.uid]
    require(prefix.condition == original.condition and prefix.cell_type == original.cell_type and prefix.soc == original.soc
            and prefix.temperature == original.temperature and np.array_equal(prefix.q_ratio, original.q_ratio)
            and np.array_equal(prefix.elapsed_days, original.elapsed_days), 'FIXED_PREFIX_CONTENT_CHANGED')
    old.validate_prefix(prefix)


@dataclass(frozen=True)
class FoldScaler:
    base: old.PrefixScaler
    condition_vocab: tuple
    response_mean: np.ndarray
    response_std: np.ndarray
    response_support: np.ndarray
    fitted_uids: tuple
    heldout_fold: int

    @property
    def static_dimension(self): return self.base.dimension + len(self.condition_vocab) + 40

    def to_dict(self):
        return dict(base=self.base.to_dict(), condition_vocab=[list(x) for x in self.condition_vocab],
            response_mean=self.response_mean.tolist(), response_std=self.response_std.tolist(),
            response_support=self.response_support.tolist(), fitted_uids=list(self.fitted_uids), heldout_fold=self.heldout_fold,
            response_order=list(RESPONSE_ORDER), context_order='base_prefix_then_condition_onehot_then_response20_then_mask20')

    @classmethod
    def from_dict(cls, value):
        require(value['response_order'] == list(RESPONSE_ORDER), 'FROZEN_RESPONSE_ORDER_REQUIRED')
        out = cls(old.PrefixScaler.from_dict(value['base']), tuple(tuple(x) for x in value['condition_vocab']),
            np.asarray(value['response_mean'], np.float64), np.asarray(value['response_std'], np.float64),
            np.asarray(value['response_support'], np.int64), tuple(value['fitted_uids']), value['heldout_fold'])
        validate_fold(out.heldout_fold)
        require(out.response_mean.shape == out.response_std.shape == out.response_support.shape == (20,)
                and np.isfinite(out.response_mean).all() and np.isfinite(out.response_std).all()
                and np.all(out.response_std > 0) and np.all(out.response_support >= 0)
                and len(set(out.fitted_uids)) == len(out.fitted_uids) == out.base.fitted_prefixes
                and len(set(out.condition_vocab)) == len(out.condition_vocab), 'VALID_FOLD_LOCAL_SCALER_REQUIRED')
        return out


def feature_arrays(prefix, source):
    check_source_prefix(prefix, source)
    value, mask = np.asarray(source.feature_response_by_uid[prefix.uid], np.float64), np.asarray(source.feature_mask_by_uid[prefix.uid])
    require(value.shape == mask.shape == (20,) and mask.dtype == bool and np.isfinite(value[mask]).all(), 'TWENTY_PREFIX_RESPONSE_VALUES_AND_MASK_REQUIRED')
    return value, mask


def fit_fold_scaler(train_prefixes, source, *, fold=None):
    uids = [p.uid for p in train_prefixes]
    require(len(uids) == len(set(uids)), 'DUPLICATE_TRAIN_PREFIX')
    candidates = [f for f in range(5) if set(uids) == {p.uid for p in fold_training_prefixes(source, f)}]
    if fold is None:
        require(len(candidates) == 1, 'ONE_EXACT_FULL_NONHELD_FOLD_COMPLEMENT_REQUIRED'); fold = candidates[0]
    validate_fold(fold)
    require(fold in candidates, 'ONE_EXACT_FULL_NONHELD_FOLD_COMPLEMENT_REQUIRED')
    canonical = fold_training_prefixes(source, fold)
    require(tuple(uids) == tuple(p.uid for p in canonical), 'TRAIN_PREFIX_REGISTRY_ORDER_REQUIRED')
    for prefix in train_prefixes: check_source_prefix(prefix, source)
    base = old.fit_prefix_scaler(train_prefixes)
    pairs = [feature_arrays(p, source) for p in train_prefixes]
    x, masks = np.stack([v for v,m in pairs]), np.stack([m for v,m in pairs])
    mean, std = np.zeros(20), np.ones(20); support = masks.sum(axis=0)
    for j in range(20):
        valid = x[masks[:,j], j]
        if len(valid): mean[j] = valid.mean(); std[j] = valid.std(ddof=0) or 1.
    require(np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0), 'FINITE_TRAIN_ONLY_RESPONSE_STATISTICS_REQUIRED')
    return FoldScaler(base, tuple(sorted({p.condition for p in train_prefixes})), mean, std, support,
                      tuple(uids), fold)


def context(prefix, scaler, arm, source):
    require(arm in ARMS, 'INFORMATION_ARM_H_OR_HR_REQUIRED')
    value, mask = feature_arrays(prefix, source)
    base = old.transform_prefix(prefix, scaler.base)
    condition = np.zeros(len(scaler.condition_vocab))
    if prefix.condition in scaler.condition_vocab: condition[scaler.condition_vocab.index(prefix.condition)] = 1.
    standardized = np.zeros(20)
    if arm == 'HR': standardized[mask] = (value[mask] - scaler.response_mean[mask]) / scaler.response_std[mask]
    result = np.concatenate((base, condition, standardized, mask.astype(np.float64)))
    require(result.shape == (scaler.static_dimension,) and np.isfinite(result).all(), 'FINITE_SAME_SHAPE_INFORMATION_CONTEXT_REQUIRED')
    return result


def query(prefix, h, scaler, arm, source):
    q = old.make_query(prefix, h, scaler.base)
    age = (q.history_weeks[-1] + q.weeks) / 52.
    basis = np.stack((age, np.sqrt(age), np.log1p(age)), axis=-1)
    static = context(prefix, scaler, arm, source)
    return np.concatenate((np.broadcast_to(static, (len(q.h_days), len(static))), basis), axis=1)


def initialization_seed(seed, fold):
    validate_fold(fold); require(seed in (42,3407), 'TWO_FIXED_SEEDS_REQUIRED')
    return seed + 100003 * (fold + 1)


def shuffle_seed(seed, fold):
    validate_fold(fold); require(seed in (42,3407), 'TWO_FIXED_SEEDS_REQUIRED')
    return seed + 200003 * (fold + 1)


def target_loader_for_training(source, fold, expected_train_uids):
    prefixes = fold_training_prefixes(source, fold)
    require(len(expected_train_uids) == len(set(expected_train_uids)) and set(expected_train_uids) == {p.uid for p in prefixes}, 'HELD_SOURCE_LABEL_ACCESS_OR_INCOMPLETE_TRAIN_COHORT')
    # These targets are supervised fit data. Held fold labels remain unopened here.
    return old.load_train_targets(source.outer_source, prefixes)


def expected_phase_units(phase):
    if phase == 'P0': arms = ('POOLED_TREND','BLOCK_GP','RIDGE_H','RIDGE_HR','MLP_H__seed42','MLP_HR__seed42')
    elif phase == 'P1': arms = ('MLP_H__seed3407','MLP_HR__seed3407')
    else: raise InformationDataError('REGISTERED_PHASE_P0_OR_P1_REQUIRED')
    return {f'fold{fold}__{arm}' for fold in range(5) for arm in arms}


def load_scoring_targets(source, barrier_token):
    """Metadata barrier only: runner must authenticate real receipts/publication first."""
    require(isinstance(barrier_token, dict) and barrier_token.get('status') == 'ALL_PHASE_PREDICTIONS_FROZEN', 'COMPLETE_PHASE_PREDICTION_BARRIER_REQUIRED')
    expected = expected_phase_units(barrier_token.get('phase'))
    receipt, predictions = barrier_token.get('receipt_sha256', {}), barrier_token.get('prediction_pack_sha256', {})
    require(barrier_token.get('completed_folds') == list(range(5)) and barrier_token.get('cohort_sha256') == source.cohort_sha256
            and set(receipt) == set(predictions) == expected and all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}',v)
            for v in list(receipt.values()) + list(predictions.values())), 'EXACT_PHASE_FOLD_COHORT_AND_HASH_BARRIER_REQUIRED')
    before = len(source.access_log)
    targets = old.load_train_targets(source.outer_source, source.prefixes)
    for event in source.access_log[before:]:
        event.update(purpose='source_internal_OOF_scoring_after_phase_prediction_barrier', phase=barrier_token['phase'],
                     runner_publication_not_verified_by_this_helper=True)
    return {uid: replace(t, purpose='source_internal_OOF_scoring_after_phase_prediction_barrier') for uid,t in targets.items()}
