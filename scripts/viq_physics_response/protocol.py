"""Finite staged candidates, source-only selection and exact reuse identities.

This module uses only the standard library. It does not decode data, inspect
held-out errors, import a model or start an optimizer.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


VERSION = 'VIQ_PHYSICS_RESPONSE_STAGED_V1_20261114'
CONFIG_KEYS = ('feature_set', 'view', 'route_bits', 'local', 'cross', 'decoder')
FEATURE_SETS = ('F1', 'F2', 'F3', 'F4')
VIEW_ORDER = ('R_ONLY', 'N_ONLY', 'FUSION', 'ROUTE')
ROUTE_ORDER = ('000', '100', '010', '001', '110', '101', '011', '111')
LOCAL_ORDER = ('MAMBA', 'TCN', 'TCN_MAMBA')
CROSS_ORDER = ('MAMBA', 'GRU', 'TRANSFORMER', 'MLP')
DECODER_ORDER = ('FLOW', 'QUERY_MLP', 'ODE')
STAGE_ORDER = ('FEATURES', 'VIEWS', 'ROUTING', 'LOCAL', 'CROSS', 'DECODER')
STAGE_NEW_FIT_UPPER_BOUNDS = dict(FEATURES=16, VIEWS=16, ROUTING=28,
                                  LOCAL=8, CROSS=12, DECODER=8)
CONFIRMATION_SEEDS = (31415, 2024, 1234)
SELECTION_TOLERANCE = 1e-12
IDENTITY_KEYS = ('source_contract_sha256', 'scaler_sha256', 'initializer_state_sha256',
                 'training_operator_sha256', 'model_semantics_sha256')
FEATURE_BANK_COLUMNS = dict(F1=list(range(12)), F2=list(range(14)),
                            F3=list(range(12)) + list(range(14, 20)),
                            F4=list(range(12)) + list(range(14, 26)))


def require(condition, code):
    if not condition:
        raise ValueError(code)


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def object_sha256(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def _valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


def canonical_config(config):
    require(set(config) == set(CONFIG_KEYS), 'EXACT_SIX_CONFIG_FIELDS_REQUIRED')
    result = {key: config[key] for key in CONFIG_KEYS}
    require(result['feature_set'] in FEATURE_SETS, 'UNREGISTERED_FEATURE_SET')
    require(result['view'] in ('LEGACY_FUSION', *VIEW_ORDER), 'UNREGISTERED_VIEW')
    require(result['route_bits'] in ROUTE_ORDER, 'UNREGISTERED_ROUTE_BITS')
    require(result['local'] in LOCAL_ORDER and result['cross'] in CROSS_ORDER and
            result['decoder'] in DECODER_ORDER, 'UNREGISTERED_BACKBONE_OR_DECODER')
    require(result['view'] == 'ROUTE' or result['route_bits'] == '000', 'ROUTE_BITS_REQUIRE_ROUTED_VIEW')
    # TCN has no local Delta/B/C. Its registered family control uses active
    # ordinary fusion and removes the local SSM instead of retaining dead parts.
    require(result['local'] != 'TCN' or (result['view'] == 'FUSION' and result['route_bits'] == '000'),
            'TCN_ONLY_REQUIRES_EXPLICIT_ORDINARY_FUSION')
    return result


def config_sha256(config):
    return object_sha256(canonical_config(config))


def _candidate(label, config, order):
    config = canonical_config(config)
    digest = config_sha256(config)
    return dict(id=label, order=order, config=config, config_sha256=digest,
                arm='CFG_' + digest[:12])


def stage_candidates(stage, choices):
    require(stage in STAGE_ORDER, 'UNREGISTERED_STAGE')
    base = dict(feature_set='F1', view='LEGACY_FUSION', route_bits='000',
                local='MAMBA', cross='MAMBA', decoder='FLOW')
    if stage == 'FEATURES':
        return [_candidate(feature, dict(base, feature_set=feature), order)
                for order, feature in enumerate(FEATURE_SETS)]
    require('FEATURES' in choices, 'FEATURE_SOURCE_SELECTION_REQUIRED')
    base['feature_set'] = choices['FEATURES']['winner']['config']['feature_set']
    if stage == 'VIEWS':
        return [_candidate(view, dict(base, view=view, route_bits='111' if view == 'ROUTE' else '000'), order)
                for order, view in enumerate(VIEW_ORDER)]
    if stage == 'ROUTING':
        require('VIEWS' in choices, 'VIEW_STAGE_COMPLETION_REQUIRED')
        return [_candidate('DBC_' + bits, dict(base, view='ROUTE', route_bits=bits), order)
                for order, bits in enumerate(ROUTE_ORDER)]
    predecessor = dict(LOCAL='ROUTING', CROSS='LOCAL', DECODER='CROSS')[stage]
    require(predecessor in choices, 'PRECEDING_SOURCE_SELECTION_REQUIRED')
    base = canonical_config(choices[predecessor]['winner']['config'])
    field, values = dict(LOCAL=('local', LOCAL_ORDER), CROSS=('cross', CROSS_ORDER),
                         DECODER=('decoder', DECODER_ORDER))[stage]
    candidates = []
    for order, value in enumerate(values):
        config = dict(base, **{field: value})
        if stage == 'LOCAL' and value == 'TCN':
            config.update(view='FUSION', route_bits='000')
        candidates.append(_candidate(value, config, order))
    return candidates


def unit_identity(config, context, seed, training_identity):
    require(set(training_identity) == set(IDENTITY_KEYS), 'COMPLETE_REUSE_IDENTITY_REQUIRED')
    require(all(_valid_hash(value) for value in training_identity.values()), 'INVALID_REUSE_IDENTITY_HASH')
    return object_sha256(dict(config=canonical_config(config), context=context, seed=int(seed),
                              training_identity=training_identity))


def make_stage_manifest(stage, choices, source_contexts, *, training_identities=None,
                        completed_registry=None):
    """Plan logical cells and exact reuse. Missing identities prohibit reuse.

    completed_registry maps unit_identity -> completed record with unit,
    selected_checkpoint_sha256 and source_fit_receipt_sha256. TRAIN units are
    returned in development_units; aliases retain the previous unit unchanged.
    """
    candidates = stage_candidates(stage, choices)
    require(len(source_contexts) == 4 and len({row['name'] for row in source_contexts}) == 4,
            'FOUR_FROZEN_SOURCE_CONTEXTS_REQUIRED')
    training_identities, completed_registry = training_identities or {}, completed_registry or {}
    logical, new_units, reused = [], [], []
    for candidate in candidates:
        for context in source_contexts:
            name = f"DEV__{stage}__{context['outer']}__{candidate['id']}__2024"
            unit = dict(name=name, phase='development', stage=stage, context=context['name'],
                        fold=context['outer'], arm=candidate['arm'], seed=2024,
                        config=deepcopy(candidate['config']), candidate_id=candidate['id'],
                        config_sha256=candidate['config_sha256'])
            identity_key = candidate['config_sha256'] + '/' + context['name'] + '/2024'
            identity = training_identities.get(identity_key)
            digest = unit_identity(candidate['config'], context['name'], 2024, identity) if identity else None
            previous = completed_registry.get(digest) if digest else None
            if previous:
                require(previous['status'] == 'DONE_WITH_EVIDENCE' and
                        _valid_hash(previous['selected_checkpoint_sha256']) and
                        _valid_hash(previous['source_fit_receipt_sha256']), 'UNACCEPTED_REUSE_RECORD')
                require(canonical_config(previous['unit']['config']) == candidate['config'] and
                        previous['unit']['context'] == context['name'] and previous['unit']['seed'] == 2024,
                        'REUSE_UNIT_IDENTITY_MISMATCH')
                reused.append(dict(logical_unit=unit, source_unit=deepcopy(previous['unit']),
                                   unit_identity_sha256=digest,
                                   selected_checkpoint_sha256=previous['selected_checkpoint_sha256'],
                                   source_fit_receipt_sha256=previous['source_fit_receipt_sha256']))
                execution = 'REUSE_IDENTICAL_SOURCE_UNIT'
            else:
                new_units.append(unit)
                execution = 'NEW_TRAINING'
            logical.append(dict(unit=unit, execution=execution, unit_identity_sha256=digest))
    registered_upper_bound = STAGE_NEW_FIT_UPPER_BOUNDS[stage]
    # This detects a missing required reuse instead of silently expanding the
    # budget. Fill the certified registry for the known stage predecessor.
    require(len(new_units) <= registered_upper_bound, 'REQUIRED_IDENTICAL_PREDECESSOR_REUSE_NOT_CERTIFIED')
    return dict(protocol_version=VERSION, phase='development', stage=stage,
                candidates=candidates, logical_units=logical, reused_units=reused,
                development_units=new_units, fixed_confirmation_units=[],
                maximum_new_fits=registered_upper_bound, actual_new_fits=len(new_units),
                successful_update_upper_bound=len(new_units) * 4000,
                preceding_selection_sha256={key: object_sha256(value) for key,value in choices.items()},
                selection_rule=selection_definition(), inner_or_target_used_for_stage_definition=False)


def selection_definition():
    return dict(metric='native_point_weighted_MAPE', checkpoint_role='source_validation',
                context_aggregation='arithmetic_equal_mean_of_the_four_fixed_source_contexts',
                development_seed=2024, tie_tolerance=SELECTION_TOLERANCE,
                tie_break='registered_candidate_order', requires_all_candidates_all_four_contexts=True,
                inner_used=False, target_used=False, CI_is_an_execution_gate=False,
                same_source_support_required=True)


def select_source_only(manifest, records, source_contexts):
    """Select on normalized, authenticated source-validation receipt rows."""
    candidates, contexts = manifest['candidates'], [row['name'] for row in source_contexts]
    expected = {(row['id'], context) for row in candidates for context in contexts}
    indexed = {}
    support = {}
    for row in records:
        key = (row['candidate_id'], row['context'])
        require(key in expected and key not in indexed, 'SOURCE_SELECTION_RECORD_SET_MISMATCH')
        require(row['source_role'] == 'source_validation' and row['seed'] == 2024 and
                row['metric'] == 'native_point_weighted_MAPE' and
                row['inner_labels_used'] is False and row['target_labels_used'] is False,
                'SOURCE_ONLY_SELECTION_REQUIRED')
        require(math.isfinite(float(row['value'])) and float(row['value']) >= 0 and row['scored_points'] > 0,
                'INVALID_SOURCE_VALIDATION_RISK_OR_SUPPORT')
        candidate = next(value for value in candidates if value['id'] == row['candidate_id'])
        require(row['config_sha256'] == candidate['config_sha256'], 'SOURCE_CONFIG_IDENTITY_CHANGED')
        for field in ('source_fit_receipt_sha256','selected_checkpoint_sha256','source_support_sha256'):
            require(_valid_hash(row[field]), 'SOURCE_SELECTION_PROOF_HASH_REQUIRED')
        identity = (row['source_support_sha256'], row['scored_points'])
        support.setdefault(row['context'], identity)
        require(support[row['context']] == identity, 'CANDIDATES_HAVE_DIFFERENT_SOURCE_SCORING_SUPPORT')
        indexed[key] = deepcopy(row)
    require(set(indexed) == expected, 'ALL_FOUR_CONTEXTS_FOR_ALL_CANDIDATES_REQUIRED')
    scores = []
    for candidate in candidates:
        values = [float(indexed[candidate['id'], context]['value']) for context in contexts]
        scores.append(dict(candidate=deepcopy(candidate), mean_source_validation_MAPE=math.fsum(values)/4,
                           source_context_values=dict(zip(contexts, values))))
    minimum = min(row['mean_source_validation_MAPE'] for row in scores)
    tied = [row for row in scores if row['mean_source_validation_MAPE'] <= minimum + SELECTION_TOLERANCE]
    winner = min(tied, key=lambda row: row['candidate']['order'])
    return dict(status='SOURCE_ONLY_SELECTION_SEALED', stage=manifest['stage'],
                winner=deepcopy(winner['candidate']),
                winner_mean_source_validation_MAPE=winner['mean_source_validation_MAPE'],
                candidates=scores, tied_candidate_ids=[row['candidate']['id'] for row in tied],
                authenticated_source_records=[indexed[row['id'], context] for row in candidates for context in contexts],
                stage_manifest_sha256=object_sha256(manifest), selection_rule=selection_definition(),
                inner_labels_used=False, target_labels_used=False)


def confirmation_candidates(choices):
    require(all(stage in choices for stage in STAGE_ORDER), 'ALL_SIX_SOURCE_SELECTIONS_REQUIRED')
    # The ordinary-fusion control must use the same shape_N and descriptor
    # information as routing. Stage-2 LEGACY_FUSION screens features only.
    fixed_control = next(row for row in stage_candidates('VIEWS', choices) if row['id'] == 'FUSION')
    roles = (('PHYSICAL_FEATURE_CONTROL', fixed_control),
             ('RESPONSIBILITY_ROUTE', choices['ROUTING']['winner']),
             ('ENCODER_DECODER_PIPELINE', choices['DECODER']['winner']))
    distinct, aliases = [], []
    for role, candidate in roles:
        digest = config_sha256(candidate['config'])
        previous = next((row for row in distinct if row['config_sha256'] == digest), None)
        if previous:
            aliases.append(dict(role=role, canonical_role=previous['id'], config_sha256=digest))
        else:
            distinct.append(_candidate(role, candidate['config'], len(distinct)))
    require(len(distinct) <= 3, 'CONFIRMATION_CANDIDATES_EXCEED_THREE')
    return dict(candidates=distinct, aliases=aliases,
                fixed_control='stage_VIEWS_FUSION_with_selected_feature_family_and_shape_N',
                source_selections_sha256={stage:object_sha256(choices[stage]) for stage in STAGE_ORDER})


def make_confirmation_manifest(choices, folds):
    require(len(folds) == 10 and len(set(folds)) == 10, 'TEN_FROZEN_LODO_FOLDS_REQUIRED')
    selected = confirmation_candidates(choices)
    units = []
    for candidate in selected['candidates']:
        for seed in CONFIRMATION_SEEDS:
            for fold in folds:
                units.append(dict(name=f"CONF__{fold}__{candidate['arm']}__{seed}",
                                  phase='confirmation', stage='CONFIRMATION', context=fold, fold=fold,
                                  arm=candidate['arm'], seed=seed, config=deepcopy(candidate['config']),
                                  candidate_id=candidate['id'], config_sha256=candidate['config_sha256']))
    return dict(protocol_version=VERSION, phase='confirmation', stage='CONFIRMATION',
                **selected, development_units=[], fixed_confirmation_units=units,
                maximum_new_fits=90, actual_new_fits=len(units),
                successful_update_upper_bound=4000*len(units),
                configurations_frozen_before_confirmation_target_access=True,
                confirmation_source_validation_only_selects_checkpoints=True)


def validate_budget(stage_manifests, confirmation_manifest=None):
    require(len({row['stage'] for row in stage_manifests}) == len(stage_manifests), 'DUPLICATE_STAGE_MANIFEST')
    development = 0
    for manifest in stage_manifests:
        stage = manifest['stage']
        require(stage in STAGE_ORDER, 'UNREGISTERED_DEVELOPMENT_STAGE')
        require(len(manifest['development_units']) == manifest['actual_new_fits'] <= STAGE_NEW_FIT_UPPER_BOUNDS[stage],
                'STAGE_NEW_TRAINING_COUNT_EXCEEDED')
        development += manifest['actual_new_fits']
    confirmation = 0 if confirmation_manifest is None else confirmation_manifest['actual_new_fits']
    require(development <= 88 and confirmation <= 90 and development + confirmation <= 178,
            'GLOBAL_REGISTERED_TRAINING_BUDGET_EXCEEDED')
    return dict(new_development_fits=development, new_confirmation_fits=confirmation,
                total_new_fits=development+confirmation,
                maximum_successful_updates=4000*(development+confirmation),
                absolute_new_fit_limit=178, absolute_successful_update_limit=712000)


def freeze_lock(path, *, spec_path, stage_manifest, code_sha256, data_manifest_sha256,
                initializations, extra=None):
    """Freeze already authenticated identities; construction stays in runtime."""
    require(all(_valid_hash(value) for value in code_sha256.values()) and
            all(_valid_hash(value) for value in data_manifest_sha256.values()), 'INVALID_LOCK_HASH')
    lock = dict(status='FROZEN_BEFORE_STAGE_SOURCE_TRAINING', protocol_version=VERSION,
                spec_sha256=file_sha256(spec_path), code_sha256=dict(code_sha256),
                initializations=deepcopy(initializations), data_manifest_sha256=dict(data_manifest_sha256),
                stage_manifest_sha256=object_sha256(stage_manifest),
                source_selection_rule=selection_definition(),
                stage=stage_manifest['stage'], formal_training_units=stage_manifest['actual_new_fits'],
                maximum_successful_updates=stage_manifest['successful_update_upper_bound'],
                target_used_for_lock=False, inner_used_for_lock=False)
    if extra:
        require(not set(extra) & set(lock), 'LOCK_EXTRA_CANNOT_OVERRIDE_FROZEN_FIELDS')
        lock.update(deepcopy(extra))
    path = Path(path)
    payload = canonical_bytes(lock)
    if path.exists():
        require(path.read_bytes() == payload, 'EXISTING_STAGE_LOCK_DIFFERS')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_bytes(payload)
        temporary.replace(path)
    return lock
