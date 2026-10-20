"""Fixed TabPFN source-only contexts, prepared in the legacy base environment.

Importing reads no products and imports no TabPFN model. Preparation fits no
model/scaler. The isolated runtime reads only prepared fitting-role labels;
it never opens a source TARGETS file or scores heldout predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / '.cache/autonomous_research_20261020/kim_tabpfn_source_v1'
DEFAULT_PRIVATE = BASE / 'training'
DEFAULT_PUBLIC = REPO / 'results/autonomous_research_20261020/kim_tabpfn_source_v1/training'
OLD_PRIVATE = REPO / '.cache/autonomous_research_20261020/kim_operation_source_v1/training'
OLD_PUBLIC = REPO / 'results/autonomous_research_20261020/kim_operation_source_v1/training'
REPORT = REPO / 'report/autonomous_research_20261020/kim_tabpfn_source_v1'
PROTOCOL = REPORT / 'FORMAL_PROTOCOL.md'
ENVIRONMENT = REPORT / 'ENVIRONMENT.json'
CHECKPOINT = BASE / 'assets/tabpfn-v2-regressor.ckpt'
INFOS = ('HF', 'HP', 'HC', 'HO')
ATOL_AH = 1e-5
MODEL_SHA = '2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736'
MODEL_BYTES = 44390977
CONTEXT_KEYS = {'X_train', 'y_train', 'train_mask', 'X_query', 'anchor_scaled'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def write_ledger(path, value):
    with Path(path).open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def safe(root, relative):
    root, relative = Path(root).resolve(), Path(relative)
    if relative.is_absolute() or not relative.parts or '..' in relative.parts or any(':' in p for p in relative.parts):
        raise ValueError('UNSAFE_RELATIVE_ARTIFACT_PATH')
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError('ARTIFACT_ESCAPES_ROOT')
    return result


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def array_identity(array):
    value = np.ascontiguousarray(array)
    return dict(dtype=value.dtype.str, shape=list(value.shape),
                sha256=hashlib.sha256(value.tobytes()).hexdigest())


def make_units():
    return [dict(unit=f'T{fold * 4 + index + 1:03d}', fold=fold,
                 information=information, family='TABPFN', seed=42, expected_fits=1)
            for fold in range(3) for index, information in enumerate(INFOS)]


def identity():
    paths = [Path(__file__), REPO / 'tests/test_kim_tabpfn_source.py',
             REPO / 'scripts/qualify_kim_tabpfn.py', REPO / 'tests/test_qualify_kim_tabpfn.py',
             REPO / 'scripts/kim_information_features.py', REPO / 'scripts/kim_operation_baseline_core.py',
             REPO / 'scripts/run_kim_operation_source_baselines.py',
             REPO / 'scripts/replay_kim_operation_final_checkpoints.py',
             REPO / 'scripts/orchestrate_kim_tabpfn_source.py',
             REPO / 'tests/test_kim_tabpfn_controller.py',
             REPO / 'scripts/score_kim_tabpfn_source.py', REPO / 'tests/test_kim_tabpfn_scorer.py',
             REPO / 'scripts/score_kim_information_controls.py',
             REPO / 'scripts/score_kim_operation_source_baselines.py', REPO / 'scripts/kim_operation_metrics.py',
             REPORT / 'NEW_BASELINE_COMPARISON_SPEC.md', ENVIRONMENT, PROTOCOL]
    return {p.relative_to(REPO).as_posix(): sha(p) for p in paths}


def runtime_environment():
    names = ('tabpfn', 'torch', 'numpy', 'scikit-learn', 'huggingface-hub',
             'joblib')
    return dict(python=platform.python_version(),
                versions={name: importlib.metadata.version(name) for name in names})


def full_dependency_versions():
    names = ('tabpfn', 'torch', 'numpy', 'scikit-learn', 'huggingface-hub',
             'scipy', 'pandas', 'einops', 'typing_extensions')
    return {name: importlib.metadata.version(name) for name in names}


def implementation_commit():
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO,
                            check=True, capture_output=True, text=True)
    commit = result.stdout.strip()
    if re.fullmatch('[0-9a-f]{40}', commit) is None:
        raise ValueError('INVALID_IMPLEMENTATION_COMMIT')
    return commit


def qualification_binding():
    # The qualification module owns its PASS evidence and exact asset/environment
    # identity. This helper must perform only receipt/hash checks, never a model call.
    import qualify_kim_tabpfn as qualification
    return qualification.verify_pass()


def _registered_cases(cases):
    if (len(cases) != 72 or len({c['uid'] for c in cases}) != 72 or
            Counter(c['fold'] for c in cases) != {0: 24, 1: 24, 2: 24} or
            len({c['group'] for c in cases}) != 24 or cases != sorted(cases, key=lambda c: c['uid'])):
        raise ValueError('OLD_SOURCE_72_CASE_ROLE_IDENTITY')
    if set(Counter(c['group'] for c in cases).values()) != {3}:
        raise ValueError('OLD_GROUP_REPLICATE_SUPPORT_DRIFT')
    for fold in range(3):
        fitting, held = [c for c in cases if c['fold'] != fold], [c for c in cases if c['fold'] == fold]
        if (len(fitting) != 48 or len(held) != 24 or
                {c['uid'] for c in fitting} & {c['uid'] for c in held} or
                {c['group'] for c in fitting} & {c['group'] for c in held}):
            raise ValueError('OLD_FOLD_ROLE_OVERLAP_OR_SUPPORT')


def legacy_preparation():
    """Base-environment-only validation; TARGETS bytes may be opaquely hashed.

    Do not call from the isolated inference environment. Its sklearn intentionally
    differs from the environment identity of the completed legacy experiment.
    """
    import run_kim_operation_source_baselines as old
    import replay_kim_operation_final_checkpoints as replay
    previous = old.verified_lock(OLD_PRIVATE, OLD_PUBLIC)
    replay.audit_barrier(OLD_PRIVATE, OLD_PUBLIC)
    scoring = read_json(OLD_PUBLIC / 'SCORING_DONE.json')
    verification = read_json(OLD_PUBLIC / 'INDEPENDENT_RECOMPUTATION.json')
    if (scoring.get('status') != 'COMPLETE_SOURCE_OOF_SCORING' or
            scoring.get('formal_shared_fits') != 144 or
            scoring.get('public_results_sha256') != sha(OLD_PUBLIC / 'BASELINE_RESULTS.json') or
            verification.get('status') != 'PASS' or verification.get('failure_count') != 0 or
            verification.get('scoring_done_sha256') != sha(OLD_PUBLIC / 'SCORING_DONE.json')):
        raise ValueError('COMPLETED_LEGACY_SOURCE_EVIDENCE_REQUIRED')
    _registered_cases(previous['cases'])
    selected = [u for u in previous['units'] if u['information'] == 'H' and u['family'] == 'ET']
    if len(selected) != 3 or {u['fold'] for u in selected} != {0, 1, 2}:
        raise ValueError('ONE_OLD_H_ET_FINAL_SCALER_PER_FOLD_REQUIRED')
    scalers = {}
    for unit in selected:
        old.verify_completed(unit, OLD_PRIVATE, OLD_PUBLIC)
        path = OLD_PRIVATE / 'units' / unit['unit'] / 'fits/FINAL/SCALER.json'
        scalers[str(unit['fold'])] = dict(path=str(path.resolve()), sha256=sha(path),
            old_unit=unit, old_receipt_path=str((OLD_PUBLIC / 'units' / (unit['unit'] + '.json')).resolve()),
            old_receipt_sha256=sha(OLD_PUBLIC / 'units' / (unit['unit'] + '.json')))
    paths = [OLD_PRIVATE / 'LOCK.json', OLD_PUBLIC / 'EXECUTION_LOCK.json',
             OLD_PUBLIC / 'PREDICTION_FREEZE.json', OLD_PUBLIC / 'PUBLICATION_ATTESTATION.json',
             OLD_PUBLIC / 'SCORING_DONE.json', OLD_PUBLIC / 'BASELINE_RESULTS.json',
             OLD_PUBLIC / 'INDEPENDENT_RECOMPUTATION.json']
    bindings = [{'path': str(path.resolve()), 'sha256': sha(path)} for path in paths]
    return previous, scalers, bindings, old.execution_environment()


def _load_fold_data(fitting, held, product_root, scaler_state):
    import kim_operation_baseline_core as core
    import run_kim_operation_source_baselines as old
    allowed = {c['uid'] for c in fitting}
    if len(allowed) != 48 or allowed.intersection(c['uid'] for c in held):
        raise ValueError('FITTING_TARGET_ROLE_GUARD')
    train_inputs, held_inputs = old.load_inputs(fitting, product_root), old.load_inputs(held, product_root)
    scaler = core.PrefixScaler.from_dict(scaler_state)
    membership = hashlib.sha256(json.dumps(sorted(allowed), ensure_ascii=False,
        separators=(',', ':')).encode('utf-8')).hexdigest()
    if scaler.n_fit_cells_ != 48 or scaler.fit_cell_ids_sha256_ != membership:
        raise ValueError('REUSED_SCALER_FITTING_MEMBERSHIP_DRIFT')
    if any(not getattr(inputs, name).all() for inputs in (train_inputs, held_inputs)
           for name in ('q_mask', 'di_mask')):
        raise ValueError('ORIGINAL_COMPLETE_INPUT_SUPPORT_DRIFT')
    target, mask = old.load_targets(fitting, product_root, allowed_ids=allowed)
    if target.shape != (48, 20) or mask.shape != target.shape or not mask.all():
        raise ValueError('EXACT_960_TRAINING_ROWS_REQUIRE_ORIGINAL_COMPLETE_SUPPORT')
    static_train = scaler.transform_static(train_inputs, information='H')
    static_query = scaler.transform_static(held_inputs, information='H')
    # Preserve legacy ET residual arithmetic: float64 Ah / 3.2 minus the
    # observed Q4/3.2 anchor already cast to FP32 by core.anchor_scaled.
    y_train = (target / 3.2 - np.asarray(core.anchor_scaled(train_inputs))[:, None]).reshape(960)
    anchor = np.asarray(core.anchor_scaled(held_inputs), dtype=np.float64)
    return dict(static_train=static_train, static_query=static_query,
                plan_train=train_inputs.future_plan, plan_query=held_inputs.future_plan,
                y_train=y_train, train_mask=mask.reshape(960), anchor_scaled=anchor)


def _context_arrays(fold_data, information):
    import kim_information_features as features
    return dict(X_train=features.build_query_features(fold_data['static_train'],
                    fold_data['plan_train'], information).reshape(960, 133),
                X_query=features.build_query_features(fold_data['static_query'],
                    fold_data['plan_query'], information).reshape(480, 133),
                **{key: fold_data[key] for key in ('y_train', 'train_mask', 'anchor_scaled')})


def scored_source_bindings():
    """Opaque identity of previously scored sources, without decoding arrays."""
    sources = {
        'baseline': (OLD_PRIVATE / 'scoring', OLD_PUBLIC, 'BASELINE_RESULTS.json',
                     'COMPLETE_SOURCE_OOF_SCORING', 144),
        'information': (REPO / '.cache/autonomous_research_20261020/kim_information_controls_v1/scoring',
                        REPO / 'results/autonomous_research_20261020/kim_information_controls_v1',
                        'INFORMATION_RESULTS.json', 'COMPLETE_INFORMATION_CONTROL_SCORING', 99),
    }
    bindings = {}
    for name, (private, public, result_name, status, fits) in sources.items():
        paths = dict(public_results=public / result_name,
            public_scoring_done=public / 'SCORING_DONE.json', private_scoring_done=private / 'DONE.json',
            scored_pack=private / 'SCORED_PREDICTIONS_LABELS_MASKS.npz', cell_metadata=private / 'CELL_METADATA.json')
        receipt, done, result = map(read_json,
            (paths['public_scoring_done'], paths['private_scoring_done'], paths['public_results']))
        if (any(doc.get('status') != status or doc.get('formal_shared_fits') != fits for doc in (receipt, done)) or
                receipt.get('public_results_sha256') != sha(paths['public_results']) or
                done.get('public_results_sha256') != sha(paths['public_results']) or
                result.get('private_scored_pack_sha256') != sha(paths['scored_pack'])):
            raise ValueError('PREEXISTING_SCORED_SOURCE_IDENTITY')
        if name == 'baseline' and any(done.get('private_outputs', {}).get(paths[role].name) != sha(paths[role])
                                      for role in ('scored_pack', 'cell_metadata')):
            raise ValueError('LEGACY_PRIVATE_SCORING_OUTPUT_IDENTITY')
        bindings[name] = {role: dict(path=str(path.resolve()), sha256=sha(path)) for role, path in paths.items()}
    return bindings


def validate_arrays(arrays):
    if set(arrays) != CONTEXT_KEYS:
        raise ValueError('PREPARED_CONTEXT_KEYS_OR_TARGET_ROLE')
    for key, shape in [('X_train', (960, 133)), ('y_train', (960,)),
                       ('X_query', (480, 133)), ('anchor_scaled', (24,)), ('train_mask', (960,))]:
        if arrays[key].shape != shape:
            raise ValueError('PREPARED_CONTEXT_SHAPE')
        if key == 'train_mask':
            if arrays[key].dtype != np.bool_ or not arrays[key].all():
                raise ValueError('PREPARED_TRAINING_SUPPORT_DRIFT')
        elif not np.isfinite(arrays[key]).all():
            raise ValueError('NONFINITE_PREPARED_CONTEXT')
    if arrays['X_train'].dtype != np.float32 or arrays['X_query'].dtype != np.float32:
        raise ValueError('LEGACY_QUERY_FEATURES_MUST_REMAIN_FP32')
    if arrays['y_train'].dtype != np.float64 or arrays['anchor_scaled'].dtype != np.float64:
        raise ValueError('LEGACY_RESIDUAL_AND_ANCHOR_RESTORE_PRECISION')
    if (arrays['anchor_scaled'] <= 0).any():
        raise ValueError('INVALID_OBSERVED_ANCHOR')


def prepare(private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC):
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    private_root.mkdir(parents=True, exist_ok=True)
    public_root.mkdir(parents=True, exist_ok=True)
    new_json(private_root / 'PREPARE_CLAIM.json', dict(single_attempt=True, model_fits=0, scaler_fits=0))
    try:
        proof = qualification_binding()
        execution_identity, reviewed_commit = identity(), implementation_commit()
        installed = read_json(ENVIRONMENT)
        if (installed.get('status') != 'INSTALLED_AND_IMPORT_QUALIFIED_NOT_MODEL_QUALIFIED' or
                installed.get('local_venv_verified') is not True or
                any(installed.get('versions', {}).get(key) != value for key, value in proof['runtime_versions'].items()
                    if key in installed.get('versions', {}))):
            raise ValueError('PUBLISHED_ENVIRONMENT_RECEIPT_IDENTITY')
        previous, scalers, bindings, base_environment = legacy_preparation()
        cases, product_root = previous['cases'], Path(previous['product_root'])
        contexts, fold_data = {}, {}
        for unit in make_units():
            fitting = [c for c in cases if c['fold'] != unit['fold']]
            held = [c for c in cases if c['fold'] == unit['fold']]
            scaler_binding = scalers[str(unit['fold'])]
            if unit['fold'] not in fold_data:
                fold_data[unit['fold']] = _load_fold_data(fitting, held, product_root,
                                                        read_json(scaler_binding['path']))
            arrays = _context_arrays(fold_data[unit['fold']], unit['information'])
            validate_arrays(arrays)
            directory = private_root / 'contexts' / unit['unit']
            directory.mkdir(parents=True, exist_ok=False)
            with (directory / 'CONTEXT.npz').open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            roles = dict(fitting_ids=[c['uid'] for c in fitting], heldout_ids=[c['uid'] for c in held],
                         fitting_groups=sorted({c['group'] for c in fitting}),
                         heldout_groups=sorted({c['group'] for c in held}),
                         query_order='cell_major_then_h1_to_h20', unit_spec=unit)
            new_json(directory / 'ROLES.json', roles)
            new_json(directory / 'SCALER.json', read_json(scaler_binding['path']))
            x = arrays['X_train']
            stats = dict(columns=133, all_zero_columns=int(np.all(x == 0, axis=0).sum()),
                constant_nonzero_columns=int((np.all(x == x[0], axis=0) & np.any(x != 0, axis=0)).sum()),
                varying_columns=int(np.any(x != x[0], axis=0).sum()),
                preprocessing_output_used_counts_checked=False,
                scope='raw_133_query_features_only_no_fitted_TabPFN_preprocessors')
            contexts[unit['unit']] = dict(
                artifacts={p.name: sha(p) for p in directory.iterdir() if p.is_file()},
                arrays={k: array_identity(v) for k, v in arrays.items()},
                scaler_binding=scaler_binding, train_feature_support=stats)
        lock = dict(schema='KIM_TABPFN_CONTEXT_LOCK_V1', identity=execution_identity, units=make_units(),
            implementation_commit=reviewed_commit, qualification_binding=proof,
            checkpoint_path=str(CHECKPOINT.resolve()), scored_sources=scored_source_bindings(),
            environment_receipt_sha256=sha(ENVIRONMENT), full_runtime_dependency_versions=installed['versions'],
            prepare_environment=base_environment,
            runtime_environment=dict(python=platform.python_version(), versions=proof['runtime_versions']),
            runtime_python_prefix=str((BASE / 'environment/venv').resolve()), old_identity=previous['identity'],
            old_source_bindings=bindings, product_root=str(product_root), cases=cases,
            old_private_lock_sha256=sha(OLD_PRIVATE / 'LOCK.json'),
            old_public_lock_sha256=sha(OLD_PUBLIC / 'EXECUTION_LOCK.json'),
            product_metadata_bindings=[dict(path=str((product_root / filename).resolve()), sha256=sha(product_root / filename))
                                       for filename in ('CASES.json', 'PRODUCTS_COMPLETION.json')],
            contexts=contexts, context_fits_budget=12, optimizer_update_budget=0,
            prediction_call_budget=24, primary_prediction_calls_per_unit=1,
            persisted_replay_prediction_calls_per_unit=1, scaler_fits=0,
            target_file_decodes_during_prepare=48 * 3, heldout_target_decodes_per_context=0,
            preparation_is_globally_label_blind=False,
            context_label_scope='Each of the twelve contexts decodes only its 48 fitting-role cells; cells may be heldout in another fold.',
            opaque_legacy_target_hash_verification=True,
            source_development_labels_previously_exposed=True, sealed_or_outer_evaluations=0,
            prepared_context_file_opens_at_runtime='X/y_train/mask/X_query/observed_anchor_only_no_source_TARGETS',
            restore_atol_Ah=ATOL_AH, restore_rtol=0.0,
            used_feature_query_isolation='finite_synthetic_qualification_plus_predict_time_exact_used_count_guard_not_a_universal_proof')
        new_json(private_root / 'LOCK.json', lock)
        public = dict(schema='KIM_TABPFN_EXECUTION_LOCK_V1', status='CONTEXTS_PREPARED_NOT_FITTED',
            identity=lock['identity'], implementation_commit=lock['implementation_commit'],
            qualification_binding_sha256=object_sha(proof), private_lock_sha256=sha(private_root / 'LOCK.json'),
            units=make_units(), source_cells=72, source_groups=24, context_cells=48, query_cells=24,
            features=133, context_rows=960, query_rows=480,
            context_fits_budget=12, prediction_call_budget=24, optimizer_update_budget=0,
            scaler_fits=0, old_private_lock_sha256=lock['old_private_lock_sha256'],
            old_public_lock_sha256=lock['old_public_lock_sha256'], runtime_environment=lock['runtime_environment'],
            environment_receipt_sha256=sha(ENVIRONMENT), full_runtime_dependency_versions=installed['versions'],
            heldout_target_decodes_per_context=0, preparation_is_globally_label_blind=False,
            source_development_labels_previously_exposed=True,
            contexts={key: dict(artifacts=value['artifacts'], arrays=value['arrays'],
                scaler_sha256=value['scaler_binding']['sha256'], train_feature_support=value['train_feature_support'])
                for key, value in contexts.items()},
            prepare_model_fits=0, prepare_scaler_fits=0, outer_test_evaluations=0,
            restore_atol_Ah=ATOL_AH, restore_rtol=0.0)
        new_json(public_root / 'EXECUTION_LOCK.json', public)
        return public
    except Exception as exc:
        new_json(private_root / 'PREPARE_FAILURE.json', dict(error_class=type(exc).__name__,
            error=str(exc), traceback=traceback.format_exc(), model_fits=0, scaler_fits=0))
        raise


def audit_lock(private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC, *, require_runtime_environment=False):
    """Receipt/byte audit only. Never decodes source labels or context arrays."""
    private_root, public_root = Path(private_root), Path(public_root)
    lock, public = read_json(private_root / 'LOCK.json'), read_json(public_root / 'EXECUTION_LOCK.json')
    if (public.get('private_lock_sha256') != sha(private_root / 'LOCK.json') or
            lock.get('identity') != identity() or lock.get('units') != make_units() or
            public.get('units') != make_units() or lock.get('qualification_binding') != qualification_binding() or
            public.get('qualification_binding_sha256') != object_sha(lock['qualification_binding']) or
            lock.get('context_fits_budget') != 12 or lock.get('prediction_call_budget') != 24 or
            lock.get('scaler_fits') != 0 or lock.get('optimizer_update_budget') != 0 or
            lock.get('environment_receipt_sha256') != sha(ENVIRONMENT)):
        raise ValueError('TABPFN_NEW_STAGE_IDENTITY_DRIFT')
    if require_runtime_environment and runtime_environment() != lock['runtime_environment']:
        raise ValueError('ISOLATED_RUNTIME_ENVIRONMENT_DRIFT_DO_NOT_REUSE_LEGACY_ENV_GUARD')
    if require_runtime_environment and Path(sys.prefix).resolve() != Path(lock['runtime_python_prefix']).resolve():
        raise ValueError('REGISTERED_WORKSPACE_PRIVATE_VENV_REQUIRED')
    if require_runtime_environment and full_dependency_versions() != lock['full_runtime_dependency_versions']:
        raise ValueError('FULL_NINE_DECLARED_RUNTIME_DEPENDENCY_DRIFT')
    _registered_cases(lock['cases'])
    for relative, expected in lock['old_identity'].items():
        if sha(safe(REPO, relative)) != expected:
            raise ValueError('FROZEN_LEGACY_CODE_DRIFT')
    for binding in lock['old_source_bindings'] + lock['product_metadata_bindings']:
        if sha(binding['path']) != binding['sha256']:
            raise ValueError('LEGACY_SOURCE_RECEIPT_IDENTITY_DRIFT')
    for source in lock['scored_sources'].values():
        for binding in source.values():
            if sha(binding['path']) != binding['sha256']:
                raise ValueError('PREEXISTING_SCORED_PACK_OR_RECEIPT_DRIFT')
    for case in lock['cases']:
        if sha(safe(lock['product_root'], case['prefix_input_path'])) != case['input_sha256']:
            raise ValueError('SOURCE_INPUT_BYTES_DRIFT')
    for unit in make_units():
        context = lock['contexts'][unit['unit']]
        directory = private_root / 'contexts' / unit['unit']
        for name, expected in context['artifacts'].items():
            if sha(safe(directory, name)) != expected:
                raise ValueError('PREPARED_CONTEXT_ARTIFACT_DRIFT')
        scaler = context['scaler_binding']
        if sha(scaler['path']) != scaler['sha256'] or sha(scaler['old_receipt_path']) != scaler['old_receipt_sha256']:
            raise ValueError('REUSED_SCALER_OR_RECEIPT_DRIFT')
    return lock


def verified_lock(private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC):
    return audit_lock(private_root, public_root, require_runtime_environment=True)


def _load_context(unit, lock, private_root):
    directory = Path(private_root) / 'contexts' / unit['unit']
    roles = read_json(directory / 'ROLES.json')
    fitting = [c for c in lock['cases'] if c['fold'] != unit['fold']]
    held = [c for c in lock['cases'] if c['fold'] == unit['fold']]
    if (roles.get('unit_spec') != unit or roles.get('fitting_ids') != [c['uid'] for c in fitting] or
            roles.get('heldout_ids') != [c['uid'] for c in held] or
            set(roles['fitting_ids']) & set(roles['heldout_ids'])):
        raise ValueError('PREPARED_CONTEXT_ROLE_DRIFT_BEFORE_ARRAY_DECODE')
    with np.load(directory / 'CONTEXT.npz', allow_pickle=False) as saved:
        arrays = {key: np.array(saved[key], copy=True) for key in saved.files}
    validate_arrays(arrays)
    if {key: array_identity(value) for key, value in arrays.items()} != lock['contexts'][unit['unit']]['arrays']:
        raise ValueError('DECODED_CONTEXT_ARRAY_IDENTITY_DRIFT')
    return arrays, held


def _restore_Ah(residual, anchor):
    value = np.asarray(residual, dtype=np.float64)
    if value.shape != (480,) or not np.isfinite(value).all():
        raise ValueError('TABPFN_RESIDUAL_PREDICTION_SHAPE_OR_VALUE')
    prediction = (np.asarray(anchor, dtype=np.float64)[:, None] + value.reshape(24, 20)) * 3.2
    if not np.isfinite(prediction).all():
        raise ValueError('NONFINITE_AH_PREDICTION')
    return prediction


def _runtime_factory(checkpoint):
    import qualify_kim_tabpfn as qualification
    return qualification.TabPFNRuntime(checkpoint)


def compare_used_counts(x, single_eval_pos):
    """Same formula as the fixed official step, without fitting or mutation."""
    import torch
    if (not isinstance(x, torch.Tensor) or x.ndim != 3 or
            type(single_eval_pos) is not int or not 0 < single_eval_pos < x.shape[0]):
        raise ValueError('USED_COUNT_GUARD_TENSOR_OR_TRAIN_BOUNDARY')
    def count(value):
        selected = (value[1:] == value[0]).sum(0) != (value.shape[0] - 1)
        return torch.clip(selected.sum(-1).unsqueeze(-1), min=1)
    if not torch.equal(count(x[:single_eval_pos]), count(x)):
        raise ValueError('QUERY_COMPANION_CHANGED_OFFICIAL_USED_FEATURE_COUNT')


def _used_feature_modules(estimator):
    return [module for module in estimator.model_.modules()
        if type(module).__module__ == 'tabpfn.model.encoders'
        and type(module).__name__ == 'VariableNumFeaturesEncoderStep'
        and getattr(module, 'normalize_by_used_features', False) is True]


@contextmanager
def used_count_guard(estimator, audit):
    """Prediction-only hooks; all handles removed before persistence or failure."""
    modules = _used_feature_modules(estimator)
    if not modules:
        raise ValueError('FIXED_NORMALIZED_USED_FEATURE_ENCODER_REQUIRED')
    audit['prediction_scopes'] += 1
    audit['registered_module_count'] = len(modules)
    handles = []
    def before(module, args, kwargs):
        audit['checks_attempted'] += 1
        if (len(args) != 1 or not isinstance(args[0], dict) or
                not isinstance(getattr(module, 'in_keys', None), (list, tuple)) or len(module.in_keys) != 1 or
                module.in_keys[0] not in args[0] or 'single_eval_pos' not in kwargs):
            raise ValueError('USED_COUNT_GUARD_OFFICIAL_SIGNATURE_DRIFT')
        compare_used_counts(args[0][module.in_keys[0]], kwargs['single_eval_pos'])
        audit['checks_equal'] += 1
    try:
        for module in modules:
            handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
        audit['hooks_remaining_after_scope'] = 0


def _guarded_predict(runtime, estimator, x, phase, audit):
    before = audit['checks_equal']
    with used_count_guard(estimator, audit):
        result = runtime.predict(estimator, x, phase=phase)
    if audit['checks_equal'] - before != 8 * audit['registered_module_count']:
        raise ValueError('USED_COUNT_GUARD_DID_NOT_COVER_ALL_EIGHT_MEMBER_FORWARDS')
    return result


def _runtime_public(snapshot):
    # Never copy arbitrary runtime error strings, paths or context metadata.
    keep = ('context_fit_attempts', 'context_fits_completed', 'predict_attempts', 'predicts_completed',
            'model_forward_attempts', 'model_forwards_completed', 'blocked_network_attempts',
            'forbidden_learning_attempts', 'optimizer_updates',
            'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'elapsed_seconds')
    return {key: snapshot[key] for key in keep if key in snapshot}


def _validate_runtime(snapshot, expected_versions):
    expected = dict(context_fit_attempts=1, context_fits_completed=1,
        predict_attempts=2, predicts_completed=2, model_forward_attempts=16,
        model_forwards_completed=16, blocked_network_attempts=0,
        forbidden_learning_attempts=0, optimizer_updates=0)
    if any(snapshot.get(key) != value for key, value in expected.items()):
        raise ValueError('ACTUAL_RUNTIME_COUNTERS_MUST_MATCH_ONE_FIT_TWO_EIGHT_MEMBER_PREDICTIONS')
    if snapshot.get('versions') != expected_versions:
        raise ValueError('ACTUAL_TABPFN_RUNTIME_VERSION_DRIFT')
    if snapshot.get('parameter_freezes_completed') != 1:
        raise ValueError('ACTUAL_PARAMETER_FREEZE_MUST_BE_COMPLETED_AFTER_FIT')


def _safe_snapshot(runtime):
    if runtime is None:
        return {}
    try:
        return runtime.snapshot()
    except Exception as exc:
        return dict(snapshot_unavailable=True, snapshot_error_class=type(exc).__name__)


def run_unit(unit_id, private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC, *, published_lock_sha256):
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    if published_lock_sha256 != sha(public_root / 'EXECUTION_LOCK.json'):
        raise ValueError('EXPLICIT_PUBLISHED_EXECUTION_LOCK_SHA_REQUIRED')
    lock = verified_lock(private_root, public_root)
    matches = [unit for unit in lock['units'] if unit['unit'] == unit_id]
    if len(matches) != 1:
        raise ValueError('UNREGISTERED_TABPFN_UNIT')
    unit = matches[0]
    directory = private_root / 'units' / unit_id
    if (directory / 'DONE.json').exists():
        return dict(status='VERIFIED_COMPLETION_SKIPPED', new_fit_attempts=0,
                    receipt=verify_completed(unit, private_root, public_root))
    if list((private_root / 'units').glob('*/FAILURE.json')):
        raise ValueError('PRIOR_UNIT_FAILURE_GLOBAL_STOP_NO_RETRY')
    if any(not (claim.parent / 'DONE.json').exists() for claim in (private_root / 'units').glob('*/CLAIM.json')):
        raise ValueError('PRIOR_UNFINISHED_UNIT_CLAIM_GLOBAL_STOP')
    directory.mkdir(parents=True, exist_ok=True)
    new_json(directory / 'CLAIM.json', dict(unit_spec=unit, private_lock_sha256=sha(private_root / 'LOCK.json'),
                                          automatic_retry=False))
    stage, counters, runtime = 'LOAD_PREPARED_CONTEXT', dict(context_fit_attempts=0,
        completed_context_fits=0, prediction_attempts=0, completed_predictions=0,
        optimizer_updates=0, source_TARGETS_files_opened=0, heldout_target_decodes=0), None
    ledger = dict(unit_spec=unit, counters=counters, stages=[])
    used_counts = dict(prediction_scopes=0, registered_module_count=0,
        checks_attempted=0, checks_equal=0, hooks_remaining_after_scope=0)
    started = time.monotonic()
    try:
        arrays, held = _load_context(unit, lock, private_root)
        checkpoint = Path(lock['checkpoint_path'])
        if checkpoint.stat().st_size != MODEL_BYTES or sha(checkpoint) != MODEL_SHA:
            raise ValueError('FIXED_OFFICIAL_CHECKPOINT_HASH_OR_LENGTH_DRIFT')
        stage = 'FROZEN_TABPFN_CONTEXT_FIT'
        with _runtime_factory(checkpoint) as runtime:
            estimator = runtime.make_estimator()
            counters['context_fit_attempts'] += 1
            ledger['stages'].append(stage)
            write_ledger(directory / 'RUNTIME_LEDGER.json', ledger)
            runtime.fit(estimator, arrays['X_train'], arrays['y_train'], phase=stage)
            counters['completed_context_fits'] += 1
            parameter_sha = runtime.parameter_sha(estimator)
            stage = 'HELDOUT_PREFIX_PREDICTION'
            counters['prediction_attempts'] += 1
            write_ledger(directory / 'RUNTIME_LEDGER.json', ledger)
            residual = _guarded_predict(runtime, estimator, arrays['X_query'], stage, used_counts)
            counters['completed_predictions'] += 1
            prediction = _restore_Ah(residual, arrays['anchor_scaled'])
            if runtime.parameter_sha(estimator) != parameter_sha:
                raise ValueError('FROZEN_WEIGHTS_CHANGED_DURING_PREDICTION')
            with (directory / 'PREDICTIONS.npz').open('xb') as stream:
                np.savez_compressed(stream, prediction_Ah=prediction)
            new_json(directory / 'HELDOUT_CASES.json', [{key: c[key] for key in
                ('uid', 'group', 'first_category', 'fold', 'rep', 'order')} for c in held])
            stage = 'PERSIST_COMPLETE_CONTEXT_AND_PREPROCESSORS'
            runtime.dump(estimator, directory / 'MODEL.joblib')
            stage = 'RESTORE_WITHOUT_FIT'
            restored = runtime.load(directory / 'MODEL.joblib')
            if runtime.parameter_sha(restored) != parameter_sha:
                raise ValueError('RESTORED_FROZEN_PARAMETER_IDENTITY')
            counters['prediction_attempts'] += 1
            write_ledger(directory / 'RUNTIME_LEDGER.json', ledger)
            replay_residual = _guarded_predict(runtime, restored, arrays['X_query'], stage, used_counts)
            counters['completed_predictions'] += 1
            replay_prediction = _restore_Ah(replay_residual, arrays['anchor_scaled'])
            maximum_difference = float(np.max(np.abs(replay_prediction - prediction)))
            if maximum_difference > ATOL_AH or runtime.parameter_sha(restored) != parameter_sha:
                raise ValueError('PERSISTED_COMPLETE_CONTEXT_REPLAY_FAILED')
            with (directory / 'REPLAY_PREDICTIONS.npz').open('xb') as stream:
                np.savez_compressed(stream, prediction_Ah=replay_prediction)
            snapshot = runtime.snapshot()
            _validate_runtime(snapshot, lock['runtime_environment']['versions'])
        new_json(directory / 'RUNTIME.json', snapshot)
        if (counters['context_fit_attempts'] != 1 or counters['completed_context_fits'] != 1 or
                counters['prediction_attempts'] != 2 or counters['completed_predictions'] != 2):
            raise ValueError('FORMAL_CONTEXT_BUDGET_DRIFT')
        write_ledger(directory / 'RUNTIME_LEDGER.json', ledger)
        artifacts = {path.name: sha(path) for path in directory.iterdir() if path.is_file()}
        done = dict(schema='KIM_TABPFN_UNIT_DONE_V1', status='COMPLETE', unit_spec=unit,
            private_lock_sha256=sha(private_root / 'LOCK.json'), counters=counters,
            context_npz_sha256=lock['contexts'][unit_id]['artifacts']['CONTEXT.npz'],
            artifacts=artifacts, parameter_sha256=parameter_sha, runtime=snapshot, used_count_guard=used_counts,
            persisted_complete_context_replay=True, maximum_replay_absolute_difference_Ah=maximum_difference,
            replay_atol_Ah=ATOL_AH, replay_rtol=0.0,
            elapsed_seconds=time.monotonic() - started, scaler_fits=0,
            no_heldout_target_decoding=True, outer_test_evaluations=0)
        new_json(directory / 'DONE.json', done)
        receipt = dict(schema='KIM_TABPFN_UNIT_RECEIPT_V1', status='COMPLETE', unit_spec=unit,
            private_lock_sha256=done['private_lock_sha256'], private_done_sha256=sha(directory / 'DONE.json'),
            predictions_sha256=sha(directory / 'PREDICTIONS.npz'), counters=counters,
            context_fits_attempted=1, context_fits_completed=1, prediction_calls=2,
            heldout_target_decodes=0, optimizer_updates=0, actual_forward_calls=16,
            parameter_sha256=parameter_sha, runtime=_runtime_public(snapshot),
            model_joblib_sha256=sha(directory / 'MODEL.joblib'),
            used_count_guard=used_counts,
            persisted_complete_context_replay=True, maximum_replay_absolute_difference_Ah=maximum_difference,
            scaler_fits=0, query_cells=24, query_slots=20, no_heldout_target_decoding=True,
            elapsed_seconds=done['elapsed_seconds'], outer_test_evaluations=0)
        new_json(public_root / 'units' / (unit_id + '.json'), receipt)
        return receipt
    except Exception as exc:
        snapshot = _safe_snapshot(runtime)
        for key, actual_key in [('context_fit_attempts', 'context_fit_attempts'),
                                ('completed_context_fits', 'context_fits_completed'),
                                ('prediction_attempts', 'predict_attempts'),
                                ('completed_predictions', 'predicts_completed')]:
            observed = snapshot.get(actual_key, 0)
            if type(observed) is int:
                counters[key] = max(counters[key], observed)
        write_ledger(directory / 'RUNTIME_LEDGER.json', ledger)
        failure = dict(status='HALT_NO_RETRY', unit_spec=unit, phase=stage,
            error_class=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
            counters=counters, runtime=snapshot, used_count_guard=used_counts, automatic_retry=False)
        new_json(directory / 'FAILURE.json', failure)
        new_json(public_root / 'units' / (unit_id + '.json'), dict(status='HALT_NO_RETRY',
            unit_spec=unit, phase=stage, error_class=type(exc).__name__, counters=counters,
            context_fits_attempted=counters['context_fit_attempts'],
            context_fits_completed=counters['completed_context_fits'],
            prediction_calls=counters['prediction_attempts'], heldout_target_decodes=0, optimizer_updates=0,
            failure_receipt_sha256=sha(directory / 'FAILURE.json'), automatic_retry=False))
        raise


def verify_completed(unit, private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    directory = private_root / 'units' / unit['unit']
    done, receipt = read_json(directory / 'DONE.json'), read_json(public_root / 'units' / (unit['unit'] + '.json'))
    expected = dict(context_fit_attempts=1, completed_context_fits=1,
        prediction_attempts=2, completed_predictions=2, optimizer_updates=0,
        source_TARGETS_files_opened=0, heldout_target_decodes=0)
    if ((directory / 'FAILURE.json').exists() or done.get('status') != 'COMPLETE' or
            receipt.get('status') != 'COMPLETE' or done.get('unit_spec') != unit or
            receipt.get('unit_spec') != unit or done.get('counters') != expected or
            receipt.get('counters') != expected or done.get('private_lock_sha256') != sha(private_root / 'LOCK.json') or
            receipt.get('private_lock_sha256') != done['private_lock_sha256'] or
            receipt.get('private_done_sha256') != sha(directory / 'DONE.json') or
            done.get('persisted_complete_context_replay') is not True or
            receipt.get('context_fits_completed') != 1 or receipt.get('context_fits_attempted') != 1 or
            receipt.get('heldout_target_decodes') != 0 or receipt.get('optimizer_updates') != 0 or
            receipt.get('prediction_calls') != 2 or receipt.get('actual_forward_calls') != 16 or
            done.get('maximum_replay_absolute_difference_Ah', float('inf')) > ATOL_AH):
        raise ValueError('COMPLETED_CONTEXT_RECEIPT_OR_BUDGET_DRIFT')
    lock = read_json(private_root / 'LOCK.json')
    _validate_runtime(done.get('runtime', {}), lock['runtime_environment']['versions'])
    guard = done.get('used_count_guard', {})
    if (guard.get('prediction_scopes') != 2 or guard.get('registered_module_count', 0) < 1 or
            guard.get('checks_attempted') != 16 * guard['registered_module_count'] or
            guard.get('checks_equal') != guard['checks_attempted'] or
            guard.get('hooks_remaining_after_scope') != 0 or receipt.get('used_count_guard') != guard):
        raise ValueError('USED_COUNT_GUARD_COMPLETION_OR_PUBLIC_IDENTITY')
    required = {'CLAIM.json', 'RUNTIME_LEDGER.json', 'PREDICTIONS.npz', 'HELDOUT_CASES.json',
                'MODEL.joblib', 'REPLAY_PREDICTIONS.npz', 'RUNTIME.json'}
    if set(done.get('artifacts', {})) != required:
        raise ValueError('PERSISTED_COMPLETE_CONTEXT_ARTIFACT_SET')
    for name, expected_sha in done['artifacts'].items():
        if sha(safe(directory, name)) != expected_sha:
            raise ValueError('COMPLETED_CONTEXT_ARTIFACT_DRIFT')
    if (receipt.get('predictions_sha256') != sha(directory / 'PREDICTIONS.npz') or
            receipt.get('model_joblib_sha256') != sha(directory / 'MODEL.joblib')):
        raise ValueError('COMPLETED_PUBLIC_GRID_OR_CONTEXT_DRIFT')
    return receipt


def verify_complete(private_root=DEFAULT_PRIVATE, public_root=DEFAULT_PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    lock = audit_lock(private_root, public_root, require_runtime_environment=False)
    receipts = [verify_completed(unit, private_root, public_root) for unit in lock['units']]
    if (sum(r['counters']['completed_context_fits'] for r in receipts) != 12 or
            sum(r['counters']['completed_predictions'] for r in receipts) != 24):
        raise ValueError('ALL_12_CONTEXTS_24_PREDICTIONS_REQUIRED')
    freeze = dict(schema='KIM_TABPFN_PREDICTION_FREEZE_V1', status='ALL_12_CONTEXT_GRIDS_FROZEN_NOT_SCORED',
        private_lock_sha256=sha(private_root / 'LOCK.json'),
        public_execution_lock_sha256=sha(public_root / 'EXECUTION_LOCK.json'),
        completed_final_units=12, completed_context_fits=12, prediction_calls=24,
        optimizer_updates=0, scaler_fits=0, heldout_target_decodes=0,
        unit_receipt_sha256={u['unit']: sha(public_root / 'units' / (u['unit'] + '.json')) for u in lock['units']},
        grid_sha256={u['unit']: r['predictions_sha256'] for u, r in zip(lock['units'], receipts)},
        publication_attestation_required_before_separate_scoring=True, outer_test_evaluations=0)
    path = public_root / 'PREDICTION_FREEZE.json'
    if path.exists():
        if read_json(path) != freeze:
            raise ValueError('EXISTING_CONTEXT_BARRIER_DRIFT')
    else:
        new_json(path, freeze)
    return freeze


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--plan-only', action='store_true')
    actions.add_argument('--prepare', action='store_true')
    actions.add_argument('--run-unit')
    actions.add_argument('--verify-complete', action='store_true')
    parser.add_argument('--private-root', type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument('--public-root', type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument('--published-lock-sha256')
    args = parser.parse_args(argv)
    if args.plan_only:
        result = dict(status='PLAN_ONLY_ZERO_FITS', units=make_units(), context_fit_budget=12,
                      prediction_call_budget=24, optimizer_updates=0)
    elif args.prepare:
        result = prepare(args.private_root, args.public_root)
    elif args.run_unit:
        if not args.published_lock_sha256:
            parser.error('--published-lock-sha256 required for --run-unit')
        result = run_unit(args.run_unit, args.private_root, args.public_root,
                          published_lock_sha256=args.published_lock_sha256)
    else:
        result = verify_complete(args.private_root, args.public_root)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps(dict(status='HALT', error_class=type(error).__name__), allow_nan=False))
        sys.exit(1)
