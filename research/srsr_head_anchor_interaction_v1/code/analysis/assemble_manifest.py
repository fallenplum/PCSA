"""Authenticate the completed 270-unit matrix without decoding target arrays."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path


STAGE = 'viq_only_10lodo_srsr_head_anchor_v1'
DOMAINS = ('CALCE', 'HUST', 'ISU_ILCC', 'MATR', 'MICH', 'RWTH', 'SNL',
           'Stanford_2', 'Tongji', 'UL_PUR')
SEEDS = (31415, 2024, 1234)
MODELS = ('SR111-FLOW', 'SR000-FLOW', 'SR111-QUERY', 'SR111-DIRECT',
          'SR000-DIRECT', 'SR000-QUERY', 'RLinear-VIQ',
          'SR111-AnchorRaw', 'SR111-AnchorDeep')
NEW_ARMS = ('SR111-DIRECT', 'SR000-DIRECT', 'SR000-QUERY', 'RLinear-VIQ',
            'SR111-AnchorRaw', 'SR111-AnchorDeep')
OLD_QUERY_FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
FLOW_ALIASES = {'SR111-FLOW': 'SR-111', 'SR000-FLOW': 'Vanilla-Mamba2-Flow'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def entry(path, expected=None):
    path = Path(path).resolve(strict=True)
    require(path.is_file(), 'REQUIRED_ARTIFACT_IS_NOT_A_FILE/' + str(path))
    actual = sha(path)
    require(expected is None or actual == expected, 'ARTIFACT_SHA_MISMATCH/' + str(path))
    return dict(path=str(path), sha256=actual)


def resolve_entry(value, base):
    path = Path(value['path'])
    if not path.is_absolute():
        path = Path(base) / path
    return entry(path, value['sha256'])


def coordinate(unit):
    return unit['arm'], unit['fold'], int(unit['seed'])


def source_gate(project):
    """Complete this source-only gate before reading any target listing."""
    project = Path(project).resolve(strict=True)
    public, private = project / 'results' / STAGE, project / '.cache' / STAGE
    spec_path = project / 'configs' / STAGE / 'SPEC.json'
    spec, lock_path = read(spec_path), project / 'report' / STAGE / 'EXPERIMENT_LOCK.json'
    lock = read(lock_path)
    lock_entry = entry(lock_path)
    require(tuple(spec['folds']) == DOMAINS and tuple(spec['seeds']) == SEEDS,
            'FROZEN_DOMAIN_OR_SEED_MATRIX_CHANGED')
    require(spec['cohort_batteries'] == 576 and spec['new_fits'] == 176
            and spec['total_reused_units'] == 94 and spec['total_primary_evaluation_units'] == 270,
            'FROZEN_EXPERIMENT_COUNTS_CHANGED')
    units = spec['new_units']
    expected = {(arm, fold, seed) for arm in NEW_ARMS for fold in DOMAINS for seed in SEEDS}
    expected -= {('SR000-QUERY', fold, 2024) for fold in OLD_QUERY_FOLDS}
    require(len(units) == 176 and len({unit['name'] for unit in units}) == 176
            and {coordinate(unit) for unit in units} == expected,
            'EXACT_176_NEW_SOURCE_UNITS_REQUIRED')
    require(lock['status'] == 'IMMUTABLE_SOURCE_TRAIN_LOCK' and lock['units'] == units
            and lock['new_fits'] == 176 and lock['reused_units'] == 94
            and lock['primary_evaluation_units'] == 270 and lock['source_only_selection'] is True,
            'SOURCE_EXECUTION_LOCK_CHANGED')
    for relative, expected_sha in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        entry(project / relative, expected_sha)
    require(lock['artifact_sha256'][spec_path.relative_to(project).as_posix()] == sha(spec_path),
            'SPEC_NOT_BOUND_TO_SOURCE_LOCK')
    authentication_path = public / 'REUSE_SOURCE_AUTHENTICATION.json'
    authentication = read(authentication_path)
    authentication_entry = entry(authentication_path)
    require(authentication['status'] == 'PASS' and authentication['reused_count'] == 94
            and authentication['source_only_authentication'] is True,
            'REUSED_SOURCE_AUTHENTICATION_INCOMPLETE')
    identities = {coordinate(row): row for row in authentication['identities']}
    expected_reuse = {(arm, fold, seed) for arm in ('SR111-FLOW', 'SR000-FLOW', 'SR111-QUERY')
                      for fold in DOMAINS for seed in SEEDS}
    expected_reuse |= {('SR000-QUERY', fold, 2024) for fold in OLD_QUERY_FOLDS}
    require(len(identities) == len(authentication['identities']) == 94
            and set(identities) == expected_reuse, 'EXACT_94_REUSED_SOURCE_IDENTITIES_REQUIRED')
    seal_path = public / 'SOURCE_SELECTIONS_SEALED.json'
    seal, seal_entry = read(seal_path), entry(seal_path)
    names = {unit['name'] for unit in units}
    require(seal['status'] == 'ALL_176_SOURCE_SELECTIONS_AND_REPLAYS_SEALED'
            and seal['lock_sha256'] == lock_entry['sha256']
            and seal['reuse_source_authentication_sha256'] == authentication_entry['sha256']
            and seal['reused_count'] == 94 and seal['main_evaluation_units'] == 270,
            'GLOBAL_SOURCE_SELECTION_SEAL_INCOMPLETE')
    require(set(seal['fit_receipt_sha256']) == set(seal['source_replay_sha256']) == names,
            'SOURCE_SEAL_UNIT_SET_CHANGED')
    supports = {}
    for fold in DOMAINS:
        folder = project / '.cache/viq_only_10lodo_v1/data/folds' / fold
        supports[fold] = {}
        for filename in ('roles.json', 'scaler.json', 'reference_scaler.json', 'train.json', 'val.json'):
            path = folder / filename
            relative = path.relative_to(project).as_posix()
            supports[fold][filename] = entry(path, lock['artifact_sha256'][relative])
    fits, replays, checkpoints = {}, {}, {}
    for unit in units:
        name = unit['name']
        fit_path, replay_path = public / 'fits' / (name + '.json'), public / 'source_replay_receipts' / (name + '.json')
        fit_entry = entry(fit_path, seal['fit_receipt_sha256'][name])
        replay_entry = entry(replay_path, seal['source_replay_sha256'][name])
        fit, replay = read(fit_path), read(replay_path)
        require(fit['status'] == 'COMPLETE' and fit['unit'] == unit
                and fit['lock_sha256'] == lock_entry['sha256'], 'SOURCE_FIT_NOT_COMPLETE/' + name)
        require(fit['configuration'] == lock['configurations'][unit['arm']], 'SOURCE_TRAINING_CONFIGURATION_CHANGED/' + name)
        initial = lock['initializations'][unit['arm'] + '/' + str(unit['seed'])]
        require(fit['build']['initial_state_sha256'] == initial['initial_state_sha256'],
                'SOURCE_INITIALIZATION_CHANGED/' + name)
        require(0 < fit['selected_update'] <= fit['successful_updates'] <= 4000
                and (fit['cap_reached'] or fit['patience_reached']), 'SOURCE_STOP_OR_SELECTION_INVALID/' + name)
        require(replay['status'] == 'COMPLETE_SOURCE_ONLY' and replay['unit'] == unit
                and replay['lock_sha256'] == lock_entry['sha256']
                and replay['fit_receipt_sha256'] == fit_entry['sha256']
                and replay['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
                and replay['selected_update'] == fit['selected_update']
                and replay['validation_candidates_replayed'] == fit['validation_count']
                and replay['target_used_for_selection'] is False and replay['target_scored'] is False,
                'SOURCE_CANDIDATE_REPLAY_INCOMPLETE/' + name)
        require(fit['scaler_sha256'] == supports[unit['fold']]['scaler.json']['sha256'],
                'SOURCE_SCALER_IDENTITY_CHANGED/' + name)
        fit_root = private / 'fits' / name
        selected = entry(fit_root / 'selected.pt', fit['selected_checkpoint_sha256'])
        entry(fit_root / 'last.pt', fit['resume_checkpoint_sha256'])
        entry(fit_root / 'history.json', fit['history_sha256'])
        entry(fit_root / 'source_validation.npz', fit['validation_archive_sha256'])
        source = entry(private / 'evaluations' / name / 'source.npz', replay['outputs']['source']['archive_sha256'])
        fits[name] = dict(value=fit, entry=fit_entry)
        replays[name] = dict(value=replay, entry=replay_entry, source_archive=source)
        checkpoints[name] = selected
    # MATRIX_COMPLETE is inspected only after every source model passes.
    matrix_path = public / 'MATRIX_COMPLETE.json'
    matrix, matrix_entry = read(matrix_path), entry(matrix_path)
    require(matrix['status'] == 'COMPLETE' and matrix['new_fits'] == matrix['source_replays'] == matrix['target_evaluations'] == 176
            and matrix['reused_units'] == 94 and matrix['primary_evaluation_units'] == 270
            and matrix['units'] == units and matrix['source_selection_seal_sha256'] == seal_entry['sha256']
            and matrix['target_used_for_selection'] is False
            and set(matrix['target_receipt_sha256']) == names, 'MATRIX_COMPLETION_MARKER_INCOMPLETE')
    return dict(project=project, public=public, private=private, units=units, lock=lock,
                lock_entry=lock_entry, spec_entry=entry(spec_path), seal_entry=seal_entry,
                matrix=matrix, matrix_entry=matrix_entry, identities=identities,
                authentication=authentication, authentication_entry=authentication_entry,
                fits=fits, replays=replays, checkpoints=checkpoints, supports=supports)


def target_receipt(receipt_entry, archive_entry, fold, seed, output_path=None):
    receipt = read(receipt_entry['path'])
    require(receipt['status'] in ('COMPLETE', 'TARGET_COMPLETE')
            and receipt['target_used_for_selection'] is False, 'TARGET_RECEIPT_BOUNDARY_INVALID')
    identity = receipt.get('unit', {})
    require(identity.get('fold') == fold and int(identity.get('seed', -1)) == seed,
            'TARGET_RECEIPT_COORDINATES_CHANGED')
    output = receipt
    for key in output_path or ('outputs', 'target'):
        output = output[key]
    require(output['archive_sha256'] == archive_entry['sha256'], 'TARGET_RECEIPT_ARCHIVE_BINDING_CHANGED')
    return receipt


def query_unit(row, gate, bindings_base):
    name, fold, seed, arm = row['unit_name'], row['fold'], int(row['seed']), row['arm']
    identity = gate['identities'][(arm, fold, seed)]
    require(identity['name'] == name and identity['status'] == 'CERTIFIED_PREVIOUS_SOURCE_SELECTION',
            'REUSED_QUERY_IDENTITY_CHANGED')
    require(row['selected_checkpoint_sha256'] == identity['selected_checkpoint_sha256']
            and row['fit_receipt_sha256'] == identity['fit_receipt_sha256']
            and row['source_archive_sha256'] == identity['source_archive_sha256']
            and row['original_lock_sha256'] == identity['lock_sha256'], 'REUSED_QUERY_SOURCE_DIGEST_CHANGED')
    fit_entry = resolve_entry(dict(path=row['fit_receipt_path'], sha256=row['fit_receipt_sha256']), bindings_base)
    fit = read(fit_entry['path'])
    require(fit['status'] == 'COMPLETE' and fit['unit']['name'] == name
            and fit['unit']['fold'] == fold and int(fit['unit']['seed']) == seed
            and fit['lock_sha256'] == row['original_lock_sha256']
            and fit['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256'],
            'REUSED_QUERY_FIT_RECEIPT_CHANGED')
    selected = resolve_entry(dict(path=row['selected_path'], sha256=row['selected_checkpoint_sha256']), bindings_base)
    source = resolve_entry(dict(path=row['source_archive'], sha256=row['source_archive_sha256']), bindings_base)
    require(fit['scaler_sha256'] == row['scaler_sha256'] == gate['supports'][fold]['scaler.json']['sha256'],
            'REUSED_QUERY_SCALER_CHANGED')
    stage_results = Path(fit_entry['path']).parent.parent
    seal_path = Path(row.get('source_selection_seal_path', stage_results / 'SOURCE_SELECTIONS_SEALED.json'))
    seal_entry = entry(seal_path, row.get('source_selection_seal_sha256'))
    seal = read(seal_entry['path'])
    fit_map = seal.get('fit_receipt_sha256', seal.get('new_fit_receipt_sha256', {}))
    require(seal['lock_sha256'] == row['original_lock_sha256'] and fit_map[name] == fit_entry['sha256'],
            'REUSED_QUERY_SOURCE_SEAL_CHANGED')
    receipt_path = Path(row.get('evaluation_receipt_path', stage_results / 'evaluation_receipts' / (name + '.json')))
    receipt_entry = entry(receipt_path, row.get('evaluation_receipt_sha256'))
    archive = resolve_entry(dict(path=row['target_archive'], sha256=row['target_archive_sha256']), bindings_base)
    output_path = ['linux_replay', 'heldout'] if arm == 'SR000-QUERY' else None
    receipt = target_receipt(receipt_entry, archive, fold, seed, output_path=output_path)
    require(receipt['lock_sha256'] == row['original_lock_sha256']
            and receipt['source_selection_seal_sha256'] == seal_entry['sha256']
            and receipt['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256'],
            'REUSED_QUERY_TARGET_SOURCE_BINDING_CHANGED')
    unit = dict(fold=fold, seed=seed, archive=archive, receipt=receipt_entry, output_role='target',
                source_selection_seal=seal_entry, fit_receipt=fit_entry,
                source_selected_checkpoint=selected, source_archive=source,
                selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
                lock_sha256=row['original_lock_sha256'], source_name=name,
                algorithm_identity='registered_shared_time_query_50_22_v1')
    if output_path:
        unit.update(receipt_output_path=output_path, receipt_risk_schema='legacy_linux_replay_heldout_v1')
        require(receipt['main_source_choice_fixed_without_target'] is True,
                'LEGACY_QUERY_LINUX_ROUTE_NOT_SOURCE_SELECTED')
    for field in ('source_replay_receipt', 'source_replay_seal'):
        path_key, sha_key = field + '_path', field + '_sha256'
        if path_key in row:
            unit[field] = entry(row[path_key], row[sha_key])
            receipt_key = 'source_replay_receipt_sha256' if field == 'source_replay_receipt' else 'source_replay_seal_sha256'
            require(receipt[receipt_key] == unit[field]['sha256'], 'LEGACY_QUERY_SOURCE_REPLAY_BINDING_CHANGED')
    if 'source_replay_seal' in unit:
        replay_seal = read(unit['source_replay_seal']['path'])
        require(replay_seal['source_selection_seal_sha256'] == seal_entry['sha256'],
                'LEGACY_QUERY_REPLAY_SEAL_SELECTION_CHANGED')
        if 'source_replay_receipt' in unit:
            require(replay_seal['source_replay_receipt_sha256'][name] == unit['source_replay_receipt']['sha256'],
                    'LEGACY_QUERY_REPLAY_RECEIPT_NOT_SEALED')
            replay = read(unit['source_replay_receipt']['path'])
            require(replay['status'] == 'COMPLETE' and replay['target_arrays_read'] == 0
                    and replay['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256']
                    and replay['source_archive_sha256'] == row['source_archive_sha256']
                    and replay['main_source_choice_fixed_without_target'] is True,
                    'LEGACY_QUERY_SOURCE_REPLAY_INVALID')
    return unit


def assemble(new_project, reuse_bindings, base_manifest):
    gate = source_gate(new_project)
    # Target metadata and archive paths are opened only after source_gate returns.
    binding_entry, base_entry = entry(reuse_bindings), entry(base_manifest)
    bindings, baseline = read(binding_entry['path']), read(base_entry['path'])
    require(bindings['status'] == 'PASS' and len(bindings['units']) == 94, 'REUSE_BINDINGS_INCOMPLETE')
    rows = {coordinate(row): row for row in bindings['units']}
    require(len(rows) == 94 and set(rows) == set(gate['identities']), 'REUSE_BINDING_COORDINATES_CHANGED')
    require(base_entry['sha256'] == gate['authentication']['current_baseline_manifest_sha256'],
            'CERTIFIED_BASE_MANIFEST_CHANGED')
    require(len(baseline['domains']) == 10 and set(baseline['domains']) == set(DOMAINS)
            and len(baseline['seeds']) == 3 and set(baseline['seeds']) == set(SEEDS),
            'CERTIFIED_BASE_MATRIX_CHANGED')
    cohort = resolve_entry(baseline['cohort_manifest'], Path(base_entry['path']).parent)
    support = resolve_entry(baseline['source_query_support'], Path(base_entry['path']).parent)
    require(read(support['path'])['source_only'] is True, 'QUERY_SUPPORT_NOT_SOURCE_ONLY')
    base_models = {model['name']: model for model in baseline['models']}
    grouped = {name: [] for name in MODELS}
    for arm, original_name in FLOW_ALIASES.items():
        model = base_models[original_name]
        require(model['status'] == 'CERTIFIED_COMPLETE' and len(model['units']) == 30,
                'BASE_FLOW_MATRIX_NOT_CERTIFIED')
        for original in model['units']:
            unit = deepcopy(original)
            fold, seed = unit['fold'], int(unit['seed'])
            row, identity = rows[(arm, fold, seed)], gate['identities'][(arm, fold, seed)]
            require(row['archive']['sha256'] == unit['archive']['sha256']
                    and row['receipt']['sha256'] == unit['receipt']['sha256'], 'BASE_FLOW_REUSE_BINDING_CHANGED')
            unit['archive'] = resolve_entry(unit['archive'], Path(base_entry['path']).parent)
            unit['receipt'] = resolve_entry(unit['receipt'], Path(base_entry['path']).parent)
            receipt = target_receipt(unit['receipt'], unit['archive'], fold, seed)
            require(receipt['selected_checkpoint_sha256'] == identity['selected_checkpoint_sha256']
                    and receipt['lock_sha256'] == identity['lock_sha256'], 'BASE_FLOW_SELECTED_IDENTITY_CHANGED')
            certificate = resolve_entry(unit['source_selection_certificate'], Path(base_entry['path']).parent)
            require(certificate['sha256'] == identity['source_selection_certificate_sha256'],
                    'BASE_FLOW_SOURCE_CERTIFICATE_CHANGED')
            unit['source_selection_certificate'] = certificate
            grouped[arm].append(unit)
    for key, row in rows.items():
        if key[0] in ('SR111-QUERY', 'SR000-QUERY'):
            grouped[key[0]].append(query_unit(row, gate, Path(binding_entry['path']).parent))
    for registered in gate['units']:
        name, arm = registered['name'], registered['arm']
        fit, replay = gate['fits'][name], gate['replays'][name]
        receipt_path = gate['public'] / 'evaluation_receipts' / (name + '.json')
        receipt_entry = entry(receipt_path, gate['matrix']['target_receipt_sha256'][name])
        receipt = read(receipt_path)
        archive = entry(gate['private'] / 'evaluations' / name / 'target.npz', receipt['outputs']['target']['archive_sha256'])
        target_receipt(receipt_entry, archive, registered['fold'], int(registered['seed']))
        require(receipt['unit'] == registered and receipt['lock_sha256'] == gate['lock_entry']['sha256']
                and receipt['source_selection_seal_sha256'] == gate['seal_entry']['sha256']
                and receipt['selected_checkpoint_sha256'] == fit['value']['selected_checkpoint_sha256']
                and receipt['selected_update'] == fit['value']['selected_update'],
                'NEW_TARGET_SOURCE_SELECTED_BINDING_CHANGED/' + name)
        grouped[arm].append(dict(
            fold=registered['fold'], seed=int(registered['seed']), archive=archive, receipt=receipt_entry,
            output_role='target', receipt_risk_schema='direct_native_metrics_v1',
            source_selection_seal=gate['seal_entry'], fit_receipt=fit['entry'],
            source_replay_receipt=replay['entry'], source_archive=replay['source_archive'],
            source_selected_checkpoint=gate['checkpoints'][name],
            selected_checkpoint_sha256=fit['value']['selected_checkpoint_sha256'],
            lock_sha256=gate['lock_entry']['sha256'], source_name=name,
            support_authentication=gate['supports'][registered['fold']],
            algorithm_identity='frozen_head_anchor_v1/' + arm + '/lock_' + gate['lock_entry']['sha256']))
    models, expected = [], {(fold, seed) for fold in DOMAINS for seed in SEEDS}
    for name in MODELS:
        units = grouped[name]
        require(len(units) == 30 and {(unit['fold'], int(unit['seed'])) for unit in units} == expected,
                'COMPLETE_THIRTY_UNIT_GROUP_REQUIRED/' + name)
        units.sort(key=lambda unit: (DOMAINS.index(unit['fold']), SEEDS.index(int(unit['seed']))))
        models.append(dict(name=name, role='main' if name == 'SR111-FLOW' else 'comparison',
                           status='CERTIFIED_COMPLETE', units=units,
                           identity_scope='source_selected_VIQ_only_registered_head_or_anchor_control'))
    return dict(schema_version=1, domains=list(DOMAINS), seeds=list(SEEDS),
                cohort_manifest=cohort, source_query_support=support, models=models,
                final_candidate_pool_sealed=True, pending_artifacts=[], target_arrays_decoded=False,
                target_archives_hashed=270, training_updates=0,
                source_gate=dict(status='PASS', source_fits=176, source_replays=176, reused_units=94,
                                 lock=gate['lock_entry'], specification=gate['spec_entry'],
                                 source_selection_seal=gate['seal_entry'],
                                 reuse_source_authentication=gate['authentication_entry'],
                                 matrix_complete=gate['matrix_entry']),
                assembly=dict(base_manifest=base_entry, reuse_bindings=binding_entry,
                              assembler_sha256=sha(__file__),
                              new_units=176, reused_units=94, main_units=270,
                              counts_by_model={name: len(grouped[name]) for name in MODELS},
                              source_gate_precedes_target_listing=True,
                              target_arrays_decoded=0, checkpoint_tensors_deserialized=0,
                              private_absolute_paths=True))


def write_manifest(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(read(path) == payload, 'EXISTING_MANIFEST_HAS_DIFFERENT_IDENTITY')
        return
    temporary = path.with_name(path.name + '.incoming')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--new-project', type=Path, required=True)
    parser.add_argument('--reuse-bindings', type=Path, required=True)
    parser.add_argument('--base-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    payload = assemble(args.new_project, args.reuse_bindings, args.base_manifest)
    write_manifest(args.output, payload)
    print(json.dumps(dict(status='COMPLETE_270_UNIT_MANIFEST', models=9, units=270,
                          source_fits=176, source_replays=176, target_arrays_decoded=0,
                          manifest_sha256=sha(args.output)), allow_nan=False))


if __name__ == '__main__':
    main()
