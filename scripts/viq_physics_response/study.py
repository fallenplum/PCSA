"""Run the bounded source-selected response study through unified evaluation.

Each stage owns an immutable SPEC, execution lock and private binding. Shared
fit files retain the stage that actually trained them. Logical reuse is an
explicit pointer to that original unit, never a renamed checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from . import protocol


POSTPROCESSING_MODULES = {'analysis.py', 'mechanism.py'}


def modules():
    # Lazy imports also allow the orchestration to be tested with fake byte
    # receipts, without constructing a real model or opening private data.
    from . import data, runtime, scheduler
    return data, runtime, scheduler


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def require(condition, code):
    if not condition:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    data, _, _ = modules()
    data.write(Path(path), value)


def identity_write(path, value):
    path = Path(path)
    if path.exists():
        require(protocol.canonical_bytes(read(path)) == protocol.canonical_bytes(value),
                'EXISTING_REGISTERED_JSON_DIFFERS:' + path.name)
    else:
        write(path, value)


def paths_for_stage(binding, stage):
    directory = Path(binding['runtime_root'])/'stages'/stage
    return dict(directory=directory, spec=directory/'SPEC.json',
                lock=directory/'EXECUTION_LOCK.json', binding=directory/'BINDING_PRIVATE.json',
                manifest=directory/'MANIFEST.json')


def _array_sha(value):
    import numpy as np
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _training_code_identity(binding):
    root = Path(binding['runtime_root'])
    identity_path = Path(binding['public_root'])/'TRAINING_CODE_IDENTITY.json'
    registered = binding.get('training_code_sha256')
    if registered is None and identity_path.exists():
        registered = read(identity_path)['code_sha256']
    if registered is None:
        registered = {}
        for directory in ('src', 'scripts'):
            for path in sorted((root/directory).rglob('*.py')):
                if '__pycache__' in path.parts:
                    continue
                if path.parent.name == 'viq_physics_response' and path.name in POSTPROCESSING_MODULES:
                    continue
                registered[path.relative_to(root).as_posix()] = protocol.file_sha256(path)
    require(registered and 'scripts/viq_physics_response/study.py' in registered and
            'scripts/viq_physics_response/protocol.py' in registered,
            'STUDY_AND_PROTOCOL_MUST_BE_IN_TRAINING_CODE_IDENTITY')
    for relative, expected in registered.items():
        require(protocol.file_sha256(root/relative) == expected, 'FROZEN_TRAINING_CODE_CHANGED:' + relative)
    evidence = dict(status='FROZEN_BEFORE_FIRST_SOURCE_STAGE', code_sha256=registered,
                    model_and_training_code_identity_sha256=protocol.object_sha256(registered),
                    postprocessing_exclusions=sorted(POSTPROCESSING_MODULES))
    identity_write(identity_path, evidence)
    return registered


def _engineering_gate(binding):
    public, runtime_root = Path(binding['public_root']), Path(binding['runtime_root'])
    p0 = read(public/'INCREMENTAL_P0_ACCEPTANCE.json')
    require(p0['status'] == 'PASS' and p0['cells'] == 576 and p0['model_bank_columns'] == 26 and
            p0['response_bank_sha256'] == binding['response_bank_sha256'] and
            p0['explicit_label_reads'] == p0['optimizer_updates'] == p0['raw_PKLs_reopened'] == 0,
            'INCREMENTAL_PREFIX_FEATURE_ACCEPTANCE_REQUIRED')
    require(p0['feature_implementation_sha256'] == protocol.file_sha256(runtime_root/'scripts/viq_physics_response/features.py'),
            'ACCEPTED_FEATURE_CODE_CHANGED')
    gpu = read(public/'ENGINEERING_ACCEPTANCE.json')
    require(gpu['status'] == 'PASS' and gpu['stage_training_updates'] == gpu['debug_optimizer_updates'] == 0 and
            gpu['target_label_decodes'] == 0 and gpu['source_legal_supervision_only'] is True and
            gpu['all_parameters_and_buffers_unchanged'] is True and gpu['device'] != 'CPU' and
            gpu['response_bank_sha256'] == binding['response_bank_sha256'], 'REAL_SOURCE_GPU_ACCEPTANCE_REQUIRED')
    for field, filename in (('model_code_sha256','model.py'), ('feature_code_sha256','features.py')):
        require(gpu[field] == protocol.file_sha256(runtime_root/'scripts/viq_physics_response'/filename),
                'ACCEPTED_GPU_MODEL_OR_FEATURE_CODE_CHANGED')
    return dict(incremental_P0_acceptance_sha256=protocol.file_sha256(public/'INCREMENTAL_P0_ACCEPTANCE.json'),
                engineering_acceptance_sha256=protocol.file_sha256(public/'ENGINEERING_ACCEPTANCE.json'))


def _registered_initializations(binding, candidates, seeds):
    """Create or verify complete CPU initial states before any optimizer step."""
    import torch
    from .model import build_for_runtime
    from scripts.signal_only_4lodo_epo.model import parameter_hash
    _, runtime, _ = modules()
    root = Path(binding['runtime_root'])
    entries = {}
    public_metadata = []
    for candidate in candidates:
        for seed in seeds:
            arm = candidate['arm']
            model, metadata = build_for_runtime(candidate['config'], seed, runtime.initializer(binding, seed))
            expected_state = parameter_hash(model)
            require(metadata['arm'] == arm and metadata['initial_state_sha256'] == expected_state,
                    'CONSTRUCTOR_CONFIG_OR_INITIAL_STATE_IDENTITY_CHANGED')
            relative = 'registered_initializations/' + arm + '__' + str(seed) + '.pt'
            path = root/relative
            if path.exists():
                saved = torch.load(path, map_location='cpu', weights_only=True)
                require(saved['untrained'] is True and saved['arm'] == arm and saved['seed'] == seed and
                        protocol.canonical_config(saved['config']) == candidate['config'],
                        'EXISTING_INITIAL_ARCHIVE_METADATA_CHANGED')
                model.load_state_dict(saved['model'], strict=True)
                require(parameter_hash(model) == expected_state, 'EXISTING_INITIAL_ARCHIVE_STATE_CHANGED')
            else:
                runtime.save(path, dict(model=model.state_dict(), untrained=True, arm=arm,
                                        seed=seed, config=candidate['config'],
                                        initial_state_sha256=expected_state))
            entries[arm+'/'+str(seed)] = dict(relative_path=relative,
                archive_sha256=protocol.file_sha256(path), initial_state_sha256=expected_state,
                config_sha256=candidate['config_sha256'])
            public_metadata.append(dict(arm=arm, seed=seed, config=candidate['config'],
                config_sha256=candidate['config_sha256'], initial_state_sha256=expected_state,
                archive_sha256=entries[arm+'/'+str(seed)]['archive_sha256'],
                parameters=metadata['parameters'], nominal_trainable_parameters=metadata['nominal_trainable_parameters']))
            del model
            gc.collect()
    return entries, public_metadata


def _training_identities(binding, global_spec, candidates, contexts, seeds,
                         initializations, code_identity):
    private = Path(binding['private_root'])
    operator = protocol.object_sha256(dict(code_sha256=code_identity,
        optimizer=global_spec['optimizer'], training=global_spec['training'],
        scoring=global_spec['scoring'], deployment=global_spec['deployment_information']))
    semantics = protocol.object_sha256(code_identity)
    result = {}
    for candidate in candidates:
        for context in contexts:
            name = context['name'] if isinstance(context, dict) else context
            manifest_path = private/'data'/name/'MANIFEST.json'
            manifest = read(manifest_path)
            for seed in seeds:
                key = candidate['config_sha256'] + '/' + name + '/' + str(seed)
                result[key] = dict(source_contract_sha256=protocol.object_sha256(dict(
                    context=name, parent_data_manifest_sha256=manifest['parent_data_manifest_sha256'],
                    response_bank_sha256=manifest['response_bank_sha256'],
                    prepared_manifest_sha256=protocol.file_sha256(manifest_path))),
                    scaler_sha256=protocol.object_sha256(manifest['feature_scaler']),
                    initializer_state_sha256=initializations[candidate['arm']+'/'+str(seed)]['initial_state_sha256'],
                    training_operator_sha256=operator, model_semantics_sha256=semantics)
    return result


def _unit_entry(unit, registered_paths, binding, identity_sha256):
    private, public = Path(binding['private_root']), Path(binding['public_root'])
    root = private/'fits'/unit['name']
    entry = dict(unit=deepcopy(unit), binding_path=str(registered_paths['binding']),
                 spec_path=str(registered_paths['spec']),
                 execution_lock_path=str(registered_paths['lock']),
                 fit_receipt_path=str(public/'fits'/(unit['name']+'.json')),
                 source_archive_path=str(root/'source_validation.npz'),
                 source_context=unit['context'], unit_identity_sha256=identity_sha256)
    role = 'inner' if unit['phase'] == 'development' else 'test'
    entry[('inner' if role == 'inner' else 'target')+'_archive_path'] = str(private/'evaluations'/unit['name']/(role+'.npz'))
    entry[('inner' if role == 'inner' else 'target')+'_receipt_path'] = str(public/'evaluations'/(unit['name']+'__'+role+'.json'))
    return entry


def _entry_index(binding):
    path = Path(binding['private_root'])/'STAGE_ENTRY_INDEX.json'
    return read(path) if path.exists() else dict(status='REGISTERED_SOURCE_UNIT_INDEX', entries=[])


def source_entries(binding):
    return _entry_index(binding)['entries']


def _register_entries(binding, entries):
    previous = _entry_index(binding)
    indexed = {row['unit']['name']:row for row in previous['entries']}
    for entry in entries:
        name = entry['unit']['name']
        if name in indexed:
            require(indexed[name] == entry, 'EXISTING_SOURCE_ENTRY_CHANGED')
        else:
            indexed[name] = entry
    previous['entries'] = list(indexed.values())
    require(len(previous['entries']) <= 178, 'REGISTERED_UNIQUE_UNIT_LIMIT_EXCEEDED')
    write(Path(binding['private_root'])/'STAGE_ENTRY_INDEX.json', previous)


def _certify_fit(entry):
    unit = entry['unit']
    binding, spec = read(entry['binding_path']), read(entry['spec_path'])
    _, runtime, _ = modules()
    lock_sha = runtime.authenticate(binding, entry['spec_path'])
    receipt_path = Path(entry['fit_receipt_path'])
    receipt = read(receipt_path)
    require(receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['unit'] == unit and
            receipt['lock_sha256'] == lock_sha and receipt['target_used_for_selection'] is False and
            0 < receipt['successful_updates'] <= 4000, 'SOURCE_FIT_NOT_CERTIFIED:' + unit['name'])
    require(unit in spec['development_units'] + spec['fixed_confirmation_units'], 'UNIT_NOT_IN_ORIGINAL_STAGE_SPEC')
    private = Path(binding['private_root'])/'fits'/unit['name']
    for filename, key in (('selected.pt','selected_checkpoint_sha256'), ('last.pt','resume_checkpoint_sha256'),
                          ('history.json','history_sha256'), ('updates.jsonl','updates_sha256'),
                          ('source_validation.npz','validation_archive_sha256')):
        require(protocol.file_sha256(private/filename) == receipt[key], 'SOURCE_FIT_ARTIFACT_CHANGED:' + filename)
    return dict(status='DONE_WITH_EVIDENCE', unit=deepcopy(unit),
                source_fit_receipt_sha256=protocol.file_sha256(receipt_path),
                selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
                execution_lock_sha256=lock_sha, successful_updates=receipt['successful_updates'])


def _completed_registry(binding, before_stage):
    order = {name:index for index,name in enumerate(protocol.STAGE_ORDER)}
    registry = {}
    for entry in source_entries(binding):
        unit = entry['unit']
        if unit['phase'] != 'development' or order[unit['stage']] >= order[before_stage]:
            continue
        proof = _certify_fit(entry)
        key = entry['unit_identity_sha256']
        require(key not in registry, 'DUPLICATE_REAL_TRAINING_FOR_IDENTICAL_SOURCE_IDENTITY')
        registry[key] = proof
    return registry


def register_stage(binding, global_spec, stage, choices, code_identity):
    candidates = protocol.stage_candidates(stage, choices)
    initializations, metadata = _registered_initializations(binding, candidates, (2024,))
    identities = _training_identities(binding, global_spec, candidates, global_spec['source_inner_contexts'],
                                      (2024,), initializations, code_identity)
    manifest = protocol.make_stage_manifest(stage, choices, global_spec['source_inner_contexts'],
        training_identities=identities, completed_registry=_completed_registry(binding, stage))
    return _register_manifest(binding, global_spec, manifest, initializations, metadata, identities, code_identity)


def _register_manifest(binding, global_spec, manifest, initializations, metadata, identities, code_identity):
    stage = manifest['stage']
    registered = paths_for_stage(binding, stage)
    stage_spec = deepcopy(global_spec)
    stage_spec.update(development_units=manifest['development_units'],
                      fixed_confirmation_units=manifest['fixed_confirmation_units'],
                      stage=stage, stage_manifest=manifest)
    stage_binding = dict(binding, execution_lock=str(registered['lock']),
                         stage=stage, stage_spec=str(registered['spec']))
    identity_write(registered['spec'], stage_spec)
    identity_write(registered['binding'], stage_binding)
    identity_write(registered['manifest'], manifest)
    hashes = {context:protocol.file_sha256(Path(binding['private_root'])/'data'/context/'MANIFEST.json')
              for context in [row['name'] for row in global_spec['source_inner_contexts']] + global_spec['folds']}
    protocol.freeze_lock(registered['lock'], spec_path=registered['spec'], stage_manifest=manifest,
        code_sha256=code_identity, data_manifest_sha256=hashes, initializations=initializations,
        extra=dict(response_bank_sha256=binding['response_bank_sha256'],
                   global_training_definition_sha256=protocol.object_sha256(global_spec)))
    current = manifest['development_units'] + manifest['fixed_confirmation_units']
    entries = []
    for unit in current:
        key = unit['config_sha256'] + '/' + unit['context'] + '/' + str(unit['seed'])
        identity = protocol.unit_identity(unit['config'], unit['context'], unit['seed'], identities[key])
        entries.append(_unit_entry(unit, registered, binding, identity))
    _register_entries(binding, entries)
    public_stage = Path(binding['public_root'])/'stages'/stage
    identity_write(public_stage/'MANIFEST.json', manifest)
    identity_write(public_stage/'INITIALIZATION_CERTIFICATION.json', dict(status='PASS', stage=stage,
                   registered_archives=len(initializations), records=metadata, optimizer_updates=0))
    identity_write(public_stage/'EXECUTION_LOCK.json', read(registered['lock']))
    return dict(paths=registered, manifest=manifest, binding=stage_binding, spec=stage_spec)


def _selection_records(binding, registered):
    import numpy as np
    entries = {row['unit']['name']:row for row in source_entries(binding)}
    reuse = {row['logical_unit']['name']:row for row in registered['manifest']['reused_units']}
    rows = []
    for logical in registered['manifest']['logical_units']:
        unit = logical['unit']
        actual = reuse[unit['name']]['source_unit'] if unit['name'] in reuse else unit
        entry = entries[actual['name']]
        proof = _certify_fit(entry)
        if unit['name'] in reuse:
            alias = reuse[unit['name']]
            require(proof['selected_checkpoint_sha256'] == alias['selected_checkpoint_sha256'] and
                    proof['source_fit_receipt_sha256'] == alias['source_fit_receipt_sha256'],
                    'REGISTERED_REUSE_PROOF_CHANGED')
        receipt = read(entry['fit_receipt_path'])
        with np.load(entry['source_archive_path'], allow_pickle=False) as archive:
            ids, mask = archive['ids'], archive['score_mask']
        require(mask.dtype == np.bool_ and mask.shape == (len(ids),5000), 'SOURCE_SCORE_SUPPORT_GEOMETRY_CHANGED')
        support_sha = protocol.object_sha256(dict(ids=_array_sha(ids), score_mask=_array_sha(mask),
                                                  scoring_definition=registered['spec']['scoring']))
        full = receipt['selected_source_validation']['full']
        rows.append(dict(candidate_id=unit['candidate_id'], context=unit['context'], seed=2024,
                         source_role='source_validation', metric='native_point_weighted_MAPE',
                         value=full['point_MAPE'], scored_points=full['points'],
                         config_sha256=unit['config_sha256'], source_fit_receipt_sha256=proof['source_fit_receipt_sha256'],
                         selected_checkpoint_sha256=proof['selected_checkpoint_sha256'],
                         source_support_sha256=support_sha, inner_labels_used=False, target_labels_used=False,
                         actual_source_unit_name=actual['name']))
    return rows


def state(binding, phase, **values):
    write(Path(binding['public_root'])/'STUDY_STATE.json', dict(phase=phase, updated_at_UTC=timestamp(), **values))
    print('STUDY_PHASE', phase, flush=True)


def _run_source_stage(binding, registered, maximum_workers):
    _, _, scheduler = modules()
    units = registered['manifest']['development_units'] + registered['manifest']['fixed_confirmation_units']
    pending = [unit for unit in units if not (Path(binding['public_root'])/'fits'/(unit['name']+'.json')).exists()]
    _wait_for_existing_unit_processes(binding, pending)
    pending = [unit for unit in pending if not (Path(binding['public_root'])/'fits'/(unit['name']+'.json')).exists()]
    if pending:
        result = scheduler.queue(registered['paths']['binding'], registered['paths']['spec'], pending,
                                 maximum_workers=maximum_workers)
        write(Path(binding['public_root'])/'stages'/registered['manifest']['stage']/'SOURCE_QUEUE_COMPLETION.json', result)
    entries = {row['unit']['name']:row for row in source_entries(binding)}
    for unit in units:
        _certify_fit(entries[unit['name']])


def _wait_for_existing_unit_processes(binding, units):
    if not units:
        return
    import psutil
    names = {unit['name'] for unit in units}
    stage_root = (Path(binding['runtime_root'])/'stages').resolve()
    while True:
        running = []
        for process in psutil.process_iter(['pid', 'cmdline']):
            try:
                command = process.info['cmdline'] or []
                if 'scripts.viq_physics_response.runtime' not in command or '--unit' not in command or '--binding' not in command:
                    continue
                path = Path(command[command.index('--binding')+1]).resolve()
                if not path.is_relative_to(stage_root):
                    continue
                unit = json.loads(command[command.index('--unit')+1])
                if unit.get('name') in names:
                    running.append((process.info['pid'], unit['name']))
            except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, IndexError):
                continue
        if not running:
            return
        print('WAITING_FOR_REGISTERED_PREVIOUS_SOURCE_CHILDREN', json.dumps(running), flush=True)
        time.sleep(15)


def _confirm_register(binding, global_spec, choices, code_identity):
    manifest = protocol.make_confirmation_manifest(choices, global_spec['folds'])
    initializations, metadata = _registered_initializations(binding, manifest['candidates'], protocol.CONFIRMATION_SEEDS)
    identities = _training_identities(binding, global_spec, manifest['candidates'], global_spec['folds'],
                                      protocol.CONFIRMATION_SEEDS, initializations, code_identity)
    return _register_manifest(binding, global_spec, manifest, initializations, metadata, identities, code_identity)


def _seal_sources(binding, confirmation, choices, manifests, entries):
    public = Path(binding['public_root'])
    diagnostics = read(public/'P2_SOURCE_SEALED.json')
    conf_lock_sha = protocol.file_sha256(confirmation['paths']['lock'])
    require(diagnostics['status'] == 'DONE_WITH_EVIDENCE' and diagnostics['source_only'] is True and
            diagnostics['lock_sha256'] == conf_lock_sha and diagnostics['target_array_reads'] == 0 and
            diagnostics['optimizer_updates'] == 0, 'SOURCE_MECHANISM_NOT_COMPLETE')
    expected = sum(row['actual_new_fits'] for row in manifests) + confirmation['manifest']['actual_new_fits']
    require(len(entries) == expected, 'UNIQUE_SOURCE_ENTRY_COUNT_CHANGED')
    complete = diagnostics.get('completed_models', diagnostics.get('completed'))
    require(complete == expected and diagnostics.get('failed_models', diagnostics.get('failed',0)) == 0,
            'SOURCE_MECHANISM_COUNT_MISMATCH')
    rows = []
    updates = 0
    for entry in entries:
        proof = _certify_fit(entry)
        updates += proof['successful_updates']
        rows.append(dict(name=entry['unit']['name'], unit=entry['unit'],
                         fit_receipt_sha256=proof['source_fit_receipt_sha256'],
                         selected_checkpoint_sha256=proof['selected_checkpoint_sha256'],
                         original_stage_lock_sha256=proof['execution_lock_sha256'],
                         unit_identity_sha256=entry['unit_identity_sha256']))
    by_name = {row['name']:row for row in rows}
    diagnostic_units = diagnostics['frozenunitidentities']
    require(len(diagnostic_units) == expected and
            {row['unit']['name'] for row in diagnostic_units} == set(by_name),
            'SOURCE_DIAGNOSTIC_UNIT_MEMBERSHIP_CHANGED')
    for row in diagnostic_units:
        selected = by_name[row['unit']['name']]
        require(row['original_stage_lock_sha256'] == selected['original_stage_lock_sha256'] and
                row['selected_checkpoint_sha256'] == selected['selected_checkpoint_sha256'] and
                row['fit_receipt_sha256'] == selected['fit_receipt_sha256'],
                'SOURCE_DIAGNOSTIC_ORIGINAL_STAGE_IDENTITY_CHANGED')
    require(updates <= 712000 and updates <= expected*4000, 'GLOBAL_SUCCESSFUL_UPDATE_BUDGET_EXCEEDED')
    seal = dict(status='DONE_WITH_EVIDENCE', sealed_at_UTC=timestamp(), lock_sha256=conf_lock_sha,
                expected_completed_fits=expected, new_source_selections=rows,
                P2_source_seal_sha256=protocol.file_sha256(public/'P2_SOURCE_SEALED.json'),
                choices_sha256=protocol.object_sha256(choices),
                diagnostic_protocol_supplement_sha256=protocol.file_sha256(
                    Path(binding['runtime_root'])/'DIAGNOSTICS_PROTOCOL_SUPPLEMENT.json'),
                confirmation_manifest_sha256=protocol.object_sha256(confirmation['manifest']),
                stage_manifest_sha256={row['stage']:protocol.object_sha256(row) for row in manifests},
                successful_updates=updates, target_labels_used_for_selection=False,
                inner_labels_used_for_selection=False)
    path = public/'ALL_SOURCE_SELECTIONS_SEALED.json'
    if path.exists():
        previous = read(path)
        seal['sealed_at_UTC'] = previous['sealed_at_UTC']
    identity_write(path, seal)
    return path


def _freeze_diagnostics(binding, confirmation, choices, entries):
    root = Path(binding['runtime_root'])
    implementations = {}
    for name in sorted(POSTPROCESSING_MODULES):
        path = root/'scripts/viq_physics_response'/name
        require(path.is_file(), 'SOURCE_DIAGNOSTICS_AND_ANALYSIS_CODE_REQUIRED_BEFORE_HELD_OUT_ACCESS')
        implementations[name] = protocol.file_sha256(path)
    supplement = dict(status='FROZEN_BEFORE_SOURCE_DIAGNOSTICS_AND_HELD_OUT_ACCESS',
        confirmation_execution_lock_sha256=protocol.file_sha256(confirmation['paths']['lock']),
        choices_sha256=protocol.object_sha256(choices), expected_source_models=len(entries),
        implementation_sha256=implementations, target_arrays_accessed=False,
        inner_arrays_accessed=False, scientific_results_are_not_execution_gates=True)
    path = root/'DIAGNOSTICS_PROTOCOL_SUPPLEMENT.json'
    identity_write(path, supplement)
    identity_write(Path(binding['public_root'])/'DIAGNOSTICS_PROTOCOL_SUPPLEMENT.json', supplement)
    return supplement


def _source_device(requested):
    if requested != 'cuda':
        return requested
    import torch
    _, _, scheduler = modules()
    while True:
        available = [row for row in scheduler.cards() if row['free_MiB'] >= 4096]
        if available:
            available.sort(key=lambda row:(row['utilization'], -row['free_MiB']))
            index = int(available[0]['index'])
            torch.cuda.set_device(index)
            print('SOURCE_DIAGNOSTIC_GPU_SELECTED', index, flush=True)
            return 'cuda:' + str(index)
        print('SOURCE_DIAGNOSTICS_WAITING_FOR_AVAILABLE_GPU', flush=True)
        time.sleep(20)


def _evaluate_entries(binding, registered_stages, entries, role, maximum_workers):
    _, _, scheduler = modules()
    phase = 'development' if role == 'inner' else 'confirmation'
    for stage, registered in registered_stages.items():
        units = [entry['unit'] for entry in entries if entry['unit']['stage'] == stage and entry['unit']['phase'] == phase]
        pending = [unit for unit in units if not (Path(binding['public_root'])/'evaluations'/(unit['name']+'__'+role+'.json')).exists()]
        if pending:
            result = scheduler.queue(registered['paths']['binding'], registered['paths']['spec'], pending,
                                     mode='evaluate', role=role, maximum_workers=maximum_workers)
            write(Path(binding['public_root'])/'stages'/stage/(role.upper()+'_QUEUE_COMPLETION.json'), result)
        for unit in units:
            receipt = read(Path(binding['public_root'])/'evaluations'/(unit['name']+'__'+role+'.json'))
            require(receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['unit'] == unit and receipt['role'] == role and
                    receipt['lock_sha256'] == protocol.file_sha256(registered['paths']['lock']),
                    'EVALUATION_RECEIPT_CHANGED')
            entry = next(row for row in entries if row['unit']['name'] == unit['name'])
            key = 'inner' if role == 'inner' else 'target'
            require(protocol.file_sha256(entry[key+'_archive_path']) == receipt['prediction_archive_sha256'],
                    'EVALUATION_ARCHIVE_IDENTITY_CHANGED')


def _run(binding_path, global_spec_path, maximum_workers=8, device='cuda'):
    require(1 <= maximum_workers <= 8, 'MAXIMUM_WORKERS_MUST_BE_ONE_TO_EIGHT')
    data, _, _ = modules()
    binding, global_spec = read(binding_path), read(global_spec_path)
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    final = public/'FINAL_SUMMARY.json'
    state_path = public/'STUDY_STATE.json'
    if final.exists() and state_path.exists() and read(final).get('status') == 'DONE' and read(state_path).get('phase') == 'STUDY_COMPLETE':
        print('STUDY_ALREADY_COMPLETE', flush=True)
        return read(final)
    engineering_identity = _engineering_gate(binding)
    data.prepare(binding_path, global_spec_path)
    code_identity = _training_code_identity(binding)
    global_identity = dict(global_spec_sha256=protocol.file_sha256(global_spec_path),
                           response_bank_sha256=binding['response_bank_sha256'],
                           training_code_sha256=protocol.object_sha256(code_identity), **engineering_identity)
    identity_write(private/'GLOBAL_STUDY_IDENTITY.json', global_identity)
    choices, manifests, registered_stages = {}, [], {}
    for stage in protocol.STAGE_ORDER:
        state(binding, 'REGISTERING_'+stage, maximum_new_fits=178, target_evaluation_started=False)
        registered = register_stage(binding, global_spec, stage, choices, code_identity)
        registered_stages[stage] = registered
        manifests.append(registered['manifest'])
        protocol.validate_budget(manifests)
        state(binding, 'SOURCE_TRAINING_'+stage, stage_new_fits=registered['manifest']['actual_new_fits'],
              registered_unique_source_units=len(source_entries(binding)), target_evaluation_started=False)
        _run_source_stage(binding, registered, maximum_workers)
        records = _selection_records(binding, registered)
        choice = protocol.select_source_only(registered['manifest'], records, global_spec['source_inner_contexts'])
        identity_write(public/'stage_choices'/(stage+'.json'), choice)
        choices[stage] = choice
        write(private/'STUDY_LEDGER.json', dict(status='SOURCE_STAGES_IN_PROGRESS', choices=choices,
              stage_manifests=manifests, entries=source_entries(binding),
              logical_reuses=[row for manifest in manifests for row in manifest['reused_units']]))
    state(binding, 'REGISTERING_CONFIRMATION', target_evaluation_started=False)
    confirmation = _confirm_register(binding, global_spec, choices, code_identity)
    registered_stages['CONFIRMATION'] = confirmation
    budget = protocol.validate_budget(manifests, confirmation['manifest'])
    state(binding, 'SOURCE_TRAINING_CONFIRMATION', **budget, target_evaluation_started=False)
    _run_source_stage(binding, confirmation, maximum_workers)
    entries = source_entries(binding)
    logical_reuses = [row for manifest in manifests for row in manifest['reused_units']]
    ledger = dict(status='ALL_SOURCE_TRAINING_COMPLETE_BEFORE_HELD_OUT_SCORING', choices=choices,
                  stage_manifests=manifests, confirmation_manifest=confirmation['manifest'],
                  entries=entries, logical_reuses=logical_reuses, budget=budget)
    write(private/'STUDY_LEDGER.json', ledger)
    identity_write(public/'CONFIRMATION_CANDIDATES_SEALED.json', dict(
        status='SOURCE_ONLY_CONFIGURATIONS_SEALED', candidates=confirmation['manifest']['candidates'],
        aliases=confirmation['manifest']['aliases'], choices_sha256=protocol.object_sha256(choices),
        confirmation_lock_sha256=protocol.file_sha256(confirmation['paths']['lock']),
        all_configurations_selected_without_inner_or_target=True))
    state(binding, 'SOURCE_MECHANISM_BEFORE_HELD_OUT_SCORING', **budget, target_evaluation_started=False)
    _freeze_diagnostics(binding, confirmation, choices, entries)
    from . import mechanism
    mechanism.run(confirmation['binding'], confirmation['spec'], entries, device=_source_device(device))
    seal_path = _seal_sources(binding, confirmation, choices, manifests, entries)
    state(binding, 'ALL_SOURCE_SEALED', **budget, target_evaluation_started=False)
    _evaluate_entries(binding, registered_stages, entries, 'inner', maximum_workers)
    state(binding, 'UNIFIED_TARGET_EVALUATION', **budget, target_evaluation_started=True)
    _evaluate_entries(binding, registered_stages, entries, 'test', maximum_workers)
    state(binding, 'FINAL_ANALYSIS', **budget, target_evaluation_started=True)
    from . import analysis
    result = analysis.run(confirmation['binding'], confirmation['spec'], entries, str(seal_path),
                          choices=choices, logical_reuses=logical_reuses)
    require(read(final)['status'] == 'DONE', 'FINAL_RESEARCH_REPORT_NOT_COMPLETE')
    state(binding, 'STUDY_COMPLETE', **budget, completed_new_training=len(entries),
          target_evaluation_completed_units=len(confirmation['manifest']['fixed_confirmation_units']),
          historical_baseline_units=30, research_report_complete=True)
    return result


@contextmanager
def _controller_guard(binding_path):
    private = Path(read(binding_path)['private_root'])
    private.mkdir(parents=True, exist_ok=True)
    path = private/'STUDY_CONTROLLER.lock'
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        acquired = False
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
            yield
        except OSError as error:
            if not acquired:
                raise ValueError('ANOTHER_STUDY_CONTROLLER_OWNS_THIS_PRIVATE_ROOT') from error
            raise
        finally:
            if acquired:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run(binding_path, global_spec_path, maximum_workers=8, device='cuda'):
    with _controller_guard(binding_path):
        return _run(binding_path, global_spec_path, maximum_workers, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binding', required=True)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--maximum-workers', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    arguments = parser.parse_args()
    try:
        run(arguments.binding, arguments.spec, arguments.maximum_workers, arguments.device)
    except Exception as error:
        failed_binding = read(arguments.binding)
        details = dict(status='FAILED_ORCHESTRATOR_RETAINED', UTC=timestamp(),
                       exception_type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        private_failure = Path(failed_binding['private_root'])/'STUDY_FAILURE.json'
        write(private_failure, details)
        write(Path(failed_binding['public_root'])/'STUDY_FAILURE.json', dict(
            status='FAILED_ORCHESTRATOR_RETAINED', exception_type=type(error).__name__,
            private_details_sha256=protocol.file_sha256(private_failure)))
        raise
