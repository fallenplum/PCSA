"""Run the bounded V2 study through source sealing and unified evaluation."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import torch

from . import data, runtime, scheduler
from .model import build_for_runtime
from scripts.signal_only_4lodo_epo.model import parameter_hash


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def register(binding_path, spec_path):
    binding, spec = data.read(binding_path), data.read(spec_path)
    public, root = Path(binding['public_root']), Path(binding['runtime_root'])
    lock_path = Path(binding['execution_lock'])
    if lock_path.exists():
        runtime.authenticate(binding, spec_path)
        return data.read(lock_path)
    acceptance = data.read(public/'ENGINEERING_ACCEPTANCE.json')
    assert acceptance['status'] == 'PASS' and acceptance['new_optimizer_updates'] == 0
    p0 = data.read(public/'P0_ACCEPTANCE.json')
    assert p0['status'] == 'PASS' and p0['completed_prefix_cells'] == 576
    assert p0['traced_member_replay_exact_cells'] == 576 and p0['raw_supplier_files_exact'] == 23
    assert p0['feature_extractor_sha256'] == data.sha(root/'scripts/srsr_physics_v2/features.py')
    assert p0['thin_features_archive_sha256'] == binding['prefix_features_sha256']
    parent = data.parent_binding(binding)
    old_bindings_path = Path(parent['runtime_root'])/'SOURCE_BINDINGS_FLOW.json'
    old_bindings = data.read(old_bindings_path)
    assert len(old_bindings) == 30
    historical = []
    for row in old_bindings:
        checkpoint = Path(parent['existing_root'])/row['selected_checkpoint_path']
        assert data.sha(checkpoint) == row['selected_checkpoint_sha256']
        certificate = Path(parent['public_root'])/'R0_source_certifications'/(row['name']+'.json')
        proof = data.read(certificate)
        assert proof['registered_tolerance_passed'] and proof['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256']
        historical.append(dict(name=row['name'], fold=row['fold'], seed=row['seed'],
                               selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
                               original_source_certificate_sha256=data.sha(certificate)))
    historical_development = []
    for context in spec['source_inner_contexts']:
        name = f"DEV__{context['outer']}__R0__2024"
        receipt_path = Path(parent['public_root'])/'fits'/(name+'.json')
        receipt = data.read(receipt_path)
        checkpoint = Path(parent['private_root'])/'fits'/name/'selected.pt'
        assert receipt['status'] == 'DONE_WITH_EVIDENCE'
        assert data.sha(checkpoint) == receipt['selected_checkpoint_sha256']
        historical_development.append(dict(name=name, fit_receipt_sha256=data.sha(receipt_path),
                                            selected_checkpoint_sha256=data.sha(checkpoint)))
    manifests = data.prepare(binding_path, spec_path)
    entries, metadata_rows = {}, []
    for seed in spec['seeds']:
        shared_hash = None
        for arm in ('V1','V2','V3','V4','V5','V6'):
            model, metadata = build_for_runtime(arm, seed, runtime.initializer(binding, seed))
            initial = parameter_hash(model)
            if shared_hash is None:
                shared_hash = initial
            assert initial == shared_hash, 'MATCHED_ARMS_REQUIRE_IDENTICAL_COMPLETE_INITIALIZATION'
            relative = f'registered_initializations/{arm}__{seed}.pt'
            path = root/relative
            runtime.save(path, dict(model=model.state_dict(), untrained=True, seed=seed, arm=arm))
            entries[arm+'/'+str(seed)] = dict(relative_path=relative, archive_sha256=data.sha(path),
                                               initial_state_sha256=initial)
            metadata_rows.append(metadata)
    code = {}
    for directory in ('src', 'scripts'):
        for path in (root/directory).rglob('*.py'):
            if 'srsr_physics_v2' in path.parts and path.name in ('study.py','analysis.py','mechanism.py','p0.py','real_acceptance.py'):
                continue
            code[path.relative_to(root).as_posix()] = data.sha(path)
    lock = dict(status='FROZEN_BEFORE_NEW_FORMAL_TRAINING', frozen_at_UTC=timestamp(),
                spec_sha256=data.sha(spec_path), code_sha256=code,
                initializations=entries,
                data_manifest_sha256={context: data.sha(Path(binding['private_root'])/'data'/context/'MANIFEST.json')
                                      for context in manifests},
                prefix_features_sha256=binding['prefix_features_sha256'],
                original_execution_lock_sha256=data.sha(data.parent_binding(binding)['execution_lock']),
                source_scaler_certification_sha256=data.sha(public/'SOURCE_SCALER_CERTIFICATION.json'),
                engineering_acceptance_sha256=data.sha(public/'ENGINEERING_ACCEPTANCE.json'),
                P0_acceptance_sha256=data.sha(public/'P0_ACCEPTANCE.json'),
                historical_R0_source_certification_sha256=data.sha(Path(parent['public_root'])/'R0_SOURCE_CERTIFICATION.json'),
                historical_source_seal_sha256=data.sha(Path(parent['public_root'])/'ALL_SOURCE_SELECTIONS_SEALED.json'),
                historical_binding_sha256=data.sha(old_bindings_path), historical_R0_checkpoints=historical,
                historical_development_V0=historical_development,
                formal_training_units=84, maximum_successful_updates=336000,
                new_debug_optimizer_updates=0, target_used_for_lock=False)
    data.write(lock_path, lock)
    data.write(public/'INITIALIZATION_CERTIFICATION.json', dict(status='PASS', seeds=spec['seeds'],
               arms=['V1','V2','V3','V4','V5','V6'], registered_full_archives=18,
               matched_initial_state_by_seed={str(seed):entries['V1/'+str(seed)]['initial_state_sha256'] for seed in spec['seeds']},
               parameters_per_arm=127089, original_parameters=100525, adapter_parameters=26564,
               metadata=metadata_rows))
    return lock


def state(binding, phase, **kwargs):
    record = dict(phase=phase, updated_at_UTC=timestamp(), **kwargs)
    data.write(Path(binding['public_root'])/'STUDY_STATE.json', record)
    print('STUDY_PHASE', phase, flush=True)


def source_seal(binding, spec, lock_sha):
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    diagnostics = data.read(public/'P2_SOURCE_SEALED.json')
    assert diagnostics['status'] == 'DONE_WITH_EVIDENCE' and diagnostics['source_only'] is True
    assert diagnostics['expected'] == diagnostics['completed'] == 60 and diagnostics['failed'] == 0
    assert diagnostics['lock_sha256'] == lock_sha
    assert diagnostics['target_array_reads'] == diagnostics['optimizer_updates'] == 0
    operator_rows = []
    for unit in spec['fixed_confirmation_units']:
        path = public/'P2'/(unit['name']+'__OPERATORS.csv')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            operator_rows.extend(csv.DictReader(stream))
    assert operator_rows
    columns = list(dict.fromkeys(key for row in operator_rows for key in row))
    operator_path = public/'P2_MECHANISM.csv'
    with operator_path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(operator_rows)
    rows = []
    for unit in spec['development_units']+spec['fixed_confirmation_units']:
        receipt = data.read(public/'fits'/(unit['name']+'.json'))
        assert receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['lock_sha256'] == lock_sha
        assert receipt['successful_updates'] <= 4000
        selected = private/'fits'/unit['name']/'selected.pt'
        assert data.sha(selected) == receipt['selected_checkpoint_sha256']
        rows.append(dict(name=unit['name'], fit_receipt_sha256=data.sha(public/'fits'/(unit['name']+'.json')),
                         selected_checkpoint_sha256=receipt['selected_checkpoint_sha256']))
    assert len(rows) == 84
    registered = {row['name']:row for row in rows}
    for row in diagnostics['frozenunitidentities']:
        selected = registered[row['unit']['name']]
        assert selected['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256']
        assert selected['fit_receipt_sha256'] == row['fit_receipt_sha256']
    seal = dict(status='DONE_WITH_EVIDENCE', sealed_at_UTC=timestamp(), lock_sha256=lock_sha,
                new_source_selections=rows, P2_source_seal_sha256=data.sha(public/'P2_SOURCE_SEALED.json'),
                P2_aggregate_csv_sha256=data.sha(operator_path),
                target_labels_used_for_selection=False)
    data.write(public/'ALL_SOURCE_SELECTIONS_SEALED.json', seal)
    return seal


def run(binding_path, spec_path):
    binding, spec = data.read(binding_path), data.read(spec_path)
    public = Path(binding['public_root'])
    if (public/'FINAL_SUMMARY.json').exists():
        assert data.read(public/'FINAL_SUMMARY.json')['status'] == 'DONE'
        print('STUDY_ALREADY_COMPLETE', flush=True)
        return
    lock = register(binding_path, spec_path)
    lock_sha = data.sha(binding['execution_lock'])
    state(binding, 'SOURCE_TRAINING', planned_new_training=84)
    # Both primary arms remain scheduled regardless of development directions.
    units = spec['development_units']+spec['fixed_confirmation_units']
    pending = [unit for unit in units if not (public/'fits'/(unit['name']+'.json')).exists()]
    if pending:
        scheduler.queue(binding_path, spec_path, pending, maximum_workers=8)
    state(binding, 'SOURCE_DEVELOPMENT_EVALUATION', completed_new_training=84)
    for unit in spec['development_units']:
        receipt = public/'evaluations'/(unit['name']+'__inner.json')
        if not receipt.exists():
            runtime.evaluate(binding, spec_path, unit, 'inner', 'cuda')
    state(binding, 'SOURCE_MECHANISM_AND_DYNAMICS', completed_new_training=84)
    from . import mechanism
    diagnostics = mechanism.run(binding, spec, spec['fixed_confirmation_units'], device='cuda')
    assert diagnostics['status'] == 'DONE_WITH_EVIDENCE' and diagnostics['completed_models'] == 60
    from . import forward_replay
    forward_replay.run(binding, spec, units, device='cuda')
    source_seal(binding, spec, lock_sha)
    state(binding, 'ALL_SOURCE_SEALED', completed_new_training=84, target_evaluation_started=False)
    for unit in spec['fixed_confirmation_units']:
        receipt = public/'evaluations'/(unit['name']+'__test.json')
        if not receipt.exists():
            runtime.evaluate(binding, spec_path, unit, 'test', 'cuda')
    state(binding, 'FINAL_ANALYSIS', completed_new_training=84, new_target_evaluations=60)
    from . import analysis
    analysis.run(binding, spec)
    state(binding, 'STUDY_COMPLETE', completed_new_training=84,
          target_evaluation_completed_units=90, research_report_complete=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', required=True)
    parser.add_argument('--spec', required=True)
    args = parser.parse_args()
    run(args.binding, args.spec)
