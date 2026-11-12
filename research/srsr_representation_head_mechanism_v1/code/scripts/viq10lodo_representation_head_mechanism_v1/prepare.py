"""Authenticate fixed old sources, cache supervision and seal the new execution."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from . import common as c


SUPERVISION_FIELDS = ('target_encoded', 'score_mask', 'legacy_score_mask', 'ids', 'domains',
    'loss_mask', 'anchor_label_encoded', 'anchor_capacity_state', 'scaler_sha256', 'query_records')


def resolve_one(candidates, expected, *, label):
    for relative in dict.fromkeys(candidates):
        path = c.ROOT / relative
        if path.is_file() and (expected is None or c.sha(path) == expected):
            return relative, c.sha(path)
    raise FileNotFoundError('AUTHENTICATED_PREVIOUS_ARTIFACT_UNAVAILABLE_' + label)


def authenticate_sources():
    requests = c.read(c.PRIVATE / 'SOURCE_BINDING_REQUESTS.json')
    assert len(requests['units']) == 120
    rows = []
    for source in requests['units']:
        row = dict(source)
        reused_path = c.ROOT / '.cache' / row['old_stage'] / 'REUSE_BINDINGS.json'
        if reused_path.is_file():
            reused = c.read(reused_path).get(row['old_name'])
            if reused is not None:
                assert reused['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256']
                assert reused['source_archive_sha256'] == row['source_archive_sha256']
                row['selected_checkpoint_candidates'] = [reused['selected_path']] + row['selected_checkpoint_candidates']
                row['source_archive_candidates'] = [reused['source_archive']] + row['source_archive_candidates']
                row['source_fit_receipt_candidates'] = [reused['fit_receipt_path']] + row['source_fit_receipt_candidates']
                row['source_fit_receipt_sha256'] = reused['fit_receipt_sha256']
                row['legacy_reuse_binding_sha256'] = c.sha(reused_path)
        relative, digest = resolve_one(row['selected_checkpoint_candidates'], row['selected_checkpoint_sha256'], label=row['name'] + '_checkpoint')
        row.update(selected_checkpoint_path=relative, selected_checkpoint_sha256=digest)
        relative, digest = resolve_one(row['source_archive_candidates'], row['source_archive_sha256'], label=row['name'] + '_source_archive')
        row.update(source_archive_path=relative, source_archive_sha256=digest)
        relative, digest = resolve_one([row['previous_evaluation_receipt_path']],
            row['previous_evaluation_receipt_sha256'], label=row['name'] + '_previous_receipt')
        receipt = c.read(c.ROOT / relative)
        assert receipt.get('target_used_for_selection') is False
        assert receipt.get('selected_checkpoint_sha256', receipt.get('checkpoint_sha256')) == row['selected_checkpoint_sha256']
        fit_candidates = row['source_fit_receipt_candidates']
        try:
            relative, digest = resolve_one(fit_candidates, row.get('source_fit_receipt_sha256'), label=row['name'] + '_fit')
        except FileNotFoundError:
            relative, digest = row['previous_evaluation_receipt_path'], row['previous_evaluation_receipt_sha256']
            row['source_fit_identity_kind'] = 'previous_certified_source_selection_receipt'
        row.update(source_fit_receipt_path=relative, source_fit_receipt_sha256=digest)
        tolerance = row['restore_tolerance']
        row['restore_tolerance'] = dict(rtol=tolerance.get('rtol', tolerance.get('relative', 0.)),
                                        atol=tolerance.get('atol', tolerance.get('absolute_encoded', 1e-10)))
        rows.append(row)
    result = dict(status='ALL120_PREVIOUS_SOURCE_IDENTITIES_AUTHENTICATED', units=rows,
        target_arrays_decoded=0, old_target_labels_used_for_new_selection=False,
        request_sha256=c.sha(c.PRIVATE / 'SOURCE_BINDING_REQUESTS.json'))
    c.write(c.PRIVATE / 'SOURCE_BINDINGS.json', result)
    c.write(c.PUBLIC / 'PREVIOUS_SOURCE_AUTHENTICATION.json', dict(status=result['status'],
        identities=[{key:row[key] for key in ('encoder','fold','seed','name','selected_checkpoint_sha256',
            'source_archive_sha256','source_fit_receipt_sha256','restore_tolerance')} for row in rows],
        target_arrays_decoded=0))
    return result


def supervision(fold, role):
    if role == 'test':
        c.verify_source_seal()
    path = c.supervision_path(fold, role)
    if path.exists():
        proof = c.read(path.with_suffix('.json'))
        assert c.sha(path) == proof['archive_sha256']
        return proof
    original = c.base.load_data(fold, role, include_reference=False,
                               include_capacity_state=role == 'train', include_aux_life=False)
    pack = {key:original[key] for key in SUPERVISION_FIELDS}
    if role == 'train':
        pack['capacity_state'] = original['capacity_state']
    if 'original_target_mask' in original:
        pack['original_target_mask'] = original['original_target_mask']
    c.save_npz(path, **pack)
    saved = c.arrays(path)
    for key, value in pack.items():
        np.testing.assert_array_equal(saved[key], value)
    original_meta = c.base.PRIVATE / 'data/folds' / fold / (role + '.json')
    original_proof = c.read(original_meta)
    proof = dict(status='AUTHENTICATED_UNCHANGED_SUPERVISION_PROJECTION', fold=fold, role=role,
        cells=len(pack['ids']), archive_sha256=c.sha(path),
        original_role_receipt_sha256=c.sha(original_meta),
        original_source_archive_sha256=original_proof['archive']['sha256'],
        scaler_sha256=str(pack['scaler_sha256'].item()), numerical_fields_changed=False,
        raw_VIQ_or_future_support_passed_to_B_head=False,
        arrays_sha256={key:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for key,value in pack.items()})
    c.write(path.with_suffix('.json'), proof)
    return proof


def initializers():
    from .train import build
    from scripts.signal_only_4lodo_epo.model import parameter_hash
    records, payloads = {}, {}
    for seed in c.SEEDS:
        for arm in c.NEW_ARMS:
            unit = next(row for row in c.units() if row['arm'] == arm and row['seed'] == seed)
            model, metadata = build(unit)
            key = arm + '/' + str(seed)
            digest = parameter_hash(model)
            filename = str(seed) + '_' + digest + '.pt'
            path = c.PRIVATE / 'initializations' / filename
            if not path.exists():
                from .train import engine
                engine.atomic_torch_save(path, dict(model=model.state_dict(), initial_state_sha256=digest,
                    seed=seed, metadata=metadata, optimizer_updates=0))
            saved = torch.load(path, map_location='cpu', weights_only=False)
            assert parameter_hash(model) == digest
            for name,value in model.state_dict().items():
                assert torch.equal(value, saved['model'][name])
            metadata.update(filename=filename, archive_sha256=c.sha(path))
            records[key] = metadata
            payloads[filename] = metadata['archive_sha256']
    for seed in c.SEEDS:
        for head in c.HEADS:
            assert len({records[f'B-{enc}-{head}/{seed}']['initial_state_sha256'] for enc in c.ENCODERS}) == 1
    c.write(c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json', dict(status='ALL36_REGISTERED_INITIALIZATIONS_AUTHENTICATED',
        initializations=records, physical_archives=payloads, new_optimizer_updates=0,
        B_same_head_seed_across_encoder_provenances_identical=True))
    return records


def bootstrap():
    c.math_flags()
    sources = authenticate_sources()
    for fold in c.FOLDS:
        for role in ('train','val'):
            supervision(fold, role)
    initializers()
    print(json.dumps(dict(status='SOURCE_IDENTITIES_SUPERVISION_AND_INITIALIZERS_READY',
                          source_identities=len(sources['units']), supervision_packs=20, optimizer_updates=0)))


def freeze():
    c.math_flags()
    from . import train, collector, evaluate
    # Import the exact data/cache/model paths before collecting their transitive source identity.
    from scripts.viq10lodo import data
    for name in ('scripts.viq10lodo_sr_flow_query.model', 'scripts.viq10lodo_srsr_head_anchor_v1.model'):
        importlib.import_module(name)
    artifacts = {}
    for name in ('SOURCE_BINDINGS.json', 'SOURCE_BINDING_REQUESTS.json'):
        path = c.PRIVATE / name
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for path in (c.SPEC, c.PUBLIC/'PREVIOUS_SOURCE_AUTHENTICATION.json',
                 c.PUBLIC/'PREVIOUS_INITIALIZER_AUTHENTICATION.json', c.PUBLIC/'INITIALIZER_AUTHENTICATION.json'):
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    initial = c.read(c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json')
    for path in c.REPORT.iterdir():
        if path.is_file() and path.name!='EXPERIMENT_LOCK.json' and path.suffix in ('.json','.md'):
            artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for name,digest in initial['physical_archives'].items():
        artifacts[(c.PRIVATE/'initializations'/name).relative_to(c.ROOT).as_posix()] = digest
    for fold in c.FOLDS:
        for role in ('train','val'):
            path=c.supervision_path(fold,role)
            for item in (path,path.with_suffix('.json')):
                artifacts[item.relative_to(c.ROOT).as_posix()] = c.sha(item)
    for unit in c.encoder_units():
        for role in ('train','val'):
            path,receipt = c.cache_paths(unit['encoder'],unit['fold'],unit['seed'],role)
            assert c.read(receipt)['status'] == 'COMPLETE_FROZEN_REPRESENTATION_CACHE'
            for item in (path,receipt):
                artifacts[item.relative_to(c.ROOT).as_posix()] = c.sha(item)
    old_lock = c.read(c.ROOT/'report/viq_only_10lodo_srsr_head_anchor_v1/EXPERIMENT_LOCK.json')
    artifacts.update(old_lock['artifact_sha256'])
    sources = dict(old_lock['code_sha256'])
    for module in tuple(sys.modules.values()):
        filename = getattr(module,'__file__',None)
        if not filename:
            continue
        path=Path(filename).resolve()
        if path.suffix=='.py' and path.is_relative_to(c.ROOT) and path.relative_to(c.ROOT).parts[0] in ('scripts','src'):
            sources[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for folder in (Path(__file__).parent, c.ROOT/'analysis'/c.STAGE):
        for path in folder.glob('*.py'):
            sources[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    lock = dict(status='FROZEN_BEFORE_FIRST_NEW_NEURAL_UPDATE', units=c.units(), new_fits=360,
        analytic_probe_fits=900, reused_future_evaluation_units=120, forecast_main_units=480,
        code_sha256=sources, artifact_sha256=artifacts, initializations=initial['initializations'],
        target_scored=False,target_used_for_selection=False,
        source_cache_roles=['train','val'],new_optimizer_updates=0,
        environment=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda))
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():
        assert c.read(path)==lock, 'FROZEN_EXECUTION_LOCK_CANNOT_BE_REPLACED'
    else:
        c.write(path,lock)
    c.verify_lock()
    print(json.dumps(dict(status=lock['status'],lock_sha256=c.sha(path),locked_code=len(sources),artifacts=len(artifacts))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('bootstrap','freeze'))
    args=parser.parse_args()
    bootstrap() if args.phase=='bootstrap' else freeze()
