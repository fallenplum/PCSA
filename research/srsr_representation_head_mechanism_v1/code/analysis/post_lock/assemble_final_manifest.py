"""Byte-authenticated private assembly after the registered source boundary.

This helper does not import a model, deserialize checkpoints, decode an NPZ,
fit a predictor, score a candidate, or change the frozen scientific code.
Use c-source immediately after source caches exist. All target paths are only
inspected after the complete new source and analytic-probe seal passes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path


STAGE = 'viq_only_10lodo_representation_head_mechanism_v1'
PACKAGE = 'viq10lodo_representation_head_mechanism_v1'
LOCK_SHA256 = 'f98f53ab61210a676f8efb401c5d911cb1924712f8d2659675511645bad1150e'
BASE_MANIFEST_SHA256 = '06c61fde2c6693790089fdb000759f7775178eb0a7ed1ecbc97716b29a92f8e2'
DOMAINS = ('CALCE', 'HUST', 'ISU_ILCC', 'MATR', 'MICH', 'RWTH', 'SNL', 'Stanford_2', 'Tongji', 'UL_PUR')
SEEDS = (31415, 2024, 1234)
ENCODERS = ('FLOW', 'DIRECT', 'QUERY')
B_MODELS = tuple('B-' + enc + '-' + head for enc in ENCODERS for head in ENCODERS)
NEW_MODELS = B_MODELS + ('D-RAW-LINEAR', 'D-NORM-LINEAR', 'D-FULL-MLP')
REUSE_ALIASES = {'E2E-FLOW': 'SR111-FLOW', 'E2E-DIRECT': 'SR111-DIRECT',
                 'E2E-QUERY': 'SR111-QUERY', 'D-FULL-LINEAR': 'RLinear-VIQ'}
MODEL_ORDER = tuple('E2E-' + enc for enc in ENCODERS) + B_MODELS + (
    'D-FULL-LINEAR', 'D-RAW-LINEAR', 'D-NORM-LINEAR', 'D-FULL-MLP')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_immutable(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(read(path) == value, 'EXISTING_ASSEMBLY_IDENTITY_CHANGED/' + path.name)
        return
    temporary = path.with_name(path.name + '.incoming')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class Assembly:
    def __init__(self, root, expected_lock=LOCK_SHA256, path_map=None):
        self.root = Path(root).resolve()
        self.private = self.root / '.cache' / STAGE
        self.public = self.root / 'results' / STAGE
        self.lock_path = self.root / 'report' / STAGE / 'EXPERIMENT_LOCK.json'
        self.expected_lock = expected_lock
        self.path_map = path_map or {}
        self.hashes = {}
        self.spec = None
        self.lock = None
        self.seal = None
        self.source_fits = {}

    def mapped_path(self, path, base=None):
        value = str(path).replace('\\', '/')
        for prefix, replacement in sorted(self.path_map.items(), key=lambda row: len(row[0]), reverse=True):
            prefix = prefix.replace('\\', '/').rstrip('/')
            if value.lower() == prefix.lower() or value.lower().startswith(prefix.lower() + '/'):
                value = str(replacement).rstrip('/\\') + value[len(prefix):]
                break
        parsed = Path(value)
        return (parsed if parsed.is_absolute() else Path(base or self.root) / parsed).resolve()

    def binding(self, path, expected=None, base=None):
        path = self.mapped_path(path, base)
        if path not in self.hashes:
            self.hashes[path] = sha(path)
        actual = self.hashes[path]
        require(expected is None or actual == expected, 'ARTIFACT_SHA_CHANGED/' + str(path))
        return dict(path=str(path), sha256=actual)

    def authenticate_binding(self, value, base=None):
        require(isinstance(value, dict) and {'path', 'sha256'} <= value.keys(), 'BOUND_ARTIFACT_REQUIRED')
        return dict(value, **self.binding(value['path'], value['sha256'], base))

    def artifact_map(self, artifacts):
        require(isinstance(artifacts, dict) and bool(artifacts), 'NONEMPTY_ARTIFACT_IDENTITY_MAP_REQUIRED')
        for relative, expected in artifacts.items():
            self.binding(relative, expected)

    def execution_gate(self):
        lock_entry = self.binding(self.lock_path, self.expected_lock)
        self.lock = read(lock_entry['path'])
        spec_path = self.root / 'configs' / STAGE / 'SPEC.json'
        self.spec = read(spec_path)
        require(self.spec['stage'] == STAGE and tuple(self.spec['folds']) == DOMAINS
                and tuple(self.spec['seeds']) == SEEDS, 'REGISTERED_STUDY_COORDINATES_CHANGED')
        units = self.spec['new_units']
        expected = {(arm, fold, seed) for arm in NEW_MODELS for fold in DOMAINS for seed in SEEDS}
        require(len(units) == len({unit['name'] for unit in units}) == 360
                and {(unit['arm'], unit['fold'], unit['seed']) for unit in units} == expected,
                'EXACT360_REGISTERED_NEW_UNIT_MATRIX_REQUIRED')
        contexts = self.spec['encoder_units']
        require(len(contexts) == len({unit['name'] for unit in contexts}) == 90
                and {(unit['encoder'], unit['fold'], unit['seed']) for unit in contexts}
                == {(enc, fold, seed) for enc in ENCODERS for fold in DOMAINS for seed in SEEDS},
                'EXACT90_FROZEN_ENCODER_CONTEXTS_REQUIRED')
        require(self.lock['status'] == 'FROZEN_BEFORE_FIRST_NEW_NEURAL_UPDATE'
                and self.lock['units'] == units and self.lock['new_fits'] == 360
                and self.lock['analytic_probe_fits'] == 900
                and self.lock['reused_future_evaluation_units'] == 120
                and self.lock['forecast_main_units'] == 480
                and self.lock['target_used_for_selection'] is False
                and self.lock['target_scored'] is False, 'FROZEN_EXECUTION_LOCK_CHANGED')
        self.artifact_map(self.lock['code_sha256'])
        self.artifact_map(self.lock['artifact_sha256'])
        return lock_entry

    def source_gate(self):
        lock_entry = self.execution_gate()
        seal_entry = self.binding(self.public / 'SOURCE_SELECTIONS_SEALED.json')
        seal = read(seal_entry['path'])
        names = {unit['name'] for unit in self.spec['new_units']}
        require(seal['status'] == 'ALL360_SOURCE_FITS_AND_A_PROBES_SEALED'
                and seal['lock_sha256'] == lock_entry['sha256']
                and seal['analytic_probe_fits'] == 900 and seal['analytic_probe_contexts'] == 90
                and seal['new_source_fits'] == 360
                and set(seal['fit_receipt_sha256']) == set(seal['source_replay_sha256']) == names
                and seal['target_used_for_selection'] is False and seal['target_scored'] is False
                and seal['new_optimizer_updates'] == 0, 'COMPLETE_SOURCE_ONLY_SEAL_REQUIRED')
        probe_entry = self.binding(self.public / 'A_SOURCE_PROBES_COMPLETE.json', seal['a_source_probes_sha256'])
        probes = read(probe_entry['path'])
        contexts = {unit['name']: unit for unit in self.spec['encoder_units']}
        require(probes['status'] == 'ALL900_SOURCE_ANCHOR_PROBES_COMPLETE'
                and probes['contexts'] == 90 and probes['probe_fits_completed'] == 900
                and probes['lock_sha256'] == lock_entry['sha256']
                and probes['target_used_for_selection'] is False
                and probes['source_validation_used_for_hyperparameter_selection'] is False
                and probes['new_optimizer_updates'] == 0 and probes['target_scored'] is False
                and set(probes['context_receipt_sha256']) == set(contexts), 'ALL900_FIXED_SOURCE_PROBES_REQUIRED')
        self.artifact_map(probes['artifact_sha256'])
        for name, unit in contexts.items():
            entry = self.binding(self.public / 'anchor_probe_receipts' / (name + '.json'),
                                 probes['context_receipt_sha256'][name])
            context = read(entry['path'])
            require(context['status'] == 'COMPLETE_SOURCE_ANCHOR_PROBE_CONTEXT' and context['unit'] == unit
                    and context['probe_fits_completed'] == len(context['fits']) == 10
                    and {fit['fit_name'] for fit in context['fits']}
                    == {'ALL'} | {'LEAVE_' + domain for domain in DOMAINS if domain != unit['fold']}
                    and context['target_used_for_selection'] is False
                    and context['target_arrays_decoded'] == 0, 'SOURCE_PROBE_CONTEXT_CHANGED/' + name)
            require(all(probes['artifact_sha256'].get(path) == digest
                        for path, digest in context['artifact_sha256'].items()),
                    'SOURCE_PROBE_ARTIFACT_NOT_BOUND_TO_ALL900_SEAL/' + name)
        evaluator_sha = self.binding(self.root / 'scripts' / PACKAGE / 'evaluate.py')['sha256']
        for unit in self.spec['new_units']:
            name = unit['name']
            fit_entry = self.binding(self.public / 'fits' / (name + '.json'), seal['fit_receipt_sha256'][name])
            replay_entry = self.binding(self.public / 'source_replay_receipts' / (name + '.json'), seal['source_replay_sha256'][name])
            fit, replay = read(fit_entry['path']), read(replay_entry['path'])
            require(fit['status'] == 'COMPLETE' and replay['status'] == 'COMPLETE_SOURCE_ONLY'
                    and fit['unit'] == replay['unit'] == unit
                    and fit['lock_sha256'] == replay['lock_sha256'] == lock_entry['sha256']
                    and replay['fit_receipt_sha256'] == fit_entry['sha256']
                    and replay['evaluator_sha256'] == evaluator_sha
                    and 0 < fit['selected_update'] <= fit['successful_updates'] <= 4000
                    and fit['selected_update'] == replay['selected_update']
                    and replay['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
                    and replay['validation_candidates_replayed'] == fit['validation_count']
                    and replay['independent_checks'] > 0 and replay['target_scored'] is False
                    and replay['target_used_for_selection'] is False and replay['new_optimizer_updates'] == 0,
                    'COMPLETE_SOURCE_FIT_AND_REPLAY_REQUIRED/' + name)
            checkpoint = self.binding(self.private / 'fits' / name / 'selected.pt', fit['selected_checkpoint_sha256'])
            source_archive = self.binding(self.private / 'evaluations' / name / 'source.npz', replay['outputs']['source']['archive_sha256'])
            self.source_fits[name] = dict(unit=unit, fit=fit, replay=replay, fit_entry=fit_entry,
                replay_entry=replay_entry, checkpoint=checkpoint, source_archive=source_archive)
        self.seal = seal
        self.seal_entry = seal_entry
        self.probe_entry = probe_entry
        self.lock_entry = lock_entry
        return seal_entry

    def normalize_old_paths(self, value, base):
        if isinstance(value, dict):
            result = {key: self.normalize_old_paths(item, base) for key, item in value.items()}
            if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
                result['path'] = str(self.mapped_path(value['path'], base))
            return result
        if isinstance(value, list):
            return [self.normalize_old_paths(item, base) for item in value]
        return deepcopy(value)

    def target_receipt(self, unit):
        archive = self.authenticate_binding(unit['archive'])
        receipt_entry = self.authenticate_binding(unit['receipt'])
        receipt = read(receipt_entry['path'])
        require(receipt['status'] in ('COMPLETE', 'TARGET_COMPLETE')
                and receipt['target_used_for_selection'] is False, 'SOURCE_SELECTED_TARGET_RECEIPT_REQUIRED')
        output = receipt
        if unit.get('receipt_output_path') is not None:
            require(isinstance(unit['receipt_output_path'], list) and bool(unit['receipt_output_path']),
                    'EXPLICIT_LEGACY_RECEIPT_OUTPUT_PATH_REQUIRED')
            for key in unit['receipt_output_path']:
                output = output[key]
        else:
            output = receipt.get('outputs', {}).get(unit.get('output_role', 'target'), receipt)
        require(output['archive_sha256'] == archive['sha256'], 'TARGET_RECEIPT_ARCHIVE_BINDING_CHANGED')
        identity = receipt.get('unit', {})
        require(not identity or (identity['fold'] == unit['fold'] and int(identity['seed']) == int(unit['seed'])),
                'TARGET_RECEIPT_COORDINATES_CHANGED')
        return receipt, archive, receipt_entry

    def assemble_future(self, base_manifest, expected_base=BASE_MANIFEST_SHA256):
        self.source_gate()  # No target archive listing, reading, or hashing precedes this gate.
        base_entry = self.binding(base_manifest, expected_base)
        old = read(base_entry['path'])
        require(tuple(old['domains']) == DOMAINS and tuple(old['seeds']) == SEEDS
                and old['final_candidate_pool_sealed'] is True and not old['pending_artifacts'],
                'SEALED_ORIGINAL270_COORDINATES_REQUIRED')
        old_models = {model['name']: model for model in old['models']}
        grouped = {model: [] for model in MODEL_ORDER}
        expected_coords = {(fold, seed) for fold in DOMAINS for seed in SEEDS}
        for model, alias in REUSE_ALIASES.items():
            original = old_models[alias]
            require(original['status'] == 'CERTIFIED_COMPLETE' and len(original['units']) == 30
                    and {(row['fold'], int(row['seed'])) for row in original['units']} == expected_coords,
                    'COMPLETE_REUSED_THIRTY_UNIT_GROUP_REQUIRED/' + alias)
            for original_unit in original['units']:
                unit = self.normalize_old_paths(original_unit, Path(base_entry['path']).parent)
                require(unit.get('output_role', 'target') == 'target', 'REUSED_TARGET_ROLE_CHANGED')
                self.target_receipt(unit)
                for field in ('source_selection_seal', 'fit_receipt', 'source_selection_certificate'):
                    if field in unit:
                        self.authenticate_binding(unit[field])
                grouped[model].append(unit)
        target_receipts = {}
        for name, record in self.source_fits.items():
            registered, fit, replay = record['unit'], record['fit'], record['replay']
            receipt_entry = self.binding(self.public / 'evaluation_receipts' / (name + '.json'))
            receipt = read(receipt_entry['path'])
            archive = self.binding(self.private / 'evaluations' / name / 'target.npz', receipt['outputs']['target']['archive_sha256'])
            unit = dict(fold=registered['fold'], seed=registered['seed'], archive=archive,
                receipt=receipt_entry, output_role='target', receipt_risk_schema='direct_native_metrics_v1',
                source_selection_seal=self.seal_entry, fit_receipt=record['fit_entry'],
                source_replay_receipt=record['replay_entry'], source_archive=record['source_archive'],
                source_selected_checkpoint=record['checkpoint'], source_name=name,
                selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], lock_sha256=self.lock_entry['sha256'])
            self.target_receipt(unit)
            require(receipt['unit'] == registered and receipt['lock_sha256'] == self.lock_entry['sha256']
                    and receipt['source_selection_seal_sha256'] == self.seal_entry['sha256']
                    and receipt['source_replay_receipt_sha256'] == record['replay_entry']['sha256']
                    and receipt['a_source_probes_sha256'] == self.probe_entry['sha256']
                    and receipt['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
                    and receipt['selected_update'] == fit['selected_update']
                    and receipt['selected_model_state_sha256'] == replay['selected_model_state_sha256']
                    and receipt['new_optimizer_updates'] == 0, 'NEW_TARGET_SOURCE_BINDING_CHANGED/' + name)
            target_receipts[name] = receipt_entry['sha256']
            grouped[registered['arm']].append(unit)
        models = []
        for name in MODEL_ORDER:
            units = grouped[name]
            require(len(units) == 30 and {(row['fold'], int(row['seed'])) for row in units} == expected_coords,
                    'EXACT480_EVALUATION_MATRIX_REQUIRED/' + name)
            units.sort(key=lambda row: (DOMAINS.index(row['fold']), SEEDS.index(row['seed'])))
            models.append(dict(name=name, status='CERTIFIED_COMPLETE', units=units))
        matrix = dict(status='COMPLETE', new_fits=360, reused_units=120, primary_evaluation_units=480,
            source_replays=360, target_evaluations=360, source_selection_seal_sha256=self.seal_entry['sha256'],
            target_receipt_sha256=target_receipts, target_used_for_selection=False,
            target_arrays_decoded=0, new_optimizer_updates=0, assembler_sha256=sha(__file__))
        matrix_path = self.public / 'MATRIX_COMPLETE.json'
        write_immutable(matrix_path, matrix)
        base = Path(base_entry['path']).parent
        return dict(schema_version=1, domains=list(DOMAINS), seeds=list(SEEDS),
            cohort_manifest=self.authenticate_binding(old['cohort_manifest'], base),
            source_query_support=self.authenticate_binding(old['source_query_support'], base),
            source_selection_seal=self.seal_entry, matrix_complete=self.binding(matrix_path),
            final_candidate_pool_sealed=True, pending_artifacts=[], models=models,
            assembly=dict(base_manifest=base_entry, lock=self.lock_entry, source_probe_seal=self.probe_entry,
                source_gate_precedes_target_listing=True, reused_units=120, new_units=360,
                main_units=480, target_arrays_decoded=0, checkpoint_tensors_deserialized=0,
                new_optimizer_updates=0, assembler_sha256=sha(__file__)))

    def assemble_c(self, role):
        require(role in ('source', 'target'), 'SOURCE_OR_TARGET_C_ROLE_REQUIRED')
        if role == 'target':
            self.source_gate()
        else:
            self.lock_entry = self.execution_gate()
        bindings_path = self.private / 'SOURCE_BINDINGS.json'
        bound = read(bindings_path)['units']
        selected = {(row['encoder'], row['fold'], int(row['seed'])): row for row in bound}
        rows = []
        for unit in self.spec['encoder_units']:
            if unit['encoder'] != 'FLOW':
                continue
            name = unit['name']
            cache_path = self.private / 'flow_diagnostics' / name / (role + '.npz')
            prediction_path = self.private / 'references' / name / (role + '.npz')
            cache_receipt_entry = self.binding(cache_path.with_suffix('.json'))
            prediction_receipt_entry = self.binding(prediction_path.with_suffix('.json'))
            cache_receipt, prediction_receipt = read(cache_receipt_entry['path']), read(prediction_receipt_entry['path'])
            identity = selected[('FLOW', unit['fold'], unit['seed'])]
            checkpoint = identity['selected_checkpoint_sha256']
            require(cache_receipt['status'] == 'COMPLETE_LABEL_FREE_FLOW_STATE_CACHE'
                    and cache_receipt['role'] == ('val' if role == 'source' else 'test')
                    and cache_receipt['labels_or_future_support_in_cache'] is False
                    and cache_receipt['optimizer_updates'] == 0
                    and prediction_receipt['status'] == 'COMPLETE_FROZEN_SELECTED_REFERENCE'
                    and prediction_receipt['encoder'] == 'FLOW'
                    and prediction_receipt['fold'] == unit['fold'] and prediction_receipt['seed'] == unit['seed']
                    and prediction_receipt['role'] == cache_receipt['role']
                    and prediction_receipt['optimizer_updates'] == 0
                    and cache_receipt['selected_checkpoint_sha256']
                    == prediction_receipt['selected_checkpoint_sha256'] == checkpoint
                    and cache_receipt['selected_model_state_sha256'] == prediction_receipt['selected_model_state_sha256']
                    and cache_receipt['reference_prediction_sha256'] == prediction_receipt['archive_sha256'],
                    'FROZEN_FLOW_SOURCE_OR_TARGET_CACHE_BINDING_CHANGED/' + name)
            if role == 'target':
                require(prediction_receipt['source_selection_seal_sha256'] == self.seal_entry['sha256'],
                        'TARGET_C_SOURCE_BOUNDARY_CHANGED/' + name)
            rows.append(dict(model='SR111-FLOW', fold=unit['fold'], seed=unit['seed'], role=role,
                selected_checkpoint_sha256=checkpoint,
                cache=self.binding(cache_path, cache_receipt['archive_sha256']),
                prediction=self.binding(prediction_path, prediction_receipt['archive_sha256']),
                cache_receipt=cache_receipt_entry, prediction_receipt=prediction_receipt_entry))
        require(len(rows) == 30, 'EXACT30_FLOW_DIAGNOSTIC_UNITS_REQUIRED')
        result = dict(schema_version=1, role=role, units=rows, lock=self.lock_entry,
            target_arrays_decoded=0, new_optimizer_updates=0, assembler_sha256=sha(__file__))
        if role == 'target':
            result['source_selection_seal'] = self.seal_entry
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('future', 'c-source', 'c-target'))
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--expected-lock-sha256', default=LOCK_SHA256)
    parser.add_argument('--base-manifest', type=Path)
    parser.add_argument('--expected-base-sha256', default=BASE_MANIFEST_SHA256)
    parser.add_argument('--path-map', type=Path, help='Private JSON old-prefix to authenticated-copy prefix mapping.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assembler = Assembly(args.root, args.expected_lock_sha256, read(args.path_map) if args.path_map else None)
    if args.phase == 'future':
        require(args.base_manifest is not None, 'PREVIOUS270_MANIFEST_REQUIRED')
        result = assembler.assemble_future(args.base_manifest, args.expected_base_sha256)
    else:
        result = assembler.assemble_c(args.phase.removeprefix('c-'))
    write_immutable(args.output, result)
    print(json.dumps(dict(status='COMPLETE_PRIVATE_' + args.phase.upper().replace('-', '_') + '_MANIFEST',
        manifest_sha256=sha(args.output), target_arrays_decoded=0, new_optimizer_updates=0), allow_nan=False))


if __name__ == '__main__':
    main()
