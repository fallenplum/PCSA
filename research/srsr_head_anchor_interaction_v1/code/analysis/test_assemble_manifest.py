"""Synthetic 270-unit metadata checks without study arrays or E-drive writes."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import py_compile
import shutil
import tempfile


HERE = Path(__file__).resolve().parent
COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30, RWTH=48,
              SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)


def module(name):
    spec = importlib.util.spec_from_file_location(name + '_synthetic', HERE / (name + '.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def binary(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return dict(path=str(path), sha256=hashlib.sha256(value).hexdigest())


def fixture(root, a):
    project = root / 'new_project'
    public, private = project / 'results' / a.STAGE, project / '.cache' / a.STAGE
    cohort_path, support_path = root / 'cohort.json', root / 'source_query_support.json'
    write(cohort_path, dict(cells={
        f'{fold}_synthetic_{index:03}': dict(domain=fold)
        for fold, count in COUNTS.items() for index in range(count)}))
    write(support_path, dict(source_only=True, folds=[dict(fold=fold) for fold in a.DOMAINS]))
    supports = {}
    for fold in a.DOMAINS:
        folder = project / '.cache/viq_only_10lodo_v1/data/folds' / fold
        for name in ('roles.json', 'scaler.json', 'reference_scaler.json', 'train.json', 'val.json'):
            write(folder / name, dict(fold=fold, source_only=True, filename=name))
        supports[fold] = a.entry(folder / 'scaler.json')['sha256']
    old_models, bindings, identities = [], [], []
    for alias, name in a.FLOW_ALIASES.items():
        folder = root / 'old_flow' / alias
        certificate = folder / 'SOURCE_CERTIFICATE.json'
        write(certificate, dict(status='COMPLETE_SOURCE_ONLY', scope='synthetic'))
        certificate_entry = a.entry(certificate)
        units = []
        for fold in a.DOMAINS:
            for seed in a.SEEDS:
                key = f'{alias}_{fold}_{seed}'
                selected_sha = hashlib.sha256((key + '_selected').encode()).hexdigest()
                archive = binary(folder / key / 'target.npz', (key + '_opaque_not_npz').encode())
                receipt_path = folder / key / 'target_receipt.json'
                write(receipt_path, dict(status='COMPLETE', target_used_for_selection=False,
                    unit=dict(name=key, fold=fold, seed=seed),
                    selected_checkpoint_sha256=selected_sha, lock_sha256=alias + '_old_lock',
                    outputs=dict(target=dict(archive_sha256=archive['sha256']))))
                unit = dict(fold=fold, seed=seed, archive=archive, receipt=a.entry(receipt_path),
                            output_role='target', source_selection_certificate=certificate_entry)
                units.append(unit)
                bindings.append(dict(unit, arm=alias, name=key))
                identities.append(dict(name=key, arm=alias, fold=fold, seed=seed,
                    selected_checkpoint_sha256=selected_sha, lock_sha256=alias + '_old_lock',
                    source_selection_certificate_sha256=certificate_entry['sha256'],
                    status='CERTIFIED_PREVIOUS_SOURCE_SELECTION'))
        old_models.append(dict(name=name, status='CERTIFIED_COMPLETE', units=units))
    base = dict(schema_version=1, domains=list(a.DOMAINS), seeds=list(a.SEEDS),
                cohort_manifest=a.entry(cohort_path), source_query_support=a.entry(support_path),
                models=old_models)
    base_path = root / 'old390_manifest.json'
    write(base_path, base)
    for arm in ('SR111-QUERY', 'SR000-QUERY'):
        folder = root / 'old_query' / arm
        matrix = [(fold, seed) for fold in a.DOMAINS for seed in a.SEEDS]
        if arm == 'SR000-QUERY':
            matrix = [(fold, 2024) for fold in a.OLD_QUERY_FOLDS]
        rows, fit_map = [], {}
        for fold, seed in matrix:
            name = f'{fold}_PM16_QUERY_seed{seed}' if arm == 'SR000-QUERY' else f'{arm}__{fold}__seed{seed}'
            private_old = folder / 'fits_private' / name
            selected = binary(private_old / 'selected.pt', (name + '_selected').encode())
            source = binary(private_old / 'source.npz', (name + '_source').encode())
            target = binary(private_old / 'target_linux.npz', (name + '_opaque_not_npz').encode())
            fit_path = folder / 'results/fits' / (name + '.json')
            write(fit_path, dict(status='COMPLETE', unit=dict(name=name, fold=fold, seed=seed),
                                lock_sha256=arm + '_old_lock', scaler_sha256=supports[fold],
                                selected_checkpoint_sha256=selected['sha256']))
            fit_entry = a.entry(fit_path)
            fit_map[name] = fit_entry['sha256']
            rows.append(dict(arm=arm, fold=fold, seed=seed, unit_name=name,
                             selected_path=selected['path'], selected_checkpoint_sha256=selected['sha256'],
                             fit_receipt_path=fit_entry['path'], fit_receipt_sha256=fit_entry['sha256'],
                             source_archive=source['path'], source_archive_sha256=source['sha256'],
                             target_archive=target['path'], target_archive_sha256=target['sha256'],
                             scaler_sha256=supports[fold], original_lock_sha256=arm + '_old_lock'))
        old_seal = folder / 'results/SOURCE_SELECTIONS_SEALED.json'
        write(old_seal, dict(lock_sha256=arm + '_old_lock', fit_receipt_sha256=fit_map))
        old_seal_sha = a.entry(old_seal)['sha256']
        replay_map = {}
        if arm == 'SR000-QUERY':
            for row in rows:
                replay_path = folder / 'results/source_replay_receipts' / (row['unit_name'] + '.json')
                write(replay_path, dict(status='COMPLETE', target_arrays_read=0,
                    selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
                    source_archive_sha256=row['source_archive_sha256'],
                    main_source_choice_fixed_without_target=True))
                row['source_replay_receipt_path'] = str(replay_path)
                row['source_replay_receipt_sha256'] = a.sha(replay_path)
                replay_map[row['unit_name']] = a.sha(replay_path)
            replay_seal = folder / 'results/SOURCE_REPLAYS_SEALED.json'
            write(replay_seal, dict(source_selection_seal_sha256=old_seal_sha,
                                   source_replay_receipt_sha256=replay_map))
        for row in rows:
            name = row['unit_name']
            receipt_path = folder / 'results/evaluation_receipts' / (name + '.json')
            receipt = dict(status='COMPLETE', target_used_for_selection=False,
                unit=dict(name=name, fold=row['fold'], seed=row['seed']),
                lock_sha256=row['original_lock_sha256'],
                source_selection_seal_sha256=old_seal_sha,
                selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
                outputs=dict(target=dict(archive_sha256=row['target_archive_sha256'])))
            if arm == 'SR000-QUERY':
                receipt['outputs']['target']['archive_sha256'] = 'incorrect_unselected_original_output'
                receipt['linux_replay'] = dict(heldout=dict(archive_sha256=row['target_archive_sha256']))
                receipt.update(main_source_choice_fixed_without_target=True,
                    source_replay_receipt_sha256=row['source_replay_receipt_sha256'],
                    source_replay_seal_sha256=a.sha(replay_seal))
                row.update(evaluation_receipt_path=str(receipt_path),
                           source_selection_seal_path=str(old_seal), source_selection_seal_sha256=old_seal_sha,
                           source_replay_seal_path=str(replay_seal), source_replay_seal_sha256=a.sha(replay_seal))
            write(receipt_path, receipt)
            if arm == 'SR000-QUERY':
                row['evaluation_receipt_sha256'] = a.sha(receipt_path)
                # Exercise relocated paths with unchanged digest identities.
                portable = root / 'portable_legacy' / name
                path_keys = ('selected_path', 'fit_receipt_path', 'source_archive', 'target_archive',
                             'evaluation_receipt_path', 'source_selection_seal_path',
                             'source_replay_receipt_path', 'source_replay_seal_path')
                for index, key in enumerate(path_keys):
                    original = Path(row[key])
                    destination = portable / str(index) / original.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original, destination)
                    row[key] = str(destination)
            bindings.append(row)
            identities.append(dict(name=name, arm=arm, fold=row['fold'], seed=row['seed'],
                lock_sha256=row['original_lock_sha256'],
                selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
                fit_receipt_sha256=row['fit_receipt_sha256'],
                source_archive_sha256=row['source_archive_sha256'],
                status='CERTIFIED_PREVIOUS_SOURCE_SELECTION'))
    binding_path = root / 'portable_bindings.json'
    write(binding_path, dict(status='PASS', original_bindings_sha256='frozen_original_binding_digest', units=bindings))
    authentication_path = public / 'REUSE_SOURCE_AUTHENTICATION.json'
    write(authentication_path, dict(status='PASS', reused_count=94, source_only_authentication=True,
        current_baseline_manifest_sha256=a.sha(base_path), query_binding_sha256='original_query_binding_digest',
        identities=identities))
    units = [dict(name=f'{arm}__{fold}__seed{seed}', arm=arm, fold=fold, seed=seed, action='new_train')
             for arm in a.NEW_ARMS for fold in a.DOMAINS for seed in a.SEEDS
             if (arm, fold, seed) not in {('SR000-QUERY', f, 2024) for f in a.OLD_QUERY_FOLDS}]
    spec_path = project / 'configs' / a.STAGE / 'SPEC.json'
    write(spec_path, dict(folds=list(a.DOMAINS), seeds=list(a.SEEDS), cohort_batteries=576,
                         new_fits=176, total_reused_units=94, total_primary_evaluation_units=270, new_units=units))
    code_path = project / 'scripts/synthetic_frozen.py'
    binary(code_path, b'# synthetic immutable training code\n')
    artifacts = {path.relative_to(project).as_posix(): a.sha(path)
                 for path in (spec_path, authentication_path)}
    for fold in a.DOMAINS:
        folder = project / '.cache/viq_only_10lodo_v1/data/folds' / fold
        artifacts.update({p.relative_to(project).as_posix(): a.sha(p) for p in folder.iterdir()})
    configurations = {arm: dict(max_successful_updates=4000) for arm in a.NEW_ARMS}
    initializations = {arm + '/' + str(seed): dict(initial_state_sha256=hashlib.sha256((arm + str(seed)).encode()).hexdigest())
                       for arm in a.NEW_ARMS for seed in a.SEEDS}
    lock_path = project / 'report' / a.STAGE / 'EXPERIMENT_LOCK.json'
    write(lock_path, dict(status='IMMUTABLE_SOURCE_TRAIN_LOCK', units=units, new_fits=176,
        reused_units=94, primary_evaluation_units=270, source_only_selection=True,
        code_sha256={code_path.relative_to(project).as_posix(): a.sha(code_path)},
        artifact_sha256=artifacts, configurations=configurations, initializations=initializations))
    lock_sha, fit_map, replay_map = a.sha(lock_path), {}, {}
    for unit in units:
        name, arm = unit['name'], unit['arm']
        folder = private / 'fits' / name
        selected = binary(folder / 'selected.pt', (name + '_selected').encode())
        last = binary(folder / 'last.pt', (name + '_last').encode())
        validation = binary(folder / 'source_validation.npz', (name + '_validation_not_npz').encode())
        history = binary(folder / 'history.json', b'[]')
        fit_path = public / 'fits' / (name + '.json')
        write(fit_path, dict(status='COMPLETE', unit=unit, lock_sha256=lock_sha,
            configuration=configurations[arm], build=initializations[arm + '/' + str(unit['seed'])],
            selected_update=100, successful_updates=2500, cap_reached=False, patience_reached=True,
            validation_count=25, scaler_sha256=supports[unit['fold']],
            selected_checkpoint_sha256=selected['sha256'], resume_checkpoint_sha256=last['sha256'],
            validation_archive_sha256=validation['sha256'], history_sha256=history['sha256']))
        fit_map[name] = a.sha(fit_path)
        source = binary(private / 'evaluations' / name / 'source.npz', (name + '_source_not_npz').encode())
        replay_path = public / 'source_replay_receipts' / (name + '.json')
        write(replay_path, dict(status='COMPLETE_SOURCE_ONLY', unit=unit, lock_sha256=lock_sha,
            fit_receipt_sha256=fit_map[name], selected_checkpoint_sha256=selected['sha256'], selected_update=100,
            validation_candidates_replayed=25, target_used_for_selection=False, target_scored=False,
            outputs=dict(source=dict(archive_sha256=source['sha256']))))
        replay_map[name] = a.sha(replay_path)
    seal_path = public / 'SOURCE_SELECTIONS_SEALED.json'
    write(seal_path, dict(status='ALL_176_SOURCE_SELECTIONS_AND_REPLAYS_SEALED', lock_sha256=lock_sha,
        reuse_source_authentication_sha256=a.sha(authentication_path), reused_count=94, main_evaluation_units=270,
        fit_receipt_sha256=fit_map, source_replay_sha256=replay_map))
    target_map = {}
    for unit in units:
        name = unit['name']
        target = binary(private / 'evaluations' / name / 'target.npz', (name + '_target_not_npz').encode())
        fit = a.read(public / 'fits' / (name + '.json'))
        path = public / 'evaluation_receipts' / (name + '.json')
        write(path, dict(status='COMPLETE', unit=unit, target_used_for_selection=False,
                        lock_sha256=lock_sha, source_selection_seal_sha256=a.sha(seal_path),
                        selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_update=100,
                        outputs=dict(target=dict(archive_sha256=target['sha256']))))
        target_map[name] = a.sha(path)
    matrix_path = public / 'MATRIX_COMPLETE.json'
    write(matrix_path, dict(status='COMPLETE', new_fits=176, source_replays=176, target_evaluations=176,
        reused_units=94, primary_evaluation_units=270, units=units,
        source_selection_seal_sha256=a.sha(seal_path), target_used_for_selection=False,
        target_receipt_sha256=target_map))
    return dict(project=project, public=public, private=private, units=units,
                bindings=binding_path, base=base_path, matrix=matrix_path)


def main():
    a, scorer = module('assemble_manifest'), module('score_interactions')
    checks = []
    with tempfile.TemporaryDirectory(dir=HERE) as temporary:
        root = Path(temporary).resolve()
        require = a.require
        require(root.is_relative_to(HERE.resolve()), 'SYNTHETIC_ROOT_OUTSIDE_WORKSPACE')
        f = fixture(root, a)
        held = f['matrix'].with_name('MATRIX_TEMPORARILY_HELD.json')
        f['matrix'].replace(held)
        try:
            a.assemble(f['project'], root / 'TARGET_LIST_MUST_NOT_OPEN.json', f['base'])
        except FileNotFoundError as error:
            require('MATRIX_COMPLETE.json' in str(error), 'TARGET_LIST_OPENED_BEFORE_SOURCE_GATE')
            checks.append('matrix_required_before_any_target_listing')
        else:
            raise AssertionError('INCOMPLETE_MATRIX_ACCEPTED')
        held.replace(f['matrix'])
        source = f['public'] / 'source_replay_receipts' / (f['units'][0]['name'] + '.json')
        original = source.read_bytes()
        source.write_bytes(b'{}')
        try:
            a.assemble(f['project'], root / 'TARGET_LIST_MUST_NOT_OPEN.json', f['base'])
        except ValueError as error:
            require('ARTIFACT_SHA_MISMATCH' in str(error), 'SOURCE_REPLAY_NOT_AUTHENTICATED_FIRST')
            checks.append('all176_source_replay_hashes_precede_target_listing')
        else:
            raise AssertionError('TAMPERED_SOURCE_ACCEPTED')
        source.write_bytes(original)
        value = a.assemble(f['project'], f['bindings'], f['base'])
        require(len(value['models']) == 9 and all(len(model['units']) == 30 for model in value['models']), 'WRONG_270_MATRIX')
        require(value['target_arrays_decoded'] is False, 'TARGET_DECODE_CLAIM_CHANGED')
        checks.append('nine_groups270_units_with176new94reused')
        checks.append('portable_legacy_paths_authenticated_by_unchanged_source_digests')
        require(not any((f['private'] / 'fits' / unit['name'] / 'steps').exists() for unit in f['units']), 'UNEXPECTED_MATERIALIZED_STEPS')
        checks.append('packed_step_ledgers_do_not_need_loose_directories')
        output = root / 'final_manifest.json'
        a.write_manifest(output, value)
        before = a.sha(output)
        a.write_manifest(output, a.assemble(f['project'], f['bindings'], f['base']))
        require(a.sha(output) == before, 'MANIFEST_REASSEMBLY_NOT_IDEMPOTENT')
        checks.append('manifest_output_and_reassembly_idempotent')
        old_np_load = scorer.np.load
        scorer.np.load = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('ARRAY_DECODING_NOT_ALLOWED'))
        try:
            _, units, _, receipt_count = scorer.verify_manifest(output)
        finally:
            scorer.np.load = old_np_load
        require(len(units) == receipt_count == 270, 'SCORER_SCHEMA_MISMATCH')
        checks.append('scorer_verify_manifest_schema270_without_array_decoding')
        legacy = [unit for model in value['models'] if model['name'] == 'SR000-QUERY'
                  for unit in model['units'] if unit.get('receipt_output_path')]
        require(len(legacy) == 4 and all(unit['receipt_output_path'] == ['linux_replay', 'heldout'] for unit in legacy),
                'FOUR_LEGACY_LINUX_HELDOUT_BINDINGS_MISSING')
        checks.append('four_legacy_nested_Linux_receipts_retained')
        selected = f['private'] / 'fits' / f['units'][0]['name'] / 'selected.pt'
        original = selected.read_bytes()
        selected.write_bytes(b'corrupted selected')
        try:
            a.assemble(f['project'], root / 'TARGET_LIST_MUST_NOT_OPEN.json', f['base'])
        except ValueError as error:
            require('ARTIFACT_SHA_MISMATCH' in str(error), 'SELECTED_HASH_NOT_CHECKED')
            checks.append('selected_checkpoint_tampering_rejected_before_targets')
        else:
            raise AssertionError('CORRUPTED_SELECTED_ACCEPTED')
        selected.write_bytes(original)
    py_compile.compile(str(HERE / 'assemble_manifest.py'), doraise=True)
    result = dict(status='PASS_SYNTHETIC_ONLY', checks=checks, count=len(checks),
                  actual_study_target_archives_opened=0, actual_study_arrays_decoded=0,
                  E_writes=0, optimizer_updates=0,
                  assembler_sha256=a.sha(HERE / 'assemble_manifest.py'),
                  scorer_sha256=a.sha(HERE / 'score_interactions.py'))
    write(HERE / 'ASSEMBLER_SYNTHETIC_ACCEPTANCE.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
