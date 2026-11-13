"""Four synthetic checks for completion gates and opaque private restoration."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('round_archive_tested', HERE / 'archive_completed_round.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
TESTED_HELPER_SHA = a.sha(HERE / 'archive_completed_round.py')
TESTED_TEST_SHA = a.sha(Path(__file__))


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(a.encoded(payload) if isinstance(payload, (dict, list)) else payload)
    return a.sha(path)


class RoundArchiveChecks(unittest.TestCase):
    def setUp(self):
        self.base = a.resolved(tempfile.mkdtemp(prefix='arc_ds_', dir=HERE))
        self.root, self.aux = self.base / 'project', self.base / 'aux'
        self.private, self.public = self.root / '.cache' / a.STAGE, self.root / 'results' / a.STAGE
        self.cache = self.root / '.cache' / a.OLD_STAGE
        self.aux.mkdir(parents=True)
        self.prepare_fixture()

    def tearDown(self):
        assert self.base.parent == a.resolved(HERE) and self.base.name.startswith('arc_ds_')
        shutil.rmtree(self.base)

    def prepare_fixture(self):
        physical_rows = {}
        for number in range(576):
            name = 'SYNTHETIC_CELL_' + str(number)
            path = self.cache / 'data/physical_cells' / (hashlib.sha256(name.encode()).hexdigest() + '.npz')
            checksum = put(path, ('OPAQUE_PHYSICAL_PREFIX_' + name).encode())
            physical_rows[name] = dict(physical_cache=dict(path=path.relative_to(self.cache).as_posix(), sha256=checksum))
        stats = self.cache / 'data/REFERENCE_CELL_STATISTICS.json'
        stats_sha = put(stats, dict(cells=physical_rows))
        code, artifacts, initializations = {}, {}, {}
        for number in range(204):
            path = self.root / 'scripts' / ('locked_' + str(number).zfill(3) + '.py')
            code[path.relative_to(self.root).as_posix()] = put(path, ('VALUE = ' + str(number) + '\n').encode())
        for seed in a.SEEDS:
            path = self.cache / 'initializations' / ('PM16_seed' + str(seed) + '.pt')
            checksum = put(path, ('OPAQUE_UNTRAINED_' + str(seed)).encode())
            artifacts[path.relative_to(self.root).as_posix()] = checksum
            initializations[str(seed)] = dict(filename=path.name, sha256=checksum,
                initial_state_sha256=hashlib.sha256(('SYNTHETIC_STATE_' + str(seed)).encode()).hexdigest())
        put(self.root / 'results' / a.OLD_STAGE / 'FLOW_INITIALIZER_AUTHENTICATION.json', dict(base_archives=initializations))
        for fold in a.FOLDS:
            for context in ('proxy', 'full'):
                folder = self.private / 'data' / fold / context
                for filename in ('scaler.json', 'reference_scaler.json', 'CLIENT_STATISTICS.json',
                                 'ROLE_IDENTITIES.json', 'SYNTHETIC_SOURCE_INPUT_CERT.json'):
                    path = folder / filename
                    artifacts[path.relative_to(self.root).as_posix()] = put(path, dict(synthetic=True))
                path = folder / 'CONTEXT.json'
                artifacts[path.relative_to(self.root).as_posix()] = put(path, dict(original_input_statistics_sha256=stats_sha))
                for role in ('train', 'val'):
                    path = folder / (role + '.npz')
                    checksum = put(path, ('OPAQUE_NEW_' + fold + context + role).encode())
                    artifacts[path.relative_to(self.root).as_posix()] = checksum
                    path = folder / (role + '.json')
                    artifacts[path.relative_to(self.root).as_posix()] = put(path, dict(archive_sha256=checksum))
            path = self.private / 'data' / fold / 'full/test.npz'
            checksum = put(path, ('OPAQUE_NEW_TARGET_' + fold).encode())
            put(path.with_suffix('.json'), dict(archive_sha256=checksum))
        for relative in ('configs/' + a.STAGE + '/SPEC.json', 'report/' + a.STAGE + '/ENGINEERING_ACCEPTANCE.json'):
            path = self.root / relative
            artifacts[relative] = put(path, dict(synthetic=True))
        self.assertEqual(len(code), 204)
        self.assertEqual(len(artifacts), 64)
        self.lock_path = self.root / 'report' / a.STAGE / 'EXPERIMENT_LOCK.json'
        self.lock_sha = put(self.lock_path, dict(code_sha256=code, artifact_sha256=artifacts, initializations=initializations))
        old_artifacts = {}
        for fold in a.FOLDS:
            folder = self.cache / 'data/folds' / fold
            for filename in ('roles.json', 'scaler.json', 'reference_scaler.json'):
                path = folder / filename
                old_artifacts[path.relative_to(self.root).as_posix()] = put(path, dict(synthetic=True))
            for role in ('train', 'val', 'test'):
                path = folder / (role + '.npz')
                checksum = put(path, ('OPAQUE_ORIGINAL_' + fold + role).encode())
                proof_sha = put(path.with_suffix('.json'), dict(archive=dict(sha256=checksum)))
                if role != 'test':
                    old_artifacts[path.relative_to(self.root).as_posix()] = checksum
                    old_artifacts[path.with_suffix('.json').relative_to(self.root).as_posix()] = proof_sha
                else:
                    put(self.root / 'results' / a.F0_STAGE / 'evaluations' /
                        ('formal__SYNTHETIC__' + fold + '__seed2024.json'), dict(fold=fold, target_archive_sha256=checksum))
        self.old_lock_sha = put(self.root / 'report' / a.F0_STAGE / 'EXPERIMENT_LOCK.json', dict(artifact_sha256=old_artifacts))
        drivers = {}
        for name in a.DRIVERS:
            payload = ('NAME = ' + repr(name) + '\n').encode()
            drivers[name] = dict(sha256=put(self.aux / name, payload))
            put(self.private / 'engineering_delivery' / name, payload)
        registration_sha = put(self.root / 'report' / a.STAGE / 'POST_TRAINING_DRIVER_SPEC.json',
            dict(status='REGISTERED_BEFORE_SOURCE_DIAGNOSTICS', target_used_for_design=False, drivers=drivers))
        put(self.public / 'POST_TRAINING_DRIVER_AUTHENTICATION.json', dict(registration_sha256=registration_sha,
            drivers=drivers, lock_sha256=self.lock_sha))
        formal, formal_rows = {}, []
        self.proxy_paths = []
        for number in range(90):
            phase = 'formal' if number < 36 else 'tune'
            index = number if phase == 'formal' else number - 36
            fold = a.FOLDS[(index // 12) % 3]
            seed = a.SEEDS[(index // 6) % 2]
            arm, architecture = a.CELLS[index % 6]
            name = ('u' if phase == 'formal' else 'p') + str(index)
            folder = self.private / 'fits' / name
            selected = put(folder / 'selected.pt', ('OPAQUE_SELECTED_' + name).encode())
            put(folder / 'last.pt', ('OPAQUE_ALL_OPTIMIZER_AND_LAST_STATES_' + name).encode())
            history = put(folder / 'history.json', [dict(round=200)])
            validation = put(folder / 'validation.npz', ('OPAQUE_SOURCE_LABEL_MASK_' + name).encode())
            entry = initializations[str(seed)]
            row = dict(status='COMPLETE', unit=name, phase=phase, fold=fold, seed=seed, arm=arm,
                architecture=architecture, lock_sha256=self.lock_sha, selected_sha256=selected,
                history_sha256=history, validation_archive_sha256=validation,
                model_identity=dict(original_PM16_archive_sha256=entry['sha256'],
                    initial_state_sha256=entry['initial_state_sha256'],
                    original_PM16_initial_state_sha256=entry['initial_state_sha256']))
            if phase == 'formal':
                row['secondary_seen_validation_selection'] = dict(
                    selected_sha256=put(folder / 'seen_validation_selected.pt', ('OPAQUE_SECONDARY_' + name).encode()),
                    validation_archive_sha256=put(folder / 'seen_validation_selected.npz', b'OPAQUE_SECONDARY_SOURCE_LABELS_MASK'))
            path = self.public / ('fits' if phase == 'formal' else 'proxies') / (name + '.json')
            checksum = put(path, row)
            if phase == 'formal':
                formal[name] = checksum
                formal_rows.append(row)
            else:
                self.proxy_paths.append(path)
        for index, row in enumerate(formal_rows):
            row['source_proxy_unit'] = 'p' + str(index)
            row['source_proxy_receipt_sha256'] = a.sha(self.public / 'proxies' / (row['source_proxy_unit'] + '.json'))
            formal[row['unit']] = put(self.public / 'fits' / (row['unit'] + '.json'), row)
        put(self.public / 'PRIMARY_SOURCE_CHOICES.json', dict(formal_units=formal,
            source_pairs=[dict(formal=name, proxy='p' + str(index)) for index, name in enumerate(formal)]))
        contexts = []
        for fold in a.FOLDS:
            for seed in a.SEEDS:
                for arm in ('CENT_SGD', 'FEDAVG'):
                    folder = self.private / 'diagnostics' / fold / str(seed) / arm
                    hashes = {}
                    for filename in ('gradients.pt', 'GRADIENTS.json', 'SUPPORTS.json', 'ANALYSIS.json', 'ATTEMPTS.json'):
                        hashes[filename] = put(folder / filename, b'OPAQUE_NAMED_GRADIENTS' if filename.endswith('.pt') else dict(synthetic=True))
                    row = dict(identity=dict(fold=fold, seed=seed, arm=arm), private_artifact_sha256=hashes)
                    put(folder / 'COMPLETE.json', row)
                    contexts.append(row)
        put(self.public / 'SOURCE_ROUTE_DIAGNOSTICS.json', dict(status='COMPLETE_SOURCE_MECHANISM_ANALYSIS_BEFORE_TARGET',
            contexts=12, target_data_reads=0, identity=dict(scientific_lock_sha256=self.lock_sha), source_contexts=contexts))
        seal_path = self.public / 'SOURCE_SELECTIONS_SEALED.json'
        seal_sha = put(seal_path, dict(status='ALL36_FORMAL_AND_REQUIRED_SOURCE_ANALYSES_SEALED',
            lock_sha256=self.lock_sha, target_used_for_selection=False, formal_receipts=formal,
            source_analysis_files={name: a.sha(self.public / name) for name in
                ('PRIMARY_SOURCE_CHOICES.json', 'SOURCE_ROUTE_DIAGNOSTICS.json', 'POST_TRAINING_DRIVER_AUTHENTICATION.json')}))
        eval_spec_sha = put(self.public / 'EVALUATION_POST_LOCK_SPEC.json', dict(source_seal_sha256=seal_sha,
            analysis_code_sha256=drivers['evaluate_completed.py']['sha256'], tracks=list(a.TRACKS)))
        source_receipts = {}
        for row in formal_rows:
            for track in a.TRACKS:
                key = row['unit'] + '__' + track
                selected = (row['selected_sha256'] if track == a.TRACKS[0]
                            else row['secondary_seen_validation_selection']['selected_sha256'])
                folder = self.private / 'evaluation' / row['unit'] / track
                for role in ('source', 'target'):
                    prediction = put(folder / (role + '_predictions.npz'), ('OPAQUE_' + role + '_PREDICTIONS_LABELS_MASKS').encode())
                    scores = put(folder / (role + '_scores.json'), dict(synthetic=True))
                    context_role = 'val' if role == 'source' else 'test'
                    input_sha = a.read(self.private / 'data' / row['fold'] / 'full' / (context_role + '.json'))['archive_sha256']
                    status = 'SOURCE_REPLAY_COMPLETE' if role == 'source' else 'TARGET_EVALUATED_AFTER_ALL_SOURCE_SEALS'
                    checksum = put(self.public / ('source_replays' if role == 'source' else 'evaluations') / (key + '.json'),
                        dict(status=status, unit=row['unit'], track=track, selected_checkpoint_sha256=selected,
                            lock_sha256=self.lock_sha, analysis_code_sha256=drivers['evaluate_completed.py']['sha256'],
                            independent_array_max_abs_difference=0., serialized_array_max_abs_difference=0.,
                            target_used_for_selection=False, exact_source_forward_replay=role == 'source',
                            input_archive_sha256=input_sha, prediction_archive_sha256=prediction, private_scores_sha256=scores))
                    if role == 'source':
                        source_receipts[key] = checksum
        put(self.public / 'SOURCE_FORWARD_REPLAYS_SEALED.json', dict(
            status='ALL72_SOURCE_TRACK_REPLAYS_COMPLETE_BEFORE_NEW_TARGET_ACCESS', source_replays=72,
            exact_source_forward_replays=72, source_seal_sha256=seal_sha, lock_sha256=self.lock_sha, receipts=source_receipts))
        self.final_path = self.public / 'FINAL_RESULTS.json'
        final_sha = put(self.final_path, dict(status='COMPLETE_36_FORMAL_MODELS_BOTH_SOURCE_SELECTED_TRACKS',
            formal_models=36, source_replays=72, target_evaluations=72, independent_array_max_abs_difference=0.,
            lock_sha256=self.lock_sha, target_used_for_selection=False, new_training_updates=0,
            analysis_code_sha256=drivers['evaluate_completed.py']['sha256'], source_seal_sha256=seal_sha,
            evaluation_registration_sha256=eval_spec_sha))
        put(self.private / 'FINISH_STATUS.json', dict(status='COMPLETE_REGISTERED_SOURCE_AND_TARGET_EVALUATION',
            formal_models=36, source_replays=72, target_evaluations=72, final_results_sha256=final_sha,
            helper_sha256=drivers['finish_registered_round.py']['sha256']))

    def pack(self):
        with patch.object(a, 'F0_LOCK_SHA', self.old_lock_sha):
            return a.CompletedPack(self.root, self.aux, self.lock_sha).pack()

    def test_01_opaque_full_restore_same_hash_resume_and_conflict_refusal(self):
        ready = self.pack()
        manifest = a.read(Path(ready['manifest_path']))
        self.assertEqual(manifest['scientific_lock']['code_files'], 204)
        self.assertEqual(manifest['scientific_lock']['artifacts'], 64)
        self.assertEqual(manifest['completion']['successful_source_model_receipts'], 90)
        self.assertEqual(manifest['completion']['physical_prefix_files'], 576)
        registry = 'results/' + a.OLD_STAGE + '/FLOW_INITIALIZER_AUTHENTICATION.json'
        self.assertIn(registry, manifest['additional_authenticated_registry'])
        destination = self.base / 'local_archive'
        first = a.install(destination, Path(ready['ready_path']), self.lock_sha)
        self.assertEqual(first['files_restored_this_invocation'], first['files_verified'])
        self.assertEqual(a.install(destination, Path(ready['ready_path']), self.lock_sha)['files_restored_this_invocation'], 0)
        self.assertEqual(len(list((destination / 'metadata/installation_receipts').glob('*.json'))), 2)
        self.assertEqual(self.pack()['archive_sha256'], ready['archive_sha256'])
        put(destination / 'project/scripts/locked_203.py', b'EXISTING_DIFFERENT_USER_FILE')
        with self.assertRaisesRegex(ValueError, 'DIFFERENT_EXISTING_PRIVATE_PROJECT_FILE'):
            a.install(destination, Path(ready['ready_path']), self.lock_sha)

    def test_02_completion_registry_initial_state_and_driver_identity_gates(self):
        path = self.private / 'FINISH_STATUS.json'
        original = path.read_bytes()
        put(path, dict(status='RUNNING'))
        with self.assertRaisesRegex(ValueError, 'FINISH_DRIVER'):
            self.pack()
        path.write_bytes(original)
        path = self.root / 'results' / a.OLD_STAGE / 'FLOW_INITIALIZER_AUTHENTICATION.json'
        original = path.read_bytes()
        value = a.read(path)
        value['base_archives']['2024']['sha256'] = '0' * 64
        put(path, value)
        with self.assertRaisesRegex(ValueError, 'INITIALIZER_REGISTRY'):
            self.pack()
        path.write_bytes(original)
        path = self.proxy_paths[52]
        original = path.read_bytes()
        value = a.read(path)
        value['model_identity']['initial_state_sha256'] = '0' * 64
        put(path, value)
        with self.assertRaisesRegex(ValueError, 'ACTUAL_JOB_INITIALIZATION'):
            self.pack()
        path.write_bytes(original)
        selected_proxy = self.public / 'proxies/p0.json'
        original = selected_proxy.read_bytes()
        selected_proxy.unlink()
        with self.assertRaisesRegex(ValueError, 'REQUIRED_PRIVATE_ARCHIVE_FILE_MISSING'):
            self.pack()
        selected_proxy.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'COMPLETED_ARTIFACT_SHA_CHANGED'):
            self.pack()
        selected_proxy.write_bytes(original)
        candidate = self.public / 'proxies/p53.json'
        checkpoint = self.private / 'fits/p53/selected.pt'
        candidate_bytes, checkpoint_bytes = candidate.read_bytes(), checkpoint.read_bytes()
        candidate.unlink()
        checkpoint.unlink()
        put(self.private / 'CONTROLLER.json', dict(status='ALL36_PRIMARY_SOURCE_REFITS_COMPLETE',
            attempts=[dict(unit='p53', exit_code=1, selected=False)]))
        partial_ready = self.pack()
        partial_manifest = a.read(Path(partial_ready['manifest_path']))
        self.assertEqual(partial_manifest['completion']['successful_source_model_receipts'], 89)
        self.assertIn('.cache/' + a.STAGE + '/fits/p53/last.pt', partial_manifest['files'])
        candidate.write_bytes(candidate_bytes)
        checkpoint.write_bytes(checkpoint_bytes)
        put(self.aux / 'evaluate_completed.py', b'CHANGED_POST_DRIVER')
        with self.assertRaisesRegex(ValueError, 'REGISTERED_POST_DRIVER_CHANGED'):
            self.pack()

    def test_03_corrupt_archive_parent_traversal_and_tar_symlink_rejected_before_restore(self):
        ready = self.pack()
        archive, proof_path, ready_path = map(Path, (ready['archive_path'], ready['proof_path'], ready['ready_path']))
        archive.write_bytes(archive.read_bytes()[:-7])
        with self.assertRaisesRegex(ValueError, 'BUNDLE_SHA_OR_SIZE'):
            a.install(self.base / 'corrupt_target', ready_path, self.lock_sha)
        for kind in ('parent', 'symlink'):
            output = io.BytesIO()
            with gzip.GzipFile(filename='', fileobj=output, mode='wb', mtime=0) as zipped:
                with tarfile.open(fileobj=zipped, mode='w|') as bundle:
                    member = tarfile.TarInfo('../escape.txt' if kind == 'parent' else 'scripts/locked_000.py')
                    if kind == 'symlink':
                        member.type, member.linkname = tarfile.SYMTYPE, '../escape.txt'
                        bundle.addfile(member)
                    else:
                        member.size = 3
                        bundle.addfile(member, io.BytesIO(b'BAD'))
            archive.write_bytes(output.getvalue())
            proof, metadata = a.read(proof_path), a.read(ready_path)
            for value in (proof, metadata):
                value.update(archive_sha256=a.sha(archive), archive_bytes=archive.stat().st_size)
            put(proof_path, proof)
            metadata['proof_sha256'] = a.sha(proof_path)
            put(ready_path, metadata)
            with self.assertRaisesRegex(ValueError, 'SAFE_ROOT_RELATIVE|UNREGISTERED_OR_UNSAFE'):
                a.install(self.base / ('unsafe_' + kind), ready_path, self.lock_sha)
            self.assertFalse((self.base / ('unsafe_' + kind) / 'project').exists())
        self.assertFalse((self.base / 'escape.txt').exists())

    def test_04_credentials_source_change_detection_and_bounded_atomic_retry(self):
        a.check_text_credentials(HERE / 'archive_completed_round.py')
        for name in ('delivery/.git/config', 'delivery/.ssh/key', 'delivery/token.pem.incoming'):
            with self.assertRaisesRegex(ValueError, 'CREDENTIAL_SSH_OR_GIT'):
                a.relative_name(name)
        path = self.private / 'engineering_delivery/record.json'
        put(path, {'password': ''.join(('NOT_', 'AN_ACTUAL_', 'SECRET_BUT_REJECT'))})
        with self.assertRaisesRegex(ValueError, 'POSSIBLE_LITERAL_CREDENTIAL'):
            self.pack()
        path.unlink()
        source = self.root / 'scripts/locked_000.py'
        original = source.read_bytes()
        real_verify = a.verify_tar
        def change_after_tar(*args):
            result = real_verify(*args)
            source.write_bytes(b'SYNTHETIC_CONCURRENT_SOURCE_CHANGE')
            return result
        with patch.object(a, 'verify_tar', change_after_tar):
            with self.assertRaisesRegex(ValueError, 'SOURCE_CHANGED_DURING'):
                self.pack()
        source.write_bytes(original)
        extra = self.private / 'engineering_delivery/new_event.log'
        def add_after_tar(*args):
            result = real_verify(*args)
            put(extra, b'SYNTHETIC_LATE_SOURCE_FILE')
            return result
        with patch.object(a, 'verify_tar', add_after_tar):
            with self.assertRaisesRegex(ValueError, 'SOURCE_FILE_SET_CHANGED'):
                self.pack()
        extra.unlink()
        original_replace, calls = a.os.replace, [0]
        def transient(first, second):
            calls[0] += 1
            if calls[0] <= 2:
                error = OSError('SYNTHETIC_WINERROR5')
                error.winerror = 5
                raise error
            return original_replace(first, second)
        with patch.object(a.os, 'replace', transient), patch.object(a.time, 'sleep'):
            a.atomic_bytes(self.base / 'retry.json', a.encoded(dict(synthetic=True)))
        self.assertEqual(calls[0], 3)
        def permanent(first, second):
            error = OSError('SYNTHETIC_PERMANENT_WINERROR5')
            error.winerror = 5
            raise error
        before = a.RETRIES['winerror5']
        with patch.object(a.os, 'replace', permanent), patch.object(a.time, 'sleep'):
            with self.assertRaises(OSError):
                a.atomic_bytes(self.base / 'permanent.json', b'SYNTHETIC')
        self.assertEqual(a.RETRIES['winerror5'] - before, 50)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RoundArchiveChecks))
    receipt = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests_run=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), synthetic_only=True,
        real_server_or_E_drive_accesses=0, real_battery_arrays_or_weights_opened=0,
        array_or_tensor_deserializations=0, original_source_files_deleted=0,
        helper_sha256=TESTED_HELPER_SHA, test_sha256=TESTED_TEST_SHA,
        helper_unchanged_during_test=TESTED_HELPER_SHA == a.sha(HERE / 'archive_completed_round.py'),
        test_unchanged_during_test=TESTED_TEST_SHA == a.sha(Path(__file__)))
    if not receipt['helper_unchanged_during_test'] or not receipt['test_unchanged_during_test']:
        receipt['status'] = 'FAIL_CODE_CHANGED_DURING_SYNTHETIC_QA'
    put(HERE / 'ARCHIVE_COMPLETED_ROUND_SYNTHETIC_ACCEPTANCE.json', receipt)
    raise SystemExit(0 if result.wasSuccessful() and receipt['status'] == 'PASS' else 1)
