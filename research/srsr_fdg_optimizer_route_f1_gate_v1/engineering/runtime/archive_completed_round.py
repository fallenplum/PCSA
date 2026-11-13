"""Pack and restore the completed optimizer-routing round without loading tensors."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import tempfile
import time


STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
OLD_STAGE = 'viq_only_10lodo_v1'
F0_STAGE = 'srsr_federated_domain_generalization_f0_v1'
FOLDS = ('UL_PUR', 'RWTH', 'ISU_ILCC')
LOCK_SHA = 'e6683e1dfd2ff661a999cf93544f6fce5e95dcecf7777fb3b0715134a6c62551'
F0_LOCK_SHA = '778302008d9de15648f1be27e44eec009a74440f57c6f658ca88f4ebcebad201'
BLOCK = 1024 * 1024
DENIED_NAMES = {'.ssh', 'known_hosts', 'known_hosts.old', 'authorized_keys', 'id_rsa',
                'id_ed25519', '.gitconfig', '.git-credentials', 'credentials', 'credentials.json',
                '.env', '.netrc', '.npmrc', '.pypirc'}
RETRIES = dict(winerror5=0)
SEEDS = (2024, 3407)
TRACKS = ('proxy_round_primary', 'seen_validation_secondary')
DRIVERS = ('finish_registered_round.py', 'source_mechanism_runner.py', 'evaluate_completed.py')
CELLS = (('CENT_SGD', 'SR-111'), ('CENT_ADAM0', 'SR-111'), ('FEDAVG', 'SR-111'),
         ('FEDADAM', 'SR-111'), ('CENT_SGD', 'SR-000'), ('FEDAVG', 'SR-000'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolved(path):
    path = Path(path).resolve()
    if os.name == 'nt' and not str(path).startswith('\\\\?\\'):
        value = str(path)
        path = Path('\\\\?\\UNC\\' + value[2:] if value.startswith('\\\\') else '\\\\?\\' + value)
    return path


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b''):
            digest.update(chunk)
    return digest.hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def no_link(path):
    require(not path.is_symlink(), 'ARCHIVE_SYMLINK_FORBIDDEN')
    if path.exists():
        attributes = getattr(path.lstat(), 'st_file_attributes', 0)
        require(not attributes & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024),
                'ARCHIVE_REPARSE_POINT_FORBIDDEN')


def relative_name(value):
    parsed = PurePosixPath(str(value))
    require(str(value) and parsed.as_posix() == str(value) and not parsed.is_absolute() and '..' not in parsed.parts
            and '\\' not in str(value) and ':' not in str(value), 'SAFE_ROOT_RELATIVE_ARCHIVE_MEMBER_REQUIRED')
    require(all(part.lower() not in DENIED_NAMES
                and (not part.lower().startswith('.git') or part == '.gitattributes')
                and 'known_hosts' not in part.lower() for part in parsed.parts)
            and not set(suffix.lower() for suffix in parsed.suffixes) & {'.pem', '.pfx', '.p12', '.key'},
            'CREDENTIAL_SSH_OR_GIT_METADATA_FORBIDDEN')
    return parsed


def safe_path(root, relative, *, must_exist=False):
    parsed = relative_name(relative)
    path = root / Path(*parsed.parts)
    require(path.is_relative_to(root), 'ARCHIVE_PATH_OUTSIDE_ROOT')
    for candidate in (path,) + tuple(path.parents):
        if candidate == root or candidate.is_relative_to(root):
            no_link(candidate)
    if must_exist:
        require(path.is_file() and stat.S_ISREG(path.lstat().st_mode), 'REQUIRED_PRIVATE_ARCHIVE_FILE_MISSING')
    return path


def atomic_replace(source, destination):
    for retry in range(51):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if getattr(error, 'winerror', None) != 5 or retry == 50:
                raise
            RETRIES['winerror5'] += 1
            time.sleep(.1)


def atomic_bytes(path, payload, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    no_link(path)
    if path.exists() and immutable:
        require(path.read_bytes() == payload, 'EXISTING_PRIVATE_ARCHIVE_METADATA_CONFLICT')
        return
    handle, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.incoming', dir=path.parent)
    temporary = Path(name)
    with os.fdopen(handle, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    atomic_replace(temporary, path)


def directory_files(root, directory):
    require(directory.is_dir() and directory.is_relative_to(root), 'REGISTERED_ARCHIVE_DIRECTORY_REQUIRED')
    result = []
    for parent, directories, names in os.walk(directory, followlinks=False):
        parent = Path(parent)
        no_link(parent)
        for name in directories:
            relative_name((parent / name).relative_to(root).as_posix())
            no_link(parent / name)
        for name in names:
            relative = (parent / name).relative_to(root).as_posix()
            result.append(safe_path(root, relative, must_exist=True))
    return result


def check_text_credentials(path):
    if not set(suffix.lower() for suffix in path.suffixes) & {'.json', '.log', '.txt', '.py', '.md', '.yaml', '.yml', '.sh'}:
        return
    literal = re.compile(r'(?i)[\"\']?(?:password|access_token|api_key|private_key)[\"\']?\s*[:=]\s*[\"\']([^\"\'\r\n]+)[\"\']')
    with path.open('r', encoding='utf-8', errors='replace') as stream:
        for line in stream:
            require(('-----BEGIN ' + 'PRIVATE KEY-----') not in line
                    and ('-----BEGIN ' + 'OPENSSH PRIVATE KEY-----') not in line,
                    'PRIVATE_KEY_MATERIAL_IN_ARCHIVE_SOURCE')
            for match in literal.finditer(line):
                value = match.group(1)
                placeholder = (value.startswith(('SYNTHETIC', 'PRIVATE_SENTINEL', '<'))
                               or value.lower() in ('redacted', 'dummy', 'not_recorded'))
                require(placeholder, 'POSSIBLE_LITERAL_CREDENTIAL_IN_ARCHIVE_TEXT')


def verify_tar(path, files, lock_relative, expected_lock, *, return_lock=False):
    seen, lock = set(), None
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            relative_name(member.name)
            require(member.isfile() and not member.issym() and not member.islnk()
                    and member.name in files and member.name not in seen, 'UNREGISTERED_OR_UNSAFE_TAR_MEMBER')
            seen.add(member.name)
            proof = files[member.name]
            require(member.size == proof['bytes'], 'PRIVATE_TAR_MEMBER_SIZE_CHANGED')
            digest, count, lock_parts = hashlib.sha256(), 0, []
            with archive.extractfile(member) as stream:
                for block in iter(lambda: stream.read(BLOCK), b''):
                    digest.update(block)
                    count += len(block)
                    if member.name == lock_relative:
                        require(count <= 4 * BLOCK, 'SCIENTIFIC_LOCK_JSON_TOO_LARGE')
                        lock_parts.append(block)
            require(count == proof['bytes'] and digest.hexdigest() == proof['sha256'],
                    'PRIVATE_TAR_MEMBER_SHA_CHANGED')
            if member.name == lock_relative:
                require(digest.hexdigest() == expected_lock, 'ARCHIVED_SCIENTIFIC_LOCK_IDENTITY_CHANGED')
                lock = json.loads(b''.join(lock_parts))
    require(seen == set(files) and lock is not None, 'PRIVATE_TAR_MEMBERS_OR_SCIENTIFIC_LOCK_MISSING')
    require(bool(lock['code_sha256']) and bool(lock['artifact_sha256']),
            'NONEMPTY_AUTHENTICATED_CODE_AND_ARTIFACT_LOCK_REQUIRED')
    for relative, expected in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        require(relative in files and files[relative]['sha256'] == expected,
                'ARCHIVED_LOCK_DEPENDENCY_NOT_COVERED')
    return (len(seen), lock) if return_lock else len(seen)


class CompletedPack:
    def __init__(self, root, aux, expected_lock=LOCK_SHA):
        no_link(Path(root).absolute())
        no_link(Path(aux).absolute())
        self.root, self.aux = resolved(root), resolved(aux)
        self.private, self.public = self.root / '.cache' / STAGE, self.root / 'results' / STAGE
        self.lock_relative = 'report/' + STAGE + '/EXPERIMENT_LOCK.json'
        self.lock_path = safe_path(self.root, self.lock_relative, must_exist=True)
        require(sha(self.lock_path) == expected_lock, 'AUTHENTICATED_ROUND_SOURCE_LOCK_REQUIRED')
        self.lock, self.lock_sha = read(self.lock_path), expected_lock
        self.files, self.directories = {}, []
        self.model_receipts, self.driver_copies, self.additional_registries = [], {}, {}
        require(not any((self.aux / 'transport').is_relative_to(self.root / prefix / STAGE)
                        for prefix in ('.cache', 'configs', 'report', 'results')),
                'TRANSPORT_MUST_NOT_BE_INSIDE_ARCHIVED_STAGE_TREES')

    def add(self, value, expected=None):
        path = safe_path(self.root, value, must_exist=True) if isinstance(value, str) else value
        relative = path.relative_to(self.root).as_posix()
        path = safe_path(self.root, relative, must_exist=True)
        if relative not in self.files:
            check_text_credentials(path)
            self.files[relative] = dict(sha256=sha(path), bytes=path.stat().st_size)
        require(expected is None or self.files[relative]['sha256'] == expected,
                'COMPLETED_ARTIFACT_SHA_CHANGED_' + relative)
        return path

    def json(self, path, expected=None):
        return read(self.add(path, expected))

    def preserve_directory(self, path):
        members = directory_files(self.root, path)
        for member in members:
            self.add(member)
        self.directories.append((path, set(members)))

    def drivers(self):
        registration_path = self.root / 'report' / STAGE / 'POST_TRAINING_DRIVER_SPEC.json'
        registration = self.json(registration_path)
        authentication = self.json(self.public / 'POST_TRAINING_DRIVER_AUTHENTICATION.json')
        require(registration['status'] == 'REGISTERED_BEFORE_SOURCE_DIAGNOSTICS'
                and registration['target_used_for_design'] is False
                and authentication['registration_sha256'] == sha(registration_path)
                and authentication['drivers'] == registration['drivers']
                and authentication['lock_sha256'] == self.lock_sha,
                'POST_LOCK_DRIVER_REGISTRATION_AND_AUTHENTICATION_REQUIRED')
        for name in DRIVERS:
            expected = registration['drivers'][name]['sha256']
            source = self.aux / name
            no_link(source)
            require(source.is_file() and sha(source) == expected, 'REGISTERED_POST_DRIVER_CHANGED_' + name)
            copies = []
            for candidate in self.private.rglob(name):
                path = safe_path(self.root, candidate.relative_to(self.root).as_posix(), must_exist=True)
                if sha(path) == expected:
                    copies.append(path)
            require(bool(copies), 'REGISTERED_DRIVER_REQUIRES_PRIVATE_STAGE_SNAPSHOT_' + name)
            self.driver_copies[name] = [self.add(path, expected).relative_to(self.root).as_posix() for path in copies]
        return registration

    def initializers(self):
        path = self.root / 'results' / OLD_STAGE / 'FLOW_INITIALIZER_AUTHENTICATION.json'
        registry = self.json(path)
        require(set(self.lock['initializations']) == set(map(str, SEEDS)), 'TWO_REGISTERED_INITIALIZATIONS_REQUIRED')
        entries = {}
        for seed in SEEDS:
            key = str(seed)
            expected = self.lock['initializations'][key]
            require(registry['base_archives'][key] == expected, 'INITIALIZER_REGISTRY_DIFFERS_FROM_SCIENTIFIC_LOCK')
            filename = expected['filename']
            require(PurePosixPath(filename).name == filename, 'SAFE_INITIALIZER_BASENAME_REQUIRED')
            checkpoint = self.root / '.cache' / OLD_STAGE / 'initializations' / filename
            relative = checkpoint.relative_to(self.root).as_posix()
            require(self.lock['artifact_sha256'].get(relative) == expected['sha256'],
                    'INITIALIZER_CHECKPOINT_NOT_COVERED_BY_SCIENTIFIC_LOCK')
            self.add(checkpoint, expected['sha256'])
            entries[key] = expected
        self.additional_registries[path.relative_to(self.root).as_posix()] = dict(
            sha256=sha(path), authentication_basis='exact_lock_initializations_and_locked_checkpoint_SHA',
            base_archives=entries, added_to_original_scientific_lock=False)

    def model_receipt(self, path):
        row = self.json(path)
        require(row['status'] == 'COMPLETE' and row['lock_sha256'] == self.lock_sha
                and row['seed'] in SEEDS and row['fold'] in FOLDS, 'COMPLETE_REGISTERED_SOURCE_MODEL_REQUIRED')
        name = row['unit']
        require(re.fullmatch(r'[A-Za-z0-9_.+\-]+', name) and path.stem == name, 'SAFE_SOURCE_MODEL_UNIT_REQUIRED')
        entry = self.lock['initializations'][str(row['seed'])]
        identity = row['model_identity']
        require(identity['original_PM16_archive_sha256'] == entry['sha256']
                and identity['initial_state_sha256'] == entry['initial_state_sha256']
                and identity['original_PM16_initial_state_sha256'] == entry['initial_state_sha256'],
                'ACTUAL_JOB_INITIALIZATION_DIFFERS_FROM_AUTHENTICATED_REGISTRY')
        folder = self.private / 'fits' / name
        for filename, expected in (('selected.pt', row['selected_sha256']), ('last.pt', None),
                                   ('history.json', row['history_sha256']),
                                   ('validation.npz', row['validation_archive_sha256'])):
            self.add(folder / filename, expected)
        if row['phase'] == 'formal':
            secondary = row['secondary_seen_validation_selection']
            self.add(folder / 'seen_validation_selected.pt', secondary['selected_sha256'])
            self.add(folder / 'seen_validation_selected.npz', secondary['validation_archive_sha256'])
        self.model_receipts.append(row)
        return row

    def evaluations(self, rows, seal, final):
        replay_path = self.public / 'SOURCE_FORWARD_REPLAYS_SEALED.json'
        replay = self.json(replay_path)
        require(replay['status'] == 'ALL72_SOURCE_TRACK_REPLAYS_COMPLETE_BEFORE_NEW_TARGET_ACCESS'
                and replay['source_replays'] == replay['exact_source_forward_replays'] == 72
                and replay['source_seal_sha256'] == final['source_seal_sha256']
                and replay['lock_sha256'] == self.lock_sha and len(replay['receipts']) == 72,
                'ALL72_EXACT_SOURCE_REPLAYS_REQUIRED')
        eval_spec_path = self.public / 'EVALUATION_POST_LOCK_SPEC.json'
        evaluation_spec = self.json(eval_spec_path)
        require(evaluation_spec['source_seal_sha256'] == final['source_seal_sha256']
                and evaluation_spec['analysis_code_sha256'] == final['analysis_code_sha256']
                and sha(eval_spec_path) == final['evaluation_registration_sha256']
                and tuple(evaluation_spec['tracks']) == TRACKS,
                'PRE_TARGET_EVALUATION_REGISTRATION_CHANGED')
        observed = set()
        for row in rows:
            for track in TRACKS:
                key = row['unit'] + '__' + track
                observed.add(key)
                expected_checkpoint = (row['selected_sha256'] if track == TRACKS[0]
                    else row['secondary_seen_validation_selection']['selected_sha256'])
                folder = self.private / 'evaluation' / row['unit'] / track
                for role, public_folder in (('source', 'source_replays'), ('target', 'evaluations')):
                    proof_path = self.public / public_folder / (key + '.json')
                    proof = self.json(proof_path, replay['receipts'][key] if role == 'source' else None)
                    status = 'SOURCE_REPLAY_COMPLETE' if role == 'source' else 'TARGET_EVALUATED_AFTER_ALL_SOURCE_SEALS'
                    require(proof['status'] == status and proof['unit'] == row['unit'] and proof['track'] == track
                            and proof['selected_checkpoint_sha256'] == expected_checkpoint
                            and proof['lock_sha256'] == self.lock_sha
                            and proof['analysis_code_sha256'] == final['analysis_code_sha256']
                            and proof['independent_array_max_abs_difference'] == 0.
                            and proof['serialized_array_max_abs_difference'] == 0.
                            and proof['target_used_for_selection'] is False,
                            'COMPLETE_EXACT_SOURCE_OR_TARGET_EVALUATION_REQUIRED')
                    if role == 'source':
                        require(proof['exact_source_forward_replay'] is True, 'EXACT_SOURCE_FORWARD_REPLAY_REQUIRED')
                    context_role = 'val' if role == 'source' else 'test'
                    context = self.json(self.private / 'data' / row['fold'] / 'full' / (context_role + '.json'))
                    require(proof['input_archive_sha256'] == context['archive_sha256'], 'EVALUATION_INPUT_CONTEXT_CHANGED')
                    self.add(folder / (role + '_predictions.npz'), proof['prediction_archive_sha256'])
                    self.add(folder / (role + '_scores.json'), proof['private_scores_sha256'])
        require(observed == set(replay['receipts']) and len(observed) == 72,
                'COMPLETE_BOTH_TRACKS_FOR_ALL36_MODELS_REQUIRED')

    def gradients(self):
        source = self.json(self.public / 'SOURCE_ROUTE_DIAGNOSTICS.json')
        require(source['status'] == 'COMPLETE_SOURCE_MECHANISM_ANALYSIS_BEFORE_TARGET'
                and source['contexts'] == 12 and source['target_data_reads'] == 0
                and source['identity']['scientific_lock_sha256'] == self.lock_sha,
                'ALL12_SOURCE_GRADIENT_CONTEXTS_REQUIRED')
        contexts = set()
        for row in source['source_contexts']:
            identity = row['identity']
            key = identity['fold'], identity['seed'], identity['arm']
            require(key not in contexts and key[0] in FOLDS and key[1] in SEEDS
                    and key[2] in ('CENT_SGD', 'FEDAVG'), 'REGISTERED_GRADIENT_CONTEXT_REQUIRED')
            contexts.add(key)
            folder = self.private / 'diagnostics' / key[0] / str(key[1]) / key[2]
            require(self.json(folder / 'COMPLETE.json') == row, 'SOURCE_GRADIENT_COMPLETION_RECORD_CHANGED')
            require('gradients.pt' in row['private_artifact_sha256'], 'RAW_NAMED_GRADIENT_ARCHIVE_REQUIRED')
            for filename, expected in row['private_artifact_sha256'].items():
                require(PurePosixPath(filename).name == filename, 'SAFE_PRIVATE_GRADIENT_MEMBER_REQUIRED')
                self.add(folder / filename, expected)
        require(len(contexts) == 12, 'ALL12_DISTINCT_SOURCE_GRADIENT_CONTEXTS_REQUIRED')

    def gates(self):
        final_path = self.public / 'FINAL_RESULTS.json'
        final = self.json(final_path)
        finish = self.json(self.private / 'FINISH_STATUS.json')
        require(finish['status'] == 'COMPLETE_REGISTERED_SOURCE_AND_TARGET_EVALUATION'
                and finish['formal_models'] == final['formal_models'] == 36
                and finish['source_replays'] == finish['target_evaluations'] == 72
                and finish['final_results_sha256'] == sha(final_path), 'REGISTERED_FINISH_DRIVER_MUST_BE_COMPLETE')
        require(final['status'] == 'COMPLETE_36_FORMAL_MODELS_BOTH_SOURCE_SELECTED_TRACKS'
                and final['source_replays'] == final['target_evaluations'] == 72
                and final['independent_array_max_abs_difference'] == 0.
                and final['lock_sha256'] == self.lock_sha and final['target_used_for_selection'] is False
                and final['new_training_updates'] == 0, 'COMPLETE_36_MODELS_AND_144_EXACT_REPLAYS_REQUIRED')
        registration = self.drivers()
        require(finish['helper_sha256'] == registration['drivers']['finish_registered_round.py']['sha256']
                and final['analysis_code_sha256'] == registration['drivers']['evaluate_completed.py']['sha256'],
                'FINISH_AND_EVALUATION_DRIVER_IDENTITY_CHANGED')
        self.initializers()
        seal_path = self.public / 'SOURCE_SELECTIONS_SEALED.json'
        seal = self.json(seal_path)
        require(seal['status'] == 'ALL36_FORMAL_AND_REQUIRED_SOURCE_ANALYSES_SEALED'
                and seal['lock_sha256'] == self.lock_sha and len(seal['formal_receipts']) == 36
                and seal['target_used_for_selection'] is False and final['source_seal_sha256'] == sha(seal_path),
                'ALL36_SOURCE_SELECTIONS_AND_REQUIRED_ANALYSES_MUST_BE_SEALED')
        for relative, expected in seal['source_analysis_files'].items():
            self.add(self.public / Path(*relative_name(relative).parts), expected)
        choices = self.json(self.public / 'PRIMARY_SOURCE_CHOICES.json')
        require(choices['formal_units'] == seal['formal_receipts'] and len(choices['source_pairs']) == 36,
                'REGISTERED_PRIMARY_SOURCE_CHOICES_CHANGED')
        proxy_bindings = {row['formal']: row['proxy'] for row in choices['source_pairs']}
        require(set(proxy_bindings) == set(seal['formal_receipts']), 'ALL36_SELECTED_PROXY_BINDINGS_REQUIRED')
        formal_rows, observed = [], set()
        for name, expected in seal['formal_receipts'].items():
            path = self.public / 'fits' / (name + '.json')
            self.add(path, expected)
            row = self.model_receipt(path)
            require(row['source_proxy_unit'] == proxy_bindings[name], 'FORMAL_SELECTED_PROXY_BINDING_CHANGED')
            proxy_path = self.public / 'proxies' / (proxy_bindings[name] + '.json')
            proxy = self.json(proxy_path, row['source_proxy_receipt_sha256'])
            require(proxy['status'] == 'COMPLETE' and proxy['phase'] != 'formal'
                    and proxy['unit'] == proxy_bindings[name] and proxy['lock_sha256'] == self.lock_sha
                    and all(proxy[field] == row[field] for field in ('fold', 'seed', 'arm', 'architecture')),
                    'SELECTED_PROXY_MODEL_IDENTITY_CHANGED')
            key = row['fold'], row['seed'], row['arm'], row['architecture']
            require(key not in observed and row['phase'] == 'formal', 'UNIQUE_FORMAL_MODEL_IDENTITY_REQUIRED')
            observed.add(key)
            formal_rows.append(row)
        expected = {(fold, seed, arm, architecture) for fold in FOLDS for seed in SEEDS for arm, architecture in CELLS}
        require(observed == expected, 'EXACT_THREE_FOLD_TWO_SEED_SIX_CELL_MATRIX_REQUIRED')
        for path in sorted((self.public / 'proxies').glob('*.json')):
            self.model_receipt(path)
        self.evaluations(formal_rows, seal, final)
        self.gradients()

    def original_inputs(self):
        f0_lock_path = self.root / 'report' / F0_STAGE / 'EXPERIMENT_LOCK.json'
        f0_lock = self.json(f0_lock_path, F0_LOCK_SHA)
        for fold in FOLDS:
            folder = self.root / '.cache' / OLD_STAGE / 'data/folds' / fold
            for filename in ('roles.json', 'scaler.json', 'reference_scaler.json',
                             'train.npz', 'train.json', 'val.npz', 'val.json', 'test.npz', 'test.json'):
                path = folder / filename
                relative = path.relative_to(self.root).as_posix()
                self.add(path, f0_lock['artifact_sha256'].get(relative))
            for role in ('train', 'val', 'test'):
                receipt = self.json(folder / (role + '.json'))
                self.add(folder / (role + '.npz'), receipt['archive']['sha256'])
            proofs = sorted((self.root / 'results' / F0_STAGE / 'evaluations').glob('*__' + fold + '__*.json'))
            require(bool(proofs), 'ORIGINAL_TARGET_REQUIRES_COMPLETED_F0_AUTHENTICATION_RECORD')
            expected = set()
            for path in proofs:
                row = self.json(path)
                require(row['fold'] == fold, 'ORIGINAL_TARGET_F0_FOLD_CHANGED')
                expected.add(row['target_archive_sha256'])
            require(expected == {sha(folder / 'test.npz')}, 'ORIGINAL_TARGET_CACHE_DIFFERS_FROM_COMPLETED_F0')
        old_reference = self.root / 'results' / F0_STAGE / 'HISTORICAL_CENTRAL_REFERENCE.json'
        if old_reference.exists():
            self.add(old_reference, 'ab18240b8028fcc2e7f1149c69c443bc7e299f140ae4cf5ebf3b64bba210561a')
        statistics_path = self.root / '.cache' / OLD_STAGE / 'data/REFERENCE_CELL_STATISTICS.json'
        statistics = self.json(statistics_path)
        require(len(statistics['cells']) == 576, 'COMPLETE_FROZEN576_PHYSICAL_PREFIX_IDENTITIES_REQUIRED')
        expected_physical = set()
        folder = statistics_path.parent / 'physical_cells'
        for name, row in statistics['cells'].items():
            filename = hashlib.sha256(str(name).encode()).hexdigest() + '.npz'
            path = folder / filename
            record = row['physical_cache']
            require(record['path'] == path.relative_to(self.root / '.cache' / OLD_STAGE).as_posix(),
                    'CANONICAL_PHYSICAL_PREFIX_PATH_CHANGED')
            self.add(path, record['sha256'])
            expected_physical.add(path)
        actual = set(directory_files(self.root, folder))
        require({path for path in actual if path.suffix == '.npz'} == expected_physical,
                'EXACT576_ORIGINAL_PHYSICAL_PREFIX_FILES_REQUIRED')
        for path in actual:
            self.add(path)
        self.directories.append((folder, actual))
        for fold in FOLDS:
            for context in ('proxy', 'full'):
                receipt = self.json(self.private / 'data' / fold / context / 'CONTEXT.json')
                require(receipt['original_input_statistics_sha256'] == sha(statistics_path),
                        'PHYSICAL_STATISTICS_DIFFERS_FROM_FROZEN_SOURCE_CONTEXT')
        self.physical_prefix_count = len(expected_physical)

    def collect(self, extras):
        self.gates()
        for relative, expected in {**self.lock['code_sha256'], **self.lock['artifact_sha256']}.items():
            self.add(relative, expected)
        self.add(self.lock_path, self.lock_sha)
        for prefix in ('.cache', 'configs', 'report', 'results'):
            self.preserve_directory(self.root / prefix / STAGE)
        self.original_inputs()
        for relative in extras:
            self.add(relative)
        return dict(sorted(self.files.items()))

    def pack(self, extras=()):
        files = self.collect(extras)
        manifest = dict(status='COMPLETE_PRIVATE_ROUND_ARTIFACT_MANIFEST', stage=STAGE,
            scientific_lock=dict(path=self.lock_relative, sha256=self.lock_sha,
                code_files=len(self.lock['code_sha256']), artifacts=len(self.lock['artifact_sha256'])),
            completion=dict(formal_models=36, source_replays=72, target_evaluations=72,
                successful_source_model_receipts=len(self.model_receipts), physical_prefix_files=self.physical_prefix_count),
            additional_authenticated_registry=self.additional_registries,
            registered_post_driver_private_copies=self.driver_copies,
            files=files, member_bytes=sum(row['bytes'] for row in files.values()),
            tensor_or_array_deserializations=0, source_mutations_or_deletions=0,
            helper_sha256=sha(Path(__file__)))
        payload = encoded(manifest)
        identity = hashlib.sha256(payload).hexdigest()
        transport = self.aux / 'transport'
        transport.mkdir(parents=True, exist_ok=True)
        for candidate in (transport,) + tuple(transport.parents):
            if candidate == self.aux or candidate.is_relative_to(self.aux):
                no_link(candidate)
        stem = 'fdg_round_completed_' + identity
        archive = transport / (stem + '.tar.gz')
        manifest_path, proof_path = transport / (stem + '.manifest.json'), transport / (stem + '.proof.json')
        if archive.exists():
            no_link(archive)
            verified = verify_tar(archive, files, self.lock_relative, self.lock_sha)
        else:
            handle, name = tempfile.mkstemp(prefix=stem + '.', suffix='.incoming', dir=transport)
            temporary = Path(name)
            with os.fdopen(handle, 'wb') as output:
                with gzip.GzipFile(filename='', fileobj=output, mode='wb', compresslevel=1, mtime=0) as zipped:
                    with tarfile.open(fileobj=zipped, mode='w|', format=tarfile.PAX_FORMAT) as bundle:
                        for relative, row in files.items():
                            source = safe_path(self.root, relative, must_exist=True)
                            info = tarfile.TarInfo(relative)
                            info.size, info.mode, info.mtime = row['bytes'], 0o600, 0
                            with source.open('rb') as stream:
                                bundle.addfile(info, stream)
                output.flush()
                os.fsync(output.fileno())
            verified = verify_tar(temporary, files, self.lock_relative, self.lock_sha)
            atomic_replace(temporary, archive)
        for relative, row in files.items():
            path = safe_path(self.root, relative, must_exist=True)
            require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                    'SOURCE_CHANGED_DURING_COMPLETED_ARCHIVE_PACKING')
        for directory, original in self.directories:
            require(set(directory_files(self.root, directory)) == original,
                    'SOURCE_FILE_SET_CHANGED_DURING_COMPLETED_ARCHIVE_PACKING')
        atomic_bytes(manifest_path, payload, immutable=True)
        proof = dict(status='VERIFIED_COMPLETE_PRIVATE_ROUND_ARCHIVE', stage=STAGE,
            scientific_lock_sha256=self.lock_sha, manifest_sha256=identity, archive_sha256=sha(archive),
            archive_bytes=archive.stat().st_size, member_count=verified, member_bytes=manifest['member_bytes'],
            helper_sha256=manifest['helper_sha256'], source_files_SHA_rechecked_after_pack=True,
            tensor_or_array_deserializations=0, source_mutations_or_deletions=0)
        atomic_bytes(proof_path, encoded(proof), immutable=True)
        ready = dict(status='READY_PRIVATE_ROUND_ARCHIVE', stage=STAGE, scientific_lock_sha256=self.lock_sha,
            archive_path=str(archive), archive_basename=archive.name,
            manifest_path=str(manifest_path), manifest_basename=manifest_path.name,
            proof_path=str(proof_path), proof_basename=proof_path.name,
            archive_sha256=proof['archive_sha256'], archive_bytes=proof['archive_bytes'],
            manifest_sha256=identity, proof_sha256=sha(proof_path), member_count=verified)
        ready_path = transport / (stem + '.ready.json')
        atomic_bytes(ready_path, encoded(ready), immutable=True)
        return dict(ready, ready_path=str(ready_path), atomic_replace_winerror5_retries=RETRIES['winerror5'])


def install(archive_root, ready_file, expected_lock=LOCK_SHA):
    no_link(Path(archive_root).absolute())
    no_link(Path(ready_file).absolute())
    archive_root, ready_file = resolved(archive_root), resolved(ready_file)
    no_link(ready_file)
    ready = read(ready_file)
    require(ready['status'] == 'READY_PRIVATE_ROUND_ARCHIVE' and ready['stage'] == STAGE
            and ready['scientific_lock_sha256'] == expected_lock, 'AUTHENTICATED_ROUND_READY_METADATA_REQUIRED')
    files = {}
    for kind, suffix in (('archive', '.tar.gz'), ('manifest', '.manifest.json'), ('proof', '.proof.json')):
        name = ready[kind + '_basename']
        require(re.fullmatch(r'fdg_round_completed_[0-9a-f]{64}' + re.escape(suffix), name),
                'EXPECTED_DOWNLOADED_ROUND_ARCHIVE_BASENAME_REQUIRED')
        path = ready_file.parent / name
        no_link(path)
        require(path.is_file(), 'DOWNLOADED_ROUND_BUNDLE_COMPONENT_MISSING')
        files[kind] = path
    require(sha(files['manifest']) == ready['manifest_sha256'] and sha(files['proof']) == ready['proof_sha256']
            and sha(files['archive']) == ready['archive_sha256']
            and files['archive'].stat().st_size == ready['archive_bytes'], 'DOWNLOADED_ROUND_BUNDLE_SHA_OR_SIZE_CHANGED')
    manifest, proof = read(files['manifest']), read(files['proof'])
    require(manifest['status'] == 'COMPLETE_PRIVATE_ROUND_ARTIFACT_MANIFEST'
            and manifest['stage'] == proof['stage'] == STAGE
            and manifest['scientific_lock']['sha256'] == proof['scientific_lock_sha256'] == expected_lock,
            'DOWNLOADED_SCIENTIFIC_LOCK_IDENTITY_CHANGED')
    for key in ('archive_sha256', 'archive_bytes', 'manifest_sha256', 'member_count'):
        require(proof[key] == ready[key], 'READY_AND_EXTERNAL_PROOF_DISAGREE')
    require(proof['member_bytes'] == manifest['member_bytes'] == sum(row['bytes'] for row in manifest['files'].values()),
            'PRIVATE_BUNDLE_TOTAL_BYTES_CHANGED')
    require(len(manifest['files']) == ready['member_count'], 'PRIVATE_BUNDLE_MEMBER_COUNT_CHANGED')
    lock_relative = manifest['scientific_lock']['path']
    _, archived_lock = verify_tar(files['archive'], manifest['files'], lock_relative, expected_lock, return_lock=True)
    require(manifest['scientific_lock']['code_files'] == len(archived_lock['code_sha256'])
            and manifest['scientific_lock']['artifacts'] == len(archived_lock['artifact_sha256']),
            'DECLARED_AND_ACTUAL_SCIENTIFIC_LOCK_COUNTS_DISAGREE')
    receipt_path = archive_root / 'PRIVATE_ROUND_INSTALLATION_RECEIPT.json'
    no_link(receipt_path)
    if receipt_path.exists():
        require(read(receipt_path)['archive_sha256'] == ready['archive_sha256'], 'DIFFERENT_ARCHIVE_REQUIRES_SEPARATE_VERSIONED_ROOT')
    project = archive_root / 'project'
    for relative, row in manifest['files'].items():
        path = safe_path(project, relative)
        if path.exists():
            require(path.is_file() and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                    'DIFFERENT_EXISTING_PRIVATE_PROJECT_FILE_' + relative)
    restored = 0
    with tarfile.open(files['archive'], 'r:gz') as bundle:
        for member in bundle:
            destination = safe_path(project, member.name)
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(prefix=destination.name + '.', suffix='.incoming', dir=destination.parent)
            temporary, digest, count = Path(name), hashlib.sha256(), 0
            with bundle.extractfile(member) as source, os.fdopen(handle, 'wb') as output:
                for block in iter(lambda: source.read(BLOCK), b''):
                    output.write(block)
                    digest.update(block)
                    count += len(block)
                output.flush()
                os.fsync(output.fileno())
            row = manifest['files'][member.name]
            require(count == row['bytes'] and digest.hexdigest() == row['sha256'], 'PRIVATE_MEMBER_CHANGED_DURING_RESTORE')
            atomic_replace(temporary, destination)
            restored += 1
    for relative, row in manifest['files'].items():
        destination = safe_path(project, relative, must_exist=True)
        require(destination.stat().st_size == row['bytes'] and sha(destination) == row['sha256'],
                'RESTORED_PRIVATE_PROJECT_SHA_CHANGED')
    receipt = dict(status='VERIFIED_COMPLETE_PRIVATE_ROUND_INSTALLATION', stage=STAGE,
        scientific_lock_sha256=expected_lock, archive_sha256=ready['archive_sha256'],
        manifest_sha256=ready['manifest_sha256'], files_verified=len(manifest['files']),
        files_restored_this_invocation=restored, bytes_verified=manifest['member_bytes'],
        scientific_code_files=len(archived_lock['code_sha256']), scientific_artifacts=len(archived_lock['artifact_sha256']),
        atomic_replace_winerror5_retries_before_receipt_write=RETRIES['winerror5'],
        tensor_or_array_deserializations=0, original_source_files_deleted=0)
    archive_root.mkdir(parents=True, exist_ok=True)
    metadata = archive_root / 'metadata'
    no_link(metadata)
    for path in (files['manifest'], files['proof'], ready_file):
        destination = metadata / path.name
        no_link(destination)
        atomic_bytes(destination, path.read_bytes(), immutable=True)
    payload = encoded(receipt)
    receipt_sha = hashlib.sha256(payload).hexdigest()
    atomic_bytes(safe_path(archive_root, 'metadata/installation_receipts/' + receipt_sha + '.json'),
                 payload, immutable=True)
    atomic_bytes(receipt_path, payload)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('pack')
    pack.add_argument('--root', type=Path, required=True)
    pack.add_argument('--aux', type=Path, required=True)
    pack.add_argument('--require-extra', action='append', default=[])
    pack.add_argument('--expected-lock', default=LOCK_SHA)
    restore = commands.add_parser('install')
    restore.add_argument('--archive-root', type=Path, required=True)
    restore.add_argument('--ready-file', type=Path, required=True)
    restore.add_argument('--expected-lock', default=LOCK_SHA)
    args = parser.parse_args()
    result = (CompletedPack(args.root, args.aux, args.expected_lock).pack(args.require_extra)
              if args.command == 'pack' else install(args.archive_root, args.ready_file, args.expected_lock))
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()


