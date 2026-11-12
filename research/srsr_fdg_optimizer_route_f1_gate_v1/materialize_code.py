"""Restore 204 authenticated sources and three post-training tools into ROOT.

Only registered Python files and their JSON manifests are read. This command
does not run training, Git, SSH, data downloads, or checkpoint deserialization.

Restored code needs the authorized private E-project artifacts before it can
run, including client data, scaler and registry records, canonical untrained
initializers, and bound source checkpoints/results. This tool supplies code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import time


STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
MODULE = 'scripts/srsr_fdg_optimizer_gate_v1/'
POST_TOOLS = ('source_mechanism_runner.py', 'finish_registered_round.py', 'evaluate_completed.py')
LEGACY_ANALYSIS_STAGE = 'viq_only_10lodo_representation_head_mechanism_v1'
LEGACY_ANALYSIS_NAMES = ('check_rlinear_algebra.py', 'flow_rate_diagnostics.py', 'flow_state_capture.py',
                         'legacy_head_anchor_score.py', 'score_mechanism_study.py',
                         'test_flow_rate_diagnostics.py', 'test_score_mechanism_study.py')
LEGACY_ANALYSIS_FILES = frozenset('analysis/' + LEGACY_ANALYSIS_STAGE + '/' + name
                                  for name in LEGACY_ANALYSIS_NAMES)
LEGACY_REPOSITORY_PREFIX = 'research/srsr_representation_head_mechanism_v1/code/'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def no_link(path):
    require(not path.is_symlink(), 'CODE_MATERIALIZATION_SYMLINK_FORBIDDEN')
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return
    attributes = getattr(metadata, 'st_file_attributes', 0)
    require(not attributes & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024),
            'CODE_MATERIALIZATION_REPARSE_POINT_FORBIDDEN')


def checked_root(value, *, existing=False):
    path = Path(value).absolute()
    for candidate in (path,) + tuple(path.parents):
        no_link(candidate)
    path = path.resolve()
    require(not existing or path.is_dir(), 'EXISTING_CODE_ROOT_REQUIRED')
    return path


def parsed_relative(value):
    require(isinstance(value, str) and value and '\\' not in value and ':' not in value,
            'SAFE_RELATIVE_CODE_PATH_REQUIRED')
    parsed = PurePosixPath(value)
    require(not parsed.is_absolute() and '..' not in parsed.parts and parsed.as_posix() == value,
            'SAFE_RELATIVE_CODE_PATH_REQUIRED')
    return parsed


def safe_path(root, relative, *, existing=False):
    parsed = parsed_relative(relative)
    path = root / Path(*parsed.parts)
    require(path.is_relative_to(root), 'CODE_MEMBER_OUTSIDE_DECLARED_ROOT')
    for candidate in (path,) + tuple(path.parents):
        if candidate == root or candidate.is_relative_to(root):
            no_link(candidate)
    require(not existing or path.is_file(), 'AUTHENTICATED_SOURCE_FILE_MISSING')
    return path


def unique_object(pairs):
    result = {}
    for name, value in pairs:
        require(name not in result, 'DUPLICATE_MANIFEST_KEY')
        result[name] = value
    return result


def manifest(package, name):
    path = safe_path(package, name, existing=True)
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique_object)


def repository_root(package, supplied=None):
    if supplied is not None:
        return checked_root(supplied, existing=True)
    for candidate in package.parents:
        if candidate / 'research' / STAGE == package:
            return checked_root(candidate, existing=True)
    raise ValueError('REPOSITORY_ROOT_NOT_FOUND_USE_EXPLICIT_REPOSITORY_ARGUMENT')


def expected_hash(value):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value),
            'EXACT_LOWERCASE_SHA256_REQUIRED')
    return value


def plan_sources(package, repository, destination):
    training = manifest(package, 'CODE_MANIFEST.json')
    code = training.get('code')
    require(isinstance(code, dict) and len(code) == 204 and training.get('inherited_files') == 191
            and training.get('new_files') == 13, 'EXACT204_SCIENTIFIC_SOURCES_191_INHERITED_13_NEW_REQUIRED')
    planned, new_count, legacy_analysis = {}, 0, set()
    package_source = ('research', STAGE, 'code')
    for relative, row in sorted(code.items()):
        target_parts = parsed_relative(relative)
        ordinary_source = len(target_parts.parts) >= 2 and target_parts.parts[0] in ('scripts', 'src')
        require((ordinary_source or relative in LEGACY_ANALYSIS_FILES) and target_parts.suffix == '.py',
                'SCIENTIFIC_DESTINATION_MUST_BE_REGISTERED_PYTHON_PATH')
        require(isinstance(row, dict), 'NAMED_SCIENTIFIC_SOURCE_RECORD_REQUIRED')
        source_parts = parsed_relative(row.get('repository_source'))
        require(len(source_parts.parts) >= 5 and source_parts.parts[0] == 'research'
                and source_parts.parts[2] == 'code' and source_parts.parts[3:] == target_parts.parts,
                'REGISTERED_REPOSITORY_RESEARCH_CODE_SOURCE_REQUIRED')
        if relative in LEGACY_ANALYSIS_FILES:
            require(source_parts.as_posix() == LEGACY_REPOSITORY_PREFIX + relative,
                    'REGISTERED_INHERITED_ANALYSIS_SOURCE_PACKAGE_REQUIRED')
            legacy_analysis.add(relative)
        if source_parts.parts[:3] == package_source:
            require(relative.startswith(MODULE), 'NEW_SCIENTIFIC_MODULE_DESTINATION_CHANGED')
            new_count += 1
        source = safe_path(repository, source_parts.as_posix(), existing=True)
        payload = source.read_bytes()
        expected = expected_hash(row.get('sha256'))
        require(digest(payload) == expected, 'AUTHENTICATED_SCIENTIFIC_SOURCE_SHA_CHANGED/' + relative)
        planned[relative] = dict(source=source, payload=payload, sha256=expected,
                                 target=safe_path(destination, relative), kind='scientific')
    require(new_count == 13, 'EXACT13_SCIENTIFIC_FILES_FROM_CURRENT_PACKAGE_REQUIRED')
    require(legacy_analysis == LEGACY_ANALYSIS_FILES, 'EXACT_SEVEN_REGISTERED_INHERITED_ANALYSIS_FILES_REQUIRED')
    post = manifest(package, 'POST_TRAINING_CODE_MANIFEST.json')
    entries = post.get('code_sha256')
    require(isinstance(entries, dict) and set(entries) == set(POST_TOOLS)
            and post.get('training_code_unchanged') is True,
            'EXACT_THREE_REGISTERED_POST_TRAINING_TOOLS_REQUIRED')
    for name in POST_TOOLS:
        relative = 'analysis/' + STAGE + '/' + name
        require(relative not in planned, 'SCIENTIFIC_AND_POST_TRAINING_DESTINATION_COLLISION')
        source = safe_path(package, 'code/post_training/' + name, existing=True)
        payload = source.read_bytes()
        expected = expected_hash(entries[name])
        require(digest(payload) == expected, 'AUTHENTICATED_POST_TRAINING_SOURCE_SHA_CHANGED/' + name)
        planned[relative] = dict(source=source, payload=payload, sha256=expected,
                                 target=safe_path(destination, relative), kind='post_training')
    # All source hashes and every destination are checked before any copy.
    for relative, row in planned.items():
        target = row['target']
        if target.exists():
            require(target.is_file() and digest(target.read_bytes()) == row['sha256'],
                    'DIFFERENT_EXISTING_PROJECT_CODE/' + relative)
    return planned


def install_file(destination, relative, row):
    target = safe_path(destination, relative)
    if target.exists():
        require(target.is_file() and digest(target.read_bytes()) == row['sha256'],
                'DIFFERENT_EXISTING_PROJECT_CODE/' + relative)
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_path(destination, relative)
    handle, name = tempfile.mkstemp(prefix=target.name + '.', suffix='.incoming', dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(row['payload'])
            stream.flush()
            os.fsync(stream.fileno())
        require(digest(temporary.read_bytes()) == row['sha256'], 'COPIED_CODE_SHA_CHANGED')
        # Windows rename refuses an existing destination. POSIX hard-link
        # publication provides the same no-overwrite behavior.
        for retry in range(51):
            try:
                if os.name == 'nt':
                    os.rename(temporary, target)
                else:
                    os.link(temporary, target)
                break
            except FileExistsError:
                require(target.is_file() and digest(target.read_bytes()) == row['sha256'],
                        'DIFFERENT_CONCURRENT_PROJECT_CODE/' + relative)
                return False
            except OSError as error:
                if getattr(error, 'winerror', None) != 5 or retry == 50:
                    raise
                time.sleep(.1)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def materialize(package, destination, repository=None):
    package = checked_root(package, existing=True)
    repository = repository_root(package, repository)
    destination = checked_root(destination)
    planned = plan_sources(package, repository, destination)
    copied = sum(install_file(destination, relative, row) for relative, row in planned.items())
    for relative, row in planned.items():
        target = safe_path(destination, relative, existing=True)
        require(digest(target.read_bytes()) == row['sha256'], 'FINAL_MATERIALIZED_CODE_SHA_CHANGED/' + relative)
    return dict(status='ALL204_SCIENTIFIC_AND_THREE_POST_TRAINING_SOURCES_MATERIALIZED',
        scientific_files_verified=204, inherited_scientific_files=191, new_scientific_files=13,
        inherited_analysis_files_verified=len(LEGACY_ANALYSIS_FILES),
        post_training_files_verified=3, files_verified=len(planned), files_copied=copied,
        data_or_checkpoint_files_read_or_changed=0, git_or_ssh_or_training_operations=0,
        private_artifacts_required='authorized_private_project_client_data_scalers_registry_canonical_initializers_and_source_artifacts')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--repository', type=Path)
    args = parser.parse_args()
    result = materialize(Path(__file__).resolve().parent, args.destination, args.repository)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
