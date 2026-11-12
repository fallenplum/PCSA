"""Restore authenticated Python sources into a user-specified project ROOT."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_path(root, relative, *, existing=False):
    parsed = PurePosixPath(relative)
    require(not parsed.is_absolute() and '..' not in parsed.parts and '\\' not in relative
            and ':' not in relative and parsed.suffix == '.py', 'SAFE_RELATIVE_PYTHON_MEMBER_REQUIRED')
    path = root / Path(*parsed.parts)
    require(path.is_relative_to(root), 'CODE_MEMBER_OUTSIDE_DECLARED_ROOT')
    for candidate in (path,) + tuple(path.parents):
        if candidate == root or candidate.is_relative_to(root):
            require(not candidate.is_symlink(), 'CODE_MATERIALIZATION_SYMLINK_FORBIDDEN')
            if candidate.exists():
                attributes = getattr(candidate.lstat(), 'st_file_attributes', 0)
                require(not attributes & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024),
                        'CODE_MATERIALIZATION_REPARSE_POINT_FORBIDDEN')
    require(not existing or path.is_file(), 'AUTHENTICATED_CODE_SOURCE_MISSING')
    return path


def materialize(package, destination):
    package, destination = Path(package).resolve(), Path(destination).resolve()
    repository = package.parents[1]
    manifest = json.loads((package / 'CODE_MANIFEST.json').read_text(encoding='utf-8'))
    rows = dict(manifest['code'])
    analysis_pending = []
    analysis_installed = 0
    analysis_manifest_path = package / 'POST_LOCK_ANALYSIS_MANIFEST.json'
    if analysis_manifest_path.exists():
        analysis = json.loads(analysis_manifest_path.read_text(encoding='utf-8'))
        names = {'source_matched_gradient_revision.py', 'analyze_local_only.py',
                 'evaluate_historical_central.py', 'summarize_source_conflicts.py'}
        require(set(analysis['tools']) == names
                and analysis['training_code_manifest_sha256'] == sha(package / 'CODE_MANIFEST.json'),
                'FIXED_POST_LOCK_ANALYSIS_AND_TRAINING_MANIFEST_REQUIRED')
        for name, row in analysis['tools'].items():
            if row['status'] == 'PENDING_SOURCE_NOT_YET_AVAILABLE':
                analysis_pending.append(name)
                continue
            relative = 'analysis/srsr_federated_domain_generalization_f0_v1/' + name
            require(row['status'] == 'SOURCE_AVAILABLE_SHA_AUTHENTICATED'
                    and row['install_path'] == relative
                    and row['source_sha256'] == row['public_sha256']
                    and row['public_path'] == 'code/post_lock_analysis/' + name
                    and row['repository_source'] == package.relative_to(repository).as_posix() + '/' + row['public_path']
                    and relative not in rows, 'AUTHENTICATED_FIXED_POST_LOCK_ANALYSIS_REQUIRED')
            rows[relative] = dict(repository_source=row['repository_source'], sha256=row['public_sha256'])
            analysis_installed += 1
    pending = []
    for relative, row in rows.items():
        require(PurePosixPath(relative).parts[0] in ('scripts', 'src', 'analysis'),
                'REGISTERED_PROJECT_CODE_PREFIX_REQUIRED')
        source = safe_path(repository, row['repository_source'], existing=True)
        require(PurePosixPath(row['repository_source']).parts[:1] == ('research',)
                and '/code/' in row['repository_source'], 'BUNDLED_RESEARCH_CODE_SOURCE_REQUIRED')
        require(sha(source) == row['sha256'], 'AUTHENTICATED_PYTHON_SOURCE_SHA_CHANGED')
        target = safe_path(destination, relative)
        if target.exists():
            require(target.is_file() and sha(target) == row['sha256'],
                    'DIFFERENT_EXISTING_PROJECT_CODE_' + relative)
        pending.append((source, target, row['sha256']))
    # Every source and every existing destination passes before the first copy.
    copied = 0
    for source, target, expected in pending:
        if target.exists():
            continue
        safe_path(destination, target.relative_to(destination).as_posix())
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=target.name + '.', suffix='.incoming', dir=target.parent)
        temporary = Path(name)
        with source.open('rb') as input_stream, os.fdopen(handle, 'wb') as output:
            for block in iter(lambda: input_stream.read(1024 * 1024), b''):
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        require(sha(temporary) == expected, 'COPIED_PYTHON_SOURCE_SHA_CHANGED')
        os.replace(temporary, target)
        copied += 1
    for _, target, expected in pending:
        require(sha(target) == expected, 'FINAL_MATERIALIZED_CODE_SHA_CHANGED')
    return dict(status='TRAINING_CODE_MATERIALIZED_ANALYSIS_PENDING' if analysis_pending
                else 'ALL_REGISTERED_PYTHON_SOURCES_MATERIALIZED', files_verified=len(pending),
                training_files_verified=len(manifest['code']), post_lock_analysis_files_verified=analysis_installed,
                pending_analysis_sources=sorted(analysis_pending), files_copied=copied,
                data_or_weight_downloads=0, project_non_code_files_changed=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(materialize(Path(__file__).resolve().parent, args.destination)))


if __name__ == '__main__':
    main()
