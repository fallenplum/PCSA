"""Rebuild a separately located source tree from byte-authenticated snapshots."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct(output):
    public = Path(__file__).resolve().parent
    manifest = json.loads((public / 'DEPENDENCIES.json').read_text(encoding='utf-8'))
    output = Path(output).resolve()
    if output == public or output.is_relative_to(public):
        raise ValueError('SEPARATE_OUTPUT_TREE_REQUIRED')
    files = []
    for relative, expected in manifest['source_sha256'].items():
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('REPOSITORY_RELATIVE_DEPENDENCY_REQUIRED')
        source = public / 'source_snapshot' / path
        if relative.startswith('scripts/viq10lodo_mamba3_direct/'):
            source = public / 'code' / path.relative_to('scripts')
        if not source.is_file() or sha(source) != expected:
            raise ValueError('SOURCE_DEPENDENCY_SHA_MISMATCH:' + relative)
        files.append((source, output / path, expected))
    for relative, expected in manifest['config_sha256'].items():
        path = Path(relative)
        source = public / 'source_snapshot' / path
        if not source.is_file() or sha(source) != expected:
            raise ValueError('CONFIG_DEPENDENCY_SHA_MISMATCH:' + relative)
        files.append((source, output / path, expected))
    stage = 'viq_only_10lodo_mamba3_direct_v1'
    files.extend([(public / 'configs/SPEC.json', output / 'configs' / stage / 'SPEC.json', None),
                  (public / 'report/EXPERIMENT_LOCK.json', output / 'report' / stage / 'EXPERIMENT_LOCK.json', None),
                  (public / 'report/ENGINEERING_ACCEPTANCE.json', output / 'results' / stage / 'ENGINEERING_ACCEPTANCE.json', None),
                  (public / 'report/INITIALIZER_AUTHENTICATION.json', output / 'results' / stage / 'INITIALIZER_AUTHENTICATION.json', None)])
    lock = json.loads((public / 'report/EXPERIMENT_LOCK.json').read_text(encoding='utf-8'))
    mapping = {destination.relative_to(output).as_posix(): source for source, destination, expected in files}
    missing_code = set(lock['code_sha256']) - set(mapping)
    if missing_code:
        raise ValueError('LOCK_CODE_CLOSURE_INCOMPLETE:' + ','.join(sorted(missing_code)))
    for relative, expected in lock['code_sha256'].items():
        if sha(mapping[relative]) != expected:
            raise ValueError('LOCK_CODE_SHA_MISMATCH:' + relative)
    private_artifacts = []
    for relative, expected in lock['artifact_sha256'].items():
        if relative in mapping:
            if sha(mapping[relative]) != expected:
                raise ValueError('LOCK_PUBLIC_ARTIFACT_SHA_MISMATCH:' + relative)
        elif relative.startswith('.cache/'):
            private_artifacts.append(relative)
        else:
            raise ValueError('PUBLIC_LOCK_ARTIFACT_MISSING:' + relative)
    for source, destination, expected in files:
        if not destination.resolve().is_relative_to(output):
            raise ValueError('DESTINATION_OUTSIDE_OUTPUT_TREE')
        expected = expected or sha(source)
        if destination.exists() and sha(destination) != expected:
            raise ValueError('EXISTING_OUTPUT_CONFLICT:' + str(destination.relative_to(output)))
    for source, destination, expected in files:
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    return dict(status='PUBLIC_SOURCE_TREE_RECONSTRUCTED', files=len(files),
                all_lock_code_covered=True, lock_code_files=len(lock['code_sha256']),
                private_lock_artifacts_required=len(private_artifacts),
                private_data_restored=False, private_initializers_restored=False,
                official_repositories_cloned=False, optimizer_updates=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.output)))
