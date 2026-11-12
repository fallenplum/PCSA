"""Preserve completed engineering logs beside the immutable scientific data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--aux', type=Path, required=True)
    args = parser.parse_args()
    root, aux = args.root.resolve(), args.aux.resolve()
    stage = 'viq_only_10lodo_representation_head_mechanism_v1'
    private = root / '.cache' / stage
    for phase in ('SOURCE', 'CACHE_TARGET', 'TARGET'):
        value = json.loads((private / ('CONTROLLER_' + phase + '.json')).read_text())
        if value['status'] != 'COMPLETE' or value['failed']:
            raise RuntimeError('REGISTERED_PHASE_NOT_COMPLETE_' + phase)
    array_state = json.loads((aux / 'ARRAY_ANALYSIS_PIPELINE_STATUS.json').read_text())
    if array_state['status'] != 'COMPLETE' or array_state['phase'] != 'FIXED_A_C_ANALYSES':
        raise RuntimeError('FIXED_ARRAY_ANALYSIS_NOT_COMPLETE')
    destination = private / 'engineering_delivery'
    destination.mkdir(exist_ok=True)
    candidates = [path for path in aux.iterdir()
                  if path.is_file() and (path.suffix in ('.json', '.py', '.log', '.md')
                                        or path.name == 'source.tar.gz')]
    versions = aux / 'engineering_versions'
    if versions.is_dir():
        candidates.extend(versions.glob('*.py'))
    manifest = {}
    for source in sorted(candidates):
        if source.is_symlink() or not source.resolve().is_relative_to(aux):
            raise RuntimeError('ENGINEERING_SOURCE_ESCAPES_TASK_AUX')
        relative = source.relative_to(aux)
        target = destination / relative
        if not target.resolve().is_relative_to(destination.resolve()):
            raise RuntimeError('ENGINEERING_DESTINATION_ESCAPES_TASK')
        identity = sha(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha(target) != identity:
                raise RuntimeError('EXISTING_ENGINEERING_SNAPSHOT_DIFFERS_' + str(relative))
        else:
            temporary = target.with_name(target.name + '.incoming')
            shutil.copyfile(source, temporary)
            if sha(source) != identity or sha(temporary) != identity:
                raise RuntimeError('ENGINEERING_LOG_CHANGED_DURING_SNAPSHOT')
            temporary.replace(target)
        manifest[relative.as_posix()] = dict(sha256=identity, bytes=source.stat().st_size)
    result = dict(status='COMPLETE_POST_TRAINING_ENGINEERING_SNAPSHOT', files=manifest,
                  scientific_source_mutations=0, source_deletions=0,
                  target_used_for_model_selection=False)
    path = destination / 'ENGINEERING_SNAPSHOT_MANIFEST.json'
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=result['status'], files=len(manifest), manifest_sha256=sha(path))))


if __name__ == '__main__':
    main()
