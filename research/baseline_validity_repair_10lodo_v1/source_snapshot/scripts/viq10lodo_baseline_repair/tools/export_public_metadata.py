"""Export an explicit allowlist of aggregate source/evaluation metadata."""
import argparse
import json
from pathlib import Path
import tarfile


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.project.resolve()
    stage='viq_only_10lodo_baseline_validity_repair_v1'
    patterns=(f'configs/{stage}/arms/*.json',f'configs/{stage}/SPEC.json',
              f'report/{stage}/arm_locks/*.json',
              f'results/{stage}/fits/*.json',f'results/{stage}/acceptance/*.json',
              f'results/{stage}/evaluation_receipts/*.json',
              f'results/{stage}/source_replay_receipts/*.json',
              f'results/{stage}/SOURCE_REUSE_AUTHENTICATION.json',
              f'results/{stage}/LIVE_PROGRESS.json',
              f'results/{stage}/ALL_SOURCE_SELECTIONS_SEALED.json',
              f'results/{stage}/SOURCE_TRAINING_MATRIX_COMPLETE.json',
              f'results/{stage}/FINALIZE_PROGRESS.json',
              f'results/{stage}/EVALUATION_MATRIX_COMPLETE.json',
              f'results/{stage}/REPORT_BUILD_STATUS.json',
              f'results/{stage}/numerical_compat/*.json',
              f'results/{stage}/final_aggregates/*.json',
              f'results/{stage}/final_aggregates/*.csv',
              f'results/{stage}/final_aggregates/FINAL_REPORT_ZH.md',
              'scripts/viq10lodo_baseline_repair/*.py',
              'scripts/viq10lodo_baseline_repair/official_models/*.py',
              'scripts/viq10lodo_baseline_repair/official_models/vendor/SOURCE_MANIFEST.json',
              'scripts/viq10lodo_baseline_repair/tools/*.py')
    files={path for pattern in patterns for path in root.glob(pattern) if path.is_file()}
    for lock_path in root.glob(f'report/{stage}/arm_locks/*.json'):
        lock=json.loads(lock_path.read_text())
        for relative in lock.get('code_sha256',{}):
            path=(root/relative).resolve()
            if (path.is_relative_to(root/'scripts') and path.suffix=='.py'
                    and path.is_file() and 'vendor' not in path.parts):
                files.add(path)
    files=sorted(files)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.output.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz') as archive:
        for path in files:
            archive.add(path,arcname=str(path.relative_to(root)))
    temporary.replace(args.output)
    print('PUBLIC_METADATA_EXPORTED',len(files),args.output.stat().st_size,flush=True)
