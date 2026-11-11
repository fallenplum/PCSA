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
              f'results/{stage}/RESOURCE_SCHEDULING.json',
              f'results/{stage}/ENGINEERING_INCIDENT_SUMMARY.json',
              f'results/{stage}/numerical_compat/*.json',
              f'results/{stage}/failures/SAMBA_TARGET_FAILURE_EVIDENCE.json',
              f'results/{stage}/final_aggregates/*.json',
              f'results/{stage}/final_aggregates/*.csv',
              f'results/{stage}/final_aggregates/FINAL_REPORT_ZH.md',
              'scripts/viq10lodo_baseline_repair/*.py',
              'scripts/viq10lodo_baseline_repair/official_models/*.py',
              'scripts/viq10lodo_baseline_repair/official_models/vendor/SOURCE_MANIFEST.json',
              'scripts/viq10lodo_baseline_repair/tools/*.py')
    failure_files=(
        'COMPLETE_MODELS_OVERALL_METRICS.csv','COMPLETE_MODELS_DOMAIN_SEED_WINDOW_METRICS.csv',
        'COMPLETE_MODELS_WINDOW_METRICS.csv','COMPLETE_MODELS_SEED_SUMMARY.csv',
        'COMPLETE_MODELS_SEED_PAIRED_COMPARISONS.csv','COMPLETE_MODELS_SR111_PAIRED_COMPARISONS.csv',
        'COMPLETE_MODELS_DOMAIN_PAIRED_COMPARISONS.csv','COMPLETE_MODELS_SAME_CELL_NEAR_FAR.csv',
        'COMPLETE_MODELS_DOMAIN_SEED_WINDOW_PAIRS.csv','SAMBA29_DOMAIN_SEED_WINDOW_METRICS.csv',
        'SAMBA_TARGET_COVERAGE.csv','FAILURE_COMPARISON_SUMMARY.json',
        'SUCCESSFUL_ARRAY_REPLAY_AUTHENTICATION.json','FAILURE_EVIDENCE_SUMMARY.json',
        'STATISTICAL_PROTOCOL.json','FAILURE_REPORT_ZH.md','FAILURE_DELIVERY_MANIFEST.json',
    )
    patterns+=tuple(f'results/{stage}/failure_aggregates/{name}' for name in failure_files)
    files={path for pattern in patterns for path in root.glob(pattern) if path.is_file()}
    support_files=(
        'scripts/common_flow_state_encoder_factorial/common.py',
        'scripts/mamba_flow_fair_confirmation/common.py',
        'scripts/mamba_flow_fair_confirmation/replay.py',
        'scripts/signal_only_4lodo_epo/common.py',
        'scripts/signal_only_4lodo_epo/data.py',
        'scripts/self_reference_selection/common.py',
        'scripts/viq10lodo/io.py',
        'scripts/viq10lodo_extension/common.py',
        'scripts/self_reference_selection/views.py',
        'scripts/signal_only_4lodo_epo/model.py',
        'scripts/viq10lodo/cp_transformer.py',
        'src/models/battery_mamba_prefix_future/model.py',
        'scripts/viq10lodo/_cp_official_core.py',
        'scripts/viq10lodo/cp_official_sources.json',
        'scripts/viq10lodo/BATTERYLIFE_CPTRANSFORMER_LICENSE.txt',
        'scripts/viq10lodo_extension/_cpmlp_official_core.py',
        'scripts/viq10lodo_extension/cpmlp_official_sources.json',
        'scripts/viq10lodo_extension/BATTERYLIFE_CPMLP_LICENSE.txt',
        'scripts/viq10lodo_extension/patch_itransformer_official_sources.json',
        'scripts/viq10lodo_extension/BATTERYLIFE_PATCH_ITRANSFORMER_LICENSE.txt',
        'scripts/viq10lodo_extension/_timemixerpp_official.py',
        'scripts/viq10lodo_extension/_timemixerpp_official_configuration.py',
        'scripts/viq10lodo_extension/timemixerpp_official_sources.json',
        'scripts/viq10lodo_extension/TIMEMIXERPP_APACHE_LICENSE.txt',
    )
    for relative in support_files:
        path=root/relative
        if not path.is_file():
            raise FileNotFoundError('REGISTERED_PUBLIC_DEPENDENCY_MISSING_'+relative)
        files.add(path)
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
