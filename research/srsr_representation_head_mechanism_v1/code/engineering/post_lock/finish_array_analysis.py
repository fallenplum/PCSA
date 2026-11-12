"""Run the fixed A/C array analyses after all registered target predictions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--aux', type=Path, required=True)
    args = parser.parse_args()
    stage = 'viq_only_10lodo_representation_head_mechanism_v1'
    status_path = args.aux / 'ARRAY_ANALYSIS_PIPELINE_STATUS.json'

    def record(phase, status, **details):
        row = dict(phase=phase, status=status, unix=time.time(), **details)
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(row, indent=2) + '\n', encoding='utf-8')
        temporary.replace(status_path)
        print(json.dumps(row), flush=True)

    def run(phase, argv):
        record(phase, 'RUNNING')
        with (args.aux / (phase + '.log')).open('ab') as stream:
            subprocess.run([sys.executable, *map(str, argv)], cwd=args.root,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        record(phase, 'COMPLETE')

    try:
        record('WAIT_REGISTERED_TARGETS', 'RUNNING')
        while True:
            path = args.aux / 'FINISH_PIPELINE_STATUS.json'
            state = json.loads(path.read_text())
            if state['status'] == 'FAILED':
                raise RuntimeError('REGISTERED_PREDICTION_PIPELINE_REQUIRES_RECOVERY')
            if (state['status'] == 'COMPLETE'
                    and state['phase'] == 'ALL_REGISTERED_TARGET_PREDICTIONS'):
                break
            time.sleep(10)
        manifest = args.aux / 'C_TARGET_MANIFEST_PRIVATE.json'
        run('assemble_c_target', [args.aux / 'assemble_final_manifest.py', 'c-target',
                                 '--root', args.root, '--output', manifest])
        run('c_target_analysis', [args.root / 'analysis' / stage / 'flow_rate_diagnostics.py',
             '--manifest', manifest, '--role', 'target', '--public-output',
             args.root / 'results' / stage / 'C_TARGET', '--private-output',
             args.root / '.cache' / stage / 'flow_analysis/target'])
        run('a_target_analysis', [args.aux / 'score_anchor_probes.py', '--role', 'target',
             '--root', args.root, '--public-output', args.root / 'results' / stage / 'A_TARGET',
             '--private-output', args.root / '.cache' / stage / 'anchor_analysis/target'])
        record('FIXED_A_C_ANALYSES', 'COMPLETE', target_model_units=30,
               anchor_target_contexts=90, new_neural_fits=0)
    except BaseException as error:
        record('ARRAY_ANALYSIS', 'FAILED', exception=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
