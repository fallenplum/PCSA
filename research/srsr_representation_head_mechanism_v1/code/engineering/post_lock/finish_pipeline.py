"""Continue the registered source-first matrix without changing scientific code."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PACKAGE = 'scripts.viq10lodo_representation_head_mechanism_v1'
STAGE = 'viq_only_10lodo_representation_head_mechanism_v1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--aux', type=Path, required=True)
    args = parser.parse_args()
    private = args.root / '.cache' / STAGE
    status_path = args.aux / 'FINISH_PIPELINE_STATUS.json'

    def record(phase, status, **details):
        row = dict(phase=phase, status=status, pid=os.getpid(), unix=time.time(), **details)
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(row, indent=2) + '\n', encoding='utf-8')
        temporary.replace(status_path)
        print(json.dumps(row), flush=True)

    def run(phase, arguments):
        record(phase, 'RUNNING')
        log_path = args.aux / (phase + '.log')
        with log_path.open('ab') as log:
            subprocess.run([sys.executable, '-m', *arguments], cwd=args.root,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        record(phase, 'COMPLETE')

    try:
        record('WAIT_SOURCE', 'RUNNING')
        while True:
            source = json.loads((private / 'CONTROLLER_SOURCE.json').read_text())
            if source['status'] == 'COMPLETE':
                if source['complete'] != 360 or source['failed'] != 0:
                    raise RuntimeError('SOURCE_MATRIX_COUNTS_INVALID')
                break
            if source['status'] in ('FAILED', 'INTERRUPTED_WITH_OWNED_WORKERS_RETAINED'):
                raise RuntimeError('SOURCE_CONTROLLER_REQUIRES_RECOVERY')
            time.sleep(10)
        run('seal_source', [PACKAGE + '.evaluate', '--phase', 'seal'])
        run('cache_target_controller', [PACKAGE + '.controller', '--phase', 'cache-target',
                                       '--workers', '16', '--per-gpu', '2'])
        run('anchor_probe_target', [PACKAGE + '.anchor_probes', 'target-all'])
        run('target_controller', [PACKAGE + '.controller', '--phase', 'target',
                                 '--workers', '16', '--per-gpu', '2'])
        record('ALL_REGISTERED_TARGET_PREDICTIONS', 'COMPLETE', new_source_fits=360,
               anchor_source_fits=900, target_predictions=360,
               target_anchor_contexts=90, scientific_code_changed=False)
    except BaseException as error:
        record('PIPELINE', 'FAILED', exception=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
