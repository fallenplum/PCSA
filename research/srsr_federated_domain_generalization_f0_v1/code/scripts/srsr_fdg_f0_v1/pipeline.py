"""Complete the bounded F0 source fits, diagnostics and held-out evaluation."""
import argparse
import json
import os
import subprocess
import sys
import time

from . import common as c


def run(gpus, slots):
    phases = [('source', ['controller', '--gpus', *map(str, gpus), '--slots-per-gpu', str(slots)]),
              ('source_diagnostics', ['diagnostics']), ('target_and_scoring', ['evaluate'])]
    status = dict(started_unix=time.time(), phases=[], status='RUNNING', target_used_for_selection=False)
    status_path = c.PRIVATE / 'PIPELINE.json'
    for name, arguments in phases:
        state = dict(phase=name, started_unix=time.time(), exit_code=None)
        status['phases'].append(state)
        c.write(status_path, status)
        environment = os.environ.copy()
        if name != 'source':
            environment['CUDA_VISIBLE_DEVICES'] = str(gpus[0])
        result = subprocess.run([sys.executable, '-u', '-m', 'scripts.srsr_fdg_f0_v1.' + arguments[0],
                                 *arguments[1:]], cwd=c.ROOT, env=environment, check=False)
        state.update(exit_code=result.returncode, finished_unix=time.time())
        if result.returncode or (name == 'source' and not (c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json').exists()):
            status['status'] = 'STOPPED_WITH_RECORDED_FAILURE'
            c.write(status_path, status)
            return 1
        c.write(status_path, status)
    status.update(status='COMPLETE_F0_REGISTERED_SCREENING', completed_unix=time.time())
    c.write(status_path, status)
    print(json.dumps(status), flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--slots-per-gpu', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    raise SystemExit(run(args.gpus, args.slots_per_gpu))
