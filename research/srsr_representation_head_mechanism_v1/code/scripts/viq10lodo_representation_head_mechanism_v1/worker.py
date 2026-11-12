"""One bounded cache, source-fit or target-evaluation attempt."""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import traceback

from . import common as c


PHASES = ('cache-source', 'source', 'cache-target', 'target')


def run(unit, phase):
    c.math_flags()
    if phase == 'cache-source':
        from .collector import collect
        collect(unit, 'train')
        collect(unit, 'val')
    elif phase == 'source':
        c.verify_lock()
        from .train import fit
        from .evaluate import replay_source
        fit(unit)
        replay_source(unit)
    elif phase == 'cache-target':
        c.verify_source_seal()
        from .prepare import supervision
        from .collector import collect
        lock = c.supervision_path(unit['fold'], 'test').with_suffix('.prepare.lock')
        lock.parent.mkdir(parents=True, exist_ok=True)
        with c.process_lock(lock):
            supervision(unit['fold'], 'test')
        collect(unit, 'test')
    elif phase == 'target':
        c.verify_source_seal()
        from .evaluate import evaluate_target
        evaluate_target(unit)
    else:
        raise ValueError('REGISTERED_WORKER_PHASE_REQUIRED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=PHASES, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--attempt', type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    units = c.encoder_units() if args.phase.startswith('cache-') else c.units()
    unit = next(row for row in units if row['name'] == args.name)
    began = time.time()
    identity = args.phase + '__' + unit['name'] + '__attempt' + str(args.attempt) + '__pid' + str(os.getpid())
    try:
        run(unit, args.phase)
        from .controller import verified_completion
        proof = verified_completion(unit, args.phase)
        if proof is None:
            raise RuntimeError('WORKER_RETURNED_WITHOUT_VERIFIED_COMPLETION')
        c.write(c.PRIVATE / 'worker_attempts' / (identity + '.json'), dict(
            status='COMPLETE_WORKER_ATTEMPT', phase=args.phase, unit=unit, attempt=args.attempt,
            pid=os.getpid(), began_unix=began, ended_unix=time.time(), completion=proof))
        print('COMPLETE_WORKER_ATTEMPT', args.phase, unit['name'], args.attempt, flush=True)
    except Exception as error:
        private_path = c.PRIVATE / 'worker_attempts' / (identity + '_failure.json')
        c.write(private_path, dict(status='FAILED_WORKER_ATTEMPT', phase=args.phase, unit=unit,
            attempt=args.attempt, pid=os.getpid(), began_unix=began, ended_unix=time.time(),
            exception=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        c.write(c.PUBLIC / 'failures' / (identity + '.json'), dict(
            status='FAILED_WORKER_ATTEMPT', phase=args.phase, unit=unit, attempt=args.attempt,
            exception=type(error).__name__, private_failure_sha256=c.sha(private_path),
            error_message_sha256=hashlib.sha256(str(error).encode('utf-8')).hexdigest(),
            exact_traceback_retained_privately=True))
        raise


if __name__ == '__main__':
    main()
