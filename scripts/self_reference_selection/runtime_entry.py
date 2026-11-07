"""Record the actual Linux environment for each registered selection-routing job."""
import argparse
import json
from pathlib import Path
import time

from . import common as c
from scripts.normalized_clock_flow.runtime_entry import (
    require_linux_environment,
    runtime_environment,
    set_math_flags,
)


MODES = ('train', 'source_diagnostic', 'evaluate', 'acceptance')


def runtime_receipt(unit, mode, status, environment, private, **extra):
    name = unit['name'] if unit is not None else 'ACCEPTANCE'
    lock = c.REPORT / 'EXPERIMENT_LOCK.json'
    value = dict(
        status=status,
        unit=unit,
        mode=mode,
        environment=environment,
        lock_sha256=c.sha(lock) if lock.exists() else None,
        runtime_entry_sha256=c.sha(Path(__file__)),
        unix=time.time(),
        **extra,
    )
    private_path = c.PRIVATE / 'runtime_actual' / (name + '_' + mode + '.json')
    public_path = c.PUBLIC / 'runtime_actual' / (name + '_' + mode + '.json')
    c.write(private_path, dict(value, private_process_identity=private))
    c.write(public_path, dict(value, private_runtime_receipt_sha256=c.sha(private_path)))


def run_mode(mode, unit=None, *, device='cuda:0'):
    assert mode in MODES
    if mode != 'acceptance':
        assert unit in c.units(), 'REGISTERED_UNIT_REQUIRED'
        assert mode != 'train' or unit['action'] == 'new_train'
        c.verify_lock()
    set_math_flags()
    environment, private = runtime_environment()
    require_linux_environment(environment)
    runtime_receipt(unit, mode, 'STARTED', environment, private)
    try:
        if mode == 'train':
            from .train import fit
            result = fit(unit)
        elif mode == 'source_diagnostic':
            from .diagnostic import run
            result = run(unit)
        elif mode == 'evaluate':
            from .evaluate import eval_one
            result = eval_one(unit)
        else:
            from .acceptance import run
            result = run(device=device)
        after, private_after = runtime_environment()
        require_linux_environment(after)
        runtime_receipt(unit, mode, 'COMPLETE', after, private_after,
                        environment_unchanged=environment == after)
    except BaseException as error:
        runtime_receipt(unit, mode, 'FAILED_RETAINED', environment, private,
                        exception_type=type(error).__name__)
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--unit-json')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    unit = json.loads(args.unit_json) if args.unit_json else None
    assert (unit is None) == (args.mode == 'acceptance')
    run_mode(args.mode, unit, device=args.device)


if __name__ == '__main__':
    main()
