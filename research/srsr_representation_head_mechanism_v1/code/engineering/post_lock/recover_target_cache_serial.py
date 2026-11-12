"""Recover cache-only shared-preparation lock contention in serial order."""
import json
import time
from pathlib import Path

from scripts.viq10lodo_representation_head_mechanism_v1 import common as c
from scripts.viq10lodo_representation_head_mechanism_v1.controller import verified_completion
from scripts.viq10lodo_representation_head_mechanism_v1.worker import run


def main():
    c.verify_source_seal()
    path = c.PRIVATE / 'CONTROLLER_CACHE_TARGET.json'
    original_bytes = path.read_bytes()
    state = json.loads(original_bytes)
    if state['active'] or state['status'] != 'FAILED':
        raise RuntimeError('QUIESCENT_FAILED_CACHE_PHASE_REQUIRED')
    backup = path.with_name('CONTROLLER_CACHE_TARGET_FAILED_ORIGINAL.json')
    if backup.exists():
        if backup.read_bytes() != original_bytes:
            raise RuntimeError('PRIOR_CACHE_FAILURE_SNAPSHOT_DIFFERS')
    else:
        backup.write_bytes(original_bytes)
    registry = {row['name']: row for row in c.encoder_units()}
    recovered = []
    for name, row in sorted(state['units'].items()):
        if row['status'] != 'FAILED':
            continue
        unit = registry[name]
        began = time.time()
        run(unit, 'cache-target')
        proof = verified_completion(unit, 'cache-target')
        if proof is None:
            raise RuntimeError('SERIAL_CACHE_RECOVERY_WITHOUT_COMPLETION')
        receipt = dict(status='COMPLETE_SERIAL_CACHE_ONLY_RECOVERY', unit=unit,
                       original_failed_attempts=len(row['attempts']), completion=proof,
                       reason='nonblocking_shared_fold_supervision_preparation_lock_contention',
                       new_optimizer_updates=0, neural_training_performed=False,
                       began_unix=began, ended_unix=time.time())
        c.write(c.PRIVATE / 'cache_recovery' / (name + '.json'), receipt)
        recovered.append(name)
        print(json.dumps(dict(status=receipt['status'], name=name)), flush=True)
    c.write(c.PUBLIC / 'CACHE_SERIAL_RECOVERY.json', dict(
        status='COMPLETE_CACHE_PREPARATION_LOCK_RECOVERY', recovered=recovered,
        original_failure_snapshot_sha256=c.sha(backup), formal_training_failures=0,
        new_optimizer_updates=0, scientific_lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
        scientific_code_changed=False))


if __name__ == '__main__':
    main()
