"""Read source worker receipts and logs without opening arrays or weights."""
import argparse
import base64
import contextlib
import io
import json
from pathlib import Path
import shutil
import time


def snapshot(root):
    stage = 'srsr_fdg_optimizer_route_f1_gate_v1'
    private, public = root / '.cache' / stage, root / 'results' / stage
    def read(path):
        return json.loads(path.read_text()) if path.exists() else {}
    controller, finish = read(private / 'CONTROLLER.json'), read(private / 'FINISH_STATUS.json')
    last = {}
    for path in (private / 'logs').glob('*.log'):
        lines = path.read_text(errors='replace').splitlines()
        for line in reversed(lines):
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if 'unit' in row and 'round' in row:
                last[row['unit']] = row
                break
    rounds = [row['round'] for row in last.values()]
    proxies = [read(path) for path in (public / 'proxies').glob('*.json')]
    result = dict(status=controller.get('status', 'NOT_STARTED'), finish=finish.get('status', 'NOT_STARTED'),
        source_proxies=sum(row.get('status') == 'COMPLETE' and not row.get('phase', '').startswith('generic')
                           for row in proxies),
        generic_source_proxies=sum(row.get('status') == 'COMPLETE' and row.get('phase', '').startswith('generic')
                                   for row in proxies),
        formal_models=sum(read(path).get('status') == 'COMPLETE' for path in (public / 'fits').glob('*.json')),
        active_workers=controller.get('active_workers', 0), worker_attempts=len(controller.get('attempts', [])),
        failed_worker_attempts=sum(row.get('exit_code') not in (None, 0) for row in controller.get('attempts', [])),
        completed_round_range=[min(rounds), max(rounds)] if rounds else None,
        gradient_batches_completed_round_lower_bound=sum(row['gradient_equivalents'] for row in last.values()),
        target_receipts=len(list((public / 'evaluations').glob('*.json'))),
        snapshot_unix=time.time(), metadata_only=True)
    storage = read(private / 'LOCAL_CHECKPOINT_STORAGE.json')
    if storage:
        result['checkpoint_storage'] = storage['status']
        result['local_storage_free_bytes'] = shutil.disk_usage(storage['fast_root']).free
        result['local_storage_reserve_bytes'] = storage['reserve_bytes']
        result['local_storage_below_reserve'] = result['local_storage_free_bytes'] < storage['reserve_bytes']
    active_ages = []
    for attempt in controller.get('attempts', []):
        if attempt.get('exit_code') is not None:
            continue
        path = private / 'logs' / (attempt['unit'] + '.log')
        modified = path.stat().st_mtime if path.exists() else attempt['started_unix']
        active_ages.append((max(0., time.time() - modified), attempt['unit']))
    if active_ages:
        age, unit = max(active_ages)
        result['max_active_log_age_seconds'] = age
        result['oldest_active_log_unit'] = unit
    print(json.dumps(result, separators=(',', ':')), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--line-protocol', action='store_true')
    arguments = parser.parse_args()
    if arguments.line_protocol:
        with contextlib.redirect_stdout(io.StringIO()):
            result = snapshot(arguments.root)
        encoded = base64.b64encode(json.dumps(result).encode()).decode()
        print('FDG_META_BEGIN', flush=True)
        for start in range(0, len(encoded), 40):
            print('FDG_META:' + encoded[start:start + 40], flush=True)
        print('FDG_META_END', flush=True)
    else:
        snapshot(arguments.root)
