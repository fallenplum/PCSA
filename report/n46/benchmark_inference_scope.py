"""Post-hoc N46 resource accounting; does not select models or alter gates.

May run only after all 52 S-stage neural fits have DONE receipts and no
training process/manifest remains active. Reuses 16 selected checkpoints;
does not fit, score targets, or save any model weights.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import n46_common as c

HERE = Path(__file__).resolve().parent
VARIANTS = ('B0_SADT', 'B1_AUX_SADT', 'C_POOL', 'P_FULL')
BATCH_SIZES = (1, 32)
WARMUP = 3
REPEATS = 10


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def run_command(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Required resource guard failed: {command!r}: {result.stderr}')
    return result.stdout.strip()


def idle_guard():
    """Fail closed if a trainer or another CUDA compute process is active."""
    script = ("Get-CimInstance Win32_Process | Where-Object { "
              "$_.Name -match '^(python|pythonw)(\\.exe)?$' } | "
              "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Depth 3")
    raw = run_command(['powershell', '-NoProfile', '-Command', script])
    processes = json.loads(raw) if raw else []
    if isinstance(processes, dict):
        processes = [processes]
    trainers = [row for row in processes if int(row['ProcessId']) != os.getpid()
                and 'run_n46.py' in (row.get('CommandLine') or '')]
    assert not trainers, ('TRAINER_PROCESS_ACTIVE', trainers)
    gpu_raw = run_command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader,nounits'])
    gpu_processes = []
    for line in gpu_raw.splitlines():
        if not line.strip():
            continue
        pid_text, _, name = line.partition(',')
        if pid_text.strip().isdigit():
            gpu_processes.append({'pid': int(pid_text.strip()), 'name': name.strip()})
        else:
            raise RuntimeError(f'Cannot parse CUDA process guard: {line!r}')
    other = [row for row in gpu_processes if row['pid'] != os.getpid()]
    assert not other, ('OTHER_CUDA_PROCESS_ACTIVE', other)
    return {'python_processes': processes, 'cuda_compute_processes': gpu_processes,
            'nvidia_smi_raw': gpu_raw, 'trainer_active': False, 'other_cuda_compute_active': False}


def completed_screen_guard(lock):
    design = c.contract()
    variants = list(design['variants']) + ['SOH_MLP', 'FE_R4_L0.001', 'FE_R4_L0.1',
                                          'FE_R16_L0.001', 'FE_R16_L0.1']
    expected = {(variant, c.taskname(task)) for task in design['screen']['tasks'] for variant in variants}
    assert len(expected) == 52
    verified = []
    for variant, name in sorted(expected):
        run = c.OUT / 'S' / variant / name / 'seed2024'
        done_path = run / 'DONE.json'
        assert done_path.is_file(), ('S_STAGE_NOT_COMPLETE', variant, name)
        done = read(done_path)
        manifest = read(run / 'run_manifest.json')
        assert done['status'] == 'COMPLETE' and manifest['status'] == 'COMPLETE'
        assert c.accepted_run_lock(lock, done['lock_sha256'], variant), ('UNREGISTERED_RUN', variant, name)
        assert c.sha(run / 'run_manifest.json') == done['artifact_sha256']['run_manifest.json']
        verified.append({'variant': variant, 'task': name, 'DONE_sha256': c.sha(done_path),
                         'run_lock_sha256': done['lock_sha256']})
    running = []
    for path in (c.OUT / 'S').glob('*/*/seed*/run_manifest.json'):
        if read(path).get('status') == 'RUNNING':
            running.append(str(path))
    assert not running, ('RUNNING_MANIFESTS_PRESENT', running)
    for task in design['screen']['tasks']:
        for variant in VARIANTS:
            run = c.OUT / 'S' / variant / c.taskname(task) / 'seed2024'
            manifest = read(run / 'run_manifest.json')
            assert Path(manifest['checkpoint_path']).is_file(), ('SELECTED_CHECKPOINT_MISSING', variant, task)
    return {'expected_neural_fit_count': 52, 'verified_neural_fit_count': len(verified),
            'running_manifests': running, 'verified_DONE_receipts': verified}


def prefix_input(split, size, device):
    batch = split.batch(torch.arange(size))
    # Only prefix tensors are retained/transferred; no target, future mask,
    # dataset ID, EOL or future curves enter either timed path.
    return {key: batch[key].to(device) for key in ('curves', 'physical', 'cycle_mask', 'soh_prefix', 'observed')}


@torch.no_grad()
def matched(model, variant, batch):
    return c.forward(model, variant, batch)['queries']


@torch.no_grad()
def necessary(model, variant, batch):
    if variant == 'P_FULL':
        # Its response identification genuinely needs 100,50,75. No elision.
        return matched(model, variant, batch)
    observed = batch['observed'].bool()
    part = model.prefix_summary(batch['curves'], batch['physical'], batch['cycle_mask'],
                                batch['soh_prefix'], observed, 100)
    if variant == 'C_POOL':
        with torch.autocast(device_type='cuda', enabled=False):
            correction = model.head(part.pooled.float(), part.anchor)
        return part.mean_queries.detach() + correction
    assert variant in ('B0_SADT', 'B1_AUX_SADT')
    return part.mean_queries


@torch.no_grad()
def validate_paths(model, variant, batch):
    recorded = []
    handle = model.base.register_forward_pre_hook(lambda module, args: recorded.append(args[0].shape[1]))
    one = necessary(model, variant, batch)
    torch.cuda.synchronize()
    needed_calls = list(recorded)
    recorded.clear()
    three = matched(model, variant, batch)
    torch.cuda.synchronize()
    matched_calls = list(recorded)
    handle.remove()
    assert needed_calls == ([100, 50, 75] if variant == 'P_FULL' else [100])
    assert matched_calls == [100, 50, 75]
    assert one.dtype == torch.float32 and three.dtype == torch.float32
    assert torch.equal(one, three), ('NECESSARY_PATH_CHANGED_PREDICTION', variant, len(batch['soh_prefix']))
    return {'outputs_bitwise_equal': True, 'max_abs_query_delta': 0.0,
            'necessary_prefix_calls': needed_calls, 'matched_prefix_calls': matched_calls}


@torch.no_grad()
def measure_interleaved(model, variant, batch, metadata):
    paths = {'necessary_deployment': necessary, 'matched_three_prefix': matched}
    # Both paths receive precisely three warmups. Paired order alternates by
    # fixed parity, avoiding an always-first path without selecting a winner.
    for repeat in range(WARMUP):
        order = ('necessary_deployment', 'matched_three_prefix') if repeat % 2 == 0 else ('matched_three_prefix', 'necessary_deployment')
        for mode in order:
            output = paths[mode](model, variant, batch)
            torch.cuda.synchronize()
            del output
    samples = {mode: [] for mode in paths}
    for repeat in range(REPEATS):
        order = ('necessary_deployment', 'matched_three_prefix') if repeat % 2 == 0 else ('matched_three_prefix', 'necessary_deployment')
        for order_index, mode in enumerate(order):
            torch.cuda.synchronize()
            resident = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            output = paths[mode](model, variant, batch)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated()
            samples[mode].append({'repeat': repeat + 1, 'pair_order_index': order_index,
                                  'seconds': seconds, 'resident_GPU_bytes': resident,
                                  'peak_GPU_bytes': peak, 'additional_peak_GPU_bytes': max(0, peak - resident)})
            del output
    rows = []
    for mode, values in samples.items():
        times = [row['seconds'] for row in values]
        prefix_calls = [100, 50, 75] if mode == 'matched_three_prefix' or variant == 'P_FULL' else [100]
        rows.append({**metadata, 'scope': mode, 'batch_size': len(batch['soh_prefix']),
                     'warmup_per_path': WARMUP, 'repeats_per_path': REPEATS,
                     'precision': 'FP32', 'seconds_mean': statistics.mean(times),
                     'seconds_std_population': statistics.pstdev(times),
                     'batteries_per_second': len(batch['soh_prefix']) / statistics.mean(times),
                     'prefix_forward_calls': len(prefix_calls),
                     'prefix_call_cutoffs': json.dumps(prefix_calls),
                     'resident_GPU_bytes_mean': statistics.mean(row['resident_GPU_bytes'] for row in values),
                     'resident_GPU_bytes_min': min(row['resident_GPU_bytes'] for row in values),
                     'resident_GPU_bytes_max': max(row['resident_GPU_bytes'] for row in values),
                     'peak_GPU_bytes_max': max(row['peak_GPU_bytes'] for row in values),
                     'additional_peak_GPU_bytes_max': max(row['additional_peak_GPU_bytes'] for row in values),
                     'timing_order': 'alternating necessary/matched then matched/necessary, fixed parity',
                     'selected_prediction_unchanged': True, 'new_fit': False})
    return rows, samples


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    receipt = {'status': 'RUNNING', 'analysis_type': 'POST_HOC_RESOURCE_ACCOUNTING',
               'used_for_model_epoch_or_gate_selection': False, 'new_fits': 0,
               'source_train_prefix_only': True, 'targets_scored': False,
               'weights_saved': False,
               'execution_command': subprocess.list2cmdline([sys.executable, *sys.argv]),
               'script_sha256': c.sha(Path(__file__)),
               'locked_source_modified': False}
    started = time.time()
    rows, raw = [], []
    try:
        assert torch.cuda.is_available()
        lock = c.lock_check()
        receipt['active_execution_lock'] = {'path': str(c.LOCK.relative_to(ROOT)), 'sha256': c.sha(c.LOCK)}
        receipt['original_execution_lock'] = {'path': 'configs/N46_EXECUTION_LOCK.json',
                                                'sha256': c.sha(ROOT / 'configs/N46_EXECUTION_LOCK.json')}
        receipt['screen_completion_guard'] = completed_screen_guard(lock)
        receipt['idle_guard_before'] = idle_guard()
        receipt['environment'] = {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                                  'GPU': torch.cuda.get_device_name(0), 'device': 'cuda:0',
                                  'nvidia_smi_GPU_driver': run_command(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'])}
        device = torch.device('cuda:0')
        for task in c.contract()['screen']['tasks']:
            sets, audit, corpus, stats = c.load_task(task)
            c.verify_task_lock(task, sets, audit, corpus, stats, lock)
            train = sets['train']
            assert len(train) >= 32
            for variant in VARIANTS:
                # Recheck against a trainer starting during this analysis.
                receipt['idle_guard_latest'] = idle_guard()
                run = c.OUT / 'S' / variant / c.taskname(task) / 'seed2024'
                manifest, done = read(run / 'run_manifest.json'), read(run / 'DONE.json')
                checkpoint = Path(manifest['checkpoint_path'])
                selected_file_sha = c.sha(checkpoint)
                assert selected_file_sha == manifest['selected_checkpoint_file_sha256']
                assert selected_file_sha == done['selected_checkpoint_file_sha256']
                snapshot = torch.load(checkpoint, map_location='cpu', weights_only=False)
                assert snapshot['lock_sha256'] == done['lock_sha256']
                model = c.build(variant, 2024, device)
                model.load_state_dict(snapshot['model'])
                model.eval()
                assert c.thash(model.state_dict()) == done['selected_state_sha']
                assert snapshot['epoch'] == manifest['selected_epoch']
                del snapshot
                metadata = {'variant': variant, 'task': c.taskname(task), 'seed': 2024,
                            'selected_epoch': manifest['selected_epoch'],
                            'selected_checkpoint_sha256': selected_file_sha,
                            'selected_state_sha256': done['selected_state_sha'],
                            'training_run_lock_sha256': done['lock_sha256']}
                for size in BATCH_SIZES:
                    batch = prefix_input(train, size, device)
                    validation = validate_paths(model, variant, batch)
                    measured_rows, samples = measure_interleaved(model, variant, batch, metadata)
                    rows.extend(measured_rows)
                    raw.append({**metadata, 'batch_size': size, 'validation': validation,
                                'source_train_battery_ids': train.ids[:size], 'samples': samples})
                    del batch
                del model
                gc.collect()
                torch.cuda.empty_cache()
                print(json.dumps({'posthoc_resource_done': variant, 'task': c.taskname(task)}), flush=True)
        receipt['idle_guard_after'] = idle_guard()
        receipt['selected_checkpoint_count'] = 16
        receipt['measurement_row_count'] = len(rows)
        assert len(rows) == 64
        receipt['rows'] = rows
        receipt['raw_interleaved_samples'] = raw
        receipt['status'] = 'COMPLETE'
        write_csv(HERE / 'INFERENCE_NECESSARY_VS_MATCHED.csv', rows)
        receipt['CSV_sha256'] = c.sha(HERE / 'INFERENCE_NECESSARY_VS_MATCHED.csv')
    except BaseException:
        receipt['status'] = 'FAILED_OR_BLOCKED'
        receipt['traceback'] = traceback.format_exc()
        raise
    finally:
        receipt['wall_seconds'] = time.time() - started
        c.jwrite(HERE / 'INFERENCE_NECESSARY_VS_MATCHED.json', receipt)


if __name__ == '__main__':
    main()
