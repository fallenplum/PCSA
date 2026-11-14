"""Read-only, lineage-authenticated V2 physical-feature acceptance.

Only frozen prefix VIQ, point masks and the 23 preregistered supplier files
are decoded.  No training split labels or model predictions are opened.
The full supplier pickle scope is recorded explicitly during exact replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import psutil

from . import features


TRACE_MEMBERS = ('RAW', 'point_valid', 'grid_time', 'left', 'right', 'weight')
CUTOFFS = (40, 60, 80)
EXPECTED_CELLS = 576
EXPECTED_RAW = 23


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.incoming')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.incoming')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def require(condition, code):
    if not condition:
        raise ValueError(code)


def _resource_snapshot():
    processes = [psutil.Process()]
    processes.extend(processes[0].children(recursive=True))
    rows = []
    for process in processes:
        try:
            cpu = process.cpu_times()
            rows.append(dict(pid=process.pid, rss_bytes=process.memory_info().rss,
                             cpu_user_seconds=cpu.user, cpu_system_seconds=cpu.system))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return dict(UTC=datetime.now(timezone.utc).isoformat(), processes=rows,
                process_tree_rss_bytes=sum(row['rss_bytes'] for row in rows),
                system_available_bytes=psutil.virtual_memory().available,
                logical_CPU_count=psutil.cpu_count())


def _extract(physical, mask, prototype=False):
    if hasattr(features, 'extract_with_diagnostics'):
        result, diagnostics = features.extract_with_diagnostics(
            physical, mask, certified_phase_soc_alignment=False,
            certified_fast_step_response=False)
        reasons = np.asarray(diagnostics['reasons']).astype(str)
    else:
        require(prototype, 'FINAL_EXTRACTOR_DIAGNOSTIC_API_REQUIRED')
        result = features.extract(physical, mask,
                                  certified_phase_soc_alignment=False,
                                  certified_fast_step_response=False)
        valid = np.asarray(result).reshape(100, 4, 12)[..., 6:] == 1
        reasons = np.where(valid, 'AVAILABLE', 'UNAVAILABLE_UNSPECIFIED_PROTOTYPE')
        diagnostics = dict(version=features.VERSION, thresholds={}, reasons=reasons)
    result = np.asarray(result)
    require(result.dtype == np.float32 and result.shape == (100, 48),
            'FEATURES_MUST_BE_FP32_100_48')
    require(np.isfinite(result).all(), 'NONFINITE_FEATURES')
    grouped = result.reshape(100, 4, 12)
    availability = grouped[..., 6:]
    require(np.isin(availability, (0, 1)).all(), 'AVAILABILITY_MUST_BE_BINARY')
    require(np.all(grouped[..., :6][availability == 0] == 0), 'MISSING_VALUE_MUST_BE_ZERO')
    require(np.all(grouped[:, 3] == 0), 'G3_REQUIRES_UNAVAILABLE_CERTIFICATION')
    require(reasons.shape == (100, 4, 6), 'REASON_SHAPE_100_4_6_REQUIRED')
    require(np.array_equal(reasons == 'AVAILABLE', availability == 1),
            'REASONS_AND_AVAILABILITY_DISAGREE')
    return result, diagnostics, reasons


def _isolation_checks(physical, mask, expected, prototype):
    checks = {}
    for cutoff in CUTOFFS:
        limited_mask = mask.copy()
        limited_mask[cutoff:] = False
        clean, _, _ = _extract(physical, limited_mask, prototype)
        contaminated = physical.copy()
        contaminated[cutoff:] = np.nan
        replay, _, _ = _extract(contaminated, limited_mask, prototype)
        exact = bool(np.array_equal(clean, replay))
        prefix_exact = bool(np.array_equal(expected[:cutoff], replay[:cutoff]))
        require(exact and prefix_exact, f'SUFFIX_ISOLATION_FAILED_K{cutoff}')
        checks[str(cutoff)] = dict(censored_full_output_exact=exact,
                                  available_prefix_matches_K100=prefix_exact)
    extremes = physical.copy()
    invalid_count = int((~mask).sum())
    # Alternate signs deterministically, without changing the observed mask.
    signs = np.where(np.arange(invalid_count) % 2 == 0, 1.0, -1.0)
    extremes[~mask] = signs[:, None] * np.finfo(np.float32).max
    replay, _, _ = _extract(extremes, mask, prototype)
    require(np.array_equal(expected, replay), 'MASKED_EXTREME_ISOLATION_FAILED')
    checks['masked_extremes'] = dict(exact=True, perturbed_points=invalid_count)
    return checks


def _trace_replay(entry, physical, mask, expected_features, prototype):
    """Hash only the six permitted members, before any cast or transpose."""
    path = Path(entry['path'])
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in TRACE_MEMBERS}
    hashes = {name: array_sha(value) for name, value in arrays.items()}
    require(hashes == entry['decoded_member_array_sha256'], 'TRACE_MEMBER_IDENTITY_CHANGED')
    rebuilt = np.transpose(arrays['RAW'], (0, 1, 3, 2))
    observed = arrays['point_valid']
    require(np.array_equal(rebuilt, physical), 'TRACE_PHYSICAL_MISMATCH')
    require(np.array_equal(observed, mask), 'TRACE_MASK_MISMATCH')
    feature_replay, _, _ = _extract(rebuilt, observed, prototype)
    require(np.array_equal(feature_replay, expected_features), 'TRACE_FEATURE_REPLAY_NOT_EXACT')
    return dict(member_array_sha256=hashes, physical_exact=True, mask_exact=True,
                features_exact=True, features_sha256=array_sha(feature_replay))


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes_returned = 0

    def read(self, size=-1):
        value = self.stream.read(size)
        self.digest.update(value)
        self.bytes_returned += len(value)
        return value

    def readline(self, size=-1):
        value = self.stream.readline(size)
        self.digest.update(value)
        self.bytes_returned += len(value)
        return value

    def readinto(self, buffer):
        count = self.stream.readinto(buffer)
        self.digest.update(memoryview(buffer)[:count])
        self.bytes_returned += count
        return count


def _producer(index):
    registered = index['retained_prefix_producer']
    path = Path(registered['path'])
    require(sha(path) == registered['expected_sha256'], 'RETAINED_PRODUCER_CODE_CHANGED')
    module_spec = importlib.util.spec_from_file_location('v2_authenticated_prefix_resampler', path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


def _raw_replay(entry, producer, physical, mask, expected_features, prototype):
    began = time.perf_counter()
    path = Path(entry['raw_path'])
    before = path.stat()
    require(before.st_size == entry['raw_bytes'], 'SUPPLIER_SIZE_CHANGED')
    with path.open('rb') as stream:
        reader = HashingReader(stream)
        product = pickle.load(reader)
        unpickler_bytes = reader.bytes_returned
        for _ in iter(lambda: reader.read(4 * 1024 * 1024), b''):
            pass
    require(reader.digest.hexdigest() == entry['raw_expected_sha256'], 'SUPPLIER_SHA_CHANGED')
    require(reader.bytes_returned == before.st_size, 'SUPPLIER_AUTHENTICATION_INCOMPLETE')
    require(isinstance(product, dict) and len(product['cycle_data']) >= 100,
            'SUPPLIER_PREFIX_UNAVAILABLE')
    records = product['cycle_data'][:100]
    numbers = [int(record['cycle_number']) for record in records]
    require(numbers == entry['provided_cycle_numbers'], 'SUPPLIED_RECORD_ORDER_CHANGED')
    receipt_path = Path(entry['prefix_receipt_path'])
    require(sha(receipt_path) == entry['prefix_receipt_sha256'], 'PREFIX_RECEIPT_CHANGED')
    receipt = read(receipt_path)
    # Existing static capacity is used exclusively to replay the retained
    # upstream phase mask. It is never added to features or deployment input.
    rebuilt = [producer.resample_record(record, float(receipt['nominal_capacity_Ah']))
               for record in records]
    with np.load(entry['prefix_trace_path'], allow_pickle=False) as archive:
        expected = {name: archive[name] for name in TRACE_MEMBERS}
    comparisons = {}
    for name in TRACE_MEMBERS:
        actual = np.stack([row[name] for row in rebuilt])
        comparisons[name] = bool(np.array_equal(actual, expected[name]))
    require(all(comparisons.values()), 'SUPPLIER_C_REPLAY_NOT_EXACT')
    rebuilt_physical = np.transpose(np.stack([row['RAW'] for row in rebuilt]), (0, 1, 3, 2))
    rebuilt_mask = np.stack([row['point_valid'] for row in rebuilt])
    require(np.array_equal(rebuilt_physical, physical), 'SUPPLIER_PHYSICAL_MISMATCH')
    require(np.array_equal(rebuilt_mask, mask), 'SUPPLIER_MASK_MISMATCH')
    observed_features, _, _ = _extract(rebuilt_physical, rebuilt_mask, prototype)
    require(np.array_equal(observed_features, expected_features), 'SUPPLIER_FEATURES_NOT_EXACT')
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            'SUPPLIER_CHANGED_DURING_READ')
    result = dict(cell_id=entry['cell_id'], domain=entry['domain'],
                  source_raw_sha256=reader.digest.hexdigest(), source_raw_bytes=before.st_size,
                  bytes_returned_to_unpickler=unpickler_bytes,
                  total_bytes_read_for_authentication=reader.bytes_returned,
                  whole_pickle_deserialized=True, future_containers_temporarily_materialized=True,
                  future_values_used_for_features_or_thresholds=False,
                  explicit_label_field_accesses=0, model_forwards=0, optimizer_updates=0,
                  record_number_exact=True, C_members_exact=comparisons,
                  features_exact=True, features_sha256=array_sha(observed_features),
                  wall_seconds=time.perf_counter() - began)
    del product, records, rebuilt, expected
    gc.collect()
    return result


def _coverage(domain_names, features_array, reasons):
    rows = []
    grouped = features_array.reshape(-1, 100, 4, 12)
    for domain in sorted(set(domain_names.tolist())):
        selected = domain_names == domain
        for group in range(4):
            for column in range(6):
                available = grouped[selected, :, group, 6 + column] == 1
                selected_reasons = reasons[selected, :, group, column]
                reason_counts = dict(sorted(Counter(selected_reasons[~available].tolist()).items()))
                phase = f'phase_{column % 2}' if group < 3 or column >= 4 else 'phase_pair'
                rows.append(dict(domain=domain, group=group,
                                 group_name=features.GROUPS[group], column=column,
                                 feature=features.FEATURE_NAMES[group][column], phase=phase,
                                 cells=int(selected.sum()), records=int(available.size),
                                 available_records=int(available.sum()),
                                 available_record_fraction=float(available.mean()),
                                 cells_any_available_record=int(available.any(axis=1).sum()),
                                 cells_all_100_available_records=int(available.all(axis=1).sum()),
                                 unavailable_reasons=reason_counts))
    return rows


def _accept_prefix_cell(task):
    physical, mask, trace, prototype = task
    values, diagnostic, reasons = _extract(physical, mask, prototype)
    isolation = _isolation_checks(physical, mask, values, prototype)
    replay = _trace_replay(trace, physical, mask, values, prototype)
    phase_diagnostics = {key: np.asarray(diagnostic[key]) for key in
                         ('segment_start', 'segment_end', 'contiguous_run_count', 'valid_points')
                         if key in diagnostic}
    return values, reasons, phase_diagnostics, diagnostic.get('thresholds', {}), isolation, replay


def run(lineage_path, private_root, public_root, *, mode='complete',
        expected_features_sha256=None, workers=4):
    began = time.perf_counter()
    prototype = mode == 'precheck'
    require(isinstance(workers, int) and 1 <= workers <= 4, 'P0_WORKERS_MUST_BE_1_TO_4')
    index = read(lineage_path)
    private_root, public_root = Path(private_root), Path(public_root)
    private_root.mkdir(parents=True, exist_ok=True)
    public_root.mkdir(parents=True, exist_ok=True)
    feature_code_sha = sha(features.__file__)
    if expected_features_sha256:
        require(feature_code_sha == expected_features_sha256, 'EXTRACTOR_CODE_SHA_MISMATCH')
    if not prototype:
        require(expected_features_sha256 is not None, 'FINAL_REQUIRES_FROZEN_EXTRACTOR_SHA')
    for registered in index['source_manifests'].values():
        require(sha(registered['path']) == registered['sha256'], 'SOURCE_LINEAGE_MANIFEST_CHANGED')
    archive_path = Path(index['physical_input']['preferred_local_archive'])
    physical_archive_sha = sha(archive_path)
    require(physical_archive_sha == index['physical_input']['expected_sha256'],
            'PHYSICAL_INPUT_ARCHIVE_CHANGED')
    with np.load(archive_path, allow_pickle=False) as archive:
        ids, domains = archive['ids'].astype(str), archive['domains'].astype(str)
        physical, masks = archive['physical_viq'], archive['point_mask']
    require(len(ids) == EXPECTED_CELLS and len(set(ids.tolist())) == EXPECTED_CELLS,
            'FROZEN_576_COHORT_MISMATCH')
    require(physical.shape == (576, 100, 2, 150, 3), 'PHYSICAL_SHAPE_MISMATCH')
    require(masks.shape == (576, 100, 2, 150), 'POINT_MASK_SHAPE_MISMATCH')
    traces = {entry['cell_id']: entry for entry in index['trace576_inputs']}
    whitelist = index['raw23_whitelist']
    require(len(whitelist) == EXPECTED_RAW and len(traces) == EXPECTED_CELLS,
            'FROZEN_LINEAGE_CARDINALITY_MISMATCH')
    require(set(ids.tolist()) == set(traces), 'TRACE_COHORT_JOIN_MISMATCH')
    rows = [i for i, cell in enumerate(ids) if not prototype or cell in {x['cell_id'] for x in whitelist}]
    selected_ids, selected_domains = ids[rows], domains[rows]
    outputs = np.zeros((len(rows), 100, 48), np.float32)
    all_reasons = []
    diagnostic_arrays = {}
    private_cells = []
    thresholds = None
    resource_samples = [_resource_snapshot()]
    prototype_prefix = 'PROTOTYPE_' if prototype else ''
    progress_file = public_root / (prototype_prefix + 'P0_PROGRESS.json')
    for position in rows:
        require(domains[position] == traces[ids[position]]['domain'], 'TRACE_DOMAIN_MISMATCH')
    tasks = ((physical[i], masks[i], traces[ids[i]], prototype) for i in rows)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        results = pool.map(_accept_prefix_cell, tasks, chunksize=1) if pool else map(_accept_prefix_cell, tasks)
        # map preserves frozen archive order regardless of completion order.
        for offset, accepted in enumerate(results):
            position = rows[offset]
            values, reasons, phase_diagnostics, cell_thresholds, isolation, replay = accepted
            outputs[offset] = values
            all_reasons.append(reasons)
            for key, value in phase_diagnostics.items():
                require(value.shape == (100, 2), 'PER_PHASE_DIAGNOSTIC_SHAPE_MISMATCH')
                diagnostic_arrays.setdefault(key, []).append(value)
            private_cells.append(dict(cell_id=ids[position], domain=domains[position],
                                      features_sha256=array_sha(values), trace_replay=replay,
                                      isolation=isolation))
            if thresholds is None:
                thresholds = cell_thresholds
            require(thresholds == cell_thresholds, 'FEATURE_THRESHOLDS_CHANGED_MID_RUN')
            if (offset + 1) % 8 == 0 or offset + 1 == len(rows):
                resource_samples.append(_resource_snapshot())
                write(progress_file, dict(status='RUNNING', mode=mode,
                      completed_prefix_cells=offset + 1, planned_prefix_cells=len(rows),
                      target_label_reads=0, optimizer_updates=0,
                      wall_seconds=time.perf_counter() - began))
                print(json.dumps(dict(stage='PREFIX_ACCEPTANCE', mode=mode,
                                      completed=offset + 1, total=len(rows))), flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    all_reasons = np.asarray(all_reasons)
    require(sha(features.__file__) == feature_code_sha, 'EXTRACTOR_CHANGED_DURING_PREFIX_ACCEPTANCE')
    output_path = private_root / (prototype_prefix + 'PREFIX_FEATURES_V2.npz')
    write_npz(output_path, ids=selected_ids, domains=selected_domains, features=outputs)
    write(public_root / (prototype_prefix + 'PREFIX_FEATURES_READY.json'), dict(
          status='READY_PENDING_REGISTERED_RAW23_REPLAY' if not prototype else 'PROTOTYPE_ONLY',
          completed_prefix_cells=len(rows), feature_extractor_sha256=feature_code_sha,
          thin_features_archive_sha256=sha(output_path), features_array_sha256=array_sha(outputs),
          target_label_reads=0, formal_training_authorized_by_this_receipt=False))
    print(json.dumps(dict(stage='THIN_FEATURES_READY', mode=mode, cells=len(rows),
                          sha256=sha(output_path), raw23_acceptance_still_required=not prototype)), flush=True)
    raw_receipts = []
    if not prototype:
        producer = _producer(index)
        lookup = {cell: i for i, cell in enumerate(ids)}
        output_lookup = {cell: i for i, cell in enumerate(selected_ids)}
        for count, entry in enumerate(whitelist, 1):
            i, j = lookup[entry['cell_id']], output_lookup[entry['cell_id']]
            receipt = _raw_replay(entry, producer, physical[i], masks[i], outputs[j], prototype)
            raw_receipts.append(receipt)
            resource_samples.append(_resource_snapshot())
            write(private_root / 'p0_raw_replay' / (hashlib.sha256(entry['cell_id'].encode()).hexdigest()+'.json'), receipt)
            print(json.dumps(dict(stage='SUPPLIER_REPLAY', completed=count, total=EXPECTED_RAW,
                                  exact=True)), flush=True)
    require(sha(features.__file__) == feature_code_sha, 'EXTRACTOR_CHANGED_DURING_ACCEPTANCE')
    private_diagnostics_path = private_root / (prototype_prefix + 'P0_FEATURE_DIAGNOSTICS.npz')
    for key, value in diagnostic_arrays.items():
        require(len(value) == len(rows), 'INCOMPLETE_PER_PHASE_DIAGNOSTIC')
    write_npz(private_diagnostics_path, ids=selected_ids, domains=selected_domains,
              reasons=all_reasons,
              **{key: np.asarray(value) for key, value in diagnostic_arrays.items()})
    write(private_root / (prototype_prefix + 'P0_CELL_ACCEPTANCE.json'), dict(cells=private_cells,
          raw23_replays=raw_receipts, decoded_input_members=['ids','domains','physical_viq','point_mask'],
          decoded_trace_members=list(TRACE_MEMBERS)))
    coverage = _coverage(selected_domains, outputs, all_reasons)
    write(public_root / (prototype_prefix + 'P0_FEATURE_COVERAGE.json'), dict(
          feature_version=features.VERSION, thresholds=thresholds, rows=coverage,
          cell_coverage_definition='any or all 100 retained records, stated separately',
          G3_certified_phase_soc_alignment=False, G3_certified_fast_step_response=False))
    resource_samples.append(_resource_snapshot())
    write(private_root / (prototype_prefix + 'P0_RESOURCE_SAMPLES.json'), resource_samples)
    cpu_by_pid = {}
    for sample in resource_samples:
        for process in sample['processes']:
            total = process['cpu_user_seconds'] + process['cpu_system_seconds']
            cpu_by_pid[process['pid']] = max(total, cpu_by_pid.get(process['pid'], 0.))
    result = dict(status='PROTOTYPE_COMPLETE_NOT_FORMAL_ACCEPTANCE' if prototype else 'PASS',
                  feature_version=features.VERSION, mode=mode,
                  CPU_prefix_workers=workers,
                  completed_prefix_cells=len(rows), frozen_total_cells=576,
                  processed_phase_records=len(rows)*100*2,
                  feature_value_slots=len(rows)*100*24,
                  domain_counts=dict(sorted(Counter(selected_domains.tolist()).items())),
                  traced_member_replay_exact_cells=len(private_cells),
                  raw_supplier_files_reopened=len(raw_receipts),
                  raw_supplier_files_exact=len(raw_receipts),
                  raw_supplier_bytes_read=sum(row['source_raw_bytes'] for row in raw_receipts),
                  future_containers_temporarily_materialized=len(raw_receipts),
                  future_values_used_for_features_or_thresholds=False,
                  prefix_suffix_NaN_tests=len(rows)*len(CUTOFFS),
                  masked_extreme_tests=len(rows),
                  target_label_reads=0, explicit_label_field_accesses=0,
                  label_access_accounting='explicit supervision-field access; whole-pickle materialization disclosed separately',
                  model_forwards=0, new_optimizer_updates=0,
                  feature_extractor_sha256=feature_code_sha,
                  p0_runner_sha256=sha(__file__),
                  lineage_index_sha256=sha(lineage_path),
                  physical_input_archive_sha256=physical_archive_sha,
                  physical_viq_array_sha256=array_sha(physical),
                  point_mask_array_sha256=array_sha(masks),
                  thin_features_archive_sha256=sha(output_path),
                  features_array_sha256=array_sha(outputs),
                  diagnostics_archive_sha256=sha(private_diagnostics_path),
                  authenticated_source_manifest_sha256={name: item['sha256'] for name, item in index['source_manifests'].items()},
                  retained_phase_mask_static_capacity_dependency=True,
                  input_coordinate='retained provided-record index, physical cycle not certified',
                  CPU_RAM_observation=dict(samples=len(resource_samples),
                      peak_sampled_process_tree_rss_bytes=max(row['process_tree_rss_bytes'] for row in resource_samples),
                      minimum_sampled_system_available_bytes=min(row['system_available_bytes'] for row in resource_samples),
                      sum_observed_per_process_max_CPU_seconds=sum(cpu_by_pid.values()),
                      sampling_limit='point samples; unsampled peaks and process CPU tails are not included'),
                  finished_UTC=datetime.now(timezone.utc).isoformat(),
                  wall_seconds=time.perf_counter()-began)
    write(public_root / (prototype_prefix + 'P0_ACCEPTANCE.json'), result)
    write(progress_file, dict(status=result['status'], completed_prefix_cells=len(rows),
                             target_label_reads=0, optimizer_updates=0))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lineage', required=True)
    parser.add_argument('--private-root', required=True)
    parser.add_argument('--public-root', required=True)
    parser.add_argument('--mode', choices=('precheck','complete'), default='complete')
    parser.add_argument('--features-sha256')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    try:
        run(args.lineage, args.private_root, args.public_root,
            mode=args.mode, expected_features_sha256=args.features_sha256, workers=args.workers)
    except Exception as error:
        output = Path(args.public_root) / ('PROTOTYPE_P0_FAILURE.json' if args.mode == 'precheck' else 'P0_FAILURE.json')
        # Operating-system errors can contain private absolute paths. Keep
        # their complete text only in the private evidence directory.
        error_code = str(error) if isinstance(error, ValueError) else type(error).__name__
        write(output, dict(status='FAIL', exception_type=type(error).__name__,
                           error=error_code, target_label_reads=0, new_optimizer_updates=0,
                           P0_ACCEPTANCE_completed=False))
        write(Path(args.private_root) / 'P0_FAILURE_PRIVATE.json',
              dict(status='FAIL', exception_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()
