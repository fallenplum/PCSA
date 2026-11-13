"""Audit authenticated input-only Q geometry without loading supervision or models."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

from q_geometry import (COORDINATES, EPS_Q, coverage_intervals, coverage_stats,
                        intersection_intervals, interval_length, record_geometry,
                        union_intervals)


TASK = Path(__file__).resolve().parents[1]
PROTOCOL = TASK / 'report' / 'PROTOCOL.json'
EXPECTED = '6bc4cac9d11ff91cc829f8a3f155db9f498730b7db702552cc596b8c21eb6767'
COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30,
              RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
MEMBERS = ('ids', 'domains', 'physical_viq', 'point_mask', 'physical_source',
           'provided_record_number', 'storage_point_index')
VALUE_FIELDS = ('Q_start', 'Q_end', 'Q_min', 'Q_max', 'Q_range', 'Q_net',
                'Q95_minus_Q05', 'unique_Q', 'valid_points', 'mask_runs',
                'direction_reversals', 'endpoint_to_range_ratio', 'Q_total_variation')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def mean(values):
    good = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(good)) if good else None


def median(values):
    good = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.median(good)) if good else None


def quantiles(values, prefix):
    good = [float(value) for value in values if value is not None and np.isfinite(value)]
    result = {prefix + '_n': len(good)}
    for label, fraction in (('q05', .05), ('median', .5), ('q95', .95)):
        result[prefix + '_' + label] = float(np.quantile(good, fraction, method='linear')) if good else None
    return result


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def jaccard(left, right):
    union = interval_length(union_intervals(left + right))
    return ratio(interval_length(intersection_intervals(left, right)), union)


def write_csv(path, rows):
    assert rows
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            clean = {}
            for key, value in row.items():
                if isinstance(value, np.generic):
                    value = value.item()
                assert value is None or not isinstance(value, float) or math.isfinite(value)
                clean[key] = value
            writer.writerow(clean)


def process_cell(job):
    identity, domain, values, original_mask = job
    records, phases, coverages, populations = [], [], [], []
    for phase in range(2):
        geometry = [record_geometry(values[record, phase], original_mask[record, phase])
                    for record in range(100)]
        phase_records = []
        for record, result in enumerate(geometry):
            valid = original_mask[record, phase] & np.isfinite(values[record, phase]).all(-1)
            current = values[record, phase, valid, 1]
            expected_sign = current > 0 if phase == 0 else current < 0
            row = dict(cell_id=identity, domain=domain, phase=phase, provided_record=record + 1,
                       **result['metrics'], current_wrong_sign_points=int((~expected_sign).sum()))
            phase_records.append(row)
            records.append(row)
        observed = [row for row in phase_records if row['valid_points'] > 0]
        directions = Counter(row['direction'] for row in phase_records)
        summary = dict(cell_id=identity, domain=domain, phase=phase, requested_records=100,
                       observed_records=len(observed), range_valid_records=sum(row['range_valid'] for row in phase_records),
                       endpoint_valid_records=sum(row['endpoint_valid'] for row in phase_records),
                       original_mask_points=sum(row['original_mask_points'] for row in phase_records),
                       valid_points=sum(row['valid_points'] for row in phase_records),
                       original_mask_nonfinite_points=sum(row['orig_mask_nonfinite_points'] for row in phase_records),
                       masked_nonfinite_points=sum(row['masked_nonfinite_points'] for row in phase_records),
                       current_wrong_sign_points=sum(row['current_wrong_sign_points'] for row in phase_records),
                       point_coverage_fraction=sum(row['valid_points'] for row in phase_records) / 15000,
                       edge_coverage_fraction=sum(row['adjacent_edges'] for row in phase_records) / 14900,
                       q_start_near_zero_fraction=mean([row['q_start_near_zero'] for row in observed]),
                       q_end_near_zero_fraction=mean([row['q_end_near_zero'] for row in observed]),
                       start_at_storage_zero_fraction=mean([row['first_valid_index'] == 0 for row in observed]),
                       end_at_storage149_fraction=mean([row['last_valid_index'] == 149 for row in observed]),
                       fragmented_fraction=mean([row['mask_runs'] > 1 for row in observed]),
                       singleton_fraction=mean([row['valid_points'] == 1 for row in observed]),
                       mixed_direction_fraction=ratio(directions['mixed'], len(observed)),
                       negative_Q_fraction=mean([row['Q_min'] < -EPS_Q for row in observed]))
        for direction in ('no_valid_points', 'no_adjacent_edges', 'flat', 'increasing', 'decreasing', 'mixed'):
            summary['direction_' + direction + '_records'] = directions[direction]
        for field in VALUE_FIELDS:
            summary[field + '_within_cell_median'] = median([row[field] for row in phase_records])
        spans = [row['Q_range'] for row in observed]
        summary['Q_range_CV'] = ratio(float(np.std(spans)), abs(float(np.mean(spans)))) if len(spans) >= 2 else None
        early = [row for row in phase_records[:20] if row['valid_points'] > 0]
        late = [row for row in phase_records[80:] if row['valid_points'] > 0]
        summary['early_observed_records'], summary['late_observed_records'] = len(early), len(late)
        summary['Q_start_late_minus_early'] = None
        summary['Q_range_late_minus_early'] = None
        if len(early) >= 3 and len(late) >= 3:
            summary['Q_start_late_minus_early'] = median([row['Q_start'] for row in late]) - median([row['Q_start'] for row in early])
            summary['Q_range_late_minus_early'] = median([row['Q_range'] for row in late]) - median([row['Q_range'] for row in early])
        phases.append(summary)
        for coordinate in COORDINATES:
            available = [(index, result['supports'][coordinate]) for index, result in enumerate(geometry)
                         if result['supports'][coordinate] is not None]
            supports = [support for _, support in available]
            row = dict(cell_id=identity, domain=domain, phase=phase, coordinate=coordinate,
                       **coverage_stats(supports, requested_count=100))
            bounds = [geometry[index]['coordinate_bounds'][coordinate] for index, _ in available]
            row['envelope_intersection_length'] = max(0., min(b[1] for b in bounds) - max(b[0] for b in bounds)) if bounds else None
            row['actual_over_envelope_intersection'] = (
                ratio(row['intersection_length'], row['envelope_intersection_length']) if bounds else None)
            early_sets = [support for index, support in available if index < 20]
            late_sets = [support for index, support in available if index >= 80]
            row['early_available_records'], row['late_available_records'] = len(early_sets), len(late_sets)
            row['early_late_80_available_jaccard'] = None
            row['early_late_100_available_jaccard'] = None
            for field in ('early80_available_length', 'late80_available_length',
                          'early100_available_length', 'late100_available_length'):
                row[field] = None
            regions = {}
            for label, group in (('early', early_sets), ('late', late_sets)):
                if len(group) >= 3:
                    for percentage in (80, 100):
                        required = math.ceil(percentage * len(group) / 100)
                        regions[label, percentage] = coverage_intervals(group, required)
                        row[label + str(percentage) + '_available_length'] = interval_length(regions[label, percentage])
            if len(early_sets) >= 3 and len(late_sets) >= 3:
                for percentage in (80, 100):
                    row['early_late_' + str(percentage) + '_available_jaccard'] = jaccard(
                        regions['early', percentage], regions['late', percentage])
            row['early80_requested_length'] = interval_length(coverage_intervals(early_sets, 16))
            row['late80_requested_length'] = interval_length(coverage_intervals(late_sets, 16))
            row['early100_requested_length'] = interval_length(coverage_intervals(early_sets, 20))
            row['late100_requested_length'] = interval_length(coverage_intervals(late_sets, 20))
            coverages.append(row)
            population = coverage_intervals(supports, math.ceil(.8 * len(supports))) if len(supports) >= 3 else []
            populations.append(dict(cell_id=identity, domain=domain, phase=phase, coordinate=coordinate,
                                    available_records=len(supports), support=population))
    return records, phases, coverages, populations


def aggregate(records, phases, coverages, populations):
    domain_rows, coverage_rows, interval_rows, domain_pairs, across_domains, sequence = [], [], [], [], [], []
    public_supports = {}
    for domain, phase in itertools.product(COUNTS, range(2)):
        members = [row for row in phases if row['domain'] == domain and row['phase'] == phase]
        assert len(members) == COUNTS[domain]
        row = dict(domain=domain, phase=phase, batteries=len(members), requested_record_slots=len(members) * 100,
                   observed_record_slots=sum(x['observed_records'] for x in members),
                   range_valid_record_slots=sum(x['range_valid_records'] for x in members),
                   endpoint_valid_record_slots=sum(x['endpoint_valid_records'] for x in members),
                   valid_points=sum(x['valid_points'] for x in members),
                   original_mask_nonfinite_points=sum(x['original_mask_nonfinite_points'] for x in members),
                   current_wrong_sign_points=sum(x['current_wrong_sign_points'] for x in members),
                   cells_without_observed_records=sum(x['observed_records'] == 0 for x in members))
        for direction in ('no_valid_points', 'no_adjacent_edges', 'flat', 'increasing', 'decreasing', 'mixed'):
            row['direction_' + direction + '_record_slots'] = sum(x['direction_' + direction + '_records'] for x in members)
        for field in ('point_coverage_fraction', 'edge_coverage_fraction', 'q_start_near_zero_fraction',
                      'q_end_near_zero_fraction', 'fragmented_fraction', 'singleton_fraction',
                      'start_at_storage_zero_fraction', 'end_at_storage149_fraction',
                      'mixed_direction_fraction', 'negative_Q_fraction'):
            row[field + '_battery_equal_mean'] = mean([x[field] for x in members])
        for field in VALUE_FIELDS:
            row.update(quantiles([x[field + '_within_cell_median'] for x in members], field + '_cell_median'))
        for field in ('Q_range_CV', 'Q_start_late_minus_early', 'Q_range_late_minus_early'):
            row.update(quantiles([x[field] for x in members], field))
        domain_rows.append(row)
        for coordinate in COORDINATES:
            available = [x for x in coverages if (x['domain'], x['phase'], x['coordinate']) == (domain, phase, coordinate)]
            result = dict(domain=domain, phase=phase, coordinate=coordinate, batteries=len(members),
                          cells_with_at_least2_available_records=sum(x['available_records'] >= 2 for x in available),
                          cells_with_at_least3_available_records=sum(x['available_records'] >= 3 for x in available),
                          cells_without_positive_Q_support=sum(x['records_with_positive_support'] == 0 for x in available),
                          total_available_records=sum(x['available_records'] for x in available),
                          total_pairwise_jaccard_defined_pairs=sum(x['pairwise_jaccard_valid_pairs'] for x in available),
                          total_pairwise_jaccard_requested_pairs=sum(x['pairwise_jaccard_total_pairs'] for x in available))
            for field in ('available_records', 'mean_support_length', 'union_length', 'intersection_length',
                          'intersection_over_mean', 'coverage80_available_length', 'coverage80_requested_length',
                          'coverage100_requested_length', 'pairwise_jaccard_mean', 'envelope_intersection_length',
                          'actual_over_envelope_intersection', 'early_late_80_available_jaccard',
                          'early_late_100_available_jaccard', 'early80_available_length', 'late80_available_length',
                          'early100_available_length', 'late100_available_length',
                          'early80_requested_length', 'late80_requested_length',
                          'early100_requested_length', 'late100_requested_length'):
                values = [x[field] for x in available]
                result[field + '_battery_equal_mean'] = mean(values)
                result.update(quantiles(values, field))
            coverage_rows.append(result)
            selected = [x for x in populations
                        if (x['domain'], x['phase'], x['coordinate']) == (domain, phase, coordinate)]
            cell_regions = [x['support'] for x in selected]
            assert len(cell_regions) == COUNTS[domain]
            eligible = [x['support'] for x in selected if x['available_records'] >= 3]
            for population, sets in (('all_frozen_cells', cell_regions), ('eligible_cells_at_least3_records', eligible)):
                for fraction in (.8, 1.):
                    required = max(1, math.ceil(fraction * len(sets)))
                    common = coverage_intervals(sets, required)
                    if population == 'all_frozen_cells':
                        public_supports[domain, phase, coordinate, fraction] = common
                    for segment, bounds in enumerate(common or [(None, None)]):
                        interval_rows.append(dict(domain=domain, phase=phase, coordinate=coordinate,
                            population=population, cell_fraction=fraction, denominator_cells=len(sets),
                            required_cells=required if sets else None, eligible_cells=len(eligible), frozen_cells=len(cell_regions),
                            support_status='POSITIVE_SUPPORT' if common else 'EMPTY_COMMON_SUPPORT' if sets else 'NO_ELIGIBLE_CELLS',
                            has_positive_support=bool(common), segment=segment,
                            lower=bounds[0], upper=bounds[1], length=bounds[1] - bounds[0] if common else 0. if sets else None))
    for phase, coordinate in itertools.product(range(2), COORDINATES):
        all_regions = [public_supports[domain, phase, coordinate, .8] for domain in COUNTS]
        common = all_regions[0]
        for other in all_regions[1:]:
            common = intersection_intervals(common, other)
        across_domains.append(dict(phase=phase, coordinate=coordinate, requested_domains=len(COUNTS),
                                   domains_with_positive_support=sum(interval_length(x) > 0 for x in all_regions),
                                   all_domain_intersection_length=interval_length(common),
                                   all_domain_intersection_segments=json.dumps(common)))
        for left, right in itertools.combinations(COUNTS, 2):
            l, r = public_supports[left, phase, coordinate, .8], public_supports[right, phase, coordinate, .8]
            domain_pairs.append(dict(domain_left=left, domain_right=right, phase=phase, coordinate=coordinate,
                left_cells=COUNTS[left], right_cells=COUNTS[right], left_support_length=interval_length(l),
                right_support_length=interval_length(r), intersection_length=interval_length(intersection_intervals(l, r)),
                jaccard=jaccard(l, r)))
    grouping = defaultdict(list)
    for row in records:
        grouping[row['domain'], row['phase'], row['provided_record']].append(row)
    for (domain, phase, record), members in sorted(grouping.items()):
        row = dict(domain=domain, phase=phase, provided_record=record, batteries=len(members),
                   observed_batteries=sum(x['valid_points'] > 0 for x in members),
                   range_valid_batteries=sum(x['range_valid'] for x in members))
        for field in ('Q_start', 'Q_end', 'Q_range', 'valid_points', 'mask_runs'):
            row.update(quantiles([x[field] for x in members], field))
        sequence.append(row)
    return dict(DOMAIN_PHASE_Q=domain_rows, DOMAIN_COORDINATE_COVERAGE=coverage_rows,
                DOMAIN_COMMON_INTERVALS=interval_rows, DOMAIN_PAIR_COVERAGE=domain_pairs,
                CROSS_DOMAIN_COMMON_COVERAGE=across_domains, RECORD_POSITION_SUMMARY=sequence)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--private-output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--expected-lock', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    output = TASK / 'results'
    output.mkdir(exist_ok=True)
    assert not (output / 'AUDIT_COMPLETION.json').exists(), 'COMPLETE_AUDIT_OUTPUT_REQUIRES_NEW_VERSION'
    lock_path = TASK / 'report' / 'EXECUTION_LOCK.json'
    assert sha(lock_path) == args.expected_lock
    lock = json.loads(lock_path.read_bytes())
    assert sha(PROTOCOL) == lock['protocol_sha256']
    assert all(sha(TASK / name) == expected for name, expected in lock['code_sha256'].items())
    assert EPS_Q == 1e-8 and len(COORDINATES) == 4
    assert sha(args.input) == EXPECTED and args.input.stat().st_size == 330182867
    with np.load(args.input, allow_pickle=False) as archive:
        assert not any(any(token in name.lower() for token in ('soh', 'label', 'target', 'rul')) for name in archive.files)
        arrays = {name: archive[name] for name in MEMBERS}
        directory_members = list(archive.files)
    ids, domains = arrays['ids'].astype(str), arrays['domains'].astype(str)
    values, masks = arrays['physical_viq'], arrays['point_mask']
    assert len(set(ids)) == len(ids) == 576 and dict(Counter(domains)) == COUNTS
    assert values.shape == (576, 100, 2, 150, 3) and masks.shape == (576, 100, 2, 150)
    assert masks.dtype == bool and np.array_equal(arrays['provided_record_number'], np.arange(1, 101))
    assert np.array_equal(arrays['storage_point_index'], np.arange(150))
    assert set(arrays['physical_source'].astype(str)) == {'physical_cache_exact'}
    print(json.dumps(dict(status='AUTHENTICATED_INPUT_ONLY_COHORT_LOADED', batteries=576,
                          workers=args.workers, labels_decoded=0)), flush=True)
    jobs = ((ids[i], domains[i], values[i], masks[i]) for i in range(576))
    records, phases, coverages, populations = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(process_cell, jobs, chunksize=1), 1):
            for target, rows in zip((records, phases, coverages, populations), result):
                target.extend(rows)
            if index % 48 == 0:
                print(json.dumps(dict(status='AUDITING', batteries_complete=index)), flush=True)
    assert len(records) == 576 * 100 * 2 and len(phases) == 576 * 2 and len(coverages) == 576 * 2 * 4
    tables = aggregate(records, phases, coverages, populations)
    args.private_output.mkdir(parents=True, exist_ok=True)
    write_csv(args.private_output / 'PER_RECORD_Q_GEOMETRY.csv', records)
    write_csv(args.private_output / 'PER_BATTERY_PHASE_Q.csv', phases)
    write_csv(args.private_output / 'PER_BATTERY_COORDINATE_COVERAGE.csv', coverages)
    (args.private_output / 'PER_BATTERY_COMMON_REGIONS.json').write_text(
        json.dumps(populations, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    for name, rows in tables.items():
        write_csv(output / (name + '.csv'), rows)
    assert sha(args.input) == EXPECTED
    assert sha(PROTOCOL) == lock['protocol_sha256']
    assert all(sha(TASK / name) == expected for name, expected in lock['code_sha256'].items())
    files = {path.name: dict(sha256=sha(path), bytes=path.stat().st_size)
             for path in sorted(output.glob('*.csv'))}
    private_files = {path.name: dict(sha256=sha(path), bytes=path.stat().st_size)
                     for path in sorted(args.private_output.iterdir()) if path.is_file()}
    receipt = dict(status='COMPLETE_INPUT_ONLY_Q_COORDINATE_AUDIT', cohort_batteries=576,
        domain_counts=COUNTS, phase_records=len(records), battery_phases=len(phases), coordinate_units=len(coverages),
        input_archive_sha256=EXPECTED, input_archive_bytes=330182867, input_SHA_rechecked_after_audit=True,
        execution_lock_sha256=args.expected_lock, protocol_sha256=lock['protocol_sha256'],
        input_members_decoded=list(MEMBERS), archive_directory_members=directory_members,
        physical_source_counts=dict(Counter(arrays['physical_source'].astype(str))),
        source_or_target_labels_decoded=0, model_forwards=0, optimizer_updates=0, source_scaler_refits=0,
        requested_batteries_deleted=0, original_inputs_or_masks_modified=False,
        worker_processes=args.workers, wall_seconds=time.monotonic() - started,
        environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform()),
        public_tables=files, private_tables=private_files)
    payload = json.dumps(receipt, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    (output / 'AUDIT_COMPLETION.json').write_text(payload, encoding='utf-8')
    (args.private_output / 'AUDIT_COMPLETION.json').write_text(payload, encoding='utf-8')
    print(json.dumps({key: receipt[key] for key in ('status', 'cohort_batteries', 'phase_records', 'wall_seconds')}), flush=True)


if __name__ == '__main__':
    main()
