"""Descriptive strict-100-record support supplement after the main Q audit."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

from q_geometry import (COORDINATES, EPS_Q, coverage_intervals, intersection_intervals,
                        interval_length, record_geometry)


TASK = Path(__file__).resolve().parents[1]
SPEC = TASK / 'report/STRICT_COVERAGE_SUPPLEMENT_SPEC.json'
INPUT_SHA = '6bc4cac9d11ff91cc829f8a3f155db9f498730b7db702552cc596b8c21eb6767'
GEOMETRY_SHA = '063fb4b31beac551e2927483d3dc0755c74beb2e34fb62e02b2ee3de39bf8fd9'
COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30,
              RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
MEMBERS = ('ids', 'domains', 'physical_viq', 'point_mask', 'physical_source',
           'provided_record_number', 'storage_point_index')
FRACTIONS = (.8, 1.)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    assert rows
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def strict_record_region(defined_supports):
    """Keep all100 requested units even when fewer supports have a definition."""
    assert len(defined_supports) <= 100
    return coverage_intervals(defined_supports, required_count=100)


def cell_fraction_region(cell_supports, fraction):
    assert cell_supports and fraction in FRACTIONS
    required = (4 * len(cell_supports) + 4) // 5 if fraction == .8 else len(cell_supports)
    return coverage_intervals(cell_supports, required), required


def synthetic_acceptance():
    empty = strict_record_region([])
    complete = strict_record_region([[(0., 1.)]] * 100)
    assert empty == [] and complete == [(0., 1.)]
    for fraction in FRACTIONS:
        region, required = cell_fraction_region([empty, complete], fraction)
        assert region == [] and required == 2
    partial = [[(0., 1.)]] * 80 + [[(2., 3.)]] * 20
    assert coverage_intervals(partial, 80) == [(0., 1.)]
    assert strict_record_region(partial) == []
    population = [complete] * 4 + [strict_record_region(partial)]
    robust, required80 = cell_fraction_region(population, .8)
    strict, required100 = cell_fraction_region(population, 1.)
    assert robust == [(0., 1.)] and strict == [] and (required80, required100) == (4, 5)
    return dict(status='STRICT_COVERAGE_SYNTHETIC_PASS', cases=2,
                empty_cells_retained=True, all_record_intersection_differs_from80pct=True,
                conditional_labels_or_models_used=0, code_sha256=sha(__file__))


def process_cell(job):
    identity, domain, values, masks = job
    rows = []
    for phase in range(2):
        records = [record_geometry(values[record, phase], masks[record, phase]) for record in range(100)]
        for coordinate in COORDINATES:
            defined = [row['supports'][coordinate] for row in records if row['supports'][coordinate] is not None]
            support = strict_record_region(defined)
            rows.append(dict(cell_id=identity, domain=domain, phase=phase, coordinate=coordinate,
                             requested_record_slots=100, defined_record_supports=len(defined),
                             records_with_positive_support=sum(interval_length(unit) > 0 for unit in defined),
                             interval_length=interval_length(support), interval_segments=support))
    return rows


def aggregate(private_rows):
    domain_rows, common_rows = [], []
    regions = {}
    for domain, phase, coordinate in itertools.product(COUNTS, range(2), COORDINATES):
        members = [row for row in private_rows if
                   (row['domain'], row['phase'], row['coordinate']) == (domain, phase, coordinate)]
        assert len(members) == COUNTS[domain]
        supports = [row['interval_segments'] for row in members]
        for fraction in FRACTIONS:
            region, required = cell_fraction_region(supports, fraction)
            regions[domain, phase, coordinate, fraction] = region
            domain_rows.append(dict(
                domain=domain, phase=phase, coordinate=coordinate,
                requested_record_slots_per_cell=100, within_cell_record_fraction=1.,
                cell_fraction=fraction, denominator_frozen_cells=COUNTS[domain], required_cells=required,
                cells_with100_defined_records=sum(row['defined_record_supports'] == 100 for row in members),
                cells_with_any_defined_records=sum(row['defined_record_supports'] > 0 for row in members),
                positive_support_cells=sum(row['interval_length'] > 0 for row in members),
                interval_length=interval_length(region), interval_segments=json.dumps(region),
                status='POSITIVE_STRICT_RECORD_INTERVAL' if region else 'EMPTY_STRICT_RECORD_COMMON_SUPPORT',
            ))
    for phase, coordinate, fraction in itertools.product(range(2), COORDINATES, FRACTIONS):
        domain_sets = [regions[domain, phase, coordinate, fraction] for domain in COUNTS]
        common = domain_sets[0]
        for other in domain_sets[1:]:
            common = intersection_intervals(common, other)
        common_rows.append(dict(
            phase=phase, coordinate=coordinate, requested_record_slots_per_cell=100,
            within_cell_record_fraction=1., within_domain_cell_fraction=fraction,
            denominator_domains=len(COUNTS), domains_with_positive_support=sum(bool(unit) for unit in domain_sets),
            interval_length=interval_length(common), interval_segments=json.dumps(common),
            status='POSITIVE_TEN_DOMAIN_STRICT_RECORD_INTERVAL' if common else 'EMPTY_TEN_DOMAIN_STRICT_RECORD_INTERSECTION',
        ))
    assert len(domain_rows) == 160 and len(common_rows) == 16
    return domain_rows, common_rows


def verify_core(lock):
    for name, expected in lock['code_sha256'].items():
        assert sha(TASK / name) == expected, 'LOCKED_MAIN_AUDIT_CODE_CHANGED'
    assert sha(TASK / 'scripts/q_geometry.py') == GEOMETRY_SHA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic-only', action='store_true')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--private-output', type=Path)
    parser.add_argument('--workers', type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument('--expected-spec-sha')
    args = parser.parse_args()
    if args.synthetic_only:
        print(json.dumps(synthetic_acceptance()))
        return
    assert args.input and args.private_output and args.expected_spec_sha
    started = time.monotonic()
    spec_hash = sha(SPEC)
    assert spec_hash == args.expected_spec_sha
    spec = json.loads(SPEC.read_bytes())
    assert spec['script_sha256'] == sha(__file__) and spec['registered_after_main_audit'] is True
    lock_path = TASK / 'report/EXECUTION_LOCK.json'
    lock = json.loads(lock_path.read_bytes())
    assert sha(lock_path) == spec['main_execution_lock_sha256']
    verify_core(lock)
    main_completion = TASK / 'results/AUDIT_COMPLETION.json'
    assert sha(main_completion) == spec['main_completion_sha256']
    assert json.loads(main_completion.read_bytes())['status'] == 'COMPLETE_INPUT_ONLY_Q_COORDINATE_AUDIT'
    assert sha(args.input) == INPUT_SHA and args.input.stat().st_size == 330182867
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
    print(json.dumps(dict(status='STRICT_SUPPLEMENT_INPUT_AUTHENTICATED', batteries=576,
                          decoded_members=list(MEMBERS), labels_decoded=0, workers=args.workers)), flush=True)
    jobs = ((ids[index], domains[index], values[index], masks[index]) for index in range(576))
    private_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(process_cell, jobs, chunksize=1), 1):
            private_rows.extend(result)
            if index % 96 == 0:
                print(json.dumps(dict(status='STRICT_SUPPLEMENT_RUNNING', cells_complete=index)), flush=True)
    assert len(private_rows) == 4608
    domain_rows, common_rows = aggregate(private_rows)
    assert all('cell_id' not in row for row in domain_rows + common_rows)
    output = TASK / 'results'
    completion = output / 'STRICT_COVERAGE_COMPLETION.json'
    assert not completion.exists(), 'COMPLETED_SUPPLEMENT_REQUIRES_NEW_VERSION'
    write_csv(output / 'STRICT_DOMAIN_COMMON_COVERAGE.csv', domain_rows)
    write_csv(output / 'STRICT_CROSS_DOMAIN_COMMON_COVERAGE.csv', common_rows)
    args.private_output.mkdir(parents=True, exist_ok=True)
    private_serializable = [dict(row, interval_segments=json.dumps(row['interval_segments'])) for row in private_rows]
    write_csv(args.private_output / 'PER_CELL_STRICT100_COVERAGE.csv', private_serializable)
    assert sha(args.input) == INPUT_SHA
    assert sha(SPEC) == spec_hash and sha(__file__) == spec['script_sha256']
    assert sha(lock_path) == spec['main_execution_lock_sha256']
    assert sha(main_completion) == spec['main_completion_sha256']
    verify_core(lock)
    receipt = dict(
        status='COMPLETE_DESCRIPTIVE_STRICT_RECORD_POPULATION_COVERAGE', registered_after_main_audit=True,
        cohort_batteries=576, private_cell_coordinate_units=4608, public_domain_rows=160, public_cross_domain_rows=16,
        input_archive_sha256=INPUT_SHA, input_SHA_rechecked_after_supplement=True,
        input_members_decoded=list(MEMBERS), archive_directory_members=directory_members,
        supplement_spec_sha256=spec_hash, script_sha256=spec['script_sha256'], geometry_code_sha256=GEOMETRY_SHA,
        main_execution_lock_sha256=spec['main_execution_lock_sha256'], main_completion_sha256=spec['main_completion_sha256'],
        original_main_code_files_changed=0, original_main_results_changed=0,
        source_or_target_labels_decoded=0, model_forwards=0, optimizer_updates=0,
        worker_processes=args.workers, wall_seconds=time.monotonic() - started,
        public_tables={name: dict(sha256=sha(output / name), bytes=(output / name).stat().st_size)
                       for name in ('STRICT_DOMAIN_COMMON_COVERAGE.csv', 'STRICT_CROSS_DOMAIN_COMMON_COVERAGE.csv')},
        private_table=dict(filename='PER_CELL_STRICT100_COVERAGE.csv',
                           sha256=sha(args.private_output / 'PER_CELL_STRICT100_COVERAGE.csv'),
                           bytes=(args.private_output / 'PER_CELL_STRICT100_COVERAGE.csv').stat().st_size),
    )
    payload = (json.dumps(receipt, sort_keys=True, indent=2) + '\n').encode()
    completion.write_bytes(payload)
    (args.private_output / 'STRICT_COVERAGE_COMPLETION.json').write_bytes(payload)
    print(json.dumps({key: receipt[key] for key in ('status', 'cohort_batteries', 'public_domain_rows',
                                                   'public_cross_domain_rows', 'wall_seconds')}), flush=True)


if __name__ == '__main__':
    main()
