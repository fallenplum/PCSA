"""Independent input-array replay using endpoint-event coverage, without audit imports."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np


EPS = 1e-8
EXPECTED_INPUT = '6bc4cac9d11ff91cc829f8a3f155db9f498730b7db702552cc596b8c21eb6767'
TASK = Path(__file__).resolve().parents[1]
COORDINATES = ('raw', 'shifted', 'relative_range')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def event_regions(sets, required=1):
    """Count half-open interval coverage via independent NumPy event summation."""
    starts, ends = [], []
    for intervals in sets:
        for lower, upper in intervals:
            if upper > lower:
                starts.append(lower)
                ends.append(upper)
    if not starts or required > len(sets):
        return []
    values = np.asarray(starts + ends, np.float64)
    coordinates, inverse = np.unique(values, return_inverse=True)
    increments = np.r_[np.ones(len(starts), np.int64), -np.ones(len(ends), np.int64)]
    changes = np.bincount(inverse, weights=increments, minlength=len(coordinates))
    active = np.cumsum(changes)[:-1] >= required
    borders = np.flatnonzero(np.diff(np.r_[False, active, False].astype(np.int8)))
    return [(float(coordinates[a]), float(coordinates[b])) for a, b in zip(borders[::2], borders[1::2])]


def length(intervals):
    return float(np.sum([upper - lower for lower, upper in intervals], dtype=np.float64))


def common_and_union(left, right):
    return length(event_regions([left, right], 2)), length(event_regions([left, right], 1))


def basic(values, original):
    finite = np.isfinite(values).all(axis=1)
    valid = original & finite
    positions = np.nonzero(valid)[0]
    edges = np.nonzero(valid[1:] & valid[:-1])[0]
    left, right = values[edges, 2], values[edges + 1, 2]
    differences = right - left
    positive = int(np.sum(differences > EPS))
    negative = int(np.sum(differences < -EPS))
    flat = len(edges) - positive - negative
    run_starts = int(valid[0]) + int(np.sum(valid[1:] & ~valid[:-1]))
    support = event_regions([[(min(a, b), max(a, b)) for a, b in zip(left, right) if a != b]])
    direction = ('no_valid_points' if not len(positions) else
                 'no_adjacent_edges' if not len(edges) else
                 'mixed' if positive and negative else
                 'increasing' if positive else 'decreasing' if negative else 'flat')
    result = dict(original_mask_points=int(original.sum()), valid_points=len(positions),
        mask_runs=run_starts, adjacent_edges=len(edges), nonzero_adjacent_edges=int(np.sum(differences != 0)),
        first_valid_index=int(positions[0]) if len(positions) else None,
        last_valid_index=int(positions[-1]) if len(positions) else None,
        orig_mask_nonfinite_points=int(np.sum(original & ~finite)),
        masked_nonfinite_points=int(np.sum(~original & ~finite)),
        positive_edges=positive, negative_edges=negative, flat_edges=flat, direction=direction,
        Q_start=None, Q_end=None, Q_min=None, Q_max=None, Q_range=None, Q_net=None,
        Q_total_variation=float(np.sum(np.abs(differences))) if len(edges) else None,
        raw_support_length=length(support), range_valid=False, endpoint_valid=False)
    if len(positions):
        q = values[positions, 2]
        result.update(Q_start=float(q[0]), Q_end=float(q[-1]), Q_min=float(np.min(q)),
            Q_max=float(np.max(q)), Q_range=float(np.ptp(q)), Q_net=float(q[-1] - q[0]),
            range_valid=bool(np.ptp(q) > EPS), endpoint_valid=bool(abs(q[-1] - q[0]) > EPS))
    return result, support


def coverage(supports):
    count = len(supports)
    sizes = [length(region) for region in supports]
    average = float(np.mean(sizes)) if sizes else None
    common = length(event_regions(supports, count)) if count else 0.
    return dict(available_records=count, records_with_positive_support=sum(size > 0 for size in sizes),
        mean_support_length=average, union_length=length(event_regions([r for r in supports], 1)),
        intersection_length=common,
        intersection_over_mean=common / average if count >= 2 and average and average > 0 else None,
        coverage80_available_length=length(event_regions(supports, math.ceil(.8 * count))) if count else 0.,
        coverage80_requested_length=length(event_regions(supports, 80)),
        coverage100_requested_length=length(event_regions(supports, 100)))


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def parse(value, expected):
    if value == '':
        return None
    if isinstance(expected, bool):
        assert value in ('True', 'False')
        return value == 'True'
    if isinstance(expected, str):
        return value
    return float(value)


def self_checks():
    assert event_regions([[(0., 1.), (2., 3.)]], 1) == [(0., 1.), (2., 3.)]
    sets = [[(0., 2.)], [(1., 3.)], [(0., 1.), (2., 3.)]]
    assert length(event_regions(sets, 3)) == 0.
    for i in range(3):
        for j in range(i + 1, 3):
            assert common_and_union(sets[i], sets[j])[0] > 0
    assert event_regions([[], [(0., 1.)]], 2) == []
    assert coverage([])['intersection_over_mean'] is None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--private-results', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    self_checks()
    main_completion = TASK / 'results' / 'AUDIT_COMPLETION.json'
    assert main_completion.exists(), 'MAIN_AUDIT_MUST_COMPLETE_BEFORE_INDEPENDENT_REPLAY'
    completion = json.loads(main_completion.read_bytes())
    assert completion['status'] == 'COMPLETE_INPUT_ONLY_Q_COORDINATE_AUDIT'
    assert sha(args.input) == EXPECTED_INPUT
    script_before = sha(Path(__file__))
    with np.load(args.input, allow_pickle=False) as source:
        identities = source['ids'].astype(str)
        domains = source['domains'].astype(str)
        values = source['physical_viq']
        masks = source['point_mask']
    assert values.shape == (576, 100, 2, 150, 3) and masks.shape == (576, 100, 2, 150)
    selected = set()
    for domain in sorted(set(domains)):
        candidates = np.nonzero(domains == domain)[0]
        selected.update(sorted(candidates, key=lambda index: hashlib.sha256(str(identities[index]).encode()).hexdigest())[:2])
    selected_digest = hashlib.sha256('\n'.join(sorted(str(identities[index]) for index in selected)).encode()).hexdigest()
    phase_rows = {(row['cell_id'], int(row['phase'])): row
                  for row in csv_rows(args.private_results / 'PER_BATTERY_PHASE_Q.csv')}
    cover_rows = {(row['cell_id'], int(row['phase']), row['coordinate']): row
                  for row in csv_rows(args.private_results / 'PER_BATTERY_COORDINATE_COVERAGE.csv')}
    full_rows = iter(csv_rows(args.private_results / 'PER_RECORD_Q_GEOMETRY.csv'))
    maximum = defaultdict(float)
    checked = Counter()
    missing = Counter()
    failures = []
    domain_phase_values = defaultdict(list)

    def check(row, field, expected, group):
        actual = parse(row[field], expected)
        checked[group] += 1
        if expected is None:
            missing[group] += 1
            if actual is not None:
                failures.append(dict(group=group, field=field, expected=None, actual=actual))
        elif isinstance(expected, (str, bool)):
            if actual != expected:
                failures.append(dict(group=group, field=field, expected=expected, actual=actual))
        elif actual is None:
            failures.append(dict(group=group, field=field, expected=expected, actual=None))
        else:
            difference = abs(float(actual) - float(expected))
            maximum[group] = max(maximum[group], difference)
            if difference > 1e-10:
                failures.append(dict(group=group, field=field, expected=expected, actual=actual, abs_difference=difference))

    for cell_index, identity in enumerate(identities):
        for phase in range(2):
            basics, local_supports = [], {name: [] for name in COORDINATES}
            for record in range(100):
                row = next(full_rows)
                assert (row['cell_id'], row['domain'], int(row['phase']), int(row['provided_record'])) == (
                    str(identity), str(domains[cell_index]), phase, record + 1)
                expected, raw_support = basic(values[cell_index, record, phase], masks[cell_index, record, phase])
                for field, value in expected.items():
                    check(row, field, value, 'all_record_basics_and_raw_support')
                basics.append(expected)
                if cell_index in selected and expected['range_valid']:
                    origin, span = expected['Q_start'], expected['Q_range']
                    local_supports['raw'].append((record, raw_support))
                    local_supports['shifted'].append((record, [(a - origin, b - origin) for a, b in raw_support]))
                    local_supports['relative_range'].append((record, [((a - origin) / span, (b - origin) / span)
                                                                 for a, b in raw_support]))
            phase_row = phase_rows[str(identity), phase]
            observed = [row for row in basics if row['valid_points'] > 0]
            phase_expected = dict(observed_records=len(observed), range_valid_records=sum(row['range_valid'] for row in basics),
                endpoint_valid_records=sum(row['endpoint_valid'] for row in basics), valid_points=sum(row['valid_points'] for row in basics),
                point_coverage_fraction=sum(row['valid_points'] for row in basics) / 15000.,
                edge_coverage_fraction=sum(row['adjacent_edges'] for row in basics) / 14900.,
                mixed_direction_fraction=sum(row['direction'] == 'mixed' for row in basics) / len(observed) if observed else None)
            for name in ('Q_start', 'Q_end', 'Q_range', 'Q_net'):
                phase_expected[name + '_within_cell_median'] = (
                    float(np.median([row[name] for row in observed])) if observed else None)
            for field, expected in phase_expected.items():
                check(phase_row, field, expected, 'all_battery_phase_aggregates')
            domain_phase_values[str(domains[cell_index]), phase].append(phase_expected)
            if cell_index in selected:
                for coordinate in COORDINATES:
                    current = cover_rows[str(identity), phase, coordinate]
                    available = local_supports[coordinate]
                    expected_coverage = coverage([support for _, support in available])
                    early = [support for record, support in available if record < 20]
                    late = [support for record, support in available if record >= 80]
                    expected_coverage.update(early_available_records=len(early), late_available_records=len(late),
                                             early_late_80_available_jaccard=None)
                    if len(early) >= 3 and len(late) >= 3:
                        e = event_regions(early, math.ceil(.8 * len(early)))
                        l = event_regions(late, math.ceil(.8 * len(late)))
                        intersection, union = common_and_union(e, l)
                        expected_coverage['early_late_80_available_jaccard'] = intersection / union if union > 0 else None
                    for field, expected in expected_coverage.items():
                        check(current, field, expected, 'hash_selected_coordinate_coverage')
        if (cell_index + 1) % 96 == 0:
            print(json.dumps(dict(status='INDEPENDENT_REPLAY', batteries=cell_index + 1)), flush=True)
    assert next(full_rows, None) is None
    for row in csv_rows(TASK / 'results' / 'DOMAIN_PHASE_Q.csv'):
        selected_phases = domain_phase_values[row['domain'], int(row['phase'])]
        check(row, 'batteries', len(selected_phases), 'domain_phase_aggregates')
        check(row, 'observed_record_slots', sum(item['observed_records'] for item in selected_phases), 'domain_phase_aggregates')
        check(row, 'point_coverage_fraction_battery_equal_mean',
              float(np.mean([item['point_coverage_fraction'] for item in selected_phases])), 'domain_phase_aggregates')
        for name in ('Q_start', 'Q_end', 'Q_range', 'Q_net'):
            finite = [item[name + '_within_cell_median'] for item in selected_phases
                      if item[name + '_within_cell_median'] is not None]
            for label, fraction in (('q05', .05), ('median', .5), ('q95', .95)):
                value = float(np.quantile(finite, fraction, method='linear')) if finite else None
                check(row, name + '_cell_median_' + label, value, 'domain_phase_aggregates')
    assert sha(args.input) == EXPECTED_INPUT and sha(Path(__file__)) == script_before
    report = dict(status='PASS_INDEPENDENT_ARRAY_REPLAY' if not failures else 'FAIL_INDEPENDENT_ARRAY_REPLAY',
        input_archive_sha256=EXPECTED_INPUT, input_SHA_rechecked_after_replay=True,
        primary_completion_sha256=sha(main_completion), verifier_sha256=script_before,
        imported_primary_metric_functions=0, method='independent_numpy_endpoint_event_cumsum',
        cohort_batteries=576, phase_records_checked=115200, battery_phases_checked=1152,
        selected_batteries=len(selected), selected_coordinate_units=len(selected) * 2 * 3,
        selection_rule='within_each_domain_first2_sorted_by_SHA256_cell_id', selection_digest=selected_digest,
        comparisons=dict(checked), NA_comparisons_preserved=dict(missing),
        maximum_abs_differences=dict(maximum), tolerance_absolute=1e-10,
        mismatch_count=len(failures), mismatch_fields=dict(Counter(row['field'] for row in failures)),
        input_members_decoded=['ids', 'domains', 'physical_viq', 'point_mask'],
        source_or_target_labels_decoded=0, model_forwards=0, optimizer_updates=0,
        original_inputs_modified=False, synthetic_checks_passed=4, wall_seconds=time.monotonic() - started)
    (TASK / 'report' / 'INDEPENDENT_ARRAY_REPLAY.json').write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    prose = '# Q坐标实际数组独立复算\n\n'
    prose += ('**独立复算通过。**\n\n' if not failures else '**独立复算发现差异。**\n\n')
    prose += '逐一读取115200条相位记录，复核首末Q、有效范围、方向、mask和相邻合法边的连续Q支持。'
    prose += '另按每域ID哈希固定选取2块电池，共20块，对两相位及三主坐标的120单元复算共同覆盖与早晚比较。\n\n'
    prose += '使用独立NumPy端点事件累积算法，主审计函数导入数为0。源或目标SOH解码、预测和优化器更新均为0。'
    prose += 'NA在比较时保持NA。输入容器SHA在计算前后与既有身份完全一致。\n\n'
    prose += '```json\n' + json.dumps(report, ensure_ascii=False, indent=2) + '\n```\n'
    if failures:
        prose += '\n## 差异记录\n\n```json\n' + json.dumps(failures[:100], ensure_ascii=False, indent=2) + '\n```\n'
    (TASK / 'private' / 'INDEPENDENT_ARRAY_REPLAY_ZH.md').write_text(prose, encoding='utf-8')
    print(json.dumps(report), flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
