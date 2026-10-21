"""Train-prefix-only qualification of provided within-diagnostic capacities. No models."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.autonomous_research_20261020 import calendar_baseline_data as bound
from scripts.autonomous_research_20261020 import qualify_calendar_provided_product as old

PRIVATE = ROOT / '.cache/autonomous_research_20261020/calendar_within_diagnostic_qualification_v1'
PUBLIC = ROOT / 'results/autonomous_research_20261020/calendar_within_diagnostic_qualification_v1'
PROTOCOL = ROOT / 'report/autonomous_research_20261020/calendar_within_diagnostic_qualification_v1/PROTOCOL.md'
TEST = ROOT / 'tests/test_qualify_calendar_within_diagnostic.py'
SCOPE = 'CALENDAR_TRAIN120_FIXED_FOUR_PROVIDED_RPT_WITHIN_DIAGNOSTIC_V1'
COLUMNS = tuple(f'RPT0.2C_{i}_{kind}_capacity' for i in range(3) for kind in ('D', 'C', 'C_CV'))
SHARED = 'RPT0.2C_2_D_capacity'
RESPONSES = ('d02', 'd12', 'cv0', 'cv1', 'cv2')
EXPECTED_CELLS, MAX_SCALARS = 120, 4320
DEPENDENCIES = {
    'scripts/autonomous_research_20261020/calendar_baseline_data.py': '2d3357fbd0c928dd9e2f99b4f860e872104e692a2c24ae77bdf402f444906e8e',
    'scripts/autonomous_research_20261020/qualify_calendar_provided_product.py': '987ab926e979a2dd58c1c1fae22f11e998fa42923588e991764803bd6cff87ea',
}


class QualificationError(ValueError): pass


def require(test, code):
    if not test: raise QualificationError(code)


def sha(path): return bound.sha(path)
def read(path): return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(old.safe(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def identity():
    actual = {name: sha(ROOT / name) for name in DEPENDENCIES}
    require(actual == DEPENDENCIES, 'FROZEN_BOUND_MODULE_CHANGED')
    paths = [Path(__file__), TEST, PROTOCOL]
    return {**actual, **{p.relative_to(ROOT).as_posix(): sha(p) for p in paths}}


def counters():
    return dict(summary_string_unescapes=0, selected_json_scalar_decodes=0, selected_json_scalar_decode_attempts=0,
                selected_non_scalar_containers=0, selected_column_object_decodes=0,
                future_row_scalar_decodes=0, other_column_value_decodes=0)


def object_spans(raw):
    """Decode keys only; values remain byte spans, including all skipped future rows."""
    c = old.Cursor(raw); c.expect(b'{'); seen = set()
    c.ws()
    if raw[c.i:c.i + 1] == b'}': c.i += 1
    else:
        while True:
            key = c.string()
            require(key not in seen, 'DUPLICATE_JSON_KEY')
            seen.add(key); c.expect(b':'); c.ws(); start = c.i; c.skip()
            yield key, start, c.i
            c.ws()
            if raw[c.i:c.i + 1] == b'}': c.i += 1; break
            c.expect(b',')
    c.ws(); require(c.i == len(raw), 'JSON_TRAILING_BYTES')


def selected_scalar(raw, count):
    token = raw.strip()
    if token.startswith((b'{', b'[')):
        count['selected_non_scalar_containers'] += 1
        return dict(non_scalar_container_sha256=hashlib.sha256(raw).hexdigest()), None, 'NON_SCALAR_CONTAINER'
    count['selected_json_scalar_decode_attempts'] += 1
    require(count['selected_json_scalar_decode_attempts'] <= MAX_SCALARS, 'SELECTED_SCALAR_BUDGET')
    value = json.loads(raw)
    count['selected_json_scalar_decodes'] += 1
    if value is None: return value, None, 'NULL'
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return value, None, 'INVALID_TYPE'
    try: number = float(value)
    except (ValueError, OverflowError): return value, None, 'NOT_NUMERIC'
    if not math.isfinite(number): return value, None, 'NONFINITE'
    return value, number, 'FINITE_POSITIVE' if number > 0 else 'FINITE_NONPOSITIVE'


def parse_selected_slots(body, row_keys, count):
    """Two-level selection: never json.loads a capacity column or future row value."""
    require(len(row_keys) == 4 and len(set(row_keys)) == 4 and all(isinstance(x, str) for x in row_keys), 'FOUR_FIXED_UNIQUE_STRING_ROW_KEYS')
    outer = None
    for key, start, end in object_spans(body):
        if key == 'summary_data':
            token = body[start:end].strip()
            require(token.startswith(b'"'), 'SUMMARY_CONTAINER_STRING_REQUIRED')
            outer = json.loads(token)
            require(isinstance(outer, str), 'SUMMARY_CONTAINER_STRING_REQUIRED')
            count['summary_string_unescapes'] += 1
    require(outer is not None, 'SUMMARY_CONTAINER_STRING_REQUIRED')
    raw = outer.encode('utf-8'); requested = set(row_keys)
    values = {col: [None] * 4 for col in COLUMNS}; numeric = {col: [None] * 4 for col in COLUMNS}
    classes = {col: ['MISSING_COLUMN'] * 4 for col in COLUMNS}; presence = {col: False for col in COLUMNS}
    selected_order = {}
    for column, start, end in object_spans(raw):
        if column not in values: continue
        presence[column] = True; classes[column] = ['MISSING_ROW'] * 4
        column_raw = raw[start:end]
        require(column_raw.lstrip().startswith(b'{'), 'SELECTED_COLUMN_OBJECT_REQUIRED')
        found = []
        for key, a, b in object_spans(column_raw):
            if key not in requested: continue
            slot = row_keys.index(key); found.append(key)
            value, number, status = selected_scalar(column_raw[a:b], count)
            values[column][slot], numeric[column][slot], classes[column][slot] = value, number, status
        selected_order[column] = found
    require(presence[SHARED] and set(selected_order[SHARED]) == requested,
            'SHARED_THIRD_D_FIXED_ROW_KEYS_CHANGED')
    return dict(row_keys=list(row_keys), columns=list(COLUMNS), values=values, numeric=numeric,
                classes=classes, positive_mask={c: [x == 'FINITE_POSITIVE' for x in classes[c]] for c in COLUMNS},
                column_presence=presence, selected_order=selected_order)


def validate_shared(selection, original_ratios):
    require(len(original_ratios) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x) and x > 0 for x in original_ratios), 'OLD_FOUR_SUPPORTED_RATIOS_REQUIRED')
    q = selection['numeric'][SHARED]
    require(all(x is not None and x > 0 and math.isfinite(x) for x in q), 'SHARED_THIRD_D_NOT_FINITE_POSITIVE')
    ratios = [x / q[0] for x in q]
    require(all(math.isfinite(x) and x > 0 for x in ratios), 'SHARED_RATIO_NOT_FINITE_POSITIVE')
    require(all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12) for a, b in zip(ratios, original_ratios)),
            'SHARED_THIRD_D_RATIO_MISMATCH')
    return ratios


def response_values(selection):
    n = selection['numeric']; out = {key: [None] * 4 for key in RESPONSES}
    pairs = [('d02', COLUMNS[0], COLUMNS[6]), ('d12', COLUMNS[3], COLUMNS[6])]
    pairs += [(f'cv{i}', COLUMNS[3*i+2], COLUMNS[3*i+1]) for i in range(3)]
    for name, left, right in pairs:
        for k, (a, b) in enumerate(zip(n[left], n[right])):
            if a is None or b is None or not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0): continue
            denominator = b if name.startswith('d') else a
            value = (a - b) / denominator
            if math.isfinite(value): out[name][k] = value
    return out


def distribution(values):
    values = [x for x in values if x is not None]
    if not values: return dict(count=0, median=None, q25=None, q75=None, min=None, max=None, positive=0, negative=0, zero=0)
    values = sorted(values)
    def quantile(probability):
        position = (len(values) - 1) * probability; low = math.floor(position); high = math.ceil(position)
        fraction = position - low
        return math.fsum((values[low] * (1 - fraction), values[high] * fraction))
    return dict(count=len(values), median=quantile(.5), q25=quantile(.25), q75=quantile(.75),
                min=values[0], max=values[-1], positive=sum(x > 0 for x in values),
                negative=sum(x < 0 for x in values), zero=sum(x == 0 for x in values))


def coverage(records):
    """Only support/missing counters, never subgroup response or capacity values."""
    return dict(registered_cells=len(records), registered_fixed_slots=4 * len(records),
        columns={col: dict(present_cells=sum(r['selection']['column_presence'][col] for r in records),
                 slot_classes=dict(Counter(x for r in records for x in r['selection']['classes'][col]))) for col in COLUMNS},
        responses={key: dict(supported_cells=sum(any(v is not None for v in r['responses'][key]) for r in records),
                  supported_slots=sum(v is not None for r in records for v in r['responses'][key])) for key in RESPONSES})


def aggregate(records):
    require(len({r['uid'] for r in records}) == len(records), 'DUPLICATE_FIXED_CELL')
    out = dict(cohort=coverage(records), responses={})
    for key in RESPONSES:
        slot = [x for r in records for x in r['responses'][key]]; by_condition = defaultdict(list); means = []
        for record in records:
            supported = [x for x in record['responses'][key] if x is not None]
            if supported:
                mean = math.fsum(x / len(supported) for x in supported)
                means.append(mean); by_condition[record['condition_alias']].append(mean)
        condition_means = [math.fsum(x / len(vals) for x in vals) for vals in by_condition.values()]
        out['responses'][key] = dict(slot_distribution=distribution(slot), cell_available_slot_mean_distribution=distribution(means),
            condition_equal_cell_mean=math.fsum(x / len(condition_means) for x in condition_means) if condition_means else None,
            supported_cells=len(means), supported_conditions=len(condition_means),
            mean_support='each_cell_mean_uses_its_available_fixed_slots_then_equal_cells_then_supported_conditions')
    groups = defaultdict(list)
    for row in records: groups[row['condition_alias']].append(row)
    out['by_anonymous_condition_support_only'] = {k: coverage(v) for k, v in sorted(groups.items())}
    out['static_support_only'] = {}
    for key in ('Cell_type', 'SOC', 'Temperature'):
        groups = defaultdict(list)
        for row in records: groups[row['metadata'][key]].append(row)
        out['static_support_only'][key] = {k: coverage(v) for k, v in sorted(groups.items())}
    return out


def locations(private, public):
    require(Path(private).resolve().is_relative_to((ROOT / '.cache').resolve()), 'PRIVATE_NAMESPACE')
    require(Path(public).resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()), 'PUBLIC_NAMESPACE')


def source_selection(source):
    selected = []
    for uid, row in source.registry.items():
        if row['role'] != 'train' or uid not in source.eligible: continue
        values = bound.checked_artifact(source, uid, 'INPUT.json', 'train')
        require(values['prefix_eligible'] is True and values['fixed_prefix_rows'] == 4
                and values['history_capacity_mask'] == [True] * 4, 'FIXED_QUALIFIED_TRAIN_PREFIX_REQUIRED')
        keys = values['source_row_keys']; ratio = values['capacity_history_ratio']
        require(len(keys) == len(set(keys)) == 4 and all(isinstance(x, str) for x in keys), 'FOUR_FIXED_UNIQUE_STRING_ROW_KEYS')
        require(len(ratio) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in ratio), 'OLD_FOUR_SUPPORTED_RATIOS_REQUIRED')
        raw = source.private_root / uid / 'PROVIDED_MEMBER.raw.bin'
        require(raw.stat().st_size <= old.MEMBER_CAP, 'CACHED_MEMBER_BYTE_CAP')
        selected.append(dict(uid=uid, role='train', condition_alias=f"G{row['condition_index']:03d}",
            metadata={key: row['metadata'][key] for key in ('Cell_type', 'SOC', 'Temperature')},
            row_keys=keys, original_ratios=ratio, old_input_sha256=source.artifacts[uid]['INPUT.json'],
            raw_sha256=source.artifacts[uid]['PROVIDED_MEMBER.raw.bin'], raw_bytes=raw.stat().st_size))
    require(len(selected) == EXPECTED_CELLS and sum(x['raw_bytes'] for x in selected) <= old.TOTAL_CAP, 'FIXED_120_TRAIN_OR_CACHE_BYTE_CAP')
    require(all(x['role'] == 'train' and x['decoded_artifact'] == 'INPUT.json' for x in source.access_log), 'ONLY_120_TRAIN_INPUT_DECODE_ALLOWED')
    return selected


def prepare(private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public); locations(private, public)
    require(not private.exists() and not public.exists(), 'PREPARATION_ALREADY_ATTEMPTED')
    code = identity(); source = bound.bind_source(); selection = source_selection(source)
    private.mkdir(parents=True); public.mkdir(parents=True)
    write(private / 'SELECTION.json', selection)
    lock = dict(scope=SCOPE, identity=code, source_binding=source.source_binding,
                source_private_root=str(source.private_root.resolve()), selection_sha256=sha(private / 'SELECTION.json'),
                cells=EXPECTED_CELLS, fixed_slots=4, columns=list(COLUMNS), max_selected_json_scalar_decodes=MAX_SCALARS,
                member_cap=old.MEMBER_CAP, total_cached_byte_cap=old.TOTAL_CAP)
    write(private / 'LOCK.json', lock)
    public_lock = {k: v for k, v in lock.items() if k != 'source_private_root'}
    public_lock.update(status='PREPARED_TRAIN_FIXED_PREFIX_ONLY_ZERO_NEW_SCALARS', private_lock_sha256=sha(private / 'LOCK.json'),
        new_capacity_scalar_decodes=0, train_INPUT_decodes=len(selection), val_or_test_or_pending_decodes=0,
        ZIP_member_opens=0, fit_calls=0, optimizer_updates=0)
    write(public / 'EXECUTION_LOCK.json', public_lock)
    return public_lock


def verify_lock(expected_lock_sha, private, public):
    private, public = Path(private), Path(public); locations(private, public)
    require(sha(public / 'EXECUTION_LOCK.json') == expected_lock_sha, 'PUBLIC_LOCK_CHANGED')
    published, lock = read(public / 'EXECUTION_LOCK.json'), read(private / 'LOCK.json')
    require(sha(private / 'LOCK.json') == published['private_lock_sha256'], 'PRIVATE_LOCK_CHANGED')
    require(lock['scope'] == SCOPE and lock['identity'] == identity(), 'FROZEN_SCOPE_CODE_OR_PROTOCOL_CHANGED')
    require(all(published[k] == v for k, v in lock.items() if k != 'source_private_root'), 'PUBLIC_PRIVATE_LOCK_MISMATCH')
    require(sha(private / 'SELECTION.json') == lock['selection_sha256'], 'FIXED_SELECTION_CHANGED')
    source = bound.bind_source()
    require(source.source_binding == lock['source_binding'] and source.private_root.resolve() == Path(lock['source_private_root']).resolve(), 'OLD_SOURCE_BINDING_CHANGED')
    selection = read(private / 'SELECTION.json')
    current = {uid for uid, row in source.registry.items() if row['role'] == 'train' and uid in source.eligible}
    require(len(selection) == EXPECTED_CELLS and {row['uid'] for row in selection} == current, 'FIXED_TRAIN120_SELECTION_REQUIRED')
    for row in selection:
        uid = row['uid']; require(row['role'] == source.registry[uid]['role'] == 'train', 'ONLY_FIXED_TRAIN_ROLE_ALLOWED')
        require(row['old_input_sha256'] == source.artifacts[uid]['INPUT.json'] and row['raw_sha256'] == source.artifacts[uid]['PROVIDED_MEMBER.raw.bin'], 'FIXED_OLD_INPUT_RAW_BINDING_CHANGED')
    return lock, source, selection


def build(expected_lock_sha, private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    lock, source, selected = verify_lock(expected_lock_sha, private, public)
    with (private / 'CLAIM.json').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(dict(status='ONCE_NO_RETRY', lock_sha256=expected_lock_sha)) + '\n')
    count = counters(); records = []; ledgers = []; returned = 0; stage = 'FIXED_CACHE_ONLY'; unit = None
    try:
        for unit in selected:
            uid = unit['uid']; stage = 'READ_FIXED_HASHED_CACHE'
            path = source.private_root / uid / 'PROVIDED_MEMBER.raw.bin'
            with path.open('rb') as stream: body = stream.read(lock['member_cap'] + 1)
            returned += len(body)
            require(len(body) == unit['raw_bytes'] <= lock['member_cap'] and returned <= lock['total_cached_byte_cap'], 'CACHE_BYTE_BUDGET_OR_SIZE')
            require(hashlib.sha256(body).hexdigest() == unit['raw_sha256'], 'FIXED_CACHED_RAW_CHANGED')
            before = dict(count); stage = 'SELECT_NINE_COLUMNS_FOUR_FIXED_ROWS'
            parsed = parse_selected_slots(body, unit['row_keys'], count)
            result = dict(uid=uid, row_keys=unit['row_keys'], raw_sha256=unit['raw_sha256'], old_input_sha256=unit['old_input_sha256'],
                          selection=parsed, metadata=unit['metadata'], condition_alias=unit['condition_alias'])
            # Preserve already consumed selected values even if the shared-contract check fails.
            write(private / uid / 'SELECTED_SLOTS.json', result)
            stage = 'CHECK_SHARED_THIRD_D'; validate_shared(parsed, unit['original_ratios'])
            result['responses'] = response_values(parsed)
            write(private / uid / 'SELECTED_SLOTS.json', result)
            ledger = dict(uid=uid, status='QUALIFIED_FIXED_PROVIDED_INTERFACE_NOT_PREDICTIVE_GAIN',
                raw_sha256=unit['raw_sha256'], old_input_sha256=unit['old_input_sha256'],
                selected_slots_sha256=sha(private / uid / 'SELECTED_SLOTS.json'), cached_bytes=len(body),
                counter_delta={k: count[k] - before[k] for k in count}, shared_third_D_ratio_matches=True,
                coverage=coverage([result]))
            write(private / uid / 'LEDGER.json', ledger); ledgers.append(ledger); records.append(result)
            write(private / 'PROGRESS.json', dict(completed_cells=len(records), cached_bytes_returned=returned, counters=count))
        require(len(records) == EXPECTED_CELLS and count['selected_json_scalar_decodes'] <= MAX_SCALARS, 'COMPLETE_FIXED_COHORT_AND_SCALAR_BUDGET')
        write(private / 'CELL_LEDGERS.json', ledgers)
        manifest = {p.relative_to(private).as_posix(): sha(p) for p in sorted(private.rglob('*')) if p.is_file() and p.name not in ('ARTIFACTS.json', 'DONE.json')}
        write(private / 'ARTIFACTS.json', manifest)
        result = dict(status='COMPLETE_TRAIN_FIXED_PREFIX_PROVIDED_RPT_INTERFACE_NO_TRAINING', scope=SCOPE,
            lock_sha256=expected_lock_sha, cells_completed=len(records), fixed_requested_slots=EXPECTED_CELLS * 4 * 9,
            cached_bytes_returned=returned, counters=count, aggregate=aggregate(records),
            private_artifacts_sha256=sha(private / 'ARTIFACTS.json'), private_cell_ledgers_sha256=sha(private / 'CELL_LEDGERS.json'),
            source_binding=lock['source_binding'], selected_rows_from_existing_INPUT_only=True,
            additional_capacity_columns=8, common_existing_capacity_columns=1,
            new_ZIP_member_opens=0, future_label_decodes=0, val_test_pending_payload_decodes=0,
            fit_calls=0, optimizer_updates=0, automatic_retries=0, no_predictive_gain_or_causal_claim=True,
            time_scope='offline_full_provided_RPT_not_diagnostic_start_online_availability')
        write(public / 'QUALIFICATION.json', result)
        write(private / 'DONE.json', dict(status=result['status'], qualification_sha256=sha(public / 'QUALIFICATION.json'), artifact_manifest_sha256=result['private_artifacts_sha256']))
        return result
    except BaseException as error:
        failure = dict(status='STOP_NO_RETRY', stage=stage, uid=unit['uid'] if unit else None,
            error_type=type(error).__name__, message=str(error), completed_cells=len(records), cached_bytes_returned=returned, counters=count)
        write(private / 'FAILURE.json', failure)
        if unit:
            write(private / unit['uid'] / 'FAILURE.json', failure)
        write(public / 'QUALIFICATION.json', dict(status='STOP_NO_RETRY', scope=SCOPE, lock_sha256=expected_lock_sha,
            stage=stage, error_type=type(error).__name__, completed_cells=len(records), cached_bytes_returned=returned,
            counters=count, new_ZIP_member_opens=0, future_label_decodes=0, val_test_pending_payload_decodes=0,
            fit_calls=0, optimizer_updates=0, automatic_retries=0))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('command', choices=('prepare', 'build'))
    p.add_argument('--private-root', type=Path, default=PRIVATE); p.add_argument('--public-root', type=Path, default=PUBLIC)
    p.add_argument('--expected-lock-sha'); args = p.parse_args()
    if args.command == 'prepare': result = prepare(args.private_root, args.public_root)
    else:
        p.error('--expected-lock-sha required') if not args.expected_lock_sha else None
        result = build(args.expected_lock_sha, args.private_root, args.public_root)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__': main()
