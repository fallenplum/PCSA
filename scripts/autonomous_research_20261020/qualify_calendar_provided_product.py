"""Frozen static roles and four-column calendar source qualification. No models."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import zipfile


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'report/autonomous_research_20261020/calendar_provided_product_v1/PROTOCOL.md'
TEST = ROOT / 'tests/test_calendar_provided_product.py'
ARCHIVE_ROOT = ROOT / '.cache/autonomous_research_20261020/calendar_summary_archive_v1'
METADATA_ROOT = ROOT / '.cache/autonomous_research_20261020/calendar_static_metadata_v1'
PRIVATE = ROOT / '.cache/autonomous_research_20261020/calendar_provided_product_v1'
PUBLIC = ROOT / 'results/autonomous_research_20261020/calendar_provided_product_v1'
ARCHIVE_SHA = '49babeed89739e0850d0da8bf817801889622e1c23c83f357904fe282d0afc78'
DIRECTORY_SHA = '24cc41634edd9d9a5fc6b86b055150802a56b99daf130ba0d266a8dde4035c35'
MAPPING_SHA = '3b23f42e9fec7d8c3470588db1e429f07dcd29b376e7cb573f4b7562e42b5b0f'
ARCHIVE_BYTES, EXPECTED_REGISTERED, EXPECTED_PROVIDED = 2_269_469, 259, 232
MEMBER_CAP, TOTAL_CAP = 128 * 1024, 8 * 1024 * 1024
SALT = 'PCSA_CALENDAR_V1_20261021|'
COLS = ('diag_num', 'Calendar_Time(date)', 'Calendar_DateTime(days)', 'RPT0.2C_2_D_capacity')
WINDOWS = {'near': (0, 90), 'middle': (90, 365), 'long': (365, 1095), 'extended': (1095, 7305)}


class ContractError(ValueError): pass
class DataError(ValueError): pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_literal': repr(value)}
    if isinstance(value, dict): return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(x) for x in value]
    return value


def dump(path, value):
    with Path(path).open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def identity():
    return {'script_sha256': sha(__file__), 'test_sha256': sha(TEST), 'protocol_sha256': sha(PROTOCOL)}


def directory_of(archive):
    return [dict(name=i.filename, declared_bytes=i.file_size, compressed_bytes=i.compress_size,
                 crc32=i.CRC, directory=i.is_dir(), compression_method=i.compress_type) for i in archive.infolist()]


def static_registry(metadata, directory):
    if len(metadata) != EXPECTED_REGISTERED or len({x['Cell_id'] for x in metadata}) != len(metadata):
        raise ContractError('FIXED_REGISTERED_METADATA_COUNT_OR_DUPLICATE')
    members = {}
    for entry in directory:
        p = PurePosixPath(entry['name'])
        if p.is_absolute() or '..' in p.parts or '\\' in entry['name']:
            raise ContractError('UNSAFE_MEMBER_PATH')
        if entry['directory']: continue
        if not p.name.endswith('_sum.json'): raise ContractError('UNKNOWN_MEMBER_FILENAME')
        cell = p.name[:-len('_sum.json')]
        if cell in members: raise ContractError('AMBIGUOUS_CELL_MEMBER')
        if not isinstance(entry['declared_bytes'], int) or not 0 <= entry['declared_bytes'] <= MEMBER_CAP:
            raise ContractError('MEMBER_DECLARED_BUDGET')
        members[cell] = entry
    known = {x['Cell_id'] for x in metadata}
    if set(members) - known or len(members) != EXPECTED_PROVIDED:
        raise ContractError('FIXED_PROVIDED_MEMBER_COHORT')
    if sum(x['declared_bytes'] for x in members.values()) > TOTAL_CAP:
        raise ContractError('TOTAL_DECLARED_BUDGET')
    conditions = sorted({(x['Cell_type'], x['SOC'], x['Temperature']) for x in metadata})
    groups = {key: i for i, key in enumerate(conditions)}
    registry = [dict(index=i, alias=f'R{i:04d}', metadata=dict(x),
                     condition_index=groups[(x['Cell_type'], x['SOC'], x['Temperature'])],
                     role='pending', member=members.get(x['Cell_id']),
                     order_hash=hashlib.sha256((SALT + x['Cell_id']).encode('utf-8')).hexdigest()) for i, x in enumerate(metadata)]
    for group in range(len(conditions)):
        provided = sorted((r for r in registry if r['condition_index'] == group and r['member']), key=lambda r: r['order_hash'])
        if len({r['order_hash'] for r in provided}) != len(provided): raise ContractError('ORDER_HASH_COLLISION')
        n = len(provided); count = max(1, math.floor(.2 * n)) if n >= 3 else 1 if n == 2 else 0
        for i, record in enumerate(provided):
            record['role'] = 'val' if i < count else 'test' if n >= 3 and i < 2 * count else 'train'
    return registry


def role_counts(registry):
    groups = sorted({r['condition_index'] for r in registry})
    return {'registered_cells': len(registry), 'provided_cells': sum(r['member'] is not None for r in registry),
            'role_counts': dict(Counter(r['role'] for r in registry)),
            'anonymous_conditions': {f'G{k:03d}': dict(Counter(r['role'] for r in registry if r['condition_index'] == k)) for k in groups}}


class Cursor:
    def __init__(self, raw): self.raw, self.i = raw, 0
    def ws(self):
        while self.i < len(self.raw) and self.raw[self.i] in b' \t\n\r': self.i += 1
    def expect(self, token):
        self.ws()
        if self.raw[self.i:self.i + 1] != token: raise DataError('JSON_STRUCTURE')
        self.i += 1
    def span(self):
        self.ws(); begin = self.i; self.expect(b'"')
        while self.i < len(self.raw):
            b = self.raw[self.i]; self.i += 1
            if b == 92: self.i += 1
            elif b == 34: return begin, self.i
        raise DataError('JSON_UNTERMINATED_STRING')
    def string(self):
        a, b = self.span(); return json.loads(self.raw[a:b])
    def skip(self):
        self.ws(); token = self.raw[self.i:self.i + 1]
        if token == b'"': self.span(); return
        if token in (b'{', b'['):
            self.i += 1; closing = b'}' if token == b'{' else b']'; self.ws()
            if self.raw[self.i:self.i + 1] == closing: self.i += 1; return
            while True:
                if token == b'{': self.span(); self.expect(b':')
                self.skip(); self.ws()
                if self.raw[self.i:self.i + 1] == closing: self.i += 1; return
                self.expect(b',')
        else:
            start = self.i
            while self.i < len(self.raw) and self.raw[self.i] not in b',]} \r\n\t': self.i += 1
            if self.i == start: raise DataError('JSON_VALUE')


def reject_duplicate_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value: raise DataError('SELECTED_JSON_DUPLICATE_KEY')
        value[key] = item
    return value


def selected_object(raw, names):
    c = Cursor(raw); c.expect(b'{'); out = {}
    while True:
        c.ws()
        if c.raw[c.i:c.i + 1] == b'}': c.i += 1; break
        key = c.string(); c.expect(b':'); c.ws(); start = c.i; c.skip()
        if key in names:
            if key in out: raise DataError('SELECTED_JSON_DUPLICATE_COLUMN')
            out[key] = json.loads(raw[start:c.i], object_pairs_hook=reject_duplicate_keys)
        c.ws()
        if c.raw[c.i:c.i + 1] == b'}': c.i += 1; break
        c.expect(b',')
    c.ws()
    if c.i != len(raw): raise DataError('JSON_TRAILING_BYTES')
    return out


def parse_four_columns(body, counters):
    outer = selected_object(body, {'summary_data'})
    if set(outer) != {'summary_data'} or not isinstance(outer['summary_data'], str):
        raise DataError('SUMMARY_CONTAINER_STRING_REQUIRED')
    counters['summary_container_string_unescapes'] += 1
    selected = selected_object(outer['summary_data'].encode('utf-8'), set(COLS))
    counters['selected_column_object_decodes'] += len(selected)
    if set(selected) != set(COLS) or any(not isinstance(selected[k], dict) for k in COLS):
        raise DataError('FOUR_COLUMN_OBJECTS_REQUIRED')
    keys = list(selected[COLS[0]])
    if any(set(selected[k]) != set(keys) for k in COLS):
        raise DataError('SELECTED_COLUMNS_ROW_KEY_MISMATCH')
    return [dict(row_key=key, **{column: selected[column][key] for column in COLS}) for key in keys]


def number(value, counters):
    counters['selected_numeric_scalar_checks'] += 1
    if isinstance(value, bool) or not isinstance(value, (str, int, float)): return None
    try: value = float(value)
    except (ValueError, OverflowError): return None
    return value if math.isfinite(value) else None


def calendar_date(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value): return None
    try: return date.fromisoformat(value)
    except ValueError: return None


def build_cell_product(rows):
    counters = {'selected_numeric_scalar_checks': 0}; dates = [calendar_date(r[COLS[1]]) for r in rows]
    days = [number(r[COLS[2]], counters) for r in rows]; capacities = [number(r[COLS[3]], counters) for r in rows]
    diags = [number(r[COLS[0]], counters) for r in rows]
    first = dates[0] if dates else None; q0 = capacities[0] if capacities else None
    reasons = []
    if len(rows) < 4: reasons.append('FEWER_THAN_FOUR_FIXED_RECORDS')
    if q0 is None or q0 <= 0: reasons.append('INITIAL_CAPACITY_NOT_FINITE_POSITIVE')
    if len(rows) >= 4:
        if any(d is None for d in dates[:4]): reasons.append('PREFIX_DATE_INVALID')
        elif any(dates[k] <= dates[k - 1] for k in range(1, 4)): reasons.append('PREFIX_DATES_NOT_STRICTLY_INCREASING')
        if any(q is None or q <= 0 for q in capacities[:4]): reasons.append('PREFIX_CAPACITY_NOT_FINITE_POSITIVE')
        if first is None or any(dates[k] is None or days[k] is None or days[k] != (dates[k] - first).days for k in range(4)):
            reasons.append('PREFIX_PROVIDED_DAYS_DATE_MISMATCH')
    ratios = [None if q0 is None or q0 <= 0 or q is None else q / q0 for q in capacities]
    if len(rows) >= 4 and any(r is not None and not math.isfinite(r) for r in ratios[:4]):
        reasons.append('NUMERICAL_RATIO_NOT_FINITE')
    eligible = not reasons; cutoff = dates[3] if len(dates) >= 4 else None
    elapsed = [None if first is None or d is None else (d - first).days for d in dates]
    inputs = dict(prefix_eligible=eligible, prefix_reasons=reasons, fixed_prefix_rows=min(4, len(rows)),
                  capacity_history_ratio=ratios[:4], history_capacity_mask=[q is not None and q > 0 and q0 is not None and q0 > 0 for q in capacities[:4]],
                  history_elapsed_days=elapsed[:4], provided_history_days=days[:4], provided_history_dates=[r[COLS[1]] for r in rows[:4]],
                  anchor_ratio=ratios[3] if eligible else None, history_span_days=(dates[3] - first).days if eligible else None,
                  provided_history_diag_num=[r[COLS[0]] for r in rows[:4]], source_row_keys=[r['row_key'] for r in rows[:4]])
    targets = []; reasons_count = Counter()
    for k in range(4, len(rows)):
        row_reasons = []; d = dates[k]; q = capacities[k]
        h = None if d is None or cutoff is None else (d - cutoff).days
        if d is None: row_reasons.append('INVALID_FUTURE_DATE')
        if d is None or first is None or days[k] is None or days[k] != (d - first).days: row_reasons.append('FUTURE_PROVIDED_DAYS_DATE_MISMATCH')
        if h is None: row_reasons.append('ELAPSED_UNAVAILABLE')
        elif h <= 0: row_reasons.append('NONPOSITIVE_ELAPSED_INCLUDING_CUTOFF_SAME_DAY')
        elif h > 7305: row_reasons.append('ELAPSED_EXCEEDS_7305')
        if q is None or q <= 0: row_reasons.append('FUTURE_CAPACITY_NOT_FINITE_POSITIVE')
        if q0 is None or q0 <= 0: row_reasons.append('INITIAL_CAPACITY_UNAVAILABLE')
        if ratios[k] is not None and not math.isfinite(ratios[k]): row_reasons.append('NUMERICAL_RATIO_NOT_FINITE')
        intrinsic = not row_reasons
        targets.append(dict(source_row_key=rows[k]['row_key'], diag_num=rows[k][COLS[0]], provided_date=rows[k][COLS[1]],
                            provided_days=rows[k][COLS[2]], provided_capacity=rows[k][COLS[3]], elapsed_days=h,
                            capacity_ratio=ratios[k], record_support=intrinsic, mask=eligible and intrinsic, reasons=row_reasons))
        reasons_count.update(row_reasons)
    valid_times = [r['elapsed_days'] for r in targets if r['record_support']]
    duplicate_rows = sum(v - 1 for v in Counter(valid_times).values())
    diag_pairs = [(a, b) for a, b in zip(diags, diags[1:]) if a is not None and b is not None]
    valid_targets = [r for r in targets if r['mask']]
    ledger = dict(prefix_eligible=eligible, prefix_reasons=reasons, provided_records=len(rows),
                  prefix_span_days=inputs['history_span_days'], future_records=len(targets), supported_future_records=len(valid_targets),
                  intrinsic_future_records=sum(r['record_support'] for r in targets), future_reason_counts=dict(reasons_count),
                  positive_supported_duplicate_date_rows=duplicate_rows,
                  diag_num_nonunit_forward_gaps=sum(b - a > 1 for a, b in diag_pairs),
                  diag_num_nonincreasing_pairs=sum(b <= a for a, b in diag_pairs), diag_num_invalid_records=sum(x is None for x in diags),
                  window_support={key: sum(lo < r['elapsed_days'] <= hi for r in valid_targets) for key, (lo, hi) in WINDOWS.items()}, **counters)
    return inputs, dict(records=targets), ledger


def locations(private, public):
    if not private.resolve().is_relative_to((ROOT / '.cache').resolve()): raise ContractError('PRIVATE_NAMESPACE')
    if not public.resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()): raise ContractError('PUBLIC_NAMESPACE')


def source_metadata(archive_root, metadata_root):
    archive = archive_root / 'joule_declass_sum.zip'; mapping = metadata_root / 'PRIVATE_STATIC_MAPPING.json'; directory = archive_root / 'PRIVATE_DIRECTORY.json'
    if archive.stat().st_size != ARCHIVE_BYTES or sha(archive) != ARCHIVE_SHA or sha(mapping) != MAPPING_SHA or sha(directory) != DIRECTORY_SHA:
        raise ContractError('FIXED_ARCHIVE_DIRECTORY_OR_MAPPING_BYTES_CHANGED')
    metadata, saved_directory = json.loads(mapping.read_bytes()), json.loads(directory.read_bytes())
    with zipfile.ZipFile(archive) as z:
        if directory_of(z) != saved_directory: raise ContractError('CENTRAL_DIRECTORY_CHANGED')
    registry = static_registry(metadata, saved_directory)
    return registry, dict(archive_root=str(archive_root.resolve()), metadata_root=str(metadata_root.resolve()),
             archive_sha256=ARCHIVE_SHA, directory_sha256=DIRECTORY_SHA, mapping_sha256=MAPPING_SHA)


def prepare(archive_root, metadata_root, private, public):
    locations(private, public); private.mkdir(parents=True, exist_ok=False); public.mkdir(parents=True, exist_ok=False)
    registry, source = source_metadata(archive_root, metadata_root)
    dump(private / 'REGISTRY.json', registry)
    lock = dict(schema='CALENDAR_PROVIDED_PRODUCT_V1', identity=identity(), source=source,
                registry_sha256=sha(private / 'REGISTRY.json'), salt=SALT, member_cap=MEMBER_CAP, total_cap=TOTAL_CAP)
    dump(private / 'PRIVATE_LOCK.json', lock)
    out = dict(status='PREPARED_STATIC_ROLES_ZERO_OBSERVATIONS', **role_counts(registry), identity=identity(),
               registry_sha256=lock['registry_sha256'], private_lock_sha256=sha(private / 'PRIVATE_LOCK.json'),
               archive_sha256=ARCHIVE_SHA, mapping_sha256=MAPPING_SHA, member_payload_opens=0, observation_decodes=0,
               fit_calls=0, optimizer_updates=0)
    dump(public / 'EXECUTION_LOCK.json', out); return out


def require_readable(record):
    if record['role'] not in ('train', 'val') or not record['member']:
        raise ContractError('SEALED_TEST_OR_PENDING_MEMBER_READ_FORBIDDEN')


def read_member(archive, record, counters, body):
    require_readable(record); member = record['member']; counters['member_open_attempts'] += 1
    with archive.open(member['name']) as stream:
        while len(body) < member['declared_bytes']:
            room = min(member['declared_bytes'] - len(body), MEMBER_CAP - len(body), TOTAL_CAP - counters['returned_member_bytes'])
            if room <= 0: raise ContractError('RETURNED_MEMBER_BUDGET')
            block = stream.read(min(65536, room))
            if not block: raise DataError('TRUNCATED_MEMBER')
            body.extend(block); counters['returned_member_bytes'] += len(block)
        if not stream._eof: raise DataError('MEMBER_EOF_NOT_CONFIRMED')
    counters['member_CRC_checks'] += 1


def build(private, public, expected_lock_sha):
    locations(private, public)
    if sha(public / 'EXECUTION_LOCK.json') != expected_lock_sha: raise ContractError('EXPECTED_PUBLISHED_LOCK_REQUIRED')
    published = json.loads((public / 'EXECUTION_LOCK.json').read_bytes()); lock = json.loads((private / 'PRIVATE_LOCK.json').read_bytes())
    if sha(private / 'PRIVATE_LOCK.json') != published['private_lock_sha256'] or lock['identity'] != identity() or lock['salt'] != SALT or lock['member_cap'] != MEMBER_CAP or lock['total_cap'] != TOTAL_CAP:
        raise ContractError('FROZEN_IMPLEMENTATION_OR_LOCK_CHANGED')
    if sha(private / 'REGISTRY.json') != lock['registry_sha256']: raise ContractError('REGISTRY_CHANGED')
    source = lock['source']; registry, rebound = source_metadata(Path(source['archive_root']), Path(source['metadata_root']))
    if rebound != source or registry != json.loads((private / 'REGISTRY.json').read_bytes()): raise ContractError('SOURCE_OR_ROLES_CHANGED')
    with (private / 'BUILD_CLAIM.json').open('x', encoding='utf-8') as stream: stream.write('{"status":"CLAIMED_ONCE_NO_RETRY"}\n')
    counters = dict(member_open_attempts=0, returned_member_bytes=0, member_CRC_checks=0, summary_container_string_unescapes=0,
                    selected_column_object_decodes=0, selected_numeric_scalar_checks=0, unselected_column_scalar_decodes=0,
                    meta_data_values_decoded=0, comment_values_decoded=0, test_member_opens=0, fit_calls=0, optimizer_updates=0)
    all_ledgers = []; status_counts = Counter(); failures = 0
    try:
        with zipfile.ZipFile(Path(source['archive_root']) / 'joule_declass_sum.zip') as archive:
            for record in registry:
                if record['role'] not in ('train', 'val'):
                    status = 'SEALED_TEST_NOT_OPENED' if record['role'] == 'test' else 'PENDING_NOT_PROVIDED'
                    all_ledgers.append(dict(index=record['index'], condition_index=record['condition_index'], role=record['role'], status=status)); status_counts[status] += 1
                    continue
                out = private / record['alias']; out.mkdir(exist_ok=False); body = bytearray(); stage = 'READ_FIXED_MEMBER'
                try:
                    read_member(archive, record, counters, body)
                    raw = out / 'PROVIDED_MEMBER.raw.bin'; raw.write_bytes(body)
                    stage = 'FOUR_COLUMN_SELECTED_PARSE'; rows = parse_four_columns(bytes(body), counters)
                    stage = 'FIXED_FOUR_PREFIX_AND_ROW_TARGETS'; inputs, targets, result = build_cell_product(rows)
                    counters['selected_numeric_scalar_checks'] += result['selected_numeric_scalar_checks']
                    dump(out / 'PROVIDED_FOUR_COLUMNS.json', rows); dump(out / 'INPUT.json', inputs); dump(out / 'TARGETS.json', targets)
                    result.update(index=record['index'], condition_index=record['condition_index'], role=record['role'],
                                  status='PREFIX_ELIGIBLE' if result['prefix_eligible'] else 'PREFIX_INELIGIBLE_RETAINED',
                                  raw_sha256=sha(raw), returned_bytes=len(body), CRC_passed=True,
                                  artifact_sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()})
                except (DataError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile) as error:
                    (out / 'PROVIDED_MEMBER.raw.bin').write_bytes(body)
                    result = dict(index=record['index'], condition_index=record['condition_index'], role=record['role'],
                                  status='FAILED_MEMBER_RETAINED', stage=stage, error_type=type(error).__name__, error=str(error),
                                  returned_bytes=len(body), raw_sha256=sha(out / 'PROVIDED_MEMBER.raw.bin'))
                    failures += 1
                dump(out / 'LEDGER.json', result); all_ledgers.append(result); status_counts[result['status']] += 1
                dump(private / 'PROGRESS.json', dict(counters=counters, processed=len(all_ledgers), status_counts=dict(status_counts)))
        dump(private / 'CELL_LEDGERS.json', all_ledgers)
        aggregate = {}
        for group in sorted({r['condition_index'] for r in registry}):
            by_role = {}
            for role in ('train', 'val', 'test', 'pending'):
                entries = [x for x in all_ledgers if x['condition_index'] == group and x['role'] == role]
                eligible = [x for x in entries if x.get('prefix_eligible')]
                spans = [x['prefix_span_days'] for x in eligible]
                by_role[role] = dict(registered=len(entries), prefix_eligible=len(eligible),
                    prefix_eligible_with_future_supervision_cells=sum(x['supported_future_records'] > 0 for x in eligible),
                    target_points=sum(x.get('supported_future_records', 0) for x in entries),
                    window_support={w: sum(x.get('window_support', {}).get(w, 0) for x in entries) for w in WINDOWS},
                    prefix_span_days_min=min(spans) if spans else None, prefix_span_days_max=max(spans) if spans else None,
                    prefix_span_days_mean=sum(spans) / len(spans) if spans else None,
                    future_duplicate_date_extra_rows=sum(x.get('positive_supported_duplicate_date_rows', 0) for x in entries))
            aggregate[f'G{group:03d}'] = dict(by_role=by_role,
                eligible_train_prefix_exists=by_role['train']['prefix_eligible'] > 0,
                eligible_train_with_future_supervision_exists=by_role['train']['prefix_eligible_with_future_supervision_cells'] > 0,
                eligible_train_with_future_supervision_cells=by_role['train']['prefix_eligible_with_future_supervision_cells'],
                supervised_train_points=by_role['train']['target_points'],
                supervised_train_points_exist=by_role['train']['target_points'] > 0)
        registration = role_counts(registry); registration['anonymous_conditions'] = aggregate
        result = dict(status='COMPLETE_SOURCE_QUALIFICATION_NO_TRAINING', **registration, counters=counters,
                      status_counts=dict(status_counts), failed_members=failures,
                      prefix_reason_counts=dict(Counter(reason for x in all_ledgers for reason in x.get('prefix_reasons', []))),
                      future_reason_counts=dict(sum((Counter(x.get('future_reason_counts', {})) for x in all_ledgers), Counter())),
                      source_lock_sha256=expected_lock_sha, private_lock_sha256=sha(private / 'PRIVATE_LOCK.json'),
                      registry_sha256=lock['registry_sha256'], private_cell_ledgers_sha256=sha(private / 'CELL_LEDGERS.json'),
                      identity=identity(), complete_does_not_mean_all_prefixes_eligible=True, observation_point_risk_not_daily_truth=True)
        dump(private / 'PRIVATE_COMPLETION.json', result); dump(public / 'SOURCE_QUALIFICATION.json', result); return result
    except Exception as error:
        dump(private / 'BUILD_FAILURE.json', dict(status='STOP_NO_RETRY', error_type=type(error).__name__, error=str(error), counters=counters))
        dump(public / 'SOURCE_QUALIFICATION.json', dict(status='STOP_NO_RETRY', error_type=type(error).__name__, counters=counters))
        raise


def main():
    parser = argparse.ArgumentParser(); mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true'); mode.add_argument('--build', action='store_true')
    parser.add_argument('--archive-root', type=Path, default=ARCHIVE_ROOT); parser.add_argument('--metadata-root', type=Path, default=METADATA_ROOT)
    parser.add_argument('--private-root', type=Path, default=PRIVATE); parser.add_argument('--public-root', type=Path, default=PUBLIC)
    parser.add_argument('--expected-lock-sha'); args = parser.parse_args()
    if args.prepare: result = prepare(args.archive_root, args.metadata_root, args.private_root, args.public_root)
    else:
        if not args.expected_lock_sha: parser.error('--build requires --expected-lock-sha')
        result = build(args.private_root, args.public_root, args.expected_lock_sha)
    print(json.dumps({k: result[k] for k in ('status', 'registered_cells', 'provided_cells') if k in result}, ensure_ascii=False))


if __name__ == '__main__': main()
