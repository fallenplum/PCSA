"""Cache-only format adjudication; zero ZIP access and no author code execution."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
V1_SCRIPT = ROOT / 'scripts/autonomous_research_20261020/qualify_eis_source_events.py'
PROTOCOL = ROOT / 'report/autonomous_research_20261020/EIS_SOURCE_EVENT_FORMAT_REPLAY_PROTOCOL.md'
TEST_FILE = ROOT / 'tests/test_eis_source_event_format_replay.py'
V1_SHA = '71d82beba5390a5d6f844846eca07f9be952e114f24018f93f86b426e256d66c'
V1_RECEIPT_SHA = '9f29b3eb8fcf7419d5468bb19c307f8860f74de351cfd2e308fc83fcc09e09a3'
V1_LOCK_SHA = 'ea307ddf2de84fa282ee1d6263b7d5a7f35c01deef08d9bf67334f951fd405a9'
EXPECTED_CACHED_BYTES = 3_344_570
MEMBER_CAP, TOTAL_CAP = 2 * 1024 * 1024, 32 * 1024 * 1024
HEADERS = {
    'GCPL': ['time/s', 'Ecell/V', '<I>/mA', 'Capacity/mA.h', 'P/W', 'ox/red', ''],
    'GEIS': ['freq/Hz', 'Re(Z)/Ohm', '-Im(Z)/Ohm', 'time/s', ''],
}


class ReplayError(ValueError):
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: dict | list) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def frozen_v1():
    if sha(V1_SCRIPT) != V1_SHA:
        raise ReplayError('FROZEN_V1_CODE_CHANGED')
    spec = importlib.util.spec_from_file_location('frozen_own_eis_v1_statistics', V1_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def identity() -> dict:
    if sha(V1_SCRIPT) != V1_SHA:
        raise ReplayError('FROZEN_V1_CODE_CHANGED')
    return {'script_sha256': sha(Path(__file__)), 'test_sha256': sha(TEST_FILE),
            'protocol_sha256': sha(PROTOCOL), 'frozen_v1_script_sha256': V1_SHA}


def validate_selection(selected: list[dict]) -> None:
    if len(selected) != 36 or len({x['cell'] for x in selected}) != 2:
        raise ReplayError('FROZEN_SOURCE_SET_COUNT')
    for cell in {x['cell'] for x in selected}:
        items = [x for x in selected if x['cell'] == cell]
        blocks = {x['block'] for x in items if not x['formation']}
        if len(blocks) != 1:
            raise ReplayError('FROZEN_NORMAL_BLOCK_COUNT')
        block = next(iter(blocks))
        roles = [(x['block'], x['formation'], x['step'], x['kind']) for x in items]
        wanted = [(0, True, 3, 'GCPL'), (0, True, 4, 'GEIS')]
        wanted += [(block, False, n, 'GEIS' if n % 2 else 'GCPL') for n in range(1, 17)]
        if roles != wanted:
            raise ReplayError('FROZEN_EVENT_ORDER_OR_MISSING_ROLE')
        for x in items:
            if x['cycle_in_block'] != (None if x['formation'] else (x['step'] - 1) // 4 + 1):
                raise ReplayError('FROZEN_CYCLE_KEY_CHANGED')
    if any(not isinstance(x['declared_bytes'], int) or not 0 <= x['declared_bytes'] <= MEMBER_CAP for x in selected):
        raise ReplayError('MEMBER_CACHE_BYTE_BUDGET')
    total = sum(x['declared_bytes'] for x in selected)
    if total > TOTAL_CAP or total != EXPECTED_CACHED_BYTES:
        raise ReplayError('TOTAL_CACHE_BYTE_BUDGET_OR_IDENTITY')


def source_cache(source: Path, keep_bodies: bool = False) -> tuple[list, dict, dict[int, bytes]]:
    """Hash all fixed raw bytes before any numeric decoding; optionally retain them."""
    if sha(V1_SCRIPT) != V1_SHA:
        raise ReplayError('FROZEN_V1_CODE_CHANGED')
    rp, lp, sp = source / 'PRIVATE_EVENT_RECEIPT.json', source / 'PRIVATE_LOCK.json', source / 'PRIVATE_SELECTION.json'
    if sha(rp) != V1_RECEIPT_SHA or sha(lp) != V1_LOCK_SHA:
        raise ReplayError('FROZEN_V1_RECEIPT_OR_LOCK_CHANGED')
    receipt, lock = json.loads(rp.read_bytes()), json.loads(lp.read_bytes())
    if sha(sp) != lock['selection_sha256'] or receipt['selection_sha256'] != sha(sp) or receipt['private_lock_sha256'] != sha(lp):
        raise ReplayError('FROZEN_SELECTION_BINDING')
    if lock['identity']['script_sha256'] != V1_SHA or receipt['identity'] != lock['identity']:
        raise ReplayError('FROZEN_V1_IDENTITY')
    if receipt['status'] != 'COMPLETE_FIXED_SET_WITH_MEMBER_FAILURES' or receipt['member_payload_open_attempts'] != 36 or receipt['numeric_scalar_parse_attempts'] != 0 or receipt['numeric_scalar_parses_completed'] != 0:
        raise ReplayError('V1_FAILURE_STAGE_NOT_TARGETED_FORMAT')
    selected = json.loads(sp.read_bytes())
    validate_selection(selected)
    if len(receipt['members']) != 36:
        raise ReplayError('V1_RECEIPT_MEMBER_COUNT')
    bodies, raw_bindings = {}, []
    total = 0
    for index, (item, record) in enumerate(zip(selected, receipt['members'])):
        if record['member_index'] != index or record['kind'] != item['kind'] or not record['full_member_crc_checked'] or record['status'] != 'FAILED_MEMBER_RETAINED' or record.get('error') != 'ROW_WIDTH_OR_TRAILING_FIELD_AT_2':
            raise ReplayError('V1_MEMBER_NOT_THE_FIXED_CRC_FORMAT_FAILURE')
        path = source / f'M{index:03d}.raw.bin'
        if not path.resolve().is_relative_to(source.resolve()):
            raise ReplayError('CACHE_PATH_ESCAPES_SOURCE')
        size = path.stat().st_size
        if size != item['declared_bytes'] or size != record['returned_bytes'] or size > MEMBER_CAP or total + size > TOTAL_CAP:
            raise ReplayError('CACHE_LENGTH_OR_BUDGET')
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if len(body) != size or digest != record['raw_sha256']:
            raise ReplayError('CACHED_RAW_SHA_CHANGED')
        total += len(body)
        raw_bindings.append({'index': index, 'bytes': size, 'sha256': digest})
        if keep_bodies:
            bodies[index] = body
    if total != EXPECTED_CACHED_BYTES or total != receipt['returned_bytes']:
        raise ReplayError('V1_TOTAL_RETURNED_BYTES')
    binding = {'v1_private_root': str(source.resolve()), 'v1_lock_sha256': sha(lp),
               'v1_receipt_sha256': sha(rp), 'v1_selection_sha256': sha(sp),
               'raw_bindings': raw_bindings, 'opaque_cached_bytes_hashed': total,
               'v1_full_member_crc_checks_reused': 36, 'v1_numeric_scalar_parse_attempts': 0}
    return selected, binding, bodies


def locations(private: Path, public: Path) -> None:
    if not private.resolve().is_relative_to((ROOT / '.cache').resolve()):
        raise ReplayError('PRIVATE_OUTPUT_MUST_BE_IN_CACHE')
    if not public.resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()):
        raise ReplayError('PUBLIC_OUTPUT_NAMESPACE')


def prepare(source: Path, private: Path, public: Path) -> dict:
    locations(private, public)
    private.mkdir(parents=True, exist_ok=False)
    public.mkdir(parents=True, exist_ok=False)
    try:
        selected, binding, _ = source_cache(source)
        (private / 'PRIVATE_SELECTION.json').write_bytes((source / 'PRIVATE_SELECTION.json').read_bytes())
        lock = {'schema': 'EIS_CACHE_FORMAT_REPLAY_V2', 'status': 'PREPARED_CACHE_IDENTITY_ONLY',
                'identity': identity(), 'source_binding': binding, 'selection_sha256': sha(private / 'PRIVATE_SELECTION.json'),
                'member_cap': MEMBER_CAP, 'total_cap': TOTAL_CAP}
        dump(private / 'PRIVATE_LOCK.json', lock)
        result = {'status': lock['status'], 'fixed_members': len(selected), 'source_cells': 2,
                  'cached_raw_bytes_bound': binding['opaque_cached_bytes_hashed'],
                  'v1_receipt_sha256': V1_RECEIPT_SHA, 'v1_lock_sha256': V1_LOCK_SHA,
                  'private_lock_sha256': sha(private / 'PRIVATE_LOCK.json'), 'new_ZIP_member_opens': 0,
                  'numeric_scalar_parse_attempts': 0, 'fit_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0, **identity()}
        dump(public / 'FORMAT_REPLAY_PREPARE.json', result)
        return result
    except Exception as error:
        dump(private / 'PREPARE_FAILURE.json', {'error_type': type(error).__name__, 'error': str(error), 'numeric_scalar_parse_attempts': 0})
        dump(public / 'FORMAT_REPLAY_PREPARE_FAILURE.json', {'status': 'STOP_CACHE_IDENTITY_BEFORE_PARSE', 'error_type': type(error).__name__, 'new_ZIP_member_opens': 0})
        raise


def parse_rows(body: bytes, kind: str, counts: dict) -> np.ndarray:
    lines = body.decode('utf-8', errors='strict').splitlines()
    if not lines or lines[0].split('\t') != HEADERS[kind]:
        raise ReplayError('EXACT_HEADER_MISMATCH')
    width = len(HEADERS[kind]) - 1
    rows = []
    for number, line in enumerate(lines[1:], 2):
        fields = line.split('\t')
        if len(fields) == width:
            counts['rows_without_trailing_empty'] += 1
        elif len(fields) == width + 1 and fields[-1] == '':
            fields = fields[:-1]
            counts['rows_with_explicit_trailing_empty'] += 1
        else:
            raise ReplayError('REQUIRED_OR_EXTRA_FIELD_AT_' + str(number))
        row = []
        for field in fields:
            counts['numeric_scalar_parse_attempts'] += 1
            try:
                value = float(field)
            except ValueError as exc:
                raise ReplayError('NON_NUMERIC_REQUIRED_FIELD_AT_' + str(number)) from exc
            if not math.isfinite(value):
                raise ReplayError('NONFINITE_REQUIRED_FIELD_AT_' + str(number))
            counts['numeric_scalar_parses_completed'] += 1
            row.append(value)
        rows.append(row)
        counts['numeric_rows_parsed'] += 1
    if not rows:
        raise ReplayError('NO_OBSERVATION_ROWS')
    return np.asarray(rows, dtype=np.float64)


def run(private: Path, public: Path) -> dict:
    locations(private, public)
    with (private / 'CLAIM.json').open('x', encoding='utf-8') as claim:
        json.dump({'status': 'CLAIMED_ONCE_NO_RETRY'}, claim)
    ledger = {'status': 'RUNNING_CACHE_FORMAT_REPLAY', 'new_ZIP_member_opens': 0, 'new_CRC_checks': 0,
              'cached_raw_files_processed': 0, 'cached_raw_bytes_processed': 0, 'numeric_scalar_parse_attempts': 0,
              'numeric_scalar_parses_completed': 0, 'numeric_rows_parsed': 0,
              'rows_without_trailing_empty': 0, 'rows_with_explicit_trailing_empty': 0,
              'fit_calls': 0, 'context_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0, 'members': []}
    rp = private / 'PRIVATE_REPLAY_RECEIPT.json'
    try:
        lock = json.loads((private / 'PRIVATE_LOCK.json').read_bytes())
        if lock['identity'] != identity() or lock['member_cap'] != MEMBER_CAP or lock['total_cap'] != TOTAL_CAP:
            raise ReplayError('REPLAY_LOCK_IDENTITY_CHANGED')
        selected, binding, bodies = source_cache(Path(lock['source_binding']['v1_private_root']), keep_bodies=True)
        if binding != lock['source_binding'] or sha(private / 'PRIVATE_SELECTION.json') != lock['selection_sha256'] or json.loads((private / 'PRIVATE_SELECTION.json').read_bytes()) != selected:
            raise ReplayError('REPLAY_SOURCE_BINDING_CHANGED')
        old = frozen_v1()
        arrays = {}
        ledger.update(private_lock_sha256=sha(private / 'PRIVATE_LOCK.json'), identity=identity(),
                      v1_receipt_sha256=V1_RECEIPT_SHA, v1_status_preserved='COMPLETE_FIXED_SET_WITH_MEMBER_FAILURES')
        dump(rp, ledger)
        for index, item in enumerate(selected):
            body = bodies[index]
            record = {'member_index': index, 'kind': item['kind'], 'status': 'STARTED', 'stage': 'COPY_BOUND_CACHE_BYTES',
                      'raw_sha256': hashlib.sha256(body).hexdigest(), 'cached_bytes': len(body)}
            ledger['members'].append(record)
            ledger['cached_raw_files_processed'] += 1
            ledger['cached_raw_bytes_processed'] += len(body)
            dump(rp, ledger)
            try:
                (private / f'R{index:03d}.raw.bin').write_bytes(body)
                record['stage'] = 'PARSE_REQUIRED_FIELDS_OPTIONAL_FINAL_EMPTY'
                array = parse_rows(body, item['kind'], ledger)
                record['stage'] = 'FROZEN_V1_STATISTICS'
                stats = old.member_statistics(array, item['kind'])
                np.savez_compressed(private / f'R{index:03d}.npz', values=array)
                record.update(status='COMPLETE', statistics=stats, array_sha256=sha(private / f'R{index:03d}.npz'))
                arrays[index] = array
            except Exception as error:
                record.update(status='FAILED_MEMBER_RETAINED', error_type=type(error).__name__, error=str(error))
            dump(rp, ledger)
        comparisons = old.compare_events(selected, ledger['members'], arrays)
        dump(private / 'PRIVATE_EVENT_COMPARISONS.json', comparisons)
        failures = [r for r in ledger['members'] if r['status'] != 'COMPLETE']
        ledger['status'] = 'COMPLETE_REPLAY_WITH_MEMBER_FAILURES' if failures else 'COMPLETE_CACHE_FORMAT_REPLAY'
        ledger['private_comparisons_sha256'] = sha(private / 'PRIVATE_EVENT_COMPARISONS.json')
        dump(rp, ledger)
        result = {k: v for k, v in ledger.items() if k not in ('members', 'identity')}
        result.update(completed_members=len(arrays), failed_members=len(failures), fixed_members=36, source_cells=2,
                      failure_type_counts=dict(Counter(r['error_type'] for r in failures)),
                      planned_cycle_keys=len(comparisons['cycles']), complete_cycle_keys=sum(x['complete_components'] == 4 for x in comparisons['cycles']),
                      file_clock_backward_pairs=sum(r.get('statistics', {}).get('clock_backward_pairs', 0) for r in ledger['members']),
                      file_clock_equal_pairs=sum(r.get('statistics', {}).get('clock_equal_pairs', 0) for r in ledger['members']),
                      boundary_status_counts=dict(Counter(x['status'] for x in comparisons['clock_boundaries'])),
                      grid_comparison_pairs=len(comparisons['frequency_grid_pairs']),
                      ordered_grid_exact_pairs=sum(x['ordered_grid_exact'] for x in comparisons['frequency_grid_pairs']),
                      ordered_grid_within_tolerance_pairs=sum(x['ordered_grid_within_tolerance'] for x in comparisons['frequency_grid_pairs']),
                      private_receipt_sha256=sha(rp), **identity(),
                      limitation='Independent format interpretation only; reuses frozen V1 statistics, preserves V1 failure, no new samples/ZIP reads/model or global-clock/plan/health certification.')
        dump(public / 'SOURCE_EVENT_FORMAT_REPLAY.json', result)
        return result
    except Exception as error:
        ledger.update(status='STOP_NO_RETRY', error_type=type(error).__name__, error=str(error))
        dump(rp, ledger)
        dump(public / 'SOURCE_EVENT_FORMAT_REPLAY.json', {'status': ledger['status'], 'error_type': type(error).__name__,
             'new_ZIP_member_opens': 0, 'numeric_scalar_parse_attempts': ledger['numeric_scalar_parse_attempts'],
             'private_receipt_sha256': sha(rp), 'fit_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--v1-private-root', type=Path)
    parser.add_argument('--private-root', type=Path, required=True)
    parser.add_argument('--public-root', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        if args.v1_private_root is None:
            parser.error('prepare requires --v1-private-root')
        result = prepare(args.v1_private_root, args.private_root, args.public_root)
    else:
        result = run(args.private_root, args.public_root)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
