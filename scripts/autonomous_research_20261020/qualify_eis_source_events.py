"""Finite, source-only event qualification. Never imports the author's code."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'report/autonomous_research_20261020/EIS_SOURCE_EVENT_QUALIFICATION_PROTOCOL.md'
TEST_FILE = ROOT / 'tests/test_eis_source_event_qualification.py'
ARCHIVE_SIZE = 576_709_232
ARCHIVE_SHA256 = '41d03fc748b7170b207e6bdc059770710147d2d9df66553e728de77435864ca9'
ARCHIVE_MD5 = '9d8d1a0eff302ba6f2770d593858f2be'
HEADER_SELECTION_SHA256 = 'f10fd2c5d074c3210ecd4535e558fea9fbc00c0f992524b2d8a19fcdb16540cc'
HEADER_RECEIPT_SHA256 = '797345716a412fbc611cb5f0baa69d31e5d82c4774a1b8d4f0e07f96e4722c3a'
MEMBER_CAP = 2 * 1024 * 1024
TOTAL_CAP = 32 * 1024 * 1024
ATOL, RTOL = 1e-10, 1e-8
HEADERS = {
    'GCPL': ['time/s', 'Ecell/V', '<I>/mA', 'Capacity/mA.h', 'P/W', 'ox/red', ''],
    'GEIS': ['freq/Hz', 'Re(Z)/Ohm', '-Im(Z)/Ohm', 'time/s', ''],
}
PATTERN = re.compile(r'(?P<cell>.+)_(?P<block>\d{3})(?P<formation>a?)_(?P<step>\d{2})_(?P<kind>GEIS|GCPL)_CA(?P<channel>[^./]+)\.txt$')


class QualificationError(ValueError):
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: dict | list) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def identity() -> dict:
    return {'script_sha256': sha(Path(__file__)), 'test_sha256': sha(TEST_FILE),
            'protocol_sha256': sha(PROTOCOL)}


def directory_of(container: zipfile.ZipFile) -> list[dict]:
    return [{'name': x.filename, 'compressed_bytes': x.compress_size, 'declared_bytes': x.file_size,
             'crc32': x.CRC, 'compression_method': x.compress_type, 'directory': x.is_dir()}
            for x in container.infolist()]


def parsed_key(item: dict) -> tuple | None:
    name = item['name']
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name:
        raise QualificationError('UNSAFE_DIRECTORY_ENTRY')
    if item['directory'] or '__MACOSX' in path.parts or 'variable-discharge' not in path.parts:
        return None
    pos = path.parts.index('variable-discharge')
    if len(path.parts) != pos + 3:
        return None
    match = PATTERN.fullmatch(path.name)
    if match is None or match['cell'] != path.parts[pos + 1]:
        return None
    return (match['cell'], int(match['block']), bool(match['formation']), int(match['step']), match['kind'], match['channel'])


def select_events(directory: list[dict], header_selection: list[dict]) -> list[dict]:
    """Reuse the two identities and normal blocks; never seek replacement support."""
    if len(header_selection) != 12:
        raise QualificationError('HEADER_SELECTION_COUNT')
    grouped: dict[str, list] = {}
    for item in header_selection:
        key = parsed_key(item)
        if key is None or key[:5] != (item['cell'], item['block'], item['formation'], item['step'], item['kind']):
            raise QualificationError('HEADER_IDENTITY_ROLE')
        grouped.setdefault(item['cell'], []).append(key)
    if len(grouped) != 2:
        raise QualificationError('SOURCE_CELL_COUNT')
    wanted = []
    for cell, keys in sorted(grouped.items()):
        ordinary = {k[1] for k in keys if not k[2]}
        channels = {k[5] for k in keys}
        if len(ordinary) != 1 or len(channels) != 1:
            raise QualificationError('HEADER_BLOCK_CHANNEL_AMBIGUITY')
        block, channel = next(iter(ordinary)), next(iter(channels))
        expected_header = {(cell, 0, True, 3, 'GCPL', channel), (cell, 0, True, 4, 'GEIS', channel)}
        expected_header |= {(cell, block, False, s, 'GEIS' if s % 2 else 'GCPL', channel) for s in range(1, 5)}
        if len(set(keys)) != 6 or set(keys) != expected_header:
            raise QualificationError('HEADER_EVENT_SET')
        wanted.extend([(cell, 0, True, 3, 'GCPL', channel), (cell, 0, True, 4, 'GEIS', channel)])
        wanted.extend((cell, block, False, s, 'GEIS' if s % 2 else 'GCPL', channel) for s in range(1, 17))
    found: dict[tuple, dict] = {}
    wanted_set = set(wanted)
    for item in directory:
        key = parsed_key(item)
        if key is None:
            continue
        # A second channel for the same fixed event is also ambiguous.
        fixed_role = next((k for k in wanted if k[:5] == key[:5]), None)
        if fixed_role is not None and key != fixed_role:
            raise QualificationError('DUPLICATE_EVENT_KEY')
        if key in wanted_set:
            if key in found:
                raise QualificationError('DUPLICATE_EVENT_KEY')
            found[key] = item
    if set(found) != wanted_set:
        raise QualificationError('MISSING_FIXED_EVENT_NO_REPLACEMENT')
    selected = []
    for k in wanted:
        item = found[k]
        if not isinstance(item['declared_bytes'], int) or not 0 <= item['declared_bytes'] <= MEMBER_CAP:
            raise QualificationError('MEMBER_DECLARED_BYTE_BUDGET')
        selected.append({**item, 'cell': k[0], 'block': k[1], 'formation': k[2], 'step': k[3],
                         'kind': k[4], 'channel': k[5],
                         'cycle_in_block': None if k[2] else (k[3] - 1) // 4 + 1})
    if len(selected) != 36 or sum(x['declared_bytes'] for x in selected) > TOTAL_CAP:
        raise QualificationError('TOTAL_DECLARED_BYTE_BUDGET')
    return selected


def source_binding(archive_root: Path, header_root: Path) -> tuple[list, list, dict]:
    acq = json.loads((archive_root / 'ACQUISITION.json').read_bytes())
    hp, hr = header_root / 'PRIVATE_SELECTION.json', header_root / 'PRIVATE_HEADER_RECEIPT.json'
    if sha(hp) != HEADER_SELECTION_SHA256 or sha(hr) != HEADER_RECEIPT_SHA256:
        raise QualificationError('FROZEN_HEADER_IDENTITY')
    header_receipt = json.loads(hr.read_bytes())
    if header_receipt['status'] != 'COMPLETE_HEADERS_ONLY' or header_receipt['numeric_parses'] != 0 or header_receipt['member_payload_opens'] != 12:
        raise QualificationError('HEADER_STAGE_NOT_COMPLETE')
    if header_receipt['selection_sha256'] != sha(hp) or header_receipt['archive_sha256'] != ARCHIVE_SHA256:
        raise QualificationError('HEADER_ARCHIVE_BINDING')
    if acq['status'] != 'COMPLETE_ARCHIVE_AND_DIRECTORY_ONLY' or acq['bytes_received'] != ARCHIVE_SIZE or acq['actual_sha256'] != ARCHIVE_SHA256 or acq['actual_md5'] != ARCHIVE_MD5:
        raise QualificationError('ARCHIVE_ACQUISITION_IDENTITY')
    directory_path = archive_root / 'PRIVATE_DIRECTORY.json'
    if sha(directory_path) != acq['directory_sha256']:
        raise QualificationError('DIRECTORY_HASH')
    archive = archive_root / 'raw-data.zip'
    stat = archive.stat()
    if stat.st_size != ARCHIVE_SIZE:
        raise QualificationError('ARCHIVE_SIZE_CHANGED')
    directory = json.loads(directory_path.read_bytes())
    with zipfile.ZipFile(archive) as z:
        if directory_of(z) != directory:
            raise QualificationError('CENTRAL_DIRECTORY_CHANGED')
    binding = {'archive_root': str(archive_root.resolve()), 'header_root': str(header_root.resolve()),
               'archive_sha256_from_completed_acquisition': ARCHIVE_SHA256,
               'archive_size': stat.st_size, 'archive_mtime_ns': stat.st_mtime_ns,
               'acquisition_sha256': sha(archive_root / 'ACQUISITION.json'),
               'directory_sha256': sha(directory_path), 'header_selection_sha256': sha(hp), 'header_receipt_sha256': sha(hr),
               'fresh_whole_archive_hash_computed': False}
    return directory, json.loads(hp.read_bytes()), binding


def check_locations(private: Path, public: Path) -> None:
    if not private.resolve().is_relative_to((ROOT / '.cache').resolve()):
        raise QualificationError('PRIVATE_OUTPUT_MUST_BE_IN_CACHE')
    if not public.resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()):
        raise QualificationError('PUBLIC_OUTPUT_NAMESPACE')


def prepare(archive_root: Path, header_root: Path, private: Path, public: Path) -> dict:
    check_locations(private, public)
    private.mkdir(parents=True, exist_ok=False)
    public.mkdir(parents=True, exist_ok=False)
    try:
        directory, headers, binding = source_binding(archive_root, header_root)
        selected = select_events(directory, headers)
        dump(private / 'PRIVATE_SELECTION.json', selected)
        lock = {'schema': 'EIS_SOURCE_EVENT_LOCK_V1', 'status': 'PREPARED_METADATA_ONLY',
                'identity': identity(), 'source': binding, 'selection_sha256': sha(private / 'PRIVATE_SELECTION.json'),
                'member_cap': MEMBER_CAP, 'total_cap': TOTAL_CAP, 'frequency_atol': ATOL, 'frequency_rtol': RTOL}
        dump(private / 'PRIVATE_LOCK.json', lock)
        summary = {'status': lock['status'], 'source_cells': 2, 'fixed_members': 36,
                   'declared_selected_bytes': sum(x['declared_bytes'] for x in selected),
                   'private_lock_sha256': sha(private / 'PRIVATE_LOCK.json'),
                   'selection_sha256': lock['selection_sha256'], **identity(),
                   'payload_opens': 0, 'numeric_parses': 0, 'fit_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0}
        dump(public / 'SOURCE_EVENT_PREPARE.json', summary)
        return summary
    except Exception as error:
        dump(private / 'PREPARE_FAILURE.json', {'error_type': type(error).__name__, 'error': str(error), 'payload_opens': 0})
        dump(public / 'SOURCE_EVENT_PREPARE_FAILURE.json', {'status': 'STOP_METADATA_NO_PAYLOAD', 'error_type': type(error).__name__, 'payload_opens': 0})
        raise


def parse_rows(body: bytes, kind: str, counts: dict) -> np.ndarray:
    lines = body.decode('utf-8', errors='strict').splitlines()
    if not lines or lines[0].split('\t') != HEADERS[kind]:
        raise QualificationError('EXACT_HEADER_MISMATCH')
    rows = []
    for line_number, line in enumerate(lines[1:], 2):
        fields = line.split('\t')
        if len(fields) != len(HEADERS[kind]) or fields[-1] != '':
            raise QualificationError('ROW_WIDTH_OR_TRAILING_FIELD_AT_' + str(line_number))
        row = []
        for field in fields[:-1]:
            counts['numeric_scalar_parse_attempts'] += 1
            try:
                value = float(field)
            except ValueError as exc:
                raise QualificationError('NON_NUMERIC_FIELD_AT_' + str(line_number)) from exc
            if not math.isfinite(value):
                raise QualificationError('NONFINITE_FIELD_AT_' + str(line_number))
            counts['numeric_scalar_parses_completed'] += 1
            row.append(value)
        rows.append(row)
    if not rows:
        raise QualificationError('NO_OBSERVATION_ROWS')
    return np.asarray(rows, dtype=np.float64)


def contiguous_runs(mask: np.ndarray) -> list[np.ndarray]:
    ids = np.flatnonzero(mask)
    return [] if not len(ids) else list(np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1))


def member_statistics(array: np.ndarray, kind: str) -> dict:
    t = array[:, 0 if kind == 'GCPL' else 3]
    dt = np.diff(t)
    out = {'rows': len(array), 'first_time_seconds': float(t[0]), 'last_time_seconds': float(t[-1]),
           'clock_backward_pairs': int(np.sum(dt < 0)), 'clock_equal_pairs': int(np.sum(dt == 0)),
           'clock_backward_pair_indices_first_10': np.flatnonzero(dt < 0)[:10].tolist(), 'time_modified': False}
    if kind == 'GEIS':
        freq, counts = np.unique(array[:, 0], return_counts=True)
        out.update(unique_frequencies=len(freq), repeated_frequency_rows=len(array) - len(freq),
                   nonpositive_frequency_rows=int(np.sum(array[:, 0] <= 0)),
                   frequency_min=float(freq[0]), frequency_max=float(freq[-1]),
                   frequency_multiplicity_min=int(counts.min()), frequency_multiplicity_max=int(counts.max()),
                   minus_imaginary_sign_counts={k: int(np.sum(v)) for k, v in
                       {'negative': array[:, 2] < 0, 'zero': array[:, 2] == 0, 'positive': array[:, 2] > 0}.items()})
    else:
        discharge_runs = contiguous_runs((array[:, 2] < 0) & (array[:, 5] == 0))
        descriptions = []
        for indices in discharge_runs:
            subset = array[indices]
            integral = float(-np.trapz(subset[:, 2], subset[:, 0]) / 3600.0)
            increment = float(subset[-1, 3] - subset[0, 3])
            if not math.isfinite(integral) or not math.isfinite(increment):
                raise QualificationError('DERIVED_ARITHMETIC_NONFINITE')
            descriptions.append({'start_row': int(indices[0]), 'end_row': int(indices[-1]), 'rows': len(indices),
                                 'last_logged_capacity_mAh': float(subset[-1, 3]), 'logged_capacity_increment_mAh': increment,
                                 'signed_record_order_trapezoid_mAh': integral,
                                 'increment_minus_integral_mAh': increment - integral,
                                 'clock_backward_pairs': int(np.sum(np.diff(subset[:, 0]) < 0)),
                                 'integral_is_physical_exposure_certified': False})
        positive_runs = []
        for indices in contiguous_runs(array[:, 2] > 0):
            subset = array[indices]
            positive_runs.append({'start_row': int(indices[0]), 'end_row': int(indices[-1]), 'rows': len(indices),
                                  'duration_seconds_record_order': float(subset[-1, 0] - subset[0, 0]),
                                  'current_min_mA': float(subset[:, 2].min()), 'current_max_mA': float(subset[:, 2].max()),
                                  'current_mean_mA': float(subset[:, 2].mean()), 'current_std_mA': float(subset[:, 2].std())})
        out.update(discharge_runs=descriptions, positive_current_runs=positive_runs,
                   target_last_negative_current_oxred0_capacity_mAh=None if not descriptions else descriptions[-1]['last_logged_capacity_mAh'],
                   no_bridge_between_disjoint_discharge_runs=True, no_plan_setpoint_certification=True)
    return out


def compare_events(selected: list[dict], records: list[dict], arrays: dict[int, np.ndarray]) -> dict:
    """Keep all eight planned cycle keys, including unavailable components."""
    cycles, boundaries = [], []
    for cell in sorted({x['cell'] for x in selected}):
        indexes = [i for i, x in enumerate(selected) if x['cell'] == cell]
        for cycle in range(1, 5):
            component = [i for i in indexes if not selected[i]['formation'] and selected[i]['cycle_in_block'] == cycle]
            cycles.append({'cell': cell, 'block': selected[component[0]]['block'], 'cycle_in_block': cycle,
                           'member_indices': component, 'complete_components': sum(i in arrays for i in component),
                           'cycle_key_preserved': True})
        for left, right in zip(indexes, indexes[1:]):
            a, b = selected[left], selected[right]
            relation = 'within_formation' if a['formation'] and b['formation'] else (
                'formation_to_normal' if a['formation'] else (
                    'within_cycle' if a['cycle_in_block'] == b['cycle_in_block'] else 'cross_cycle'))
            item = {'cell': cell, 'left_member_index': left, 'right_member_index': right, 'relation': relation}
            if left not in arrays or right not in arrays:
                item['status'] = 'UNAVAILABLE_COMPONENT_NOT_SKIPPED'
            else:
                gap = records[right]['statistics']['first_time_seconds'] - records[left]['statistics']['last_time_seconds']
                item.update(status='NEXT_CLOCK_NOT_EARLIER' if gap >= 0 else 'CLOCK_RESET_OR_ORDER_AMBIGUITY',
                            next_start_minus_previous_end_seconds=gap)
            boundaries.append(item)
    geis = [i for i in arrays if selected[i]['kind'] == 'GEIS']
    grids = []
    for j, left in enumerate(geis):
        for right in geis[j + 1:]:
            a, b = arrays[left][:, 0], arrays[right][:, 0]
            same_shape = a.shape == b.shape
            grids.append({'left_member_index': left, 'right_member_index': right,
                          'ordered_grid_exact': bool(np.array_equal(a, b)),
                          'ordered_grid_within_tolerance': bool(same_shape and np.allclose(a, b, atol=ATOL, rtol=RTOL)),
                          'atol': ATOL, 'rtol': RTOL})
    return {'cycles': cycles, 'clock_boundaries': boundaries, 'frequency_grid_pairs': grids,
            'physical_global_clock_certified': False, 'instrument_online_availability_certified': False,
            'no_cycle_compression': True}


def read_member(container: zipfile.ZipFile, item: dict, target: Path, ledger: dict, record: dict) -> bytes:
    body = bytearray()
    record['stage'] = 'READ_FULL_MEMBER'
    ledger['member_payload_open_attempts'] += 1
    with container.open(item['name']) as stream, target.open('xb') as raw:
        while len(body) < item['declared_bytes']:
            permitted = min(item['declared_bytes'] - len(body), MEMBER_CAP - len(body), TOTAL_CAP - ledger['returned_bytes'])
            if permitted <= 0:
                raise QualificationError('ACTUAL_RETURNED_BYTE_BUDGET')
            chunk = stream.read(min(65536, permitted))
            if not chunk:
                raise QualificationError('TRUNCATED_MEMBER')
            body.extend(chunk)
            raw.write(chunk)
            ledger['returned_bytes'] += len(chunk)
            record['returned_bytes'] += len(chunk)
        # ZipExtFile reaches its declared EOF and checks CRC when the final bytes are read.
        if not stream._eof:
            raise QualificationError('MEMBER_EOF_NOT_CONFIRMED')
    record['full_member_crc_checked'] = True
    record['raw_sha256'] = hashlib.sha256(body).hexdigest()
    return bytes(body)


def run(private: Path, public: Path) -> dict:
    check_locations(private, public)
    with (private / 'CLAIM.json').open('x', encoding='utf-8') as claim:
        json.dump({'status': 'CLAIMED_ONCE_NO_RETRY'}, claim)
    ledger = {'status': 'RUNNING', 'member_payload_open_attempts': 0, 'returned_bytes': 0,
              'numeric_scalar_parse_attempts': 0, 'numeric_scalar_parses_completed': 0, 'members': [],
              'fit_calls': 0, 'context_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0}
    receipt = private / 'PRIVATE_EVENT_RECEIPT.json'
    try:
        lock = json.loads((private / 'PRIVATE_LOCK.json').read_bytes())
        if lock['identity'] != identity() or lock['member_cap'] != MEMBER_CAP or lock['total_cap'] != TOTAL_CAP or lock['frequency_atol'] != ATOL or lock['frequency_rtol'] != RTOL:
            raise QualificationError('LOCK_OR_CURRENT_SOURCE_CHANGED')
        directory, headers, binding = source_binding(Path(lock['source']['archive_root']), Path(lock['source']['header_root']))
        if binding != lock['source'] or sha(private / 'PRIVATE_SELECTION.json') != lock['selection_sha256']:
            raise QualificationError('LOCK_SOURCE_BINDING_CHANGED')
        selected = json.loads((private / 'PRIVATE_SELECTION.json').read_bytes())
        if selected != select_events(directory, headers):
            raise QualificationError('FIXED_SELECTION_CHANGED')
        ledger.update(private_lock_sha256=sha(private / 'PRIVATE_LOCK.json'), selection_sha256=lock['selection_sha256'], identity=identity())
        dump(receipt, ledger)
        arrays = {}
        with zipfile.ZipFile(Path(binding['archive_root']) / 'raw-data.zip') as z:
            if directory_of(z) != directory:
                raise QualificationError('CENTRAL_DIRECTORY_CHANGED_BEFORE_PAYLOAD')
            for index, item in enumerate(selected):
                record = {'member_index': index, 'kind': item['kind'], 'stage': 'PENDING', 'returned_bytes': 0,
                          'status': 'STARTED', 'full_member_crc_checked': False}
                ledger['members'].append(record)
                dump(receipt, ledger)
                raw = private / f'M{index:03d}.raw.bin'
                try:
                    body = read_member(z, item, raw, ledger, record)
                    record['stage'] = 'PARSE_EXACT_SCHEMA_AND_FINITE_ROWS'
                    array = parse_rows(body, item['kind'], ledger)
                    record['stage'] = 'DESCRIBE_ORIGINAL_VALUES'
                    stats = member_statistics(array, item['kind'])
                    np.savez_compressed(private / f'M{index:03d}.npz', values=array)
                    record.update(status='COMPLETE', statistics=stats,
                                  array_sha256=sha(private / f'M{index:03d}.npz'))
                    arrays[index] = array
                except Exception as error:
                    record.update(status='FAILED_MEMBER_RETAINED', error_type=type(error).__name__, error=str(error))
                    if raw.exists():
                        record['retained_raw_sha256'] = sha(raw)
                dump(receipt, ledger)
        events = compare_events(selected, ledger['members'], arrays)
        dump(private / 'PRIVATE_EVENT_COMPARISONS.json', events)
        failures = [r for r in ledger['members'] if r['status'] != 'COMPLETE']
        ledger['status'] = 'COMPLETE_FIXED_SET_WITH_MEMBER_FAILURES' if failures else 'COMPLETE_FIXED_SET_QUALIFICATION'
        ledger['private_comparisons_sha256'] = sha(private / 'PRIVATE_EVENT_COMPARISONS.json')
        dump(receipt, ledger)
        summary = {k: ledger[k] for k in ['status', 'member_payload_open_attempts', 'returned_bytes', 'numeric_scalar_parse_attempts',
                                          'numeric_scalar_parses_completed', 'fit_calls', 'context_calls', 'forward_calls', 'optimizer_updates']}
        summary.update(source_cells=2, fixed_members=36, completed_members=len(arrays), failed_members=len(failures),
                       failure_type_counts=dict(Counter(r['error_type'] for r in failures)),
                       full_member_crc_checks=sum(r['full_member_crc_checked'] for r in ledger['members']),
                       planned_cycle_keys=len(events['cycles']), complete_cycle_keys=sum(x['complete_components'] == 4 for x in events['cycles']),
                       file_clock_backward_pairs=sum(r.get('statistics', {}).get('clock_backward_pairs', 0) for r in ledger['members']),
                       file_clock_equal_pairs=sum(r.get('statistics', {}).get('clock_equal_pairs', 0) for r in ledger['members']),
                       boundary_status_counts=dict(Counter(x['status'] for x in events['clock_boundaries'])),
                       geis_rows=sum(r.get('statistics', {}).get('rows', 0) for r in ledger['members'] if r['kind'] == 'GEIS'),
                       nonpositive_frequency_rows=sum(r.get('statistics', {}).get('nonpositive_frequency_rows', 0) for r in ledger['members']),
                       grid_comparison_pairs=len(events['frequency_grid_pairs']),
                       ordered_grid_exact_pairs=sum(x['ordered_grid_exact'] for x in events['frequency_grid_pairs']),
                       ordered_grid_within_tolerance_pairs=sum(x['ordered_grid_within_tolerance'] for x in events['frequency_grid_pairs']),
                       private_lock_sha256=sha(private / 'PRIVATE_LOCK.json'), private_receipt_sha256=sha(receipt),
                       private_comparisons_sha256=ledger['private_comparisons_sha256'], **identity(),
                       limitation='Two fixed source cells, formation and four early cycle keys only; no global clock, plan issuance, health, forecast or model certification.')
        dump(public / 'SOURCE_EVENT_QUALIFICATION.json', summary)
        return summary
    except Exception as error:
        ledger.update(status='STOP_NO_RETRY', error_type=type(error).__name__, error=str(error))
        dump(receipt, ledger)
        dump(public / 'SOURCE_EVENT_QUALIFICATION.json', {'status': ledger['status'], 'error_type': type(error).__name__,
             'member_payload_open_attempts': ledger['member_payload_open_attempts'], 'returned_bytes': ledger['returned_bytes'],
             'private_receipt_sha256': sha(receipt), 'fit_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--private-root', type=Path, required=True)
    parser.add_argument('--public-root', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path)
    parser.add_argument('--header-root', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        if args.archive_root is None or args.header_root is None:
            parser.error('prepare requires --archive-root and --header-root')
        result = prepare(args.archive_root, args.header_root, args.private_root, args.public_root)
    else:
        result = run(args.private_root, args.public_root)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
