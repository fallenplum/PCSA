"""Fixed-source EIS data qualification. No normalization, models, or author code."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'report/autonomous_research_20261020/EIS_SOURCE_PRODUCT_PROTOCOL.md'
TEST_FILE = ROOT / 'tests/test_build_eis_source_product.py'
V1_FILE = ROOT / 'scripts/autonomous_research_20261020/qualify_eis_source_events.py'
V2_FILE = ROOT / 'scripts/autonomous_research_20261020/replay_eis_source_event_format.py'
V1_SHA = '71d82beba5390a5d6f844846eca07f9be952e114f24018f93f86b426e256d66c'
V2_SHA = 'aba59e6c6941137decff80658454520496539ec991e9eed1fad3660e4c750df0'
V2_RECEIPT_SHA = '7d3edcb4618871ee54f2f17f40017084a10905918721006b288776153859bc61'
V2_LOCK_SHA = 'd5b340db0d281eeb20dacff5474124f0300f4444ede268428c3eef86ad88fbc1'
COHORT_SHA = '9f844267040f7417697b70b93ae6d313e207b949b77444295ba6da0942b66f95'
ROLE_METADATA_SHA = '10c2e5f2f3c0d1e91e440fed0b2c02729219b01bef24aacd3522b0fd9a8be1d9'
ARCHIVE_SHA = '41d03fc748b7170b207e6bdc059770710147d2d9df66553e728de77435864ca9'
ARCHIVE_SIZE = 576_709_232
MEMBER_CAP, TOTAL_CAP = 512 * 1024, 800 * 1024 * 1024
ATOL, RTOL = 1e-10, 1e-8


class ProductError(ValueError):
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: dict | list) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def own_dependency(path: Path, expected: str, name: str):
    if sha(path) != expected:
        raise ProductError('FROZEN_DEPENDENCY_CHANGED')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    return own_dependency(V1_FILE, V1_SHA, 'eis_product_frozen_v1'), own_dependency(V2_FILE, V2_SHA, 'eis_product_frozen_v2')


def identity() -> dict:
    if sha(V1_FILE) != V1_SHA or sha(V2_FILE) != V2_SHA:
        raise ProductError('FROZEN_DEPENDENCY_CHANGED')
    return {'script_sha256': sha(Path(__file__)), 'test_sha256': sha(TEST_FILE), 'protocol_sha256': sha(PROTOCOL),
            'v1_sha256': V1_SHA, 'v2_sha256': V2_SHA}


def extract_gcpl(array: np.ndarray, role: str, runs) -> dict:
    """Only fixed current/time rules; capacity does not define charge actions."""
    if array.ndim != 2 or array.shape[1] != 6 or not len(array) or not np.isfinite(array).all():
        return {'supported': False, 'reason': 'GCPL_SHAPE_OR_FINITE'}
    if not np.all(np.diff(array[:, 0]) > 0):
        return {'supported': False, 'reason': 'GCPL_CLOCK_NOT_STRICTLY_INCREASING',
                'clock_backward_pairs': int(np.sum(np.diff(array[:, 0]) < 0)),
                'clock_equal_pairs': int(np.sum(np.diff(array[:, 0]) == 0))}
    if role == 'charge':
        positive = runs(array[:, 2] > 0)
        if len(positive) != 2:
            return {'supported': False, 'reason': 'CHARGE_NOT_EXACTLY_TWO_POSITIVE_RUNS', 'positive_runs': len(positive)}
        currents = [float(array[index, 2].mean()) for index in positive]
        return {'supported': True, 'currents_mA': currents, 'run_rows': [len(x) for x in positive]}
    if role != 'discharge':
        raise ProductError('UNKNOWN_GCPL_ROLE')
    negative = runs((array[:, 2] < 0) & (array[:, 5] == 0))
    if len(negative) != 1:
        return {'supported': False, 'reason': 'DISCHARGE_NOT_EXACTLY_ONE_NEGATIVE_OXRED0_RUN', 'discharge_runs': len(negative)}
    index = negative[0]
    current = float(-np.median(array[index, 2]))
    capacity = float(array[index[-1], 3])
    return {'supported': True, 'discharge_current_mA': current, 'capacity_mAh': capacity,
            'capacity_supported': capacity >= 0, 'discharge_run_rows': len(index)}


def extract_eis(array: np.ndarray, reference: np.ndarray) -> dict:
    if array.shape != (57, 4) or not np.isfinite(array).all():
        return {'supported': False, 'reason': 'EIS_NOT_57_FINITE_ROWS'}
    if not np.all(np.diff(array[:, 3]) > 0):
        return {'supported': False, 'reason': 'EIS_CLOCK_NOT_STRICTLY_INCREASING'}
    if np.any(array[:, 0] <= 0) or len(np.unique(array[:, 0])) != 57:
        return {'supported': False, 'reason': 'EIS_FREQUENCIES_NOT_57_UNIQUE_POSITIVE'}
    if reference.shape != (57,) or not np.allclose(array[:, 0], reference, atol=ATOL, rtol=RTOL):
        return {'supported': False, 'reason': 'EIS_GRID_NOT_FROZEN_REFERENCE_ORDER'}
    return {'supported': True, 'frequency_grid_exact': bool(np.array_equal(array[:, 0], reference))}


def empty_product(n: int, frequency: np.ndarray) -> dict[str, np.ndarray]:
    out = {'prefix_q': np.zeros((n, 21)), 'prefix_q_mask': np.zeros((n, 21), dtype=bool),
           'past_actions': np.zeros((n, 20, 3)), 'past_actions_mask': np.zeros((n, 20, 3), dtype=bool),
           'eis': np.zeros((n, 57, 2)), 'eis_mask': np.zeros((n, 57, 2), dtype=bool),
           'eis_freq': frequency.copy(), 'future_actions': np.zeros((n, 96, 3)),
           'future_actions_mask': np.zeros((n, 96, 3), dtype=bool), 'targets': np.zeros((n, 96)),
           'target_mask': np.zeros((n, 96), dtype=bool), 'prefix_cycle_keys': np.arange(21),
           'past_action_cycle_keys': np.arange(1, 21), 'future_cycle_keys': np.arange(21, 117)}
    return out


def ingest(product: dict, cell_index: int, event: dict, array: np.ndarray, description: dict) -> None:
    if not description['supported']:
        return
    if event['kind'] == 'GEIS':
        if event['formation'] or event['block'] != 7 or event['step'] != 1:
            raise ProductError('FUTURE_OR_UNAUTHORIZED_EIS')
        product['eis'][cell_index] = array[:, 1:3]
        product['eis_mask'][cell_index] = True
        return
    cycle = 0 if event['formation'] else event['provided_record_cycle']
    charge = not event['formation'] and event['step'] % 4 == 2
    if charge:
        dest, mask = ('past_actions', 'past_actions_mask') if cycle <= 20 else ('future_actions', 'future_actions_mask')
        column = cycle - 1 if cycle <= 20 else cycle - 21
        product[dest][cell_index, column, :2] = description['currents_mA']
        product[mask][cell_index, column, :2] = True
    else:
        if description['capacity_supported']:
            dest, mask = ('prefix_q', 'prefix_q_mask') if cycle <= 20 else ('targets', 'target_mask')
            column = cycle if cycle <= 20 else cycle - 21
            product[dest][cell_index, column] = description['capacity_mAh']
            product[mask][cell_index, column] = True
        if cycle:
            dest, mask = ('past_actions', 'past_actions_mask') if cycle <= 20 else ('future_actions', 'future_actions_mask')
            column = cycle - 1 if cycle <= 20 else cycle - 21
            product[dest][cell_index, column, 2] = description['discharge_current_mA']
            product[mask][cell_index, column, 2] = True


def finalize_support(product: dict) -> dict:
    n = len(product['prefix_q'])
    anchor_q, anchor_cycle, anchor_mask = np.zeros(n), np.full(n, -1, dtype=int), np.zeros(n, dtype=bool)
    for cell in range(n):
        valid = np.flatnonzero(product['prefix_q_mask'][cell])
        if len(valid):
            anchor_cycle[cell] = valid[-1]; anchor_q[cell] = product['prefix_q'][cell, valid[-1]]; anchor_mask[cell] = True
    conditional = product['target_mask'] & np.logical_and.accumulate(product['future_actions_mask'].all(axis=2), axis=1)
    ordinary_count = product['prefix_q_mask'][:, 1:].sum(axis=1)
    eis_valid = product['eis_mask'].all(axis=(1, 2))
    gate = eis_valid & anchor_mask & (ordinary_count >= 12) & (conditional.sum(axis=1) >= 48)
    product.update(anchor_q=anchor_q, anchor_cycle=anchor_cycle, anchor_mask=anchor_mask,
                   conditional_query_mask=conditional, cell_qualification=gate)
    return {'qualified_cells': int(gate.sum()), 'all_source_cells_qualified': bool(n == 24 and gate.all()),
            'current_EIS_supported_cells': int(eis_valid.sum()), 'anchor_supported_cells': int(anchor_mask.sum()),
            'ordinary_prefix_supported_total': int(ordinary_count.sum()),
            'conditional_queries_supported_total': int(conditional.sum()),
            'ordinary_prefix_support_count_histogram': dict(Counter(str(int(x)) for x in ordinary_count)),
            'conditional_query_support_count_histogram': dict(Counter(str(int(x)) for x in conditional.sum(axis=1))),
            'target_supported_total': int(product['target_mask'].sum()),
            'zero_targets_retained': int(np.sum(product['target_mask'] & (product['targets'] == 0))),
            'conditional_support_per_h': conditional.sum(axis=0).astype(int).tolist()}


def prefix_inputs(product: dict) -> dict:
    return {key: product[key].copy() for key in ('prefix_q', 'prefix_q_mask', 'past_actions', 'past_actions_mask', 'eis', 'eis_mask', 'eis_freq')}


def query_action_prefix(product: dict, cell: int, h: int) -> np.ndarray:
    if not 1 <= h <= 96:
        raise ProductError('QUERY_RANGE')
    if not product['future_actions_mask'][cell, :h].all():
        raise ProductError('QUERY_CONDITIONS_UNSUPPORTED')
    return product['future_actions'][cell, :h].copy()


def directory_of(z: zipfile.ZipFile) -> list[dict]:
    return [{'name': x.filename, 'compressed_bytes': x.compress_size, 'declared_bytes': x.file_size,
             'crc32': x.CRC, 'compression_method': x.compress_type, 'directory': x.is_dir()} for x in z.infolist()]


def metadata_selection(directory: list[dict], cohort: dict, roles: dict) -> tuple[list, list]:
    cells = cohort['cells']
    if len(cells) != 24 or roles['source_cells'] != 24 or len(roles['cells']) != 24 or not roles['cohort_order_unchanged']:
        raise ProductError('ALL_24_SOURCE_COHORT_REQUIRED')
    channels = Counter()
    names = [x['cell'] for x in cells]
    if len(set(names)) != 24:
        raise ProductError('DUPLICATE_COHORT_ID')
    by_name = {}
    for item in directory:
        by_name.setdefault(item['name'], []).append(item)
    selected, cell_meta = [], []
    pattern = re.compile(r'(.+)_(\d{3})(a?)_(\d{2})_(GEIS|GCPL)_CA([^./]+)\.txt$')
    for ci, (cell, cell_roles) in enumerate(zip(cells, roles['cells'])):
        if cell['cell'] != cell_roles['cell'] or len(cell['channels_from_all_matching_filenames']) != 1:
            raise ProductError('COHORT_ORDER_OR_CHANNEL_AMBIGUITY')
        channel = cell['channels_from_all_matching_filenames'][0]
        channels[channel] += 1
        cell_meta.append({'index': ci, 'alias': cell['alias'], 'cell': cell['cell'], 'channel': channel})
        expected = [(0, True, 3, 'GCPL')]
        expected += [(b, False, s, 'GEIS' if s % 2 else 'GCPL') for b in range(2, 31) for s in range(1, 17)
                     if s % 2 == 0 or (b == 7 and s == 1)]
        actual = [(e['block'], e['formation'], e['step'], e['kind']) for e in cell_roles['required_roles']]
        if actual != expected or len(actual) != 234:
            raise ProductError('UNAUTHORIZED_OR_MISSING_PRODUCT_ROLE_KEY')
        for event in cell_roles['required_roles']:
            members = event['members']
            cycle = None if event['formation'] else (event['block'] - 2) * 4 + (event['step'] - 1) // 4 + 1
            if event['provided_record_cycle'] != cycle or event['candidate_count'] != len(members) or len(members) > 1:
                raise ProductError('EVENT_KEY_OR_MEMBER_AMBIGUITY')
            if members:
                m = members[0]; path = PurePosixPath(m['name']); match = pattern.fullmatch(path.name)
                if path.is_absolute() or '..' in path.parts or '\\' in m['name'] or len(path.parts) < 3 or path.parts[-3:-1] != ('variable-discharge', cell['cell']):
                    raise ProductError('NON_SOURCE_MEMBER_OR_UNSAFE_PATH')
                if not match or (match[1], int(match[2]), bool(match[3]), int(match[4]), match[5], match[6]) != (cell['cell'], event['block'], event['formation'], event['step'], event['kind'], channel):
                    raise ProductError('MEMBER_ROLE_FILENAME_MISMATCH')
                candidates = by_name.get(m['name'], [])
                if len(candidates) != 1 or any(candidates[0][k] != m[k] for k in ('declared_bytes', 'compressed_bytes', 'crc32', 'compression_method', 'directory')) or m['directory']:
                    raise ProductError('DIRECTORY_MEMBER_IDENTITY_OR_DUPLICATE')
                if not isinstance(m['declared_bytes'], int) or not 0 <= m['declared_bytes'] <= MEMBER_CAP:
                    raise ProductError('MEMBER_DECLARED_BYTE_BUDGET')
            selected.append({'cell_index': ci, **event})
    if len(channels) != 8 or set(channels.values()) != {3}:
        raise ProductError('EIGHT_CHANNELS_THREE_CELLS_REQUIRED')
    if sum(e['members'][0]['declared_bytes'] for e in selected if e['members']) > TOTAL_CAP:
        raise ProductError('TOTAL_DECLARED_BYTE_BUDGET')
    return selected, cell_meta


def archive_metadata(archive_root: Path) -> tuple[list, dict]:
    acq_path, directory_path = archive_root / 'ACQUISITION.json', archive_root / 'PRIVATE_DIRECTORY.json'
    acq = json.loads(acq_path.read_bytes())
    if acq['status'] != 'COMPLETE_ARCHIVE_AND_DIRECTORY_ONLY' or acq['actual_sha256'] != ARCHIVE_SHA or acq['bytes_received'] != ARCHIVE_SIZE or sha(directory_path) != acq['directory_sha256']:
        raise ProductError('ARCHIVE_ACQUISITION_BINDING')
    path = archive_root / 'raw-data.zip'; stat = path.stat()
    if stat.st_size != ARCHIVE_SIZE:
        raise ProductError('ARCHIVE_SIZE')
    directory = json.loads(directory_path.read_bytes())
    with zipfile.ZipFile(path) as z:
        if directory_of(z) != directory:
            raise ProductError('ARCHIVE_CENTRAL_DIRECTORY_CHANGED')
    return directory, {'archive_root': str(archive_root.resolve()), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                       'acquisition_sha256': sha(acq_path), 'directory_sha256': sha(directory_path)}


def reference_metadata(v2_root: Path) -> dict:
    rp, lp, ref = v2_root / 'PRIVATE_REPLAY_RECEIPT.json', v2_root / 'PRIVATE_LOCK.json', v2_root / 'R001.npz'
    if sha(rp) != V2_RECEIPT_SHA or sha(lp) != V2_LOCK_SHA:
        raise ProductError('FROZEN_V2_REFERENCE_RECEIPT')
    receipt = json.loads(rp.read_bytes())
    if receipt['status'] != 'COMPLETE_CACHE_FORMAT_REPLAY' or receipt['identity']['script_sha256'] != V2_SHA or receipt['private_lock_sha256'] != sha(lp):
        raise ProductError('V2_REFERENCE_NOT_COMPLETE')
    r = receipt['members'][1]
    if r['member_index'] != 1 or r['kind'] != 'GEIS' or r['status'] != 'COMPLETE' or sha(ref) != r['array_sha256']:
        raise ProductError('FIXED_R001_REFERENCE_CHANGED')
    return {'v2_root': str(v2_root.resolve()), 'receipt_sha256': sha(rp), 'lock_sha256': sha(lp), 'reference_sha256': sha(ref)}


def fresh_archive_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def locations(private: Path, public: Path) -> None:
    if not private.resolve().is_relative_to((ROOT / '.cache').resolve()):
        raise ProductError('PRIVATE_OUTPUT_NAMESPACE')
    if not public.resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()):
        raise ProductError('PUBLIC_OUTPUT_NAMESPACE')


def prepare(archive_root: Path, metadata_root: Path, v2_root: Path, private: Path, public: Path) -> dict:
    locations(private, public)
    private.mkdir(parents=True, exist_ok=False); public.mkdir(parents=True, exist_ok=False)
    try:
        cp, mp = metadata_root / 'SOURCE_COHORT_METADATA.json', metadata_root / 'PROPOSED_PRODUCT_ROLE_METADATA.json'
        if sha(cp) != COHORT_SHA or sha(mp) != ROLE_METADATA_SHA:
            raise ProductError('FIXED_CENSUS_METADATA_CHANGED')
        cohort, roles = json.loads(cp.read_bytes()), json.loads(mp.read_bytes())
        if roles['source_cohort_metadata_sha256'] != sha(cp):
            raise ProductError('ROLE_COHORT_BINDING')
        directory, binding = archive_metadata(archive_root)
        if cohort['source_identity']['saved_directory_sha256'] != binding['directory_sha256']:
            raise ProductError('CENSUS_ARCHIVE_DIRECTORY_BINDING')
        selected, cells = metadata_selection(directory, cohort, roles)
        reference = reference_metadata(v2_root)
        # Exactly one new whole-archive byte hash; never member decoding in prepare.
        if fresh_archive_hash(archive_root / 'raw-data.zip') != ARCHIVE_SHA:
            raise ProductError('FRESH_ARCHIVE_SHA_MISMATCH')
        current = (archive_root / 'raw-data.zip').stat()
        if (current.st_size, current.st_mtime_ns) != (binding['size'], binding['mtime_ns']):
            raise ProductError('ARCHIVE_CHANGED_DURING_PREPARE_HASH')
        dump(private / 'PRIVATE_SELECTION.json', selected); dump(private / 'CELL_METADATA.json', cells)
        lock = {'schema': 'EIS_SOURCE_PRODUCT_LOCK_V1', 'identity': identity(), 'archive': binding, 'reference': reference,
                'metadata_root': str(metadata_root.resolve()), 'cohort_sha256': sha(cp), 'role_metadata_sha256': sha(mp),
                'selection_sha256': sha(private / 'PRIVATE_SELECTION.json'), 'cell_metadata_sha256': sha(private / 'CELL_METADATA.json'),
                'member_cap': MEMBER_CAP, 'total_cap': TOTAL_CAP, 'frequency_atol': ATOL, 'frequency_rtol': RTOL,
                'fresh_whole_archive_sha256': ARCHIVE_SHA, 'fresh_archive_hash_calls': 1}
        dump(private / 'PRIVATE_LOCK.json', lock)
        result = {'status': 'PREPARED_FIXED_24_SOURCE_PRODUCT', 'source_cells': 24, 'expected_roles': len(selected),
                  'present_member_roles': sum(bool(x['members']) for x in selected),
                  'declared_bytes': sum(x['members'][0]['declared_bytes'] for x in selected if x['members']),
                  'private_lock_sha256': sha(private / 'PRIVATE_LOCK.json'), 'fresh_archive_hash_calls': 1,
                  'new_ZIP_member_opens': 0, 'numeric_scalar_parse_attempts': 0, 'reference_numeric_loads': 0,
                  'fit_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0, **identity()}
        dump(public / 'PRODUCT_PREPARE.json', result)
        return result
    except Exception as error:
        dump(private / 'PREPARE_FAILURE.json', {'error_type': type(error).__name__, 'error': str(error)})
        dump(public / 'PRODUCT_PREPARE_FAILURE.json', {'status': 'STOP_METADATA_BEFORE_PAYLOAD', 'error_type': type(error).__name__, 'new_ZIP_member_opens': 0})
        raise


def read_role(z: zipfile.ZipFile, member: dict, counts: dict, record: dict, body: bytearray | None = None) -> bytes:
    counts['new_ZIP_member_open_attempts'] += 1
    if body is None:
        body = bytearray()
    with z.open(member['name']) as stream:
        while len(body) < member['declared_bytes']:
            available = min(member['declared_bytes'] - len(body), MEMBER_CAP - len(body), TOTAL_CAP - counts['returned_member_bytes'])
            if available <= 0:
                raise ProductError('RETURNED_BYTE_BUDGET')
            block = stream.read(min(65536, available))
            if not block:
                raise ProductError('TRUNCATED_ROLE_MEMBER')
            body.extend(block); counts['returned_member_bytes'] += len(block); record['returned_bytes'] += len(block)
        if not stream._eof:
            raise ProductError('MEMBER_EOF_NOT_CONFIRMED')
    counts['full_member_CRC_checks'] += 1
    record.update(raw_sha256=hashlib.sha256(body).hexdigest(), crc_passed=True)
    return bytes(body)


def run(private: Path, public: Path) -> dict:
    locations(private, public)
    with (private / 'CLAIM.json').open('x', encoding='utf-8') as claim:
        json.dump({'status': 'CLAIMED_ONCE_NO_RETRY'}, claim)
    counts = {'status': 'RUNNING_FIXED_SOURCE_PRODUCT', 'roles_processed': 0, 'new_ZIP_member_open_attempts': 0,
              'returned_member_bytes': 0, 'full_member_CRC_checks': 0, 'numeric_scalar_parse_attempts': 0,
              'numeric_scalar_parses_completed': 0, 'numeric_rows_parsed': 0, 'rows_without_trailing_empty': 0,
              'rows_with_explicit_trailing_empty': 0, 'reference_numeric_loads': 0, 'fit_calls': 0,
              'scaler_fits': 0, 'context_calls': 0, 'forward_calls': 0, 'optimizer_updates': 0}
    receipt = private / 'PRIVATE_PRODUCT_RECEIPT.json'
    try:
        lock = json.loads((private / 'PRIVATE_LOCK.json').read_bytes())
        if lock['identity'] != identity() or lock['member_cap'] != MEMBER_CAP or lock['total_cap'] != TOTAL_CAP or lock['frequency_atol'] != ATOL or lock['frequency_rtol'] != RTOL:
            raise ProductError('FROZEN_PRODUCT_LOCK_CHANGED')
        ar, mr, vr = Path(lock['archive']['archive_root']), Path(lock['metadata_root']), Path(lock['reference']['v2_root'])
        directory, binding = archive_metadata(ar)
        if binding != lock['archive'] or reference_metadata(vr) != lock['reference'] or sha(mr / 'SOURCE_COHORT_METADATA.json') != lock['cohort_sha256'] or sha(mr / 'PROPOSED_PRODUCT_ROLE_METADATA.json') != lock['role_metadata_sha256']:
            raise ProductError('PRODUCT_SOURCE_BINDING_CHANGED')
        selected, cells = metadata_selection(directory, json.loads((mr / 'SOURCE_COHORT_METADATA.json').read_bytes()), json.loads((mr / 'PROPOSED_PRODUCT_ROLE_METADATA.json').read_bytes()))
        if sha(private / 'PRIVATE_SELECTION.json') != lock['selection_sha256'] or sha(private / 'CELL_METADATA.json') != lock['cell_metadata_sha256'] or json.loads((private / 'PRIVATE_SELECTION.json').read_bytes()) != selected:
            raise ProductError('PRODUCT_SELECTION_CHANGED')
        old, parser = dependencies()
        with np.load(vr / 'R001.npz', allow_pickle=False) as saved:
            if saved.files != ['values']:
                raise ProductError('REFERENCE_ARRAY_SCHEMA')
            ref = saved['values']
        counts['reference_numeric_loads'] += 1
        if ref.shape != (57, 4) or not np.isfinite(ref).all() or np.any(ref[:, 0] <= 0) or len(np.unique(ref[:, 0])) != 57:
            raise ProductError('REFERENCE_FREQUENCY_SCHEMA')
        product = empty_product(24, ref[:, 0])
        role_status = Counter(); rule_failures = Counter()
        counts['private_lock_sha256'] = sha(private / 'PRIVATE_LOCK.json')
        dump(receipt, counts)
        role_log = private / 'PRIVATE_ROLE_LEDGER.jsonl'
        with zipfile.ZipFile(ar / 'raw-data.zip') as z, role_log.open('x', encoding='utf-8', newline='\n', buffering=1) as history:
            if directory_of(z) != directory:
                raise ProductError('CENTRAL_DIRECTORY_CHANGED_BEFORE_PAYLOAD')
            for index, event in enumerate(selected):
                record = {'role_index': index, 'cell_index': event['cell_index'], 'block': event['block'],
                          'formation': event['formation'], 'step': event['step'], 'kind': event['kind'],
                          'cycle': event['provided_record_cycle'], 'returned_bytes': 0, 'crc_passed': False,
                          'status': 'MISSING_FIXED_ROLE', 'stage': 'FIXED_METADATA'}
                body = None
                if event['members']:
                    body = bytearray()
                    try:
                        record['stage'] = 'BOUNDED_FULL_MEMBER_READ'
                        body = read_role(z, event['members'][0], counts, record, body)
                        record['stage'] = 'FROZEN_V2_PARSE'
                        array = parser.parse_rows(body, event['kind'], counts)
                        record['parsed_rows'] = len(array)
                        record['stage'] = 'FIXED_EVENT_EXTRACTION'
                        if event['kind'] == 'GEIS':
                            description = extract_eis(array, ref[:, 0])
                        else:
                            role = 'charge' if not event['formation'] and event['step'] % 4 == 2 else 'discharge'
                            description = extract_gcpl(array, role, old.contiguous_runs)
                        record['description'] = description
                        if description['supported']:
                            ingest(product, event['cell_index'], event, array, description)
                            record['status'] = 'SUPPORTED'
                            if description.get('capacity_supported') is False:
                                record['status'] = 'CURRENT_SUPPORTED_CAPACITY_UNSUPPORTED'
                        else:
                            record['status'] = 'UNSUPPORTED_FIXED_RULE'
                            rule_failures[description['reason']] += 1
                    except Exception as error:
                        record.update(status='FAILED_ROLE_RETAINED', error_type=type(error).__name__, error=str(error))
                    if record['status'] != 'SUPPORTED' and body is not None:
                        failure = private / f'UNSUPPORTED_{index:05d}.raw.bin'; failure.write_bytes(body)
                        record['retained_raw_sha256'] = sha(failure)
                role_status[record['status']] += 1
                counts['roles_processed'] += 1
                history.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                if counts['roles_processed'] % 32 == 0 or record['status'] not in ('SUPPORTED', 'MISSING_FIXED_ROLE'):
                    dump(receipt, counts)
        support = finalize_support(product)
        np.savez_compressed(private / 'PRODUCT.npz', **product)
        counts.update(status='PASS_FIXED_SOURCE_DATA_PRODUCT' if support['all_source_cells_qualified'] else 'STOP_FIXED_SOURCE_DATA_PRODUCT_QUALIFICATION',
                      source_cells=24, expected_roles=5616, role_status_counts=dict(role_status), rule_failure_counts=dict(rule_failures),
                      **support, product_sha256=sha(private / 'PRODUCT.npz'), role_ledger_sha256=sha(role_log),
                      cell_metadata_sha256=sha(private / 'CELL_METADATA.json'))
        dump(receipt, counts)
        public_result = {**counts, 'private_receipt_sha256': sha(receipt), **identity(),
                         'masked_storage_placeholder': 'zero_not_an_observation_or_imputation',
                         'qualification_not_model_training': True,
                         'scope_limitations': ['realized_future_current_proxy_not_issued_plan', 'actual_capacity_not_standard_SOH',
                                               'no_physical_time_reconstruction', 'fixed_24_source_cells_only']}
        dump(public / 'SOURCE_PRODUCT_QUALIFICATION.json', public_result)
        return public_result
    except Exception as error:
        counts.update(status='STOP_NO_RETRY', error_type=type(error).__name__, error=str(error))
        dump(receipt, counts)
        dump(public / 'SOURCE_PRODUCT_QUALIFICATION.json', {k: v for k, v in counts.items() if k != 'error'} | {'private_receipt_sha256': sha(receipt)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--archive-root', type=Path); parser.add_argument('--metadata-root', type=Path); parser.add_argument('--v2-root', type=Path)
    parser.add_argument('--private-root', type=Path, required=True); parser.add_argument('--public-root', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        if any(x is None for x in (args.archive_root, args.metadata_root, args.v2_root)):
            parser.error('prepare requires archive, metadata and v2 roots')
        result = prepare(args.archive_root, args.metadata_root, args.v2_root, args.private_root, args.public_root)
    else:
        result = run(args.private_root, args.public_root)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
