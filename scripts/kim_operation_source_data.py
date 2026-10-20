"""Fixed-k4 Kim source products. No model, scaler, fitting, or implicit real-data entry.

Inputs seal at the first TotCycle>124 witness. Targets have a separate reducer.
Identity and numeric audit materials returned here are PRIVATE artifacts.
"""
from __future__ import annotations

import csv
from collections import Counter
import hashlib
import io
import json
import math
import itertools
from pathlib import Path
import re
import zipfile

CURRENT_SLOT = 4
CAPACITY_CYCLES = tuple(4 + 30 * k for k in range(25))
DI_STEPS = tuple(range(49, 68, 2))
ARCHIVE_SHA256 = '8477c38e1c54feb15473d31da34bb997a7a3c87436902dd73132b2414607710c'
SOURCE_FOLDER = 'Path-dependent degradation dataset/Raw data/'
PLAN_SUFFIX = '/Path-dependent degradation dataset/Data analysis/sequence list_index.xlsx'
MAX_PLAN_XML_BYTES = 1024 * 1024
MAX_PLAN_DIMENSION = 128
MAX_CASE_BYTES = 256 * 1024 * 1024
MAX_CASE_ROWS = 1_000_000
REQUIRED_COLUMNS = ('DataSequence', 'StepNo', 'Type', 'TotTime(H:M:S)',
                    'TotCycle', 'Voltage(V)', 'Dischar. Cap.(Ah)')


class DataContractError(RuntimeError):
    pass


class ReadBudget(DataContractError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def integer(value, field):
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise DataContractError('INVALID_' + field) from exc
    if not math.isfinite(v) or v < 0 or not v.is_integer():
        raise DataContractError('INVALID_' + field)
    return int(v)


def scalar(value, positive=False):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and (not positive or v > 0) else None


def time_seconds(value):
    # Explicit instrument duration grammar; no inference, day wrapping, or repair.
    # Two registered token forms: [one ASCII space]H:MM:SS[.fraction],
    # and Nd HH:MM:SS[.fraction], with day-clock hour 00..23. No generic strip.
    text = str(value)
    plain = re.fullmatch(r' ?(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)', text)
    day = re.fullmatch(r'(\d+)d ([01]\d|2[0-3]):([0-5]\d):([0-5]\d(?:\.\d+)?)', text)
    if plain:
        days = 0
        h, m, s = plain.groups()
    elif day:
        days, h, m, s = day.groups()
    else:
        raise DataContractError('UNSUPPORTED_TOTAL_TIME_FORMAT')
    try:
        result = int(days) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)
    except OverflowError as exc:
        raise DataContractError('NONFINITE_TOTAL_TIME') from exc
    if not math.isfinite(result):
        raise DataContractError('NONFINITE_TOTAL_TIME')
    return result


def validate_plan_matrix(matrix, orders):
    """Certify 72 rows, per-letter six-interval recipes, integer labels 0..3."""
    if len(matrix) != 72 or len(orders) != 72 or any(len(row) != 24 for row in matrix):
        raise DataContractError('PLAN_SHAPE_NOT_72_BY_24')
    mapping = {}
    plans = []
    for order, row in zip(orders, matrix):
        if len(order) != 4 or set(order) != set('LMFH'):
            raise DataContractError('ORDER_NOT_FOUR_SYMBOL_PERMUTATION')
        plan = []
        for j, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise DataContractError('PLAN_INDEX_NOT_NUMERIC_INTEGER')
            if not math.isfinite(value) or int(value) != value or not 0 <= value <= 3:
                raise DataContractError('PLAN_INDEX_NOT_0_TO_3')
            value = int(value)
            letter = order[j // 6]
            if letter in mapping and mapping[letter] != value:
                raise DataContractError('PLAN_RECIPE_OR_SORTING_MISMATCH')
            mapping[letter] = value
            plan.append(value)
        plans.append(plan)
    if len(mapping) != 4 or set(mapping.values()) != {0, 1, 2, 3}:
        raise DataContractError('PLAN_MAPPING_NOT_BIJECTIVE')
    return {'plans': plans, 'letter_to_index': mapping}


def source_cases_from_directory(infos):
    members = sorted((x for x in infos if x.filename.startswith(SOURCE_FOLDER)), key=lambda x: x.filename)
    if len(members) != 72 or len({x.filename for x in members}) != 72:
        raise DataContractError('AGING_72_MEMBER_IDENTITY')
    cases = []
    for i, info in enumerate(members):
        match = re.fullmatch(r'(\d{2})_([LMFH]{4}) #([123])\.csv', Path(info.filename).name)
        if not match or info.flag_bits & 1:
            raise DataContractError('AGING_MEMBER_NAME_OR_ENCRYPTION')
        group, order, rep = match.groups()
        cases.append({'uid': f'K{i+1:03d}', 'member': info.filename, 'group': group,
                      'order': order, 'rep': int(rep), 'crc32': f'{info.CRC:08x}',
                      'uncompressed_bytes': info.file_size, 'compressed_bytes': info.compress_size,
                      'header_offset': info.header_offset})
    if (Counter(x['order'] for x in cases) != Counter({''.join(p): 3 for p in itertools.permutations('LMFH')})
            or len({x['group'] for x in cases}) != 24):
        raise DataContractError('AGING_24_PERMUTATIONS_TRIPLICATE_CONTRACT')
    for group in {x['group'] for x in cases}:
        subset = [x for x in cases if x['group'] == group]
        if len(subset) != 3 or {x['rep'] for x in subset} != {1, 2, 3} or len({x['order'] for x in subset}) != 1:
            raise DataContractError('AGING_GROUP_REPLICATE_CONTRACT')
    return cases


def read_plan_workbook(path, expected_sha256, ledger=None):
    """Only the registered protocol workbook; capacity/diagnosis workbooks excluded."""
    ledger = {} if ledger is None else ledger
    path = Path(path)
    if sha256_file(path) != expected_sha256:
        raise DataContractError('PLAN_WORKBOOK_HASH_MISMATCH')
    if path.stat().st_size > MAX_PLAN_XML_BYTES:
        raise DataContractError('PLAN_CONTAINER_BYTE_BUDGET')
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        total = sum(x.file_size for x in members)
        if total > MAX_PLAN_XML_BYTES or any(x.flag_bits & 1 for x in members):
            raise DataContractError('PLAN_UNCOMPRESSED_BYTE_BUDGET_OR_ENCRYPTION')
        ledger['registered_workbook_bytes'] = path.stat().st_size
        ledger['all_zip_members_uncompressed_bytes_upper_bound'] = total
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        ws = wb.worksheets[0]  # Matches author's default pd.read_excel sheet.
        if not ws.max_row or not ws.max_column or max(ws.max_row, ws.max_column) > MAX_PLAN_DIMENSION:
            raise DataContractError('PLAN_WORKSHEET_DIMENSION_BUDGET')
        ledger['sheet_index'] = 0
        ledger['worksheet_rows'] = ws.max_row
        ledger['worksheet_columns'] = ws.max_column
        matrix = []
        for row in ws.iter_rows():
            values = []
            for cell in row:
                if cell.data_type == 'f':
                    raise DataContractError('PLAN_FORMULA_NOT_ALLOWED')
                values.append(cell.value)
            matrix.append(values)
        ledger['cells_decoded'] = sum(map(len, matrix))
        return matrix
    finally:
        wb.close()


def prepare_metadata(private_root, archive, code_root, archive_identity_receipt):
    """One-shot plan-metadata read, preceded by a private scope; zero CSV rows."""
    root, archive, code_root = map(Path, (private_root, archive, code_root))
    root.mkdir(parents=True, exist_ok=True)
    identity_path = Path(archive_identity_receipt)
    identity = json.loads(identity_path.read_text(encoding='utf-8'))
    stat = archive.stat()
    if (identity.get('sha256') != ARCHIVE_SHA256 or identity.get('bytes') != stat.st_size
            or identity.get('mtime_ns') != stat.st_mtime_ns):
        raise DataContractError('ARCHIVE_CURRENT_BYTE_RECEIPT_OR_STAT_MISMATCH')
    manifest_path = code_root / 'MANIFEST.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    registered = [x for x in manifest if x['archive_member'].endswith(PLAN_SUFFIX)]
    if len(registered) != 1:
        raise DataContractError('REGISTERED_AGING_PLAN_WORKBOOK_NOT_UNIQUE')
    record = registered[0]
    workbook = code_root / record['local_file']
    with zipfile.ZipFile(archive) as z:
        cases = source_cases_from_directory(z.infolist())
    scope = {'purpose': 'aging independent plan category metadata only',
             'archive_private_locator': str(archive), 'archive_sha256': ARCHIVE_SHA256,
             'archive_identity_receipt_sha256': sha256_file(identity_path),
             'archive_size': stat.st_size, 'archive_mtime_ns': stat.st_mtime_ns,
             'code_manifest_sha256': sha256_file(manifest_path),
             'plan_private_locator': str(workbook), 'plan_original_member': record['archive_member'],
             'plan_sha256': record['sha256'], 'max_uncompressed_plan_bytes': MAX_PLAN_XML_BYTES,
             'max_worksheet_rows': 128, 'max_worksheet_columns': 128,
             'raw_csv_rows_permitted': 0, 'capacity_or_diagnosis_workbooks_permitted': 0,
             'dynamic_plan_permitted': False, 'script_sha256': sha256_file(__file__)}
    write_json_new(root / 'PLAN_SCOPE.json', scope)
    write_json_new(root / 'PLAN_CLAIM.json', {'scope_sha256': sha256_file(root/'PLAN_SCOPE.json'), 'single_attempt': True})
    ledger = {'raw_csv_members_opened': 0, 'raw_csv_rows_decoded': 0, 'fit': 0}
    try:
        matrix = read_plan_workbook(workbook, record['sha256'], ledger)
        verified = validate_plan_matrix(matrix, [x['order'] for x in cases])
        for case, plan in zip(cases, verified['plans']):
            case['plan'] = plan
        product = {'archive_sha256': ARCHIVE_SHA256, 'archive_size': stat.st_size,
                   'archive_mtime_ns': stat.st_mtime_ns, 'cases': cases,
                   'letter_to_index': verified['letter_to_index'], 'ledger': ledger,
                   'scope_sha256': sha256_file(root/'PLAN_SCOPE.json')}
        write_json_new(root/'PRIVATE_METADATA.json', product)
        receipt = {'status': 'PASS_PLAN_METADATA_ONLY', 'source_cells': 72, 'order_groups': 24,
                   'categories': 4, 'intervals': 24, 'repeated_intervals_per_letter': 6,
                   'raw_csv_rows_decoded': 0, 'dynamic_members_opened': 0, 'fit': 0,
                   'private_metadata_sha256': sha256_file(root/'PRIVATE_METADATA.json'),
                   'scope_sha256': product['scope_sha256'], 'plan_sha256': record['sha256']}
        write_json_new(root/'PLAN_METADATA_RECEIPT.json', receipt)
        return receipt
    except Exception as exc:
        write_json_new(root/'PLAN_FAILURE.json', {'error_class': type(exc).__name__, 'error': str(exc), 'ledger': ledger})
        raise


class InputReducer:
    def __init__(self, plan, *, clock_policy='strict'):
        if clock_policy not in ('strict', 'record_order'):
            raise DataContractError('INVALID_CLOCK_POLICY')
        if len(plan) != 24 or any(isinstance(v, bool) or v not in (0, 1, 2, 3) for v in plan):
            raise DataContractError('CASE_PLAN_INVALID')
        self.clock_policy = clock_policy
        self.clock_backward_count = 0
        self.max_clock_backward_seconds = 0.0
        self.clock_backward_events_first5 = []
        self.plan = [int(v) for v in plan]
        self.q = [None] * 5
        self.q_raw = [None] * 5
        self.q_seen = [0] * 5
        self.di_blocks = {s: [] for s in DI_STEPS}
        self.active = None
        self.previous_cycle = self.previous_sequence = self.previous_time = None
        self.sealed = False
        self.witness = None
        self.rows = 0

    def close_di(self):
        if self.active is not None:
            self.di_blocks[self.active['step']].append(self.active)
            self.active = None

    def feed(self, row):
        if self.sealed:
            return
        cycle = integer(row.get('TotCycle'), 'TOTAL_CYCLE')
        sequence = integer(row.get('DataSequence'), 'DATA_SEQUENCE')
        clock = time_seconds(row.get('TotTime(H:M:S)'))
        if self.previous_cycle is not None and cycle < self.previous_cycle:
            raise DataContractError('PREFIX_TOTAL_CYCLE_BACKWARD')
        if self.previous_sequence is not None and sequence <= self.previous_sequence:
            raise DataContractError('PREFIX_DATA_SEQUENCE_DUPLICATE_OR_BACKWARD')
        if self.previous_time is not None and clock < self.previous_time:
            if self.clock_policy == 'strict':
                raise DataContractError('PREFIX_TOTAL_TIME_BACKWARD')
            backward = self.previous_time-clock
            self.clock_backward_count += 1
            self.max_clock_backward_seconds = max(self.max_clock_backward_seconds, backward)
            if len(self.clock_backward_events_first5) < 5:
                self.clock_backward_events_first5.append({
                    'record_ordinal': self.rows+1, 'DataSequence': sequence, 'TotCycle': cycle,
                    'previous_clock_seconds': self.previous_time, 'clock_seconds': clock,
                    'backward_seconds': backward})
        if cycle > 124:
            self.close_di()
            self.witness = {'TotCycle': cycle, 'DataSequence': sequence, 'total_time_seconds': clock,
                            'sensor_values_used': False, 'whole_RPT_completion_certified': False,
                            'physical_chronology_certified': False,
                            'record_order_only': self.clock_policy == 'record_order'}
            self.sealed = True
            return
        self.previous_cycle, self.previous_sequence, self.previous_time = cycle, sequence, clock
        self.rows += 1
        step = integer(row.get('StepNo'), 'STEP_NUMBER')
        kind = row.get('Type')
        if not isinstance(kind, str) or not kind:
            raise DataContractError('PREFIX_TYPE_MISSING')
        key = step if cycle == 122 and kind == 'rest' and step in DI_STEPS else None
        if self.active is not None and self.active['step'] != key:
            self.close_di()
        if key is not None:
            if self.active is None:
                self.active = {'step': key, 'rows': 0, 'second_V': None, 'last_V': None}
            self.active['rows'] += 1
            voltage = scalar(row.get('Voltage(V)'))
            if self.active['rows'] == 2:
                self.active['second_V'] = voltage
            self.active['last_V'] = voltage
        if cycle in CAPACITY_CYCLES[:5] and kind == 'discharge':
            k = CAPACITY_CYCLES.index(cycle)
            self.q_seen[k] += 1
            # The author's selector is last recorded discharge value, not maximum.
            self.q[k] = scalar(row.get('Dischar. Cap.(Ah)'), positive=True)
            self.q_raw[k] = str(row.get('Dischar. Cap.(Ah)'))

    def result(self):
        diagnostics, masks, reasons = [], [], []
        for step in DI_STEPS:
            blocks = self.di_blocks[step]
            if len(blocks) > 1:
                raise DataContractError('AMBIGUOUS_REVISITED_DI_STEP_BLOCK')
            if not blocks:
                value, reason = None, 'MISSING_STEP_BLOCK'
            elif blocks[0]['rows'] < 2 or blocks[0]['second_V'] is None or blocks[0]['last_V'] is None:
                value, reason = None, 'INSUFFICIENT_OR_NONFINITE_ENDPOINTS'
            else:
                value = 1000 * (blocks[0]['last_V'] - blocks[0]['second_V'])
                if not math.isfinite(value):
                    value, reason = None, 'NONFINITE_DI_DIFFERENCE'
                else:
                    reason = None
            diagnostics.append(value)
            masks.append(value is not None)
            reasons.append(reason)
        q_mask = [v is not None and self.sealed for v in self.q]
        q = [v if m else None for v, m in zip(self.q, q_mask)]
        inputs = {'capacity_history_Ah': q, 'capacity_history_mask': q_mask,
                  'diagnostic_mV': diagnostics if self.sealed else [None]*10,
                  'diagnostic_mask': masks if self.sealed else [False]*10,
                  'past_plan': self.plan[:4], 'future_plan': self.plan[4:],
                  'anchor_capacity_Ah': q[4], 'current_slot': CURRENT_SLOT}
        audit = {'status': 'PASS_PREFIX' if self.sealed and q_mask[4] else 'INELIGIBLE_PREFIX',
                 'clock_policy': self.clock_policy,
                 'physical_chronology_certified': False,
                 'record_order_only': self.clock_policy == 'record_order',
                 'clock_backward_count': self.clock_backward_count,
                 'max_clock_backward_seconds': self.max_clock_backward_seconds,
                 'clock_backward_events_first5': self.clock_backward_events_first5,
                 'clock_repaired_or_accumulated': False,
                 'cutoff_observed': self.sealed, 'witness': self.witness,
                 'prefix_measurement_rows': self.rows, 'last_prefix_time_seconds': self.previous_time,
                 'capacity_discharge_record_counts': self.q_seen,
                 'last_capacity_raw_tokens': self.q_raw,
                 'diagnostic_block_counts': [len(self.di_blocks[s]) for s in DI_STEPS],
                 'diagnostic_invalid_reasons': reasons,
                 'current_Q4_finite_positive': q_mask[4]}
        return inputs, audit


class TargetReducer:
    def __init__(self):
        self.values = [None]*20
        self.raw_tokens = [None]*20
        self.seen = [0]*20
        self.closed = [False]*20
        self.previous_cycle = None
        self.issues = []
        self.finished = False

    def feed(self, row):
        try:
            cycle = integer(row.get('TotCycle'), 'TARGET_TOTAL_CYCLE')
        except DataContractError as exc:
            self.issues.append(str(exc))
            self.finished = True
            return False
        if self.previous_cycle is not None and cycle < self.previous_cycle:
            self.issues.append('TARGET_TOTAL_CYCLE_BACKWARD')
            self.finished = True
            return False
        self.previous_cycle = cycle
        for i, required in enumerate(CAPACITY_CYCLES[5:]):
            if cycle > required:
                self.closed[i] = True
        if cycle > CAPACITY_CYCLES[-1]:
            self.finished = True
            return False
        if cycle in CAPACITY_CYCLES[5:] and row.get('Type') == 'discharge':
            i = CAPACITY_CYCLES[5:].index(cycle)
            self.seen[i] += 1
            self.values[i] = scalar(row.get('Dischar. Cap.(Ah)'), positive=True)
            self.raw_tokens[i] = str(row.get('Dischar. Cap.(Ah)'))
        return True

    def result(self, eof):
        # Source EOF supplies the author's last-record product, not full-test certification.
        mask = [v is not None and (closed or eof) and not self.issues
                for v, closed in zip(self.values, self.closed)]
        target = {'capacity_Ah': [v if m else None for v, m in zip(self.values, mask)],
                  'mask': mask, 'future_slots': list(range(5, 25))}
        return target, {'discharge_record_counts': self.seen, 'closure_witness': self.closed,
                        'last_capacity_raw_tokens': self.raw_tokens,
                        'source_EOF_observed': eof, 'issues': self.issues,
                        'future_total_time_used_for_inputs_or_query': False,
                        'whole_RPT_completion_certified': False}


class CaseReducer:
    def __init__(self, plan, *, clock_policy='strict'):
        self.prefix = InputReducer(plan, clock_policy=clock_policy)
        self.targets = TargetReducer()
        self.rows = 0

    def feed(self, row):
        self.rows += 1
        self.prefix.feed(row)
        return self.targets.feed(row)

    def result(self, eof=False, partial_reason=None):
        inputs, prefix_audit = self.prefix.result()
        targets, target_audit = self.targets.result(eof)
        return {'inputs': inputs, 'targets': targets,
                'audit': {'prefix': prefix_audit, 'targets': target_audit,
                          'rows_consumed': self.rows, 'partial_reason': partial_reason}}


def extract_case_rows(rows, plan, *, clock_policy='strict'):
    reducer = CaseReducer(plan, clock_policy=clock_policy)
    for row in rows:
        if not reducer.feed(row):
            return reducer.result(eof=False)
    return reducer.result(eof=True)


def read_case(archive, case_metadata, *, max_bytes=MAX_CASE_BYTES,
              max_rows=MAX_CASE_ROWS, expected_archive_sha256=ARCHIVE_SHA256,
              clock_policy='strict'):
    """Explicit real-data entry. Caller must freeze/publish scope before calling.

    Limits count bytes/rows actually returned by ZipExtFile to this parser, not
    unobservable codec buffers. A caller-level total budget/claim remains required.
    """
    if clock_policy not in ('strict', 'record_order'):
        raise DataContractError('INVALID_CLOCK_POLICY')
    if not (0 < max_bytes <= MAX_CASE_BYTES and 0 < max_rows <= MAX_CASE_ROWS):
        raise DataContractError('CASE_BUDGET_EXCEEDS_CONTRACT')
    member = case_metadata['member']
    if not member.startswith(SOURCE_FOLDER) or not re.fullmatch(r'\d{2}_[LMFH]{4} #[123]\.csv', Path(member).name):
        raise DataContractError('NON_SOURCE_MEMBER_REFUSED')
    if sha256_file(archive) != expected_archive_sha256 or expected_archive_sha256 != ARCHIVE_SHA256:
        raise DataContractError('ARCHIVE_OPAQUE_HASH_MISMATCH')
    ledger = {'returned_uncompressed_bytes': 0, 'record_rows_returned': 0,
              'opaque_archive_hash_passes': 1, 'header_rows_returned': 0,
              'dynamic_members_opened': 0, 'fit': 0, 'member_CRC_recomputed': False}
    reducer = CaseReducer(case_metadata['plan'], clock_policy=clock_policy)
    def attach_failure_context(exc):
        exc.read_ledger = ledger.copy()
        try:
            exc.partial_result = reducer.result(eof=False)
        except Exception as partial_error:
            # Structural errors can also prevent product materialization. Never
            # replace the original exception or discard its exact read ledger.
            exc.partial_result = {'status': 'UNAVAILABLE_STRUCTURAL_CONTRACT_ERROR',
                'error_class': type(partial_error).__name__, 'error': str(partial_error),
                'rows_consumed': reducer.rows}
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo(member)
        if (f'{info.CRC:08x}' != case_metadata['crc32']
                or info.file_size != case_metadata['uncompressed_bytes']
                or info.compress_size != case_metadata['compressed_bytes']
                or info.header_offset != case_metadata['header_offset']):
            raise DataContractError('SOURCE_MEMBER_CENTRAL_IDENTITY_MISMATCH')
        with z.open(info) as stream:
            def line():
                if ledger['returned_uncompressed_bytes'] == info.file_size:
                    return b''
                remaining = max_bytes - ledger['returned_uncompressed_bytes']
                if remaining <= 0:
                    raise ReadBudget('UNCOMPRESSED_BYTE_BUDGET')
                raw = stream.readline(min(65536, remaining))
                ledger['returned_uncompressed_bytes'] += len(raw)
                if (raw and not raw.endswith(b'\n') and len(raw) == min(65536, remaining)
                        and ledger['returned_uncompressed_bytes'] != info.file_size):
                    raise ReadBudget('BYTE_OR_SINGLE_LINE_BUDGET')
                return raw
            try:
                raw = line()
                header = next(csv.reader([raw.decode('utf-8-sig')], strict=True))
                ledger['header_rows_returned'] = 1
                if len(set(header)) != len(header) or any(x not in header for x in REQUIRED_COLUMNS):
                    raise DataContractError('CSV_HEADER_CONTRACT')
                while True:
                    if ledger['returned_uncompressed_bytes'] == info.file_size:
                        result = reducer.result(eof=True)
                        ledger['member_CRC_recomputed'] = True
                        break
                    if ledger['record_rows_returned'] >= max_rows:
                        raise ReadBudget('RECORD_ROW_BUDGET')
                    raw = line()
                    if not raw:
                        result = reducer.result(eof=True)
                        ledger['member_CRC_recomputed'] = True
                        break
                    cells = next(csv.reader([raw.decode('utf-8')], strict=True))
                    ledger['record_rows_returned'] += 1
                    if len(cells) != len(header):
                        raise DataContractError('CSV_RECORD_COLUMN_COUNT')
                    if not reducer.feed(dict(zip(header, cells))):
                        result = reducer.result(eof=False)
                        break
            except ReadBudget as exc:
                try:
                    result = reducer.result(eof=False, partial_reason=str(exc))
                except Exception as structural_error:
                    attach_failure_context(structural_error)
                    raise
                result['audit']['status'] = 'PARTIAL_FIXED_BUDGET'
            except Exception as exc:
                attach_failure_context(exc)
                raise
    result['audit']['read_ledger'] = ledger
    return result
