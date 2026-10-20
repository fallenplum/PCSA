"""One authorized, already-seen row's clock token. No sensor/target decoding."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import zipfile

TARGET_RECORD = 14126
MAX_RETURNED_BYTES = 1753101
FIELD = 'TotTime(H:M:S)'


class DiagnosticBlocked(RuntimeError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def selected_csv_token(record, selected_index):
    """Lex only delimiters/quotes before selected field; decode that token only."""
    start, field, quoted, i = 0, 0, False, 0
    while i < len(record):
        b = record[i]
        if b == 34:
            if quoted and i + 1 < len(record) and record[i+1] == 34:
                i += 2
                continue
            quoted = not quoted
        if b == 44 and not quoted:
            if field == selected_index:
                raw = record[start:i]
                break
            field += 1
            start = i+1
        i += 1
    else:
        if quoted or field != selected_index:
            raise DiagnosticBlocked('SELECTED_FIELD_NOT_UNAMBIGUOUS')
        raw = record[start:].rstrip(b'\r\n')
    parsed = next(csv.reader([raw.decode('utf-8')], strict=True))
    if len(parsed) != 1:
        raise DiagnosticBlocked('SELECTED_TOKEN_CSV_SCHEMA')
    return raw, parsed[0]


def traverse_seen_prefix(stream, *, target_record=TARGET_RECORD,
                         max_returned_bytes=MAX_RETURNED_BYTES, ledger=None):
    """Pure bounded byte traversal; called on synthetic streams by tests."""
    ledger = {} if ledger is None else ledger
    ledger.update(headers_returned=0, records_returned=0, returned_uncompressed_bytes=0,
                  record_fields_decoded=[], sensor_or_target_fields_decoded=0,
                  future_records_read=0)
    if target_record < 1 or max_returned_bytes < 1:
        raise DiagnosticBlocked('INVALID_DIAGNOSTIC_BUDGET')
    def line():
        remaining = max_returned_bytes-ledger['returned_uncompressed_bytes']
        if remaining <= 0:
            raise DiagnosticBlocked('RETURNED_BYTE_BUDGET')
        raw = stream.readline(remaining)
        ledger['returned_uncompressed_bytes'] += len(raw)
        if not raw or not raw.endswith(b'\n'):
            raise DiagnosticBlocked('EOF_OR_RECORD_BOUNDARY_OUTSIDE_SCOPE')
        return raw
    header = line()
    ledger['headers_returned'] = 1
    names = next(csv.reader([header.decode('utf-8-sig')], strict=True))
    if names.count(FIELD) != 1:
        raise DiagnosticBlocked('CLOCK_HEADER_NOT_UNIQUE')
    index = names.index(FIELD)
    prefix_digest = hashlib.sha256(header)
    for number in range(1, target_record+1):
        raw_record = line()
        prefix_digest.update(raw_record)
        ledger['records_returned'] = number
        # Earlier rows remain opaque bytes: no CSV parsing, UTF-8 or floats.
    raw_token, token = selected_csv_token(raw_record, index)
    ledger['record_fields_decoded'] = [FIELD]
    return {'token': token, 'raw_csv_token_base64': base64.b64encode(raw_token).decode('ascii'),
            'raw_token_sha256': hashlib.sha256(raw_token).hexdigest(),
            'header_sha256': hashlib.sha256(header).hexdigest(),
            'retained_record_sha256': hashlib.sha256(raw_record).hexdigest(),
            'seen_returned_prefix_sha256': prefix_digest.hexdigest(), 'ledger': ledger}


def run_diagnostic(authorization_path, failed_pilot_root, private_output):
    authorization_path, pilot, output = map(Path, (authorization_path, failed_pilot_root, private_output))
    auth = json.loads(authorization_path.read_text(encoding='utf-8'))
    limits = auth['next_read_scope']
    if (limits.get('maximum_headers') != 1 or limits.get('maximum_data_records_returned') != TARGET_RECORD
            or limits.get('maximum_returned_uncompressed_bytes') != MAX_RETURNED_BYTES
            or limits.get('retained_record') != TARGET_RECORD or limits.get('retained_fields') != [FIELD]
            or limits.get('previously_unread_rows_permitted') is not False
            or limits.get('dynamic_data_permitted') is not False or limits.get('training_permitted') is not False):
        raise DiagnosticBlocked('AUTHORIZATION_SCOPE_MISMATCH')
    public_path, private_path = pilot/'PUBLIC_SCOPE.json', pilot/'PRIVATE_SCOPE.json'
    public = json.loads(public_path.read_text(encoding='utf-8'))
    private = json.loads(private_path.read_text(encoding='utf-8'))
    if sha(public_path) != auth['failed_pilot_public_scope_sha256'] or sha(private_path) != public['private_scope_sha256']:
        raise DiagnosticBlocked('FAILED_PILOT_SCOPE_HASH_MISMATCH')
    case = private['selected_cases'][0]
    if not case['member'].startswith('Path-dependent degradation dataset/Raw data/'):
        raise DiagnosticBlocked('NON_SOURCE_MEMBER')
    output.mkdir(parents=True, exist_ok=True)
    write_new(output/'PRIVATE_READ_SCOPE.json', {
        'authorization_sha256': sha(authorization_path), 'failed_public_scope_sha256': sha(public_path),
        'failed_private_scope_sha256': sha(private_path), 'member': case['member'],
        'private_archive': private['private_archive'], 'member_crc32': case['crc32'],
        'maximum_headers': 1, 'maximum_records': TARGET_RECORD, 'retained_record': TARGET_RECORD,
        'maximum_returned_bytes': MAX_RETURNED_BYTES, 'retained_fields': [FIELD],
        'script_sha256': sha(__file__), 'future_or_dynamic_permitted': False,
        'codec_note': 'Only bytes returned to parser are counted, not internal ZIP buffers'})
    write_new(output/'CLAIM.json', {'single_attempt': True,
        'private_read_scope_sha256': sha(output/'PRIVATE_READ_SCOPE.json')})
    ledger = {'fits': 0, 'optimizer_updates': 0, 'dynamic_members_opened': 0}
    try:
        with zipfile.ZipFile(private['private_archive']) as z:
            info = z.getinfo(case['member'])
            if (f'{info.CRC:08x}',info.file_size,info.compress_size,info.header_offset) != (
                    case['crc32'],case['uncompressed_bytes'],case['compressed_bytes'],case['header_offset']):
                raise DiagnosticBlocked('REGISTERED_MEMBER_CENTRAL_IDENTITY')
            with z.open(info) as stream:
                evidence = traverse_seen_prefix(stream, ledger=ledger)
        evidence['private_read_scope_sha256'] = sha(output/'PRIVATE_READ_SCOPE.json')
        write_new(output/'PRIVATE_TOKEN_EVIDENCE.json', evidence)
        return {'status': 'COMPLETE_REGISTERED_CLOCK_TOKEN_ONLY',
                'private_evidence_sha256': sha(output/'PRIVATE_TOKEN_EVIDENCE.json'),
                'headers_returned': ledger['headers_returned'], 'records_returned': ledger['records_returned'],
                'returned_uncompressed_bytes': ledger['returned_uncompressed_bytes'],
                'fits': 0, 'optimizer_updates': 0}
    except Exception as exc:
        write_new(output/'PRIVATE_FAILURE.json', {'error_class': type(exc).__name__, 'error': str(exc), 'ledger': ledger})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--authorization', required=True)
    parser.add_argument('--failed-pilot-root', required=True)
    parser.add_argument('--private-output', required=True)
    args = parser.parse_args()
    print(json.dumps(run_diagnostic(args.authorization, args.failed_pilot_root, args.private_output)))
