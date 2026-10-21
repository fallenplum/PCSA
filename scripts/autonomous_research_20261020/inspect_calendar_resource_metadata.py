"""One OSF directory request and eight CSV metadata columns; no observations."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / '.cache/autonomous_research_20261020/calendar_resource_directory_v1'
STATIC = ROOT / '.cache/autonomous_research_20261020/calendar_static_metadata_v1'
SOURCE = ROOT / '.cache/autonomous_research_20261020/calendar_official_code_v1'
URL = 'https://api.osf.io/v2/nodes/ju325/files/osfstorage/'
CAP = 1024 * 1024
FIELDS = ['Cell_type', 'Cell_chemistry', 'Form_factor', 'Approximate Recording Frequency',
          'Test_id', 'SOC', 'Temperature', 'Cell_id']
CSV_SIZE, CSV_BLOB = 22326, 'c3cbed5afc1c719fe2c2a68c54cedffaba75b1b1'


def dump(path, obj):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def selected_csv_rows(raw, width, allowed):
    """RFC4180 byte syntax; unselected field contents never become strings."""
    rows = []; selected = {}; field = bytearray(); column = 0; quoted = False
    after_quote = False; started = False; i = 0

    def finish_field():
        nonlocal field, column, after_quote, started
        if column in allowed:
            selected[column] = bytes(field).decode('utf-8')
        field = bytearray(); column += 1; after_quote = False; started = False

    def finish_row():
        nonlocal column, selected
        finish_field()
        if column != width: raise ValueError('CSV_FIELD_COUNT_CHANGED')
        rows.append(selected); selected = {}; column = 0

    while i < len(raw):
        b = raw[i]; i += 1
        if quoted:
            if b == 34:
                if i < len(raw) and raw[i] == 34:
                    i += 1
                    if column in allowed: field.append(34)
                else:
                    quoted = False; after_quote = True
            elif column in allowed:
                field.append(b)
            continue
        if after_quote and b not in (44, 10, 13): raise ValueError('CSV_SUFFIX_AFTER_CLOSING_QUOTE')
        if b == 34:
            if started: raise ValueError('CSV_UNEXPECTED_QUOTE')
            started = True; quoted = True
        elif b == 44:
            finish_field()
        elif b in (10, 13):
            if b == 13 and i < len(raw) and raw[i] == 10: i += 1
            finish_row()
        else:
            started = True
            if column in allowed: field.append(b)
    if quoted: raise ValueError('CSV_UNTERMINATED_QUOTE')
    if column or started or after_quote: finish_row()
    return rows


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): raise RuntimeError('UNEXPECTED_REDIRECT_NO_RETRY')


def directory_request():
    DIRECTORY.mkdir(parents=True, exist_ok=False)
    (DIRECTORY / 'CLAIM.json').write_text('{"status":"CLAIMED_ONCE_NO_RETRY"}\n', encoding='utf-8', newline='\n')
    dump(DIRECTORY / 'SCOPE.json', dict(URL=URL, max_GET=1, response_body_cap=CAP, follow_pagination=False,
         member_downloads=False, observation_reads=False, retries=0))
    record = dict(status='ATTEMPTED_ONCE', URL=URL, application_GET=1, returned_body_bytes=0,
                  pagination_requests=0, file_download_requests=0, observation_reads=0, retries=0)
    dump(DIRECTORY / 'RECEIPT.json', record); body = bytearray()
    try:
        req = urllib.request.Request(URL, headers={'Accept': 'application/vnd.api+json', 'User-Agent': 'PCSA-Directory-Metadata-Audit'})
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(req, timeout=60) as response:
            length = response.headers.get('Content-Length'); record['Content-Length'] = length
            if length is not None and int(length) > CAP: raise ValueError('DIRECTORY_DECLARED_CAP')
            while len(body) < CAP:
                block = response.read(min(65536, CAP - len(body)))
                if not block: break
                body.extend(block); record['returned_body_bytes'] = len(body)
            if len(body) == CAP and (length is None or int(length) != CAP): raise ValueError('AT_CAP_EOF_UNCONFIRMED')
            if length is not None and len(body) != int(length): raise ValueError('DIRECTORY_LENGTH_MISMATCH')
        raw = bytes(body); (DIRECTORY / 'root.json').write_bytes(raw); data = json.loads(raw)
        items = []
        for entry in data['data']:
            attributes = entry['attributes']
            items.append(dict(name=attributes.get('name'), kind=attributes.get('kind'), size=attributes.get('size'),
                 path=attributes.get('path'), related_links={key: value.get('links', {}).get('related') for key, value in entry.get('relationships', {}).items()}))
        record.update(status='COMPLETE_ROOT_DIRECTORY_ONLY', root_sha256=hashlib.sha256(raw).hexdigest(),
                      entries=items, pagination_links=data.get('links'), total_count=data.get('meta', {}).get('total'))
        dump(DIRECTORY / 'RECEIPT.json', record); return record
    except Exception as error:
        if body: (DIRECTORY / 'root.json.part').write_bytes(body)
        record.update(status='FAILED_NO_RETRY', error_type=type(error).__name__, error=str(error))
        dump(DIRECTORY / 'RECEIPT.json', record); raise


def static_metadata():
    STATIC.mkdir(parents=True, exist_ok=False)
    dump(STATIC / 'SCOPE.json', dict(only_columns=FIELDS, forbidden_contents=['Lot', 'Comment'],
         source='fixed official Joule_cell_id.csv; no observation fields', roles_assigned=False,
         field_processing='byte-level selected CSV fields, unselected fields only syntax-skipped', network_requests=0))
    raw = (SOURCE / 'opaque/Joule_cell_id.csv').read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if len(raw) != CSV_SIZE or blob != CSV_BLOB: raise ValueError('CSV_FIXED_BLOB_IDENTITY')
    header_record = json.loads((SOURCE / 'CSV_HEADER_ONLY.json').read_bytes())
    header = header_record['fields']
    if header != FIELDS + ['Lot', 'Comment']: raise ValueError('REGISTERED_STATIC_HEADER_CHANGED')
    end = raw.find(b'\n') + 1
    if end != header_record['header_bytes']: raise ValueError('REGISTERED_HEADER_BOUNDARY')
    parsed = selected_csv_rows(raw[end:], len(header), set(range(8)))
    rows = [{FIELDS[k]: row[k] for k in range(8)} for row in parsed]
    dump(STATIC / 'PRIVATE_STATIC_MAPPING.json', rows)
    counts = {field: dict(Counter(row[field] for row in rows)) for field in FIELDS[:4] + ['SOC', 'Temperature']}
    duplicate_ids = {key: value for key, value in Counter(x['Cell_id'] for x in rows).items() if value > 1}
    repeats = Counter((x['Cell_type'], x['SOC'], x['Temperature'], x['Test_id']) for x in rows)
    conditions = Counter((x['Cell_type'], x['SOC'], x['Temperature']) for x in rows)
    signals = []
    for i, row in enumerate(rows):
        names = [key for key, value in row.items() if re.search(r'extra|spare|reserve', value, re.I)]
        if names: signals.append(dict(row_index=i, matching_fields=names))
    summary = dict(status='COMPLETE_EIGHT_STATIC_FIELDS_ONLY', metadata_rows=len(rows),
                   distinct_cell_identifiers=len(set(x['Cell_id'] for x in rows)), duplicate_identifier_rows=sum(v - 1 for v in duplicate_ids.values()),
                   categorical_counts=counts, condition_test_row_count_histogram=dict(Counter(str(v) for v in repeats.values())),
                   distinct_condition_test_groups=len(repeats), whitespace_empty_counts={f:sum(not x[f].strip() for x in rows) for f in FIELDS},
                   type_SOC_temperature_cell_count_histogram=dict(Counter(str(v) for v in conditions.values())),
                   distinct_type_SOC_temperature_conditions=len(conditions),
                   repeated_condition_scope='metadata-identical type/SOC/temperature, not certified independent experimental replicates or lots',
                   extra_spare_lexical_signal_rows=len(signals), extra_spare_status='only lexically checkable within eight allowed fields; absence is not proof of no spare',
                   source_git_blob_sha=blob, source_sha256=hashlib.sha256(raw).hexdigest(),
                   private_mapping_sha256=hashlib.sha256((STATIC / 'PRIVATE_STATIC_MAPPING.json').read_bytes()).hexdigest(),
                   forbidden_field_contents_decoded=0, observation_rows_read=0, training_or_held_roles_assigned=0)
    dump(STATIC / 'PRIVATE_EXTRA_SPARE_LEXICAL_SIGNALS.json', signals)
    dump(STATIC / 'SUMMARY.json', summary); return summary


if __name__ == '__main__':
    directory = directory_request()
    metadata = static_metadata()
    print(json.dumps(dict(directory_status=directory['status'], directory_GET=directory['application_GET'],
        directory_bytes=directory['returned_body_bytes'], directory_entries=directory['entries'],
        metadata_summary=metadata), ensure_ascii=False, indent=2))
