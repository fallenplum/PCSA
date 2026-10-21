"""Five fixed public files: source-only notebook/CSV interpretation; no execution."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.cache/autonomous_research_20261020/calendar_official_code_v1'
PUBLIC = ROOT / 'report/autonomous_research_20261020/CALENDAR_OFFICIAL_CODE_ACQUISITION.json'
COMMIT = '0bc2d6393da223e6d850896b6501153630d393ca'
BASE = 'https://raw.githubusercontent.com/viveklam/Joule-Decade-Calendar-Aging/' + COMMIT + '/'
FILE_CAP, TOTAL_CAP = 2 * 1024 * 1024, 3 * 1024 * 1024
FILES = [
    ('structuring_code/Joule_raw_data_builder.py', 2643, 'c2a01523301b849623b1d69ac3a76879c6e26b85'),
    ('structuring_code/Joule_sum_data_builder.py', 17940, 'eb13888573668ccf37c44b2f43c61cf3737d1f52'),
    ('structuring_code/plotting_and_fitting_helpers.py', 8032, '8031dd8f2f068e84dbe7c2e7973fee5487c24748'),
    ('Joule_cell_id.csv', 22326, 'c3cbed5afc1c719fe2c2a68c54cedffaba75b1b1'),
    ('notebooks/figure8_tx_eol_prediction.ipynb', 1424016, 'eb61fb685de52e69250ccf586a3a2f342946c37f'),
]


def dump(path, obj):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


class JSONCursor:
    """Byte-level JSON skipping: decode selected keys and source strings only."""
    def __init__(self, raw):
        self.raw, self.i = raw, 0

    def whitespace(self):
        while self.i < len(self.raw) and self.raw[self.i] in b' \t\r\n': self.i += 1

    def expect(self, value):
        self.whitespace()
        if self.raw[self.i:self.i + 1] != value: raise ValueError('NOTEBOOK_JSON_STRUCTURE')
        self.i += 1

    def string_span(self):
        self.whitespace(); start = self.i; self.expect(b'"')
        while self.i < len(self.raw):
            c = self.raw[self.i]; self.i += 1
            if c == 92:
                self.i += 1
            elif c == 34:
                return start, self.i
        raise ValueError('UNTERMINATED_JSON_STRING')

    def string(self):
        a, b = self.string_span(); return json.loads(self.raw[a:b])

    def skip(self):
        self.whitespace(); c = self.raw[self.i:self.i + 1]
        if c == b'"': self.string_span(); return
        if c in (b'{', b'['):
            closing = b'}' if c == b'{' else b']'; self.i += 1; self.whitespace()
            if self.raw[self.i:self.i + 1] == closing: self.i += 1; return
            while True:
                if c == b'{': self.string_span(); self.expect(b':')
                self.skip(); self.whitespace()
                if self.raw[self.i:self.i + 1] == closing: self.i += 1; return
                self.expect(b',')
        else:
            start = self.i
            while self.i < len(self.raw) and self.raw[self.i] not in b',]} \t\r\n': self.i += 1
            if self.i == start: raise ValueError('INVALID_JSON_VALUE')


def notebook_sources(raw):
    cursor = JSONCursor(raw); cursor.expect(b'{'); cells = []; found = False
    while True:
        cursor.whitespace()
        if cursor.raw[cursor.i:cursor.i + 1] == b'}': cursor.i += 1; break
        key = cursor.string(); cursor.expect(b':')
        if key != 'cells':
            cursor.skip()
        else:
            if found: raise ValueError('DUPLICATE_NOTEBOOK_CELLS')
            found = True; cursor.expect(b'['); index = 0
            while True:
                cursor.whitespace()
                if cursor.raw[cursor.i:cursor.i + 1] == b']': cursor.i += 1; break
                cursor.expect(b'{'); cell_type = None; source = None
                while True:
                    cursor.whitespace()
                    if cursor.raw[cursor.i:cursor.i + 1] == b'}': cursor.i += 1; break
                    field = cursor.string(); cursor.expect(b':')
                    if field == 'cell_type':
                        if cell_type is not None: raise ValueError('DUPLICATE_CELL_TYPE')
                        cell_type = cursor.string()
                    elif field == 'source':
                        if source is not None: raise ValueError('DUPLICATE_CELL_SOURCE')
                        start = cursor.i; cursor.skip()
                        source = json.loads(raw[start:cursor.i])
                    else:
                        # Includes outputs, execution_count and metadata: not decoded.
                        cursor.skip()
                    cursor.whitespace()
                    if cursor.raw[cursor.i:cursor.i + 1] == b'}': cursor.i += 1; break
                    cursor.expect(b',')
                if cell_type not in ('code', 'markdown'):
                    raise ValueError('UNREGISTERED_NOTEBOOK_CELL_TYPE')
                if isinstance(source, list) and all(isinstance(x, str) for x in source): source = ''.join(source)
                if not isinstance(source, str): raise ValueError('CELL_SOURCE_NOT_TEXT')
                cells.append(dict(index=index, cell_type=cell_type, source=source)); index += 1
                cursor.whitespace()
                if cursor.raw[cursor.i:cursor.i + 1] == b']': cursor.i += 1; break
                cursor.expect(b',')
        cursor.whitespace()
        if cursor.raw[cursor.i:cursor.i + 1] == b'}': cursor.i += 1; break
        cursor.expect(b',')
    cursor.whitespace()
    if not found or cursor.i != len(raw): raise ValueError('NOTEBOOK_CELLS_OR_TRAILING_BYTES')
    return cells


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): raise RuntimeError('UNEXPECTED_REDIRECT_NO_RETRY')


def acquire(private=PRIVATE, public=PUBLIC):
    private.mkdir(parents=True, exist_ok=False)
    (private / 'CLAIM.json').write_text('{"status":"CLAIMED_ONCE_NO_RETRY"}\n', encoding='utf-8', newline='\n')
    scope = dict(commit=COMMIT, files=[dict(path=p, declared_bytes=n, git_blob_sha=s) for p, n, s in FILES],
                 max_application_GET=5, per_file_cap=FILE_CAP, total_cap=TOTAL_CAP,
                 retry=False, CSV_scope='only first header line, no observation rows',
                 notebook_scope='opaque SHA first; decode only cells cell_type/source; skip outputs without decoding',
                 OSF_data_requests=0, weights=0, author_code_execution=0)
    dump(private / 'SCOPE.json', scope)
    ledger = dict(status='RUNNING_FIXED_OFFICIAL_CODE_ACQUISITION', commit=COMMIT, application_GET=0,
                  response_body_bytes=0, files=[], retries=0, per_file_cap=FILE_CAP, total_cap=TOTAL_CAP,
                  OSF_observation_requests=0, weight_requests=0, author_code_execution=0,
                  fit_calls=0, model_forward_calls=0, CSV_observation_rows_decoded=0, notebook_outputs_decoded=0,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    opener = urllib.request.build_opener(NoRedirect())
    try:
        for path, expected_size, expected_blob in FILES:
            if expected_size > FILE_CAP or sum(x[1] for x in FILES) > TOTAL_CAP: raise RuntimeError('DECLARED_BUDGET')
            record = dict(path=path, URL=BASE + path, expected_bytes=expected_size,
                          expected_git_blob_sha=expected_blob, returned_bytes=0, status='ATTEMPTED_NO_RETRY')
            ledger['files'].append(record); ledger['application_GET'] += 1
            dump(private / 'ACQUISITION.json', ledger); body = bytearray()
            try:
                request = urllib.request.Request(BASE + path, headers={'User-Agent': 'PCSA-Official-Source-Audit'})
                with opener.open(request, timeout=60) as response:
                    record['http_status'] = response.status
                    length = response.headers.get('Content-Length')
                    if length is not None and int(length) != expected_size: raise RuntimeError('DECLARED_CONTENT_LENGTH_MISMATCH')
                    while len(body) < expected_size:
                        room = min(expected_size - len(body), FILE_CAP - len(body), TOTAL_CAP - ledger['response_body_bytes'])
                        if room <= 0: raise RuntimeError('RETURNED_BODY_BUDGET')
                        block = response.read(min(room, 65536))
                        if not block: raise RuntimeError('TRUNCATED_BODY')
                        body.extend(block); record['returned_bytes'] += len(block); ledger['response_body_bytes'] += len(block)
                    # The fixed Git blob hash additionally binds exact object length.
                    if length is None: record['HTTP_EOF_not_independently_probed'] = True
                raw = bytes(body)
                git_sha = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
                record.update(sha256=hashlib.sha256(raw).hexdigest(), git_blob_sha=git_sha)
                if len(raw) != expected_size or git_sha != expected_blob: raise RuntimeError('FIXED_GIT_BLOB_OR_LENGTH_MISMATCH')
                destination = private / 'opaque' / path; destination.parent.mkdir(parents=True, exist_ok=True); destination.write_bytes(raw)
                if path.endswith('.csv'):
                    end = raw.find(b'\n')
                    if end < 0 or end + 1 > 16384: raise RuntimeError('CSV_HEADER_BOUNDARY')
                    header = next(csv.reader([raw[:end + 1].decode('utf-8-sig')]))
                    dump(private / 'CSV_HEADER_ONLY.json', dict(path=path, fields=header, header_bytes=end + 1, observation_rows_decoded=0))
                    record['CSV_header_fields'] = len(header)
                elif path.endswith('.ipynb'):
                    cells = notebook_sources(raw)
                    dump(private / 'NOTEBOOK_SOURCE_ONLY.json', dict(path=path, cells=cells, outputs_decoded=0, executed=False))
                    record['source_cells_extracted'] = len(cells)
                    record['code_cells'] = sum(x['cell_type'] == 'code' for x in cells)
                    record['markdown_cells'] = sum(x['cell_type'] == 'markdown' for x in cells)
                record['status'] = 'COMPLETE_FIXED_BLOB_VERIFIED'
                dump(private / 'ACQUISITION.json', ledger)
            except Exception as error:
                if body: (private / f'FAILED_{ledger["application_GET"]:02d}.part').write_bytes(body)
                record.update(status='FAILED_NO_RETRY', error_type=type(error).__name__, error=str(error))
                raise
        ledger['status'] = 'COMPLETE_FIVE_FILES_SOURCE_ONLY_NO_EXECUTION'
        dump(private / 'ACQUISITION.json', ledger)
        published = {k: v for k, v in ledger.items() if k != 'files'}
        published['files'] = [{k: v for k, v in x.items() if k != 'error'} for x in ledger['files']]
        published['private_receipt_sha256'] = hashlib.sha256((private / 'ACQUISITION.json').read_bytes()).hexdigest()
        dump(public, published)
        return published
    except Exception as error:
        ledger.update(status='FAILED_FIVE_FILE_ACQUISITION_NO_RETRY', error_type=type(error).__name__, error=str(error))
        dump(private / 'ACQUISITION.json', ledger)
        dump(public, {k: v for k, v in ledger.items() if k not in ('error', 'files')} | {
             'files': [{k: v for k, v in x.items() if k != 'error'} for x in ledger['files']]})
        raise


if __name__ == '__main__':
    result = acquire()
    print(json.dumps({key: result[key] for key in ('status', 'application_GET', 'response_body_bytes', 'CSV_observation_rows_decoded', 'notebook_outputs_decoded', 'fit_calls')}, indent=2))
