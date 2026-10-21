"""One fixed OSF ZIP retrieval; opaque integrity and central directory only."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.parse
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.cache/autonomous_research_20261020/calendar_summary_archive_v1'
PUBLIC = ROOT / 'report/autonomous_research_20261020/CALENDAR_SUMMARY_ARCHIVE_ACQUISITION.json'
PLAN = ROOT / 'report/autonomous_research_20261020/CALENDAR_SUMMARY_ARCHIVE_SCOPE.json'
URL = 'https://osf.io/download/4txrk/'
SIZE = 2_269_469
SHA = '49babeed89739e0850d0da8bf817801889622e1c23c83f357904fe282d0afc78'


def dump(path, obj):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def acquire(private=PRIVATE, public=PUBLIC):
    plan = json.loads(PLAN.read_bytes())
    if plan['initial_URL'] != URL or plan['expected_bytes'] != SIZE or plan['expected_sha256'] != SHA or plan['logical_file_requests'] != 1 or plan['automatic_retries'] != 0:
        raise RuntimeError('FROZEN_ACQUISITION_PLAN_CHANGED')
    private.mkdir(parents=True, exist_ok=False)
    (private / 'CLAIM.json').write_text('{"status":"CLAIMED_ONCE_NO_RETRY"}\n', encoding='utf-8', newline='\n')
    dump(private / 'SCOPE.json', dict(initial_URL=URL, expected_bytes=SIZE, expected_sha256=SHA,
         logical_file_requests=1, redirect_limit=5, retries=0,
         allowed_operations=['opaque_streamed_byte_hash', 'ZIP_central_directory_metadata'],
         prohibited=['member_open', 'testzip', 'decompression', 'JSON_or_CSV_observation_decoding', 'raw_848MB_download', 'weights_or_models']))
    record = dict(status='ATTEMPTED_ONCE', initial_URL=URL, logical_file_requests=1, HTTP_GET_attempts=1,
                  redirects=[], bytes_received=0, expected_bytes=SIZE, expected_sha256=SHA,
                  automatic_retries=0, member_payload_opens=0, CRC_member_checks=0,
                  observation_decodes=0, raw_archive_requests=0, fit_calls=0, model_forward_calls=0,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    record['pre_registered_scope_sha256'] = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    dump(private / 'ACQUISITION.json', record)

    class Redirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            parsed = urllib.parse.urlparse(newurl)
            if parsed.scheme != 'https' or parsed.username or parsed.password or parsed.port not in (None, 443):
                raise RuntimeError('UNSAFE_REDIRECT_REJECTED')
            if len(record['redirects']) >= 5: raise RuntimeError('REDIRECT_BUDGET')
            record['redirects'].append(dict(status=code, from_URL=req.full_url, to_URL=newurl))
            record['HTTP_GET_attempts'] += 1; dump(private / 'ACQUISITION.json', record)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    part = private / 'joule_declass_sum.zip.part'; final = private / 'joule_declass_sum.zip'
    try:
        opener = urllib.request.build_opener(Redirects())
        req = urllib.request.Request(URL, headers={'User-Agent': 'PCSA-Official-Archive-Metadata-Audit'})
        hasher = hashlib.sha256()
        with opener.open(req, timeout=90) as response, part.open('xb') as stream:
            record['http_status'] = response.status
            length = response.headers.get('Content-Length'); record['Content-Length'] = length
            if length is not None and int(length) != SIZE: raise RuntimeError('DECLARED_CONTENT_LENGTH_MISMATCH')
            while record['bytes_received'] < SIZE:
                block = response.read(min(65536, SIZE - record['bytes_received']))
                if not block: raise RuntimeError('TRUNCATED_ARCHIVE')
                stream.write(block); hasher.update(block); record['bytes_received'] += len(block)
        record['actual_sha256'] = hasher.hexdigest()
        if record['bytes_received'] != SIZE or record['actual_sha256'] != SHA:
            raise RuntimeError('ARCHIVE_SIZE_OR_SHA256_MISMATCH')
        part.rename(final)
        with zipfile.ZipFile(final) as archive:
            directory = [dict(name=i.filename, declared_bytes=i.file_size, compressed_bytes=i.compress_size,
                              crc32=i.CRC, directory=i.is_dir(), compression_method=i.compress_type) for i in archive.infolist()]
        if any(PurePosixPath(x['name']).is_absolute() or '..' in PurePosixPath(x['name']).parts or '\\' in x['name'] for x in directory):
            raise RuntimeError('UNSAFE_CENTRAL_DIRECTORY_NAME')
        dump(private / 'PRIVATE_DIRECTORY.json', directory)
        record.update(status='COMPLETE_OPAQUE_ARCHIVE_AND_DIRECTORY_ONLY', central_directory_entries=len(directory),
                      files=sum(not x['directory'] for x in directory), directories=sum(x['directory'] for x in directory),
                      filename_extension_counts=dict(Counter(PurePosixPath(x['name']).suffix for x in directory if not x['directory'])),
                      members_declared_bytes=sum(x['declared_bytes'] for x in directory),
                      directory_sha256=hashlib.sha256((private / 'PRIVATE_DIRECTORY.json').read_bytes()).hexdigest())
        dump(private / 'ACQUISITION.json', record)
        shared = {k: v for k, v in record.items() if k != 'redirects'}
        shared['redirects'] = [dict(status=x['status'], from_host=urllib.parse.urlparse(x['from_URL']).hostname,
                                   to_host=urllib.parse.urlparse(x['to_URL']).hostname) for x in record['redirects']]
        shared['private_receipt_sha256'] = hashlib.sha256((private / 'ACQUISITION.json').read_bytes()).hexdigest()
        dump(public, shared); return shared
    except Exception as error:
        record.update(status='FAILED_ONCE_NO_RETRY', error_type=type(error).__name__, error=str(error))
        dump(private / 'ACQUISITION.json', record)
        dump(public, {k: v for k, v in record.items() if k not in ('error', 'redirects')} | {'redirect_count': len(record['redirects'])})
        raise


if __name__ == '__main__':
    result = acquire()
    print(json.dumps({key: result[key] for key in ('status', 'logical_file_requests', 'HTTP_GET_attempts', 'bytes_received', 'actual_sha256', 'files', 'directories', 'member_payload_opens')}, indent=2))
