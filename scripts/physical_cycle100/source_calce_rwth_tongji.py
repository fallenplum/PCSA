"""Bounded original-source recovery for CALCE, RWTH and Tongji.

This module inventories source ZIP members and small descriptive documents.
It never constructs a training pack or infers an aging origin from compacted
processed counters. Original waveform downloads remain private.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
import zlib
import ast
import datetime
from pathlib import Path

import numpy as np
import requests
from scipy.signal import medfilt


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.cache/physical_cycle100_pm16_sr111_v1/recovery/calce_rwth_tongji'
PUBLIC = ROOT / 'results/physical_cycle100_pm16_sr111_v1'


def calce_members():
    frozen = json.loads((ROOT/'.cache/physical_cycle100_pm16_sr111_v1/FROZEN_COHORT.json').read_text(encoding='utf-8'))
    return tuple(sorted(name.removeprefix('CALCE_').removesuffix('.pkl')
        for name, row in frozen['cells'].items() if row['domain'] == 'CALCE'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


class OriginalZipReader(io.RawIOBase):
    """Exact, persisted ranges with a fixed object size and bounded transfer.

    Some versioned Zenodo objects omit ETag. Their DOI, metadata checksum and
    exact content size are retained, without claiming a full-file digest check.
    """

    def __init__(self, url, directory, size, checksum=None, maximum_bytes=4*1024*1024):
        self.url = url
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.size = size
        self.checksum = checksum
        self.maximum_bytes = maximum_bytes
        self.received = 0
        self.position = 0
        self.ranges = []
        self.etag = None
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = (0, self.position, self.size)[whence]
        position = base + offset
        if not 0 <= position <= self.size:
            raise ValueError('ORIGINAL_ZIP_SEEK_OUT_OF_RANGE')
        self.position = position
        return self.position

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size-self.position)
        if not size:
            return b''
        if self.received+size > self.maximum_bytes:
            raise RuntimeError('ORIGINAL_ZIP_BOUNDED_READ_ALLOWANCE_EXHAUSTED')
        start, end = self.position, self.position+size-1
        path = self.directory / f'{start}_{end}.bin'
        receipt_path = self.directory / f'{start}_{end}.json'
        if path.exists() and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            data = path.read_bytes()
            assert receipt['url'] == self.url and receipt['object_bytes'] == self.size
            assert hashlib.sha256(data).hexdigest() == receipt['sha256']
        else:
            response = self.session.get(self.url, headers={
                'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
                stream=True, timeout=35)
            try:
                if response.status_code != 206:
                    raise RuntimeError('ORIGINAL_ZIP_RANGE_NOT_HONORED')
                if response.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}':
                    raise RuntimeError('ORIGINAL_ZIP_RANGE_IDENTITY_CHANGED')
                if 'text/html' in response.headers.get('Content-Type', ''):
                    raise RuntimeError('ORIGINAL_ARCHIVE_ACCESS_CHALLENGE_HTML')
                etag = response.headers.get('ETag')
                if self.etag is not None and etag != self.etag:
                    raise RuntimeError('ORIGINAL_ZIP_ETAG_CHANGED')
                self.etag = etag
                data = response.raw.read(size+1)
                if len(data) != size:
                    raise RuntimeError('ORIGINAL_ZIP_RANGE_LENGTH_CHANGED')
                self.received += len(data)
                receipt = dict(url=self.url, object_bytes=self.size, start=start,
                    end=end, sha256=hashlib.sha256(data).hexdigest(), etag=etag,
                    original_metadata_checksum=self.checksum,
                    full_file_checksum_verified=False)
                path.write_bytes(data)
                write(receipt_path, receipt)
            finally:
                response.close()
        self.ranges.append(receipt)
        self.position += size
        return data

    def close(self):
        self.session.close()
        super().close()


def catalogue():
    metadata = json.loads((PRIVATE/'tongji.body').read_text(encoding='utf-8'))
    availability = json.loads((PRIVATE/'range_availability.json').read_text(encoding='utf-8'))
    by_url = {row['url']: row for row in availability}
    objects = []
    for cell in calce_members():
        url = f'https://web.calce.umd.edu/batteries/data/{cell}.zip'
        header = by_url[url]['headers']['Content-Range']
        objects.append(dict(key=cell, url=url, size=int(header.split('/')[-1]), domain='CALCE'))
    for file in metadata['files']:
        if file['key'].startswith('Dataset_'):
            objects.append(dict(key=file['key'].removesuffix('.zip'), domain='Tongji',
                url=file['links']['self'], size=file['size'], checksum=file.get('checksum')))
    rows = []
    for obj in objects:
        reader = OriginalZipReader(obj['url'], PRIVATE/'zip_ranges'/obj['key'],
            obj['size'], obj.get('checksum'))
        row = dict(obj)
        try:
            with zipfile.ZipFile(reader) as archive:
                members = [dict(name=info.filename, bytes=info.file_size,
                    compressed_bytes=info.compress_size, crc32=f'{info.CRC:08x}')
                    for info in archive.infolist()]
                row.update(status='DIRECTORY_RECOVERED', members=members)
                descriptions = [info for info in archive.infolist()
                    if re.search(r'readme|description|说明|说明', info.filename, re.I)
                    and info.file_size <= 256*1024]
                for index, info in enumerate(descriptions):
                    (PRIVATE/f"{obj['key']}_description_{index}.txt").write_bytes(archive.read(info))
                row['small_description_files_recovered'] = len(descriptions)
        except Exception as error:
            row.update(status='DIRECTORY_UNAVAILABLE', error_type=type(error).__name__, error=str(error))
        finally:
            row['new_network_bytes'] = reader.received
            row['authenticated_ranges'] = reader.ranges
            reader.close()
        rows.append(row)
        write(PRIVATE/'ORIGINAL_ZIP_CATALOGUES.json', dict(objects=rows))
        print('SOURCE_ZIP_CATALOGUE', obj['key'], row['status'], reader.received, flush=True)
    return rows


def future_filter_check():
    """Replay the actual converter operators on a fixed synthetic prefix.

    This establishes operator dependence, without claiming that every real
    battery changes under a particular counterfactual suffix.
    """
    converters = ROOT.parent.parent / 'BatteryLife/process_scripts'
    calce_text = (converters/'preprocess_CALCE.py').read_text(encoding='utf-8-sig')
    calce_ast = ast.parse(calce_text)
    assignments = {node.targets[0].id: node for node in ast.walk(calce_ast)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ('Qd_med', 'ths', 'should_keep')}
    block = ast.Module(body=[assignments[key] for key in ('Qd_med', 'ths', 'should_keep')], type_ignores=[])
    calce_operator = compile(ast.fix_missing_locations(block), '<original_CALCE_mask_operator>', 'exec')
    prefix = 1 + np.linspace(0, -.03, 100)
    prefix[20] += .01
    prefix[50] -= .02
    noise = np.random.default_rng(20261108).normal(size=1000)
    calce_masks = []
    for scale in (.001, .1):
        namespace = dict(np=np, medfilt=medfilt, Qd=np.r_[prefix, 1+scale*noise])
        exec(calce_operator, namespace)
        calce_masks.append(namespace['should_keep'][:100])

    rwth_text = (converters/'preprocess_RWTH.py').read_text(encoding='utf-8-sig')
    rwth_ast = ast.parse(rwth_text)
    function = next(node for node in rwth_ast.body
        if isinstance(node, ast.FunctionDef) and node.name == 'remove_abnormal_cycle')
    function.decorator_list = []
    namespace = dict(np=np)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 '<original_RWTH_mask_operator>', 'exec'), namespace)
    rwth_prefix = np.ones(100)
    rwth_prefix[99] = 1.2
    rwth_masks = [namespace['remove_abnormal_cycle'](np.r_[rwth_prefix, np.full(20, level)])[:100]
                  for level in (1., 1.2)]
    result = dict(status='FUTURE_DEPENDENCE_CONFIRMED_ON_FIXED_SYNTHETIC_INPUTS',
        cutoff=100, numerical_model_metrics_or_battery_labels_used=False,
        calce_changed_prefix_mask_slots=int(np.count_nonzero(calce_masks[0] != calce_masks[1])),
        rwth_changed_prefix_mask_slots=int(np.count_nonzero(rwth_masks[0] != rwth_masks[1])),
        calce_reason='global median error threshold and centered21 median filtering',
        rwth_reason='following capacity window in abnormal-cycle filtering',
        calce_converter_sha256=hashlib.sha256((converters/'preprocess_CALCE.py').read_bytes()).hexdigest(),
        rwth_converter_sha256=hashlib.sha256((converters/'preprocess_RWTH.py').read_bytes()).hexdigest(),
        actual_frozen_battery_mask_changes_not_measured=True,
        strict_prefix_rebuild_requires_operator_boundary_before_filtering=True)
    assert result['calce_changed_prefix_mask_slots'] > 0
    assert result['rwth_changed_prefix_mask_slots'] > 0
    write(PUBLIC/'CALCE_RWTH_FUTURE_FILTER_OPERATOR_CHECK.json', result)
    return result


def recover_small_original_samples():
    """Inspect one early original file per CALCE cell and Tongji batch.

    These samples establish source schema and expose native counters. They do
    not certify the full 122-cell original-cycle mapping.
    """
    import pandas as pd
    crosswalk = json.loads((ROOT.parent/'_prefix_cycle_coordinate_audit_worktree/.cache/'
        'prefix_cycle_coordinate_audit_v1/CELL_COORDINATE_CROSSWALK.json').read_text(encoding='utf-8'))
    cohort = {row['battery_id'] for row in crosswalk['rows']}
    objects = json.loads((PRIVATE/'ORIGINAL_ZIP_CATALOGUES.json').read_text(encoding='utf-8'))['objects']
    rows = []
    for obj in objects:
        reader = OriginalZipReader(obj['url'], PRIVATE/'zip_ranges'/obj['key'],
            obj['size'], obj.get('checksum'), maximum_bytes=4*1024*1024)
        try:
            with zipfile.ZipFile(reader) as archive:
                if obj['domain'] == 'CALCE':
                    members = [info for info in archive.infolist()
                        if info.filename.lower().endswith(('.xlsx', '.xls', '.txt'))]
                    def original_date(info):
                        match = re.search(r'C[XS]2?_\d+_(\d+)_(\d+)B?_(\d+)', info.filename, re.I)
                        month, day, year = map(int, match.groups())
                        return datetime.date(year+2000 if year < 100 else year, month, day)
                    selected = min(members, key=original_date)
                    path = PRIVATE/'original_samples'/obj['key']/Path(selected.filename).name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        path.write_bytes(archive.read(selected))
                    if path.suffix.lower() == '.txt':
                        frame = pd.read_csv(path, sep='\t')
                        native = frame['Charge count'].to_numpy()
                        counter = 'Charge count'
                    else:
                        with pd.ExcelFile(path) as workbook:
                            names = [name for name in workbook.sheet_names if name.startswith('Channel')]
                            frame = pd.concat([workbook.parse(name) for name in names or workbook.sheet_names])
                        native = frame['Cycle_Index'].to_numpy()
                        counter = 'Cycle_Index'
                    row = dict(domain=obj['domain'], object=obj['key'], source_member=selected.filename,
                        selected_by='earliest filename calendar date', complete_member_crc_verified=True,
                        rows=len(frame), native_counter=counter, native_first_values=np.unique(native)[:15].tolist(),
                        native_min=float(np.min(native)), native_max=float(np.max(native)),
                        local_sample_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                else:
                    batch = obj['key'].split('_')[1]
                    members = [info for info in archive.infolist()
                        if info.filename.endswith('.csv') and
                        f"Tongji{batch}_{Path(info.filename).stem.replace('-#', '--')}.pkl" in cohort]
                    selected = min(members, key=lambda info: info.filename)
                    with archive.open(selected) as stream:
                        data = stream.read(8192)
                    path = PRIVATE/'original_samples'/obj['key']/(Path(selected.filename).name+'.head')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    text = data.decode('utf-8-sig', errors='replace')
                    lines = text.splitlines()
                    frame = pd.read_csv(io.StringIO('\n'.join(lines[:-1])))
                    native = frame['cycle number'].to_numpy()
                    row = dict(domain=obj['domain'], object=obj['key'], source_member=selected.filename,
                        selected_by='lexicographically first fixed-cohort member', partial_member_only=True,
                        complete_member_crc_verified=False, source_rows_parsed=len(frame),
                        columns=list(frame.columns), native_first_values=np.unique(native).tolist(),
                        local_sample_sha256=hashlib.sha256(data).hexdigest(),
                        frozen_csv_members_matched=len(members))
                row['status'] = 'SOURCE_SAMPLE_RECOVERED'
                rows.append(row)
        except Exception as error:
            rows.append(dict(domain=obj['domain'], object=obj['key'], status='SAMPLE_FAILED',
                error_type=type(error).__name__, error=str(error)))
        finally:
            rows[-1]['new_network_bytes'] = reader.received
            rows[-1]['authenticated_ranges'] = reader.ranges
            reader.close()
        write(PRIVATE/'ORIGINAL_SAMPLE_INSPECTION.json', dict(rows=rows))
        print('SOURCE_SAMPLE', obj['key'], rows[-1]['status'], reader.received, flush=True)
    return rows


def verify_hashed_original_members():
    """Bounded true-RAW verification selected without model results.

    One Tongji CSV and the early CALCE date files are selected by battery-ID
    hash. The maximum newly transferred payload for this operation is 64 MiB.
    """
    import pandas as pd
    import pickle
    crosswalk = json.loads((ROOT.parent/'_prefix_cycle_coordinate_audit_worktree/.cache/'
        'prefix_cycle_coordinate_audit_v1/CELL_COORDINATE_CROSSWALK.json').read_text(encoding='utf-8'))
    objects = json.loads((PRIVATE/'ORIGINAL_ZIP_CATALOGUES.json').read_text(encoding='utf-8'))['objects']
    budget = 64*1024*1024
    previous_path = PRIVATE/'HASHED_ORIGINAL_MEMBER_VERIFICATION.json'
    received = 0
    if previous_path.exists():
        previous = json.loads(previous_path.read_text(encoding='utf-8'))
        received = previous['new_network_bytes']
        initial = PRIVATE/'HASHED_ORIGINAL_MEMBER_INITIAL_ATTEMPT.json'
        if not initial.exists():
            initial.write_bytes(previous_path.read_bytes())
    results = []
    for domain in ('Tongji', 'CALCE'):
        selected = min((row for row in crosswalk['rows'] if row['domain'] == domain),
            key=lambda row: hashlib.sha256(('pcsa_strict_cycle100_raw_verify_v1/' + row['battery_id']).encode()).digest())
        if domain == 'Tongji':
            batch = selected['battery_id'].split('_')[0].removeprefix('Tongji')
            obj = next(item for item in objects if item['key'].startswith(f'Dataset_{batch}_'))
            filename = selected['battery_id'].split('_', 1)[1].removesuffix('.pkl').replace('--', '-#') + '.csv'
        else:
            cell = selected['battery_id'].removeprefix('CALCE_').removesuffix('.pkl')
            obj = next(item for item in objects if item['key'] == cell)
        reader = OriginalZipReader(obj['url'], PRIVATE/'zip_ranges'/obj['key'],
            obj['size'], obj.get('checksum'), maximum_bytes=budget-received)
        row = dict(domain=domain, battery_id=selected['battery_id'], selection='lowest SHA256 of fixed ID with registered prefix',
            origin_certified_for_training=False)
        try:
            with Path(selected['raw_path']).open('rb') as stream:
                processed = pickle.load(stream)
            with zipfile.ZipFile(reader) as archive:
                if domain == 'Tongji':
                    member = next(info for info in archive.infolist() if Path(info.filename).name == filename)
                    path = PRIVATE/'hashed_verification'/domain/filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        path.write_bytes(archive.read(member))
                    assert zlib.crc32(path.read_bytes()) == member.CRC
                    prefix = []
                    for chunk in pd.read_csv(path, chunksize=4096):
                        prefix.append(chunk.loc[chunk['cycle number'] <= 100])
                        if (chunk['cycle number'] > 100).any():
                            break
                    frame = pd.concat(prefix, ignore_index=True)
                    coordinate = frame['cycle number'].to_numpy()
                    row.update(source_member=member.filename, whole_member_crc_verified=True,
                        source_member_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        complete_observed_prefix_rows=len(frame), native_cycle_min=float(coordinate.min()),
                        native_cycle_max=float(coordinate.max()), native_cycles=np.unique(coordinate).tolist(),
                        total_raw_native_cycles_not_loaded=True)
                    groups = [(number, group['Ecell/V'].to_numpy(), group['<I>/mA'].to_numpy()*.001)
                              for number, group in frame.groupby('cycle number')]
                else:
                    members = [info for info in archive.infolist()
                        if info.filename.lower().endswith(('.xlsx', '.xls', '.txt'))]
                    def original_date(info):
                        match = re.search(r'C[XS]2?_\d+_(\d+)_(\d+)B?_(\d+)', info.filename, re.I)
                        month, day, year = map(int, match.groups())
                        return datetime.date(year+2000 if year < 100 else year, month, day)
                    frames = []
                    for info in sorted(members, key=original_date):
                        path = PRIVATE/'hashed_verification'/domain/Path(info.filename).name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        if not path.exists():
                            path.write_bytes(archive.read(info))
                        assert zlib.crc32(path.read_bytes()) == info.CRC
                        if path.suffix.lower() == '.txt':
                            source = pd.read_csv(path, sep='\t')
                            frame = pd.DataFrame(dict(native_cycle=source['Charge count']//2+1,
                                time=source['Time'], voltage=source['mV']/1000., current=source['mA']/1000.))
                        else:
                            with pd.ExcelFile(path) as workbook:
                                names = [name for name in workbook.sheet_names if name.startswith('Channel')]
                                source = pd.concat([workbook.parse(name) for name in names or workbook.sheet_names])
                            frame = pd.DataFrame(dict(native_cycle=source['Cycle_Index'],
                                time=source['Test_Time(s)'], voltage=source['Voltage(V)'], current=source['Current(A)']))
                        frame['date'] = original_date(info).isoformat()
                        frames.append(frame)
                        combined = pd.concat(frames, ignore_index=True).sort_values(['date', 'time'])
                        candidates = list(combined.groupby(['date', 'native_cycle']))
                        first = processed['cycle_data'][0]
                        first_matches = [index for index, (_, group) in enumerate(candidates)
                            if len(group) == len(first['voltage_in_V'])
                            and np.allclose(group['voltage'], first['voltage_in_V'], rtol=0, atol=1e-10)
                            and np.allclose(group['current'], first['current_in_A'], rtol=0, atol=1e-10)]
                        if first_matches and len(candidates)-first_matches[0] >= 110:
                            break
                    groups = [(f'{date}/{number}', group['voltage'].to_numpy(), group['current'].to_numpy())
                        for (date, number), group in combined.groupby(['date', 'native_cycle'])]
                    row.update(date_files_recovered=len(frames), native_date_counter_groups=len(groups),
                        complete_native_axis_not_recovered=True)
                matches = []
                for ordinal, cycle in enumerate(processed['cycle_data'][:100], 1):
                    voltage = np.asarray(cycle['voltage_in_V'])
                    current = np.asarray(cycle['current_in_A'])
                    candidates = [str(number) for number, v, i in groups
                        if len(v) == len(voltage) and np.allclose(v, voltage, rtol=0, atol=1e-10)
                        and np.allclose(i, current, rtol=0, atol=1e-10)]
                    matches.append(dict(provided_record=ordinal, supplied_cycle=cycle['cycle_number'],
                        original_counter_matches=candidates, unique_match=len(candidates)==1))
                row.update(status='DIRECT_ORIGINAL_MEMBERS_VERIFIED', record_matches=matches,
                    unique_processed_prefix_matches=sum(item['unique_match'] for item in matches))
        except Exception as error:
            row.update(status='PARTIAL_ORIGINAL_MEMBER_RECOVERY', error_type=type(error).__name__, error=str(error))
        finally:
            row['new_network_bytes'] = reader.received
            row['authenticated_ranges'] = reader.ranges
            received += reader.received
            reader.close()
        results.append(row)
        write(PRIVATE/'HASHED_ORIGINAL_MEMBER_VERIFICATION.json', dict(rows=results,
            new_network_bytes=received, maximum_new_network_bytes=budget,
            selection_key='pcsa_strict_cycle100_raw_verify_v1/',
            neural_training_or_scoring=0))
        print('HASHED_ORIGINAL_VERIFICATION', domain, row['status'], row.get('unique_processed_prefix_matches'), received, flush=True)
    return results


def recover_rwth_event_axis():
    """Recover the official 48-cell event index without waveform or label use."""
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    from urllib.parse import quote
    from scipy.io import loadmat
    tree = json.loads((PRIVATE/'rwth_official_mirror_tree.json').read_text(encoding='utf-8'))
    objects = [row for row in tree['tree'] if row['type'] == 'blob'
        and row['path'].endswith('/lean_data.mat')]
    assert len(objects) == 2217 and sum(row['size'] for row in objects) <= 2*1024*1024
    directory = PRIVATE/'rwth_event_index'
    directory.mkdir(parents=True, exist_ok=True)
    maximum_failures = 8
    def recover(item):
        path = directory/item['path'].removeprefix('Processed Experimental Data/')
        downloaded = 0
        if path.exists():
            content = path.read_bytes()
        else:
            url = ('https://raw.githubusercontent.com/isea-rwth-aachen/'
                'battery-degradation-trajectory-prediction/' + tree['sha'] + '/' + quote(item['path']))
            response = requests.get(url, timeout=25)
            if response.status_code != 200:
                raise RuntimeError(f'OFFICIAL_METADATA_HTTP_{response.status_code}')
            content = response.content
            downloaded = len(content)
        if len(content) != item['size']:
            raise RuntimeError('OFFICIAL_METADATA_SIZE_CHANGED')
        if hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest() != item['sha']:
            raise RuntimeError('OFFICIAL_METADATA_GIT_OBJECT_CHANGED')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        values = loadmat(io.BytesIO(content), simplify_cells=True)
        row = dict(cell=item['path'].split('/')[2], event=item['path'].split('/')[3],
            git_blob_sha1=item['sha'], new_network_bytes=downloaded)
        for name in ('StartDate', 'EndDate', 'subcycles', 'DigaProgrammName'):
            if name in values:
                value = values[name]
                row[name] = str(value) if name == 'DigaProgrammName' else float(value)
        return row
    rows, failures = [], []
    iterator = iter(objects)
    with ThreadPoolExecutor(max_workers=8) as pool:
        active = {pool.submit(recover, item): item for item in [next(iterator) for _ in range(8)]}
        while active:
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                item = active.pop(future)
                try:
                    rows.append(future.result())
                except Exception as error:
                    failures.append(dict(path=item['path'], error_type=type(error).__name__, error=str(error)))
                if len(failures) < maximum_failures:
                    item = next(iterator, None)
                    if item is not None:
                        active[pool.submit(recover, item)] = item
            if len(rows) % 200 < 8 or not active:
                write(PRIVATE/'RWTH_EVENT_INDEX_PROGRESS.json', dict(rows=rows, failures=failures,
                    expected_events=len(objects), upstream_tree=tree['sha']))
                print('RWTH_EVENT_RECOVERY', len(rows), len(failures), flush=True)
    result = dict(status='EVENT_AXIS_RECOVERED' if len(rows) == len(objects) else 'PARTIAL_EVENT_AXIS',
        expected_events=len(objects), events_recovered=len(rows),
        cells_recovered=len({row['cell'] for row in rows}),
        source_tree_sha=tree['sha'], rows=sorted(rows, key=lambda row: (row['cell'], row.get('StartDate', 0))),
        failures=failures, capacity_fields_excluded_from_result=True,
        complete_VIQ_or_record_mapping_recovered=False)
    write(PRIVATE/'RWTH_ORIGINAL_EVENT_AXIS.json', result)
    return result


def summarize_recovery():
    catalogues = json.loads((PRIVATE/'ORIGINAL_ZIP_CATALOGUES.json').read_text(encoding='utf-8'))['objects']
    verification = json.loads((PRIVATE/'HASHED_ORIGINAL_MEMBER_VERIFICATION.json').read_text(encoding='utf-8'))
    sample_rows = json.loads((PRIVATE/'ORIGINAL_SAMPLE_INSPECTION.json').read_text(encoding='utf-8'))['rows']
    event_path = PRIVATE/'RWTH_ORIGINAL_EVENT_AXIS.json'
    events = json.loads(event_path.read_text(encoding='utf-8')) if event_path.exists() else {}
    tongji = next(row for row in verification['rows'] if row['domain'] == 'Tongji')
    calce = next(row for row in verification['rows'] if row['domain'] == 'CALCE')
    overlap_path = PRIVATE/'CALCE_RAW_COUNTER_UNIT_AND_OVERLAP_CHECK.json'
    overlap = json.loads(overlap_path.read_text(encoding='utf-8')) if overlap_path.exists() else {}
    first_path = PRIVATE/'TONGJI_FIRST_NATIVE_CYCLE_SUPPORT.json'
    first = json.loads(first_path.read_text(encoding='utf-8')) if first_path.exists() else {}
    result = dict(status='PARTIAL_ORIGINAL_RECOVERY_STRICT_PREFIX_GATE_PENDING',
        neural_training=0, model_selection_or_target_error_used=False,
        original_data_or_old_labels_modified=False,
        fixed_CALCE_batteries=len(calce_members()), fixed_RWTH_batteries=48, fixed_Tongji_batteries=69,
        original_zip_directories_authenticated=len(catalogues),
        catalogue_network_bytes=sum(row['new_network_bytes'] for row in catalogues),
        initial_schema_sample_files=sum(row['status'] == 'SOURCE_SAMPLE_RECOVERED' for row in sample_rows),
        hashed_RAW_verification_cumulative_new_bytes=verification['new_network_bytes'],
        hashed_RAW_verification_new_byte_limit=verification['maximum_new_network_bytes'],
        sources=[dict(domain='CALCE',
            raw_archive_count=5, raw_archive_total_bytes=sum(row['size'] for row in catalogues if row['domain'] == 'CALCE'),
            directly_matched_batteries=1, unique_processed_prefix_matches=calce['unique_processed_prefix_matches'],
            raw_date_files_recovered_for_hashed_verification=calce['date_files_recovered'],
            original_date_counter_groups_observed=calce['native_date_counter_groups'],
            duplicated_RAW_snapshot_prefix_rows=overlap.get('exact_duplicated_prefix_rows'),
            suspected_time_unit_requires_source_documentation=bool(overlap),
            date_counter_groups_are_not_certified_physical_cycles=True,
            original_processed_prefix_begins_after_earlier_raw_date_files=True,
            physical_aging_origin_certified_for_all_batteries=False,
            next_required_material='all frozen cells original chronological raw files and first charging/discharging role audit',
            preprocessing_boundary='truncate on original chronology before centered median or global threshold fitting',
            source_url='https://web.calce.umd.edu/batteries/data/'),
        dict(domain='Tongji', raw_archive_count=3,
            raw_archive_total_bytes=sum(row['size'] for row in catalogues if row['domain'] == 'Tongji'),
            fixed_cohort_original_CSV_members_located=sum(row.get('frozen_csv_members_matched', 0) for row in sample_rows),
            directly_verified_original_members=1, unique_processed_prefix_matches=tongji['unique_processed_prefix_matches'],
            verified_original_member_includes_native_cycles1to100=True,
            first_native_cycle_observed_points=first.get('rows'),
            first_native_cycle_contains_charge_discharge_and_rest=bool(first),
            heldout_provided100_exceeds_native100_in_verified_member=True,
            original_prefix_rebuilt_for_all_batteries=False,
            next_required_material='fixed69 CSV members and pre-filter native counters1to100 with role and missing-slot audit',
            source_url='https://zenodo.org/records/6405084',
            original_paper_url='https://www.nature.com/articles/s41467-022-29837-w'),
        dict(domain='RWTH', source_event_axis_status=events.get('status', 'RECOVERY_IN_PROGRESS'),
            events_recovered=events.get('events_recovered', 0),
            event_cells_recovered=events.get('cells_recovered', 0),
            expected_original_event_files=2217,
            official_mirror_tree='488eb68c23898f46308f58b9299088c287b9380d',
            raw_download_returned_HTML_challenge=True,
            original_VIQ_Zyklus_to_processed_records_certified=False,
            roles_confirmed_by_primary_document=['BOL before aging', 'cyclic aging', 'periodic RPT'],
            next_required_material='original ZYK and RPT time series with Zeit Zyklus Prozedur and step boundaries for every fixed cell',
            preprocessing_boundary='derive cycle boundaries and capacity filters using only the allowed physical prefix',
            source_url='https://publications.rwth-aachen.de/record/818642/',
            official_mirror='https://github.com/isea-rwth-aachen/battery-degradation-trajectory-prediction')],
        synthetic_operator_future_dependence='CALCE_RWTH_FUTURE_FILTER_OPERATOR_CHECK.json',
        interrupted_event_recovery_recorded=(PRIVATE/'RWTH_RECOVERY_INTERRUPTION_01.json').exists(),
        independent_physical_cycle_certificate_issued=False,
        engineering_limitations=['native source counters require experimental role and origin validation',
            'partial member and representative evidence do not certify all122 cells',
            'event role metadata do not replace original per-cycle waveform mapping'])
    write(PUBLIC/'CALCE_RWTH_TONGJI_RECOVERY.json', result)
    return result


def recovered_raw_diagnostics():
    """Retain snapshot duplication and unresolved time units as RAW evidence."""
    import pandas as pd
    frames = {path: pd.read_csv(path, sep='\t')
        for path in sorted((PRIVATE/'hashed_verification/CALCE').glob('*.txt'))}
    overlap = next((a, b) for a in frames for b in frames
        if a != b and len(frames[a]) < len(frames[b])
        and frames[a].equals(frames[b].iloc[:len(frames[a])].reset_index(drop=True)))
    earlier, later = overlap
    a, b = frames[earlier], frames[later]
    dt = np.diff(a['Time'].to_numpy())
    dd = np.diff(a['Duration'].to_numpy())
    valid = (dt > 0) & (dd > 0)
    groups = list(a.groupby(a['Charge count']//2+1))
    number, group = next((number, group) for number, group in groups
        if (group['mA'] > 1).any() and (group['mA'] < -1).any())
    current = group['mA'].to_numpy()/1000.
    q = float(np.where(current[1:] < 0, -current[1:]*np.diff(group['Time'])/3600., 0).sum())
    write(PRIVATE/'CALCE_RAW_COUNTER_UNIT_AND_OVERLAP_CHECK.json', dict(
        status='RAW_SNAPSHOT_OVERLAP_CONFIRMED_TIME_UNIT_QUESTION_RETAINED',
        file_a=earlier.name, file_b=later.name,
        exact_duplicated_prefix_rows=len(a), second_file_rows=len(b),
        all_columns_equal_in_shared_prefix=True,
        file_a_sha256=hashlib.sha256(earlier.read_bytes()).hexdigest(),
        file_b_sha256=hashlib.sha256(later.read_bytes()).hexdigest(),
        median_positive_Duration_to_Time_increment_ratio=float(np.median(dd[valid]/dt[valid])),
        first_source_group_with_both_current_signs=float(number),
        example_integrated_discharge_Ah_if_Time_seconds=q,
        example_integrated_discharge_Ah_if_Time_minutes=q*60,
        Time_unit_candidate_minutes_not_certified_by_source_documentation=True,
        date_counter_groups_must_not_be_called_physical_cycles=True, model_results_used=False))
    verification = json.loads((PRIVATE/'HASHED_ORIGINAL_MEMBER_VERIFICATION.json').read_text(encoding='utf-8'))
    row = next(item for item in verification['rows'] if item['domain'] == 'Tongji')
    path = PRIVATE/'hashed_verification/Tongji'/Path(row['source_member']).name
    segments = []
    for chunk in pd.read_csv(path, chunksize=4096):
        segments.append(chunk.loc[chunk['cycle number'] == 1])
        if (chunk['cycle number'] > 1).any():
            break
    frame = pd.concat(segments)
    current = frame['<I>/mA'].to_numpy()
    write(PRIVATE/'TONGJI_FIRST_NATIVE_CYCLE_SUPPORT.json', dict(
        status='OBSERVED_FIRST_NATIVE_CYCLE_SUPPORT_ONLY', battery_id=row['battery_id'],
        rows=len(frame), native_cycle=1,
        voltage_min=float(frame['Ecell/V'].min()), voltage_max=float(frame['Ecell/V'].max()),
        positive_current_points=int((current > 1).sum()), negative_current_points=int((current < -1).sum()),
        near_zero_current_points=int((abs(current) <= 1).sum()), all69_battery_origins_certified=False))
    return dict(CALCE_duplicated_rows=len(a), Tongji_first_cycle_points=len(frame))


if __name__ == '__main__':
    catalogue()
