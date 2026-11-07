"""Bounded original-file probes for ISU-ILCC and source evidence for MICH.

This recovery utility is isolated from model training and scoring. It retains
original coordinate metadata and early waveforms in the private cache only.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import pickle
import struct
import zlib

import numpy as np
import orjson
import requests


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.cache/physical_cycle100_pm16_sr111_v1/recovery/isu_mich'
PUBLIC = ROOT / 'results/physical_cycle100_pm16_sr111_v1'
SOURCE_URLS = {
    'cycling': 'https://ndownloader.figshare.com/files/43777470',
    'rpt': 'https://ndownloader.figshare.com/files/43756491',
}
TRANSFER_LIMIT = 64 * 1024 * 1024


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(path)


def download_member(kind, member, directory, usage):
    """Authenticate one ZIP member against its directory and exact byte range."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / 'compressed.bin'
    receipt_path = directory / 'download.json'
    if destination.exists() and receipt_path.exists():
        receipt = read_json(receipt_path)
        assert receipt['member'] == member
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == receipt['payload_sha256']
        return destination
    official_url = SOURCE_URLS[kind]
    directories = read_json(PRIVATE / 'zip_directory_receipts_stable_url.json')
    expected = next(row['receipt'] for row in directories if row['label'] == kind)
    expected_etag = expected['source_etag']
    expected_size = expected['full_file_bytes']

    def get_range(url, start, end):
        count = end - start + 1
        assert usage['new_bytes'] + count <= TRANSFER_LIMIT
        response = requests.get(url, headers={
            'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
            stream=True, timeout=(15, 90))
        assert response.status_code == 206, 'EXACT_RANGE_REQUIRED'
        assert response.headers.get('Content-Range') == f'bytes {start}-{end}/{expected_size}'
        assert response.headers.get('ETag') == expected_etag, 'SOURCE_ETAG_CHANGED'
        return response, count

    offset = member['header_offset']
    response, count = get_range(official_url, offset, offset + 29)
    with response:
        header = response.raw.read(count + 1)
        stable_url = response.url
    assert len(header) == count
    usage['new_bytes'] += count
    fields = struct.unpack('<IHHHHHIIIHH', header)
    assert fields[0] == 0x04034B50 and fields[3] == member['compression'] == 8
    filename_bytes, extra_bytes = fields[-2:]
    data_start = offset + 30 + filename_bytes + extra_bytes
    data_end = data_start + member['compressed_bytes'] - 1
    response, count = get_range(stable_url, data_start, data_end)
    temporary = destination.with_suffix('.tmp')
    digest = hashlib.sha256()
    received = 0
    with response, temporary.open('wb') as stream:
        while received < count:
            block = response.raw.read(min(1024 * 1024, count - received))
            assert block, 'TRUNCATED_MEMBER'
            stream.write(block)
            digest.update(block)
            received += len(block)
        assert not response.raw.read(1), 'OVERSIZED_MEMBER_RANGE'
    usage['new_bytes'] += received
    assert received == count
    temporary.replace(destination)
    write_json(receipt_path, dict(
        member=member, official_url=official_url, original_zip_etag=expected_etag,
        original_zip_bytes=expected_size, payload_range=[data_start, data_end],
        payload_sha256=digest.hexdigest(), new_payload_bytes=received,
        whole_original_zip_md5_verified=False))
    write_json(PRIVATE / 'member_probe_transfer.json', usage)
    return destination


def decode_member(path, member):
    payload = path.read_bytes()
    decoded = zlib.decompress(payload, -15)
    assert len(decoded) == member['bytes']
    assert zlib.crc32(decoded) & 0xFFFFFFFF == member['crc'], 'ZIP_MEMBER_CRC_MISMATCH'
    data = orjson.loads(decoded)
    assert isinstance(data, str), 'ORIGINAL_DOUBLE_ENCODED_JSON_EXPECTED'
    data = orjson.loads(data)
    assert isinstance(data, dict)
    return data


def timestamps(values):
    return np.asarray(values, dtype='datetime64[ns]')


def inspect_original(cell, cycling, rpt, destination):
    """Recover original cycling positions and the historical deletion mapping."""
    starts = [record[0] for record in cycling['QV_discharge']['t']]
    stops = [record[-1] for record in cycling['QV_discharge']['t']]
    assert len(starts) >= 100
    discharge_starts = timestamps(starts)
    discharge_stops = timestamps(stops)
    assert np.all(np.diff(discharge_starts) > np.timedelta64(0, 'ns'))
    rpt_starts_raw = rpt['start_stop_time']['start']
    rpt_valid = np.asarray([value != '[]' for value in rpt_starts_raw], dtype=bool)
    rpt_starts = np.full(len(rpt_starts_raw), np.datetime64('NaT', 'ns'))
    rpt_starts[rpt_valid] = timestamps([value for value in rpt_starts_raw if value != '[]'])
    excluded = []
    rpt_position = 0
    for index, start in enumerate(discharge_starts):
        if rpt_position >= len(rpt_starts):
            raise RuntimeError('HISTORICAL_RPT_INDEX_WOULD_EXCEED_SOURCE')
        if not rpt_valid[rpt_position]:
            continue
        if rpt_starts[rpt_position] < start:
            excluded.append(index + 1)
            rpt_position += 1
    keep = np.setdiff1d(np.arange(1, len(starts) + 1), excluded)
    prior_crosswalk = read_json(ROOT.parent / '_prefix_cycle_coordinate_audit_worktree' /
        '.cache/prefix_cycle_coordinate_audit_v1/CELL_COORDINATE_CROSSWALK.json')
    source_row = next(row for row in prior_crosswalk['rows']
                      if row['battery_id'] == f'ISU-ILCC_{cell}.pkl')
    product_path = Path(source_row['raw_path'])
    product_bytes = product_path.read_bytes()
    assert hashlib.sha256(product_bytes).hexdigest() == source_row['raw_expected_sha256']
    product = pickle.loads(product_bytes)
    matches = []
    ordered_matches = []
    time_pair_matches = []
    for ordinal, original_cycle in enumerate(keep[:100]):
        current = product['cycle_data'][ordinal]
        index = int(original_cycle) - 1
        expected_columns = []
        actual_columns = []
        for source_key, product_key in [('I', 'current_in_A'), ('V', 'voltage_in_V')]:
            expected = np.concatenate([cycling['QV_charge'][source_key][index],
                                       cycling['QV_discharge'][source_key][index]])
            expected_columns.append(expected)
            actual_columns.append(np.asarray(current[product_key]))
        expected_pairs = np.stack(expected_columns, axis=1)
        actual_pairs = np.stack(actual_columns, axis=1)
        assert expected_pairs.shape == actual_pairs.shape
        expected_order = np.lexsort(expected_pairs.T)
        actual_order = np.lexsort(actual_pairs.T)
        valid = np.allclose(expected_pairs[expected_order], actual_pairs[actual_order],
                            rtol=0, atol=1e-12)
        matches.append(bool(valid))
        ordered_matches.append(bool(np.allclose(expected_pairs, actual_pairs, rtol=0, atol=1e-12)))
        expected_time = timestamps(cycling['QV_charge']['t'][index] +
                                   cycling['QV_discharge']['t'][index]).astype(np.int64)
        expected_time = (expected_time - expected_time.min()) / 1e9
        actual_time = np.asarray(current['time_in_s'], np.float64)
        actual_time = actual_time - actual_time.min()
        assert np.allclose(np.sort(expected_time), np.sort(actual_time), rtol=0, atol=1e-6)
        expected_triplets = np.column_stack((expected_pairs, expected_time))
        actual_triplets = np.column_stack((actual_pairs, actual_time))
        expected_triplet_order = np.lexsort(expected_triplets.T)
        actual_triplet_order = np.lexsort(actual_triplets.T)
        time_pair_matches.append(bool(np.allclose(
            expected_triplets[expected_triplet_order], actual_triplets[actual_triplet_order],
            rtol=0, atol=1e-6)))
    assert all(matches), 'ORIGINAL_TO_PRODUCT_WAVEFORM_MAPPING_FAILED'
    assert all(time_pair_matches), 'TIMESTAMP_PAIRED_WAVEFORM_MAPPING_FAILED'
    del product, product_bytes
    cutoff_time = discharge_stops[99]
    early_rpts = np.flatnonzero(rpt_valid & (rpt_starts <= cutoff_time))
    early_shapes = {}
    for key in ('QV_charge_C_5', 'QV_discharge_C_5', 'QV_charge_C_2', 'QV_discharge_C_2'):
        early_shapes[key] = [len(rpt[key]['t'][int(index)]) for index in early_rpts]
    offsets = [0]
    channels = {'V': [], 'I': [], 'Q': [], 'time_ns': []}
    for index in range(100):
        for phase in ('QV_charge', 'QV_discharge'):
            data = cycling[phase]
            length = len(data['V'][index])
            assert length == len(data['I'][index]) == len(data['Q'][index]) == len(data['t'][index])
            for key in ('V', 'I', 'Q'):
                channels[key].append(np.asarray(data[key][index], np.float64))
            channels['time_ns'].append(timestamps(data['t'][index]).astype(np.int64))
            offsets.append(offsets[-1] + length)
    np.savez_compressed(destination / 'early_original_waveforms.npz',
        original_regular_cycle=np.arange(1, 101), offsets=np.asarray(offsets, np.int64),
        **{key: np.concatenate(values) for key, values in channels.items()})
    result = dict(
        source_cell=cell, source_cycling_fields=sorted(cycling), source_rpt_fields=sorted(rpt),
        original_regular_cycles=len(starts), regular_cycle_array_origin='README_cycle1_index0',
        original_discharge_start=starts, original_discharge_stop=stops,
        rpt_start_raw=rpt_starts_raw, rpt_stop_raw=rpt['start_stop_time']['stop'],
        historical_excluded_original_cycling_positions=excluded,
        historical_retained_original_cycling_positions=keep.tolist(),
        actual_provided_prefix_waveforms_compared=100,
        actual_provided_prefix_VI_point_multiset_matches=sum(matches),
        actual_provided_prefix_VI_ordered_matches=sum(ordered_matches),
        actual_provided_prefix_VI_relative_time_point_tuple_matches=sum(time_pair_matches),
        timestamp_comparison_absolute_tolerance_seconds=1e-6,
        waveform_comparison_absolute_tolerance=1e-12,
        point_order_differences_require_stable_original_time_sort_in_rebuild=True,
        provided_cycle100_matches_original_regular_array_position=int(keep[99]),
        rpt_positions_before_regular_cycle100=early_rpts.tolist(),
        early_rpt_curve_point_counts=early_shapes,
        regular_cycle100_cutoff=str(cutoff_time),
        merged_all_charge_discharge_cycle_axis_certified=False,
        full_formation_history_not_released_in_these_jsons=True,
        source_waveforms_saved_only_for_first100_regular_arrays=True)
    write_json(destination / 'coordinate_probe.json', result)
    return result


def run_probes():
    cycling = read_json(PRIVATE / 'cycling_cohort_members.json')
    rpt = {Path(row['filename']).stem: row for row in read_json(PRIVATE / 'rpt_cohort_members.json')}
    ordered = sorted(cycling, key=lambda row: hashlib.sha256(
        ('physical_cycle100_isu_origin_probe_v1/' + Path(row['filename']).stem).encode()).hexdigest())
    chosen = ordered[:2]
    assert sum(row['compressed_bytes'] + rpt[Path(row['filename']).stem]['compressed_bytes']
               for row in chosen) + 120 <= TRANSFER_LIMIT
    usage_path = PRIVATE / 'member_probe_transfer.json'
    usage = read_json(usage_path) if usage_path.exists() else dict(
        limit_bytes=TRANSFER_LIMIT, new_bytes=0,
        selection='first_two_fixed_hash_order_no_outcomes_or_labels')
    assert usage['limit_bytes'] == TRANSFER_LIMIT
    assert usage['new_bytes'] <= TRANSFER_LIMIT
    write_json(PRIVATE / 'probe_selection.json', dict(
        selection=usage['selection'], cells=[Path(row['filename']).stem for row in chosen]))
    outputs = []
    for row in chosen:
        cell = Path(row['filename']).stem
        directory = PRIVATE / 'member_probes' / cell
        cycling_path = download_member('cycling', row, directory / 'cycling', usage)
        rpt_member = rpt[cell]
        rpt_path = download_member('rpt', rpt_member, directory / 'rpt', usage)
        cycling_data = decode_member(cycling_path, row)
        rpt_data = decode_member(rpt_path, rpt_member)
        outputs.append(inspect_original(cell, cycling_data, rpt_data, directory))
        del cycling_data, rpt_data
        gc.collect()
        print('ISU_ORIGINAL_MEMBER_PROBE_COMPLETE', len(outputs), flush=True)
    write_json(PRIVATE / 'member_probe_transfer.json', usage)
    return outputs


if __name__ == '__main__':
    run_probes()
