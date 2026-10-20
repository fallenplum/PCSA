"""Artificial fixtures only: no existing Kim CSV/workbook or model fitting."""
import copy
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import kim_operation_source_data as data


PLAN = [0]*6 + [1]*6 + [2]*6 + [3]*6


def stamp(i):
    return f'{i//3600:02d}:{i//60%60:02d}:{i%60:02d}'


def test_total_time_one_ASCII_export_prefix_preserves_duration_semantics():
    assert data.time_seconds(' 03:04:05.25') == 11045.25
    assert data.time_seconds('03:04:05.25') == 11045.25


@pytest.mark.parametrize('token', ['\t03:04:05.25', '  03:04:05.25', '03:04:05.25 '])
def test_total_time_fix_does_not_add_unobserved_whitespace_aliases(token):
    with pytest.raises(data.DataContractError, match='UNSUPPORTED_TOTAL_TIME_FORMAT'):
        data.time_seconds(token)


def test_explicit_day_duration_has_exact_seconds_and_midnight_continuity():
    assert data.time_seconds('2d 03:04:05.25') == 2*86400+11045.25
    assert data.time_seconds('1d 00:00:00')-data.time_seconds('23:59:59.90') == pytest.approx(.1)
    assert data.time_seconds('0d 23:59:59.50') == 86399.5


@pytest.mark.parametrize('token', ['1d 24:00:00', '1D 00:00:00', '1 day 00:00:00',
                                  '2024-10-21 00:00:00', '1d 00:00:60', '1d 0:00:00'])
def test_day_grammar_rejects_dates_unknown_units_and_noncanonical_day_clocks(token):
    with pytest.raises(data.DataContractError, match='UNSUPPORTED_TOTAL_TIME_FORMAT'):
        data.time_seconds(token)


def row(cycle, *, kind='discharge', step=1, voltage='4', capacity='3', n=1):
    return {'DataSequence': str(n), 'StepNo': str(step), 'Type': kind,
            'TotTime(H:M:S)': stamp(n), 'TotCycle': str(cycle),
            'Voltage(V)': voltage, 'Dischar. Cap.(Ah)': capacity}


def fixture_rows():
    rows = [row(c, capacity=str(3.4-k*.05)) for k, c in enumerate(data.CAPACITY_CYCLES[:4])]
    for step in data.DI_STEPS:
        rows.extend([row(122, kind='rest', step=step, voltage=v) for v in ['4.1', '4.0', '3.99']])
    rows.extend([row(124, capacity='3.25'), row(124, capacity='3.2')])
    # This row is an endpoint witness. No voltage/capacity coercion is permitted.
    rows.append(row(125, kind='witness', step='BAD', voltage='POISON', capacity='POISON'))
    rows.extend(row(c, capacity=str(3.1-i*.01)) for i, c in enumerate(data.CAPACITY_CYCLES[5:]))
    rows.append(row(725, kind='witness'))
    for i, record in enumerate(rows, 1):
        record['DataSequence'] = str(i)
        record['TotTime(H:M:S)'] = stamp(i)
    return rows


def test_fixed_k4_last_discharge_di_second_endpoint_and_units():
    product = data.extract_case_rows(fixture_rows(), PLAN)
    x, y = product['inputs'], product['targets']
    assert x['capacity_history_Ah'] == pytest.approx([3.4, 3.35, 3.3, 3.25, 3.2])
    assert x['anchor_capacity_Ah'] == 3.2 and x['current_slot'] == 4
    assert x['diagnostic_mV'] == pytest.approx([-10]*10)
    assert x['diagnostic_mask'] == [True]*10
    assert x['past_plan'] == PLAN[:4] and x['future_plan'] == PLAN[4:]
    assert y['capacity_Ah'] == pytest.approx([3.1-i*.01 for i in range(20)])
    assert y['future_slots'] == list(range(5, 25)) and all(y['mask'])
    assert product['audit']['prefix']['witness']['sensor_values_used'] is False


def test_future_values_suffix_rows_and_witness_sensor_cannot_change_inputs():
    rows = fixture_rows()
    baseline = data.extract_case_rows(rows, PLAN)['inputs']
    changed = copy.deepcopy(rows)
    cutoff = next(i for i, r in enumerate(changed) if int(r['TotCycle']) > 124)
    for r in changed[cutoff:]:
        r['Dischar. Cap.(Ah)'] = '-999'
        r['Voltage(V)'] = 'nan'
        r['StepNo'] = 'not-a-number'
    changed.append(row(10, voltage='999', capacity='999', n=999))
    assert data.extract_case_rows(changed, PLAN)['inputs'] == baseline


def test_eof_before_witness_is_ineligible_even_when_Q4_exists():
    rows = fixture_rows()
    rows = rows[:next(i for i, r in enumerate(rows) if int(r['TotCycle']) > 124)]
    product = data.extract_case_rows(rows, PLAN)
    assert product['inputs']['anchor_capacity_Ah'] is None
    assert product['audit']['prefix']['status'] == 'INELIGIBLE_PREFIX'
    assert product['inputs']['diagnostic_mask'] == [False]*10


def test_invalid_final_current_capacity_does_not_fall_back_to_earlier_value():
    rows = fixture_rows()
    [r for r in rows if int(r['TotCycle']) == 124][-1]['Dischar. Cap.(Ah)'] = 'nan'
    result = data.extract_case_rows(rows, PLAN)
    assert result['inputs']['anchor_capacity_Ah'] is None
    assert result['audit']['prefix']['last_capacity_raw_tokens'][4] == 'nan'
    assert result['audit']['prefix']['status'] == 'INELIGIBLE_PREFIX'


def test_missing_past_and_di_preserve_masks_without_dropping_case():
    rows = [r for r in fixture_rows() if int(r['TotCycle']) != 34 and r['StepNo'] != '49']
    x = data.extract_case_rows(rows, PLAN)['inputs']
    assert x['capacity_history_Ah'][1] is None and x['capacity_history_mask'][1] is False
    assert x['diagnostic_mV'][0] is None and x['diagnostic_mask'][0] is False
    assert x['anchor_capacity_Ah'] == 3.2


def test_revisited_di_step_is_not_silently_concatenated():
    rows = fixture_rows()
    index = next(i for i, r in enumerate(rows) if int(r['TotCycle']) == 124)
    rows[index:index] = [row(122, kind='rest', step=49, voltage='4'), row(122, kind='rest', step=49, voltage='3')]
    for i, r in enumerate(rows, 1):
        r['DataSequence'], r['TotTime(H:M:S)'] = str(i), stamp(i)
    result = data.extract_case_rows(rows, PLAN)
    assert result['inputs']['diagnostic_mask'][0] is False
    assert result['audit']['prefix']['diagnostic_block_counts'][0] == 2


@pytest.mark.parametrize('mutation,error', [
    ({'DataSequence': '1'}, 'DATA_SEQUENCE'),
    ({'TotTime(H:M:S)': '00:00:00'}, 'TIME_BACKWARD'),
    ({'TotTime(H:M:S)': '1 day 00:00:01'}, 'UNSUPPORTED_TOTAL_TIME'),
    ({'TotCycle': '-1'}, 'INVALID_TOTAL_CYCLE'),
])
def test_prefix_bad_counter_clock_and_unknown_format_fail_closed(mutation, error):
    rows = fixture_rows()
    rows[1].update(mutation)
    with pytest.raises(data.DataContractError, match=error):
        data.extract_case_rows(rows, PLAN)


def test_nonfinite_or_nonpositive_future_values_are_explicit_masks_only():
    rows = fixture_rows()
    future = [r for r in rows if int(r['TotCycle']) in data.CAPACITY_CYCLES[5:]]
    for r, token in zip(future[:3], ['NaN', '-2', '']):
        r['Dischar. Cap.(Ah)'] = token
    p = data.extract_case_rows(rows, PLAN)
    assert p['targets']['mask'][:3] == [False]*3
    assert p['targets']['capacity_Ah'][:3] == [None]*3
    assert p['inputs']['anchor_capacity_Ah'] == 3.2
    json.dumps(p, allow_nan=False)


def plan_fixture():
    orders = [order for p in itertools.permutations('LMFH') for order in [''.join(p)]*3]
    mapping = dict(zip('LMFH', range(4)))
    matrix = [[mapping[c] for c in order for _ in range(6)] for order in orders]
    return orders, matrix


def test_plan_24_order_triplicates_six_intervals_and_mapping():
    orders, matrix = plan_fixture()
    result = data.validate_plan_matrix(matrix, orders)
    assert result['plans'] == matrix
    assert result['letter_to_index'] == dict(zip('LMFH', range(4)))
    changed = copy.deepcopy(matrix)
    changed[0][1] = 3
    with pytest.raises(data.DataContractError, match='RECIPE_OR_SORTING'):
        data.validate_plan_matrix(changed, orders)
    changed = copy.deepcopy(matrix)
    changed[0][0] = 4
    with pytest.raises(data.DataContractError, match='0_TO_3'):
        data.validate_plan_matrix(changed, orders)


def save_plan(path, matrix):
    from openpyxl import Workbook
    wb = Workbook()
    for row_values in matrix:
        wb.active.append(row_values)
    wb.save(path)


def test_plan_workbook_formula_dimension_hash_and_XML_budget(tmp_path, monkeypatch):
    _, matrix = plan_fixture()
    path = tmp_path/'plan.xlsx'
    save_plan(path, matrix)
    ledger = {}
    assert data.read_plan_workbook(path, data.sha256_file(path), ledger) == matrix
    assert ledger['cells_decoded'] == 72*24
    with pytest.raises(data.DataContractError, match='HASH_MISMATCH'):
        data.read_plan_workbook(path, '0'*64)
    save_plan(path, [['=0']])
    with pytest.raises(data.DataContractError, match='FORMULA'):
        data.read_plan_workbook(path, data.sha256_file(path))
    save_plan(path, [[0]*129])
    with pytest.raises(data.DataContractError, match='DIMENSION'):
        data.read_plan_workbook(path, data.sha256_file(path))
    monkeypatch.setattr(data, 'MAX_PLAN_XML_BYTES', 10)
    with pytest.raises(data.DataContractError, match='BYTE_BUDGET'):
        data.read_plan_workbook(path, data.sha256_file(path))


def zip_fixture(tmp_path, rows=None, final_newline=True):
    archive = tmp_path/'synthetic.zip'
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=data.REQUIRED_COLUMNS)
    writer.writeheader()
    writer.writerows(fixture_rows() if rows is None else rows)
    text = out.getvalue()
    if not final_newline:
        text = text.rstrip('\r\n')
    member = data.SOURCE_FOLDER + '01_LMFH #1.csv'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(member, text)
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo(member)
        case = {'member': member, 'crc32': f'{info.CRC:08x}', 'plan': PLAN,
                'uncompressed_bytes': info.file_size, 'compressed_bytes': info.compress_size,
                'header_offset': info.header_offset}
    return archive, case


def test_bounded_reader_exact_pure_equivalence_and_no_final_LF(tmp_path, monkeypatch):
    rows = fixture_rows()[:-1]  # Final target provided record at source EOF.
    archive, case = zip_fixture(tmp_path, rows, final_newline=False)
    identity = data.sha256_file(archive)
    monkeypatch.setattr(data, 'ARCHIVE_SHA256', identity)
    product = data.read_case(archive, case, expected_archive_sha256=identity)
    expected = data.extract_case_rows(rows, PLAN)
    assert product['inputs'] == expected['inputs'] and product['targets'] == expected['targets']
    assert product['audit']['read_ledger']['member_CRC_recomputed'] is True
    exact = data.read_case(archive, case, expected_archive_sha256=identity,
                           max_rows=len(rows), max_bytes=case['uncompressed_bytes'])
    assert exact['targets'] == expected['targets']
    assert exact['audit']['partial_reason'] is None


def test_bounded_reader_row_and_byte_caps_are_partial_without_retry(tmp_path, monkeypatch):
    archive, case = zip_fixture(tmp_path)
    identity = data.sha256_file(archive)
    monkeypatch.setattr(data, 'ARCHIVE_SHA256', identity)
    product = data.read_case(archive, case, max_rows=2, expected_archive_sha256=identity)
    assert product['audit']['status'] == 'PARTIAL_FIXED_BUDGET'
    assert product['audit']['read_ledger']['record_rows_returned'] == 2
    product = data.read_case(archive, case, max_bytes=300, expected_archive_sha256=identity)
    assert product['audit']['status'] == 'PARTIAL_FIXED_BUDGET'
    assert product['audit']['read_ledger']['returned_uncompressed_bytes'] <= 300


def test_reader_source_role_archive_and_member_hash_guards(tmp_path, monkeypatch):
    archive, case = zip_fixture(tmp_path)
    identity = data.sha256_file(archive)
    bad = dict(case, member='Highly dynamic operation dataset/Raw data/forbidden.csv')
    with pytest.raises(data.DataContractError, match='NON_SOURCE'):
        data.read_case(archive, bad)
    with pytest.raises(data.DataContractError, match='ARCHIVE_OPAQUE_HASH'):
        data.read_case(archive, case)
    monkeypatch.setattr(data, 'ARCHIVE_SHA256', identity)
    with pytest.raises(data.DataContractError, match='CENTRAL_IDENTITY'):
        data.read_case(archive, dict(case, crc32='00000000'), expected_archive_sha256=identity)


def test_prepare_scope_precedes_plan_payload_and_never_opens_source_CSV(tmp_path, monkeypatch):
    orders, matrix = plan_fixture()
    archive = tmp_path/'raw.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for group in range(24):
            for rep in range(1, 4):
                z.writestr(data.SOURCE_FOLDER+f'{group+1:02d}_{orders[group*3]} #{rep}.csv', 'NEVER OPEN\n')
    identity = data.sha256_file(archive)
    monkeypatch.setattr(data, 'ARCHIVE_SHA256', identity)
    code = tmp_path/'code'
    code.mkdir()
    workbook = code/'registered.xlsx'
    save_plan(workbook, matrix)
    (code/'MANIFEST.json').write_text(json.dumps([{'archive_member': 'root'+data.PLAN_SUFFIX,
        'local_file': workbook.name, 'sha256': data.sha256_file(workbook)}]), encoding='utf-8')
    receipt = tmp_path/'archive_identity.json'
    receipt.write_text(json.dumps({'sha256': identity, 'bytes': archive.stat().st_size,
                                  'mtime_ns': archive.stat().st_mtime_ns}), encoding='utf-8')
    root = tmp_path/'private'
    original = data.read_plan_workbook
    def guarded(*args, **kwargs):
        assert (root/'PLAN_SCOPE.json').is_file() and (root/'PLAN_CLAIM.json').is_file()
        return original(*args, **kwargs)
    monkeypatch.setattr(data, 'read_plan_workbook', guarded)
    result = data.prepare_metadata(root, archive, code, receipt)
    assert result['status'] == 'PASS_PLAN_METADATA_ONLY' and result['raw_csv_rows_decoded'] == 0
    private = json.loads((root/'PRIVATE_METADATA.json').read_text(encoding='utf-8'))
    assert len(private['cases']) == 72 and private['cases'][0]['plan'] == matrix[0]
    with pytest.raises(FileExistsError):
        data.prepare_metadata(root, archive, code, receipt)
