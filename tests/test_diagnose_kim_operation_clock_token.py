import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import diagnose_kim_operation_clock_token as diagnostic


def test_only_selected_token_decoded_even_when_other_fields_not_UTF8():
    header = b'Other,TotTime(H:M:S),Sensor\n'
    old = b'\xff,DO_NOT_PARSE,\xfe\n'
    last = b'\xff,"SYNTHETIC CLOCK",\xfe\n'
    suffix = b'UNAUTHORIZED NEXT RECORD\n'
    stream = io.BytesIO(header+old+last+suffix)
    evidence = diagnostic.traverse_seen_prefix(stream, target_record=2,
        max_returned_bytes=len(header+old+last))
    assert evidence['token'] == 'SYNTHETIC CLOCK'
    assert stream.tell() == len(header+old+last)
    assert evidence['ledger']['record_fields_decoded'] == ['TotTime(H:M:S)']
    assert evidence['ledger']['sensor_or_target_fields_decoded'] == 0


def test_byte_cap_failure_keeps_partial_ledger_and_never_reads_suffix():
    ledger = {}
    stream = io.BytesIO(b'TotTime(H:M:S)\nfirst\nsecond\nUNREAD\n')
    with pytest.raises(diagnostic.DiagnosticBlocked, match='OUTSIDE_SCOPE|BYTE_BUDGET'):
        diagnostic.traverse_seen_prefix(stream, target_record=2, max_returned_bytes=23, ledger=ledger)
    assert ledger['returned_uncompressed_bytes'] <= 23
    assert stream.tell() <= 23


def test_header_ambiguity_and_missing_selected_field_fail_closed():
    with pytest.raises(diagnostic.DiagnosticBlocked, match='HEADER_NOT_UNIQUE'):
        diagnostic.traverse_seen_prefix(io.BytesIO(b'TotTime(H:M:S),TotTime(H:M:S)\n1,2\n'), target_record=1)
    with pytest.raises(diagnostic.DiagnosticBlocked, match='FIELD_NOT_UNAMBIGUOUS'):
        diagnostic.traverse_seen_prefix(io.BytesIO(b'Other,TotTime(H:M:S)\nonlyone\n'), target_record=1)


def test_quoted_commas_before_token_do_not_shift_field_selection():
    raw, parsed = diagnostic.selected_csv_token(b'"opaque,other","clock value",NEVER_DECODE\n', 1)
    assert raw == b'"clock value"' and parsed == 'clock value'
