"""Protect coordinate audit from silently turning gaps into extra history."""
import numpy as np
import pytest
from scripts.prefix_cycle_audit.census import compare_prefix
from scripts.prefix_cycle_audit.matr_coordinates import expected_index
from scripts.prefix_cycle_audit.source_evidence import syntax_sha


def test_identity_is_only_a_supplied_coordinate_property():
    result=compare_prefix(np.arange(1,201),np.ones((100,2,150),bool),100)
    assert result['supplied_coordinate_identity']
    assert result['beyond_cutoff_records']==0
    assert result['candidate_slot_to_original_record']==list(range(100))


def test_gaps_preserved_and_no_future_backfill():
    result=compare_prefix(np.arange(2,202),np.ones((100,2,150),bool),100)
    assert result['beyond_cutoff_network_visible_records']==1
    assert result['missing_supplied_cycle_slots']==[1]
    assert result['candidate_slot_to_original_record']==[-1,*range(99)]


def test_masked_late_records_are_separate_from_network_visible_late_records():
    mask=np.ones((100,2,150),bool);mask[-1]=False
    result=compare_prefix(np.arange(2,202),mask,100)
    assert result['beyond_cutoff_records']==1
    assert result['beyond_cutoff_network_visible_records']==0


@pytest.mark.parametrize('bad',[[0,1],[1,1],[2,1],[1,2.5],[True,2],['unknown',2]])
def test_coordinates_fail_without_guessing_offsets_or_sorting(bad):
    with pytest.raises((AssertionError,ValueError)):
        compare_prefix(bad,np.ones((2,2,150),bool),2)


def test_matr_named_source_shifts_are_explicit_and_limited():
    assert expected_index('MATR_b1c0.pkl',10)==10
    assert expected_index('MATR_b1c0.pkl',11)==12
    assert expected_index('MATR_b1c18.pkl',39)==40
    assert expected_index('MATR_b2c12.pkl',100)==100
    assert expected_index('MATR_b2c44.pkl',100)==100
    assert expected_index('MATR_b3c0.pkl',100)==100


def test_converter_syntax_digest_ignores_comments_but_detects_renumbering():
    assert syntax_sha('x = a + 1\n')==syntax_sha('# whitespace\nx=a+1\n')
    assert syntax_sha('x=a+1\n')!=syntax_sha('x=a\n')
