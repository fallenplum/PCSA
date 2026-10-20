"""Artificial minimal XLSX only; no real workbook or fitting accessed."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import adjudicate_farasis_structural_empty as m


def make_book(path,targets='',*,header=None,other='',shared=None):
    header=header or ''.join(f'<c r="{key}" t="inlineStr"><is><t>{value}</t></is></c>' for key,value in m.HEADERS.items())
    sheet=f'<worksheet xmlns="{m.MAIN}"><sheetData><row r="1">{header}</row>{other}<row r="15">{targets}</row></sheetData></worksheet>'
    with ZipFile(path,'w') as book:
        book.writestr('xl/workbook.xml',f'<workbook xmlns="{m.MAIN}" xmlns:r="{m.REL}"><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        book.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        book.writestr('xl/worksheets/sheet1.xml',sheet)
        if shared is not None:book.writestr('xl/sharedStrings.xml',f'<sst xmlns="{m.MAIN}">{shared}</sst>')
    return path


def test_absent_style_and_explicit_empty_are_strictly_empty(tmp_path):
    path=make_book(tmp_path/'artificial.xlsx','<c r="A15" s="3"/><c r="B15" t="inlineStr"><is><t></t></is></c>')
    result=m.read_selected_workbook(path,'Sheet1')
    assert result['status']=='STRUCTURAL_EMPTY_NON_OBSERVATION'
    assert result['target_evidence']['A15']['style_only']
    assert result['target_evidence']['A15']['value'] is None
    assert result['target_evidence']['B15']['value']==''
    assert not result['target_evidence']['C15']['present']


@pytest.mark.parametrize('content',[' ','0','nan','None','not-a-date','#VALUE!'])
def test_any_literal_nonempty_content_does_not_become_parsed_null(tmp_path,content):
    path=make_book(tmp_path/'artificial.xlsx',f'<c r="B15" t="inlineStr"><is><t xml:space="preserve">{content}</t></is></c>')
    result=m.read_selected_workbook(path,'Sheet1')
    assert result['status']=='NONEMPTY_STOP' and result['target_evidence']['B15']['value']==content


@pytest.mark.parametrize('formula',['<f/>','<f t="shared" si="0"/>','<f>""</f>'])
def test_formula_even_empty_cached_value_is_nonempty_stop(tmp_path,formula):
    path=make_book(tmp_path/'artificial.xlsx',f'<c r="C15" t="str">{formula}<v/></c>')
    result=m.read_selected_workbook(path,'Sheet1')
    assert result['status']=='NONEMPTY_STOP' and result['target_evidence']['C15']['formula']


def test_only_six_cells_and_only_selected_shared_strings_resolved(tmp_path):
    header='<c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c>'
    strings='<si><t>RPT Number</t></si><si><t>time_stamp</t></si><si><t>discharge_cap</t></si><si><t>UNREAD_OTHER_VALUE</t></si><si><t></t></si>'
    other='<row r="2"><c r="A2" t="s"><v>3</v></c><c r="D2"><f>UNREAD_OTHER_FORMULA</f><v>999</v></c></row>'
    path=make_book(tmp_path/'artificial.xlsx','<c r="A15" t="s"><v>4</v></c><c r="D15" t="s"><v>999999</v></c>',header=header,other=other,shared=strings)
    result=m.read_selected_workbook(path,'Sheet1')
    assert result['status']=='STRUCTURAL_EMPTY_NON_OBSERVATION'
    assert result['target_evidence']['A15']['value']==''
    assert result['ledger']['selected_shared_string_indices']==4
    assert result['ledger']['other_cell_values_collected']==0
    assert 'UNREAD_OTHER_' not in json.dumps(result)


def test_nonempty_shared_string_is_preserved_and_stops(tmp_path):
    path=make_book(tmp_path/'artificial.xlsx','<c r="A15" t="s"><v>0</v></c>',shared='<si><t> </t></si>')
    result=m.read_selected_workbook(path,'Sheet1')
    assert result['status']=='NONEMPTY_STOP' and result['target_evidence']['A15']['value']==' '


def test_style_only_shared_type_without_reference_has_no_content(tmp_path):
    path=make_book(tmp_path/'artificial.xlsx','<c r="A15" t="s" s="1"/>')
    result=m.read_selected_workbook(path,'Sheet1')
    assert result['status']=='STRUCTURAL_EMPTY_NON_OBSERVATION'
    assert result['target_evidence']['A15']['style_only'] and result['target_evidence']['A15']['value'] is None
    assert result['ledger']['selected_shared_string_indices']==0


def test_selected_duplicates_bad_header_and_unknown_type_fail_closed(tmp_path):
    for value,reason in [('<c r="A15"/><c r="A15"/>','DUPLICATE_SELECTED_CELL_ADDRESS'),('<c r="A15" t="unknown"/>','UNSUPPORTED_SELECTED_RAW_CELL_TYPE')]:
        with pytest.raises(m.AdjudicationBlocked,match=reason):
            m.read_selected_workbook(make_book(tmp_path/'artificial.xlsx',value),'Sheet1')
    bad='<c r="A1" t="inlineStr"><is><t>different</t></is></c>'
    with pytest.raises(m.AdjudicationBlocked,match='THREE_REGISTERED_HEADERS_NOT_EXACT'):
        m.read_selected_workbook(make_book(tmp_path/'artificial.xlsx',header=bad),'Sheet1')


def test_worksheet_and_auxiliary_budgets_do_not_expand(tmp_path,monkeypatch):
    path=make_book(tmp_path/'artificial.xlsx')
    monkeypatch.setattr(m,'MAX_WORKSHEET',1)
    with pytest.raises(m.AdjudicationBlocked,match='WORKSHEET_XML_BYTE_BUDGET'):m.read_selected_workbook(path,'Sheet1')
    monkeypatch.setattr(m,'MAX_WORKSHEET',16*1024*1024);monkeypatch.setattr(m,'MAX_AUXILIARY',1)
    with pytest.raises(m.AdjudicationBlocked,match='AUXILIARY_XML_BYTE_BUDGET'):m.read_selected_workbook(path,'Sheet1')


def test_row_coordinate_mismatch_is_not_absent_empty(tmp_path):
    path=make_book(tmp_path/'artificial.xlsx',other='<row r="14"><c r="A15"/></row>')
    with pytest.raises(m.AdjudicationBlocked,match='SELECTED_CELL_ROW_ADDRESS_MISMATCH'):m.read_selected_workbook(path,'Sheet1')


def test_existing_claim_never_rereads_a_workbook(tmp_path,monkeypatch):
    (tmp_path/'CLAIM.json').write_text('{}')
    monkeypatch.setattr(m,'read_selected_workbook',lambda *a:pytest.fail('no reread'))
    with pytest.raises(m.AdjudicationBlocked,match='ALREADY_ATTEMPTED_NO_RETRY'):m.run(private=tmp_path)


@pytest.mark.parametrize('last_member',['xl/_rels/workbook.xml.rels','xl/sharedStrings.xml'])
def test_cumulative_auxiliary_budget_rejects_before_member_open(tmp_path,monkeypatch,last_member):
    path=make_book(tmp_path/'artificial.xlsx','<c r="A15" t="s"><v>0</v></c>',shared='<si><t></t></si>')
    sequence=['xl/workbook.xml','xl/_rels/workbook.xml.rels','xl/sharedStrings.xml']
    with ZipFile(path) as book:
        budget=sum(book.getinfo(p).file_size for p in sequence[:sequence.index(last_member)+1])-1
    opened=[]
    class ObservedZip(ZipFile):
        def open(self,name,*args,**kwargs):opened.append(name);return super().open(name,*args,**kwargs)
    monkeypatch.setattr(m,'ZipFile',ObservedZip);monkeypatch.setattr(m,'MAX_AUXILIARY',budget)
    with pytest.raises(m.AdjudicationBlocked):m.read_selected_workbook(path,'Sheet1')
    assert last_member not in opened


def test_nonempty_cell_without_address_cannot_be_claimed_absent_empty(tmp_path):
    path=make_book(tmp_path/'artificial.xlsx','<c t="inlineStr"><is><t>nonempty_unlocated</t></is></c>')
    with pytest.raises(m.AdjudicationBlocked,match='UNKNOWN_OR_INCONSISTENT_CELL_REFERENCE_IN_SELECTED_ROW'):
        m.read_selected_workbook(path,'Sheet1')
