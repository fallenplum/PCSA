"""Artificial XLSX only, no original workbook/targets read or fitting."""
import json
import io
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import adjudicate_farasis_structural_empty_v2 as m

NAMES=dict(identifier='RPT Number',timestamp='time_stamp',capacity='discharge_cap')


def inline(address,value):return f'<c r="{address}" t="inlineStr"><is><t xml:space="preserve">{value}</t></is></c>'


def book(path,*,headers=None,target='',other='',shared=None,relation='worksheets/sheet1.xml'):
    headers=headers if headers is not None else inline('B1','RPT Number')+inline('D1','time_stamp')+inline('F1','discharge_cap')
    worksheet=f'<worksheet xmlns="{m.MAIN}"><sheetData><row r="1">{headers}</row>{other}<row r="15">{target}</row></sheetData></worksheet>'
    with ZipFile(path,'w') as archive:
        archive.writestr('xl/workbook.xml',f'<workbook xmlns="{m.MAIN}" xmlns:r="{m.REL}"><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        archive.writestr('xl/_rels/workbook.xml.rels',f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="{relation}"/></Relationships>')
        archive.writestr('xl/worksheets/sheet1.xml',worksheet)
        if shared is not None:archive.writestr('xl/sharedStrings.xml',f'<sst xmlns="{m.MAIN}">{shared}</sst>')
    return path


def read(path,ledger=None):return m.read_workbook(path,'Sheet1',NAMES,ledger=ledger)


def test_leading_absence_and_column_gaps_dynamically_locate_three_fields(tmp_path):
    result=read(book(tmp_path/'artificial.xlsx',target='<c r="B15" s="3"/>'+inline('D15','')))
    assert result['status']=='STRUCTURAL_EMPTY_NON_OBSERVATION'
    assert result['header_columns']==dict(identifier='B',timestamp='D',capacity='F')
    assert result['target_evidence']['identifier']['style_only']
    assert not result['target_evidence']['capacity']['present']
    assert result['ledger']['header_metadata_cells_decoded']==3
    assert result['ledger']['resolved_target_cells']==3 and result['ledger']['workbooks_opened']==1


@pytest.mark.parametrize('relation',['worksheets/sheet1.xml','/xl/worksheets/sheet1.xml','worksheets\\sheet1.xml'])
def test_registered_relative_absolute_and_backslash_relationship_forms(tmp_path,relation):
    assert read(book(tmp_path/'artificial.xlsx',relation=relation))['status']=='STRUCTURAL_EMPTY_NON_OBSERVATION'


@pytest.mark.parametrize('content',[' ','nan','not-a-date','0'])
def test_original_nonempty_is_never_parsed_into_empty(tmp_path,content):
    result=read(book(tmp_path/'artificial.xlsx',target=inline('D15',content)))
    assert result['status']=='NONEMPTY_STOP' and result['target_evidence']['timestamp']['value']==content


def test_any_formula_in_target_stops_even_empty_cached_result(tmp_path):
    result=read(book(tmp_path/'artificial.xlsx',target='<c r="F15" t="str"><f t="shared" si="0"/><v/></c>'))
    assert result['status']=='NONEMPTY_STOP' and result['target_evidence']['capacity']['formula']


def test_unique_header_required_without_stripping_and_header65_not_truncated(tmp_path):
    standard=inline('B1','RPT Number')+inline('D1','time_stamp')+inline('F1','discharge_cap')
    with pytest.raises(m.AdjudicationBlocked,match='REGISTERED_HEADER_NOT_UNIQUE'):
        read(book(tmp_path/'artificial.xlsx',headers=standard+inline('H1','time_stamp')))
    with pytest.raises(m.AdjudicationBlocked,match='REGISTERED_HEADER_NOT_UNIQUE'):
        read(book(tmp_path/'artificial.xlsx',headers=standard.replace('>time_stamp<','> time_stamp<')))
    def column(i):
        text=''
        while i:i,r=divmod(i-1,26);text=chr(65+r)+text
        return text
    many=''.join(inline(column(i)+'1','metadata'+str(i)) for i in range(1,66))
    ledger=m.new_ledger()
    with pytest.raises(m.AdjudicationBlocked,match='HEADER_METADATA_LIMIT_EXCEEDED'):
        read(book(tmp_path/'artificial.xlsx',headers=many),ledger)
    assert ledger['header_metadata_cells_collected']==64 and ledger['resolved_target_cells']==0


def test_target_unknown_coordinate_and_duplicate_fail_closed(tmp_path):
    for target,code in [('<c t="str"><v>nonempty</v></c>','UNKNOWN_OR_INCONSISTENT_SELECTED_CELL_REFERENCE'),
                        ('<c r="B15"/><c r="B15"/>','DUPLICATE_SELECTED_CELL')]:
        with pytest.raises(m.AdjudicationBlocked,match=code):read(book(tmp_path/'artificial.xlsx',target=target))


def test_only_headers_and_selected_target_shared_strings_resolved(tmp_path):
    headers='<c r="B1" t="s"><v>0</v></c><c r="D1" t="s"><v>1</v></c><c r="F1" t="s"><v>2</v></c>'
    shared='<si><t>RPT Number</t></si><si><t>time_stamp</t></si><si><t>discharge_cap</t></si><si><t>UNREAD_OTHER</t></si><si><t></t></si>'
    path=book(tmp_path/'artificial.xlsx',headers=headers,target='<c r="B15" t="s"><v>4</v></c><c r="G15" t="s"><v>3</v></c>',
              other='<row r="2"><c r="D2" t="s"><v>999999</v></c></row>',shared=shared)
    result=read(path)
    assert result['status']=='STRUCTURAL_EMPTY_NON_OBSERVATION' and 'UNREAD_OTHER' not in json.dumps(result)
    assert result['ledger']['other_cell_values_collected']==0
    assert len([p for p in result['ledger']['XML_passes'] if p['category']=='auxiliary_XML_bytes'])==4


def test_double_worksheet_passes_share_hard_limit_and_partial_ledger(tmp_path,monkeypatch):
    path=book(tmp_path/'artificial.xlsx')
    with ZipFile(path) as archive:size=archive.getinfo('xl/worksheets/sheet1.xml').file_size
    monkeypatch.setattr(m,'MAX_WORKSHEET',2*size-1)
    ledger=m.new_ledger()
    with pytest.raises(m.AdjudicationBlocked,match='XML_MEMBER_EXCEEDS_CUMULATIVE_BUDGET'):read(path,ledger)
    assert ledger['header_metadata_cells_decoded']==3 and ledger['resolved_target_cells']==0
    assert ledger['worksheet_XML_bytes']==size and ledger['worksheet_XML_bytes']<=m.MAX_WORKSHEET


def test_auxiliary_repeated_sst_reads_share_hard_limit(tmp_path,monkeypatch):
    headers='<c r="B1" t="s"><v>0</v></c><c r="D1" t="s"><v>1</v></c><c r="F1" t="s"><v>2</v></c>'
    path=book(tmp_path/'artificial.xlsx',headers=headers,target='<c r="B15" t="s"><v>3</v></c>',
        shared='<si><t>RPT Number</t></si><si><t>time_stamp</t></si><si><t>discharge_cap</t></si><si><t></t></si>')
    with ZipFile(path) as archive:
        maximum=archive.getinfo('xl/workbook.xml').file_size+archive.getinfo('xl/_rels/workbook.xml.rels').file_size+2*archive.getinfo('xl/sharedStrings.xml').file_size-1
    monkeypatch.setattr(m,'MAX_AUXILIARY',maximum);ledger=m.new_ledger()
    with pytest.raises(m.AdjudicationBlocked,match='XML_MEMBER_EXCEEDS_CUMULATIVE_BUDGET'):read(path,ledger)
    assert ledger['header_metadata_cells_decoded']==3 and ledger['target_raw_cells_collected']==1
    assert ledger['auxiliary_XML_bytes']<=maximum


def test_run_failure_keeps_error_string_partial_ledger_and_no_retry(tmp_path,monkeypatch):
    private=tmp_path/'private';public=tmp_path/'public';private.mkdir();public.mkdir()
    path=book(tmp_path/'artificial.xlsx');file=dict(path=path.name,sha256=m.sha(path),bytes=path.stat().st_size,schema=dict(first_sheet_name='Sheet1'))
    source=dict(file=file,registered_headers=NAMES,old_STOP_certificate_sha='a'*64,first_attempt_failure_public_sha='b'*64)
    identity=dict(synthetic=True);monkeypatch.setattr(m,'identity',lambda:identity);monkeypatch.setattr(m,'source_binding',lambda *a:source)
    m.write_json(private/'LOCK.json',dict(identity=identity,source=source));m.write_json(public/'EXECUTION_LOCK.json',dict(identity=identity,private_lock_sha=m.sha(private/'LOCK.json')))
    def fail(*args,ledger,**kwargs):ledger['header_metadata_cells_decoded']=2;raise m.AdjudicationBlocked('ARTIFICIAL_PARTIAL_FAILURE')
    monkeypatch.setattr(m,'read_workbook',fail)
    with pytest.raises(m.AdjudicationBlocked,match='ARTIFICIAL_PARTIAL_FAILURE'):m.run(data_root=tmp_path,private=private,public=public)
    failure=m.read_json(private/'FAILURE.json');assert failure['error_message']=='ARTIFICIAL_PARTIAL_FAILURE'
    assert m.read_json(private/'READ_LEDGER.json')['header_metadata_cells_decoded']==2
    assert m.read_json(public/'ENGINEERING_FAILURE.json')['error_code']=='ARTIFICIAL_PARTIAL_FAILURE'
    assert not (public/'ADJUDICATION.json').exists()
    with pytest.raises(m.AdjudicationBlocked,match='V2_ALREADY_ATTEMPTED_NO_RETRY'):m.run(private=private,public=public)


def test_read_zero_is_type_probe_not_eof_and_never_counts_bytes():
    ledger=m.new_ledger();entry=dict(bytes_read=0)
    stream=m.BoundedXML(io.BytesIO(b'ab'),2,ledger,'worksheet_XML_bytes',2,entry)
    assert stream.read(0)==b'' and ledger['worksheet_XML_bytes']==0
    assert stream.read(1)==b'a'
    assert stream.read(0)==b'' and ledger['worksheet_XML_bytes']==1
    assert stream.read(1)==b'b' and stream.read(0)==b'' and stream.read()==b''
    assert ledger['worksheet_XML_bytes']==2 and entry['bytes_read']==2


def test_header_limit_counts_cells_not_column_positions(tmp_path):
    headers=inline('B1','RPT Number')+inline('D1','time_stamp')+inline('ZZ1','discharge_cap')
    result=read(book(tmp_path/'artificial.xlsx',headers=headers))
    assert result['status']=='STRUCTURAL_EMPTY_NON_OBSERVATION'
    assert result['header_columns']['capacity']=='ZZ' and result['ledger']['header_metadata_cells_decoded']==3
