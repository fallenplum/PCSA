"""One locked XLSX, six specified cells, zero numeric/date conversions or fits."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
import xml.sax
from pathlib import Path
from xml.sax.handler import ContentHandler,feature_external_ges,feature_external_pes
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
PREFIX_PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/provided_capacity_prefixes'
PREFIX_PUBLIC=ROOT/'report/autonomous_research_20261020/farasis_contract'
PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/structural_empty_adjudication'
PUBLIC=PREFIX_PUBLIC/'structural_empty_adjudication'
DATA=ROOT.parent.parent/'BatteryLife/dataset/DATA'
PROTOCOL=PUBLIC/'PROTOCOL.md'
TESTS=ROOT/'tests/test_farasis_structural_empty_adjudication.py'
ACCEPTANCE=PUBLIC/'ACCEPTANCE.json'
MAIN='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
HEADERS={'A1':'RPT Number','B1':'time_stamp','C1':'discharge_cap'}
TARGETS=('A15','B15','C15')
MAX_WORKSHEET=16*1024*1024
MAX_AUXILIARY=1024*1024


class AdjudicationBlocked(RuntimeError):pass


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def identity():return dict(script_sha=sha(__file__),protocol_sha=sha(PROTOCOL),tests_sha=sha(TESTS),acceptance_sha=sha(ACCEPTANCE))


def source_binding(prefix_private,prefix_public):
    prefix_private,prefix_public=Path(prefix_private),Path(prefix_public)
    lock=read_json(prefix_private/'LOCK.json');pub=read_json(prefix_public/'PROVIDED_CAPACITY_PREFIX_LOCK.json')
    if pub['private_lock_sha256']!=sha(prefix_private/'LOCK.json'):raise AdjudicationBlocked('SOURCE_LOCK_CHANGED')
    units=[u for u in lock['units'] if u['unit']=='F07']
    if len(units)!=1:raise AdjudicationBlocked('FIXED_F07_NOT_UNIQUE')
    record=units[0]['record']
    if record['mapping']['audit_role']!='source' or len(record['rpt'])!=1:raise AdjudicationBlocked('SOURCE_SINGLE_RPT_REQUIRED')
    file=record['rpt'][0];contract=file['header_contract']
    expected=['RPT Number','time_stamp','discharge_cap']
    if file['schema']['headers'][:3]!=expected or [contract[k] for k in ('identifier_header_original','timestamp_header_original','capacity_header_original')]!=expected:
        raise AdjudicationBlocked('REGISTERED_THREE_HEADERS_CHANGED')
    old=prefix_public/'PRODUCT_CONTRACT_QUALIFICATION.json'
    if read_json(old).get('status')!='STOP':raise AdjudicationBlocked('OLD_STOP_MUST_REMAIN')
    return dict(source_private_lock_sha=sha(prefix_private/'LOCK.json'),source_public_lock_sha=sha(prefix_public/'PROVIDED_CAPACITY_PREFIX_LOCK.json'),
        old_STOP_certificate_sha=sha(old),unit='F07',worksheet_row=15,old_target_index=13,file=file)


def prepare(*,prefix_private=PREFIX_PRIVATE,prefix_public=PREFIX_PUBLIC,private=PRIVATE,public=PUBLIC):
    private,public=Path(private),Path(public)
    if (private/'LOCK.json').exists():raise AdjudicationBlocked('ADJUDICATION_LOCK_ALREADY_EXISTS')
    accepted=read_json(ACCEPTANCE)
    expected={str(Path(p).relative_to(ROOT)).replace('\\','/'):sha(p) for p in (Path(__file__),TESTS,PROTOCOL)}
    if accepted.get('acceptance_pass') is not True or accepted.get('source_sha256')!=expected:raise AdjudicationBlocked('ARTIFICIAL_ACCEPTANCE_NOT_CURRENT')
    lock=dict(identity=identity(),source=source_binding(prefix_private,prefix_public),headers=HEADERS,target_cells=list(TARGETS),
              max_worksheet_XML_bytes=MAX_WORKSHEET,max_auxiliary_XML_bytes=MAX_AUXILIARY,XLSX_files_opened=0,fits=0)
    write_json(private/'LOCK.json',lock)
    result=dict(identity=lock['identity'],private_lock_sha=sha(private/'LOCK.json'),source_private_lock_sha=lock['source']['source_private_lock_sha'],
        old_STOP_certificate_sha=lock['source']['old_STOP_certificate_sha'],workbook_sha=lock['source']['file']['sha256'],
        unit='F07',worksheet_row=15,headers=HEADERS,target_cells=list(TARGETS),XLSX_files_opened=0,fits=0)
    write_json(public/'EXECUTION_LOCK.json',result);return result


class MeasuredXML:
    def __init__(self,stream,ledger,category,limit):self.stream,self.ledger,self.category,self.limit=stream,ledger,category,limit
    def read(self,size=-1):
        remaining=self.limit-self.ledger[self.category]
        if remaining<0:raise AdjudicationBlocked('XML_BYTE_BUDGET_EXCEEDED')
        value=self.stream.read(remaining+1 if size<0 else min(size,remaining+1))
        self.ledger[self.category]+=len(value)
        if self.ledger[self.category]>self.limit:raise AdjudicationBlocked('XML_BYTE_BUDGET_EXCEEDED')
        return value
    def close(self):pass


def parser(handler):
    result=xml.sax.make_parser()
    for flag in (feature_external_ges,feature_external_pes):
        try:result.setFeature(flag,False)
        except xml.sax.SAXNotSupportedException:pass
    result.setContentHandler(handler);return result


class SelectedCells(ContentHandler):
    def __init__(self):
        super().__init__();self.cells={};self.current=None;self.capture=None;self.row=None;self.seen_rows=set()
    def startElement(self,name,attrs):
        name=name.split(':')[-1]
        if name=='row':
            self.row=attrs.get('r')
            if self.row in ('1','15'):
                if self.row in self.seen_rows:raise AdjudicationBlocked('DUPLICATE_SELECTED_ROW')
                self.seen_rows.add(self.row)
        elif name=='c':
            address=attrs.get('r','')
            if self.row in ('1','15'):
                matched=re.fullmatch(r'([A-Z]+)([1-9][0-9]*)',address)
                if matched is None or matched.group(2)!=self.row:raise AdjudicationBlocked('UNKNOWN_OR_INCONSISTENT_CELL_REFERENCE_IN_SELECTED_ROW')
            self.current=None
            if address in (*HEADERS,*TARGETS):
                if self.row!=address[1:]:raise AdjudicationBlocked('SELECTED_CELL_ROW_ADDRESS_MISMATCH')
                if address in self.cells:raise AdjudicationBlocked('DUPLICATE_SELECTED_CELL_ADDRESS')
                if attrs.get('t','n') not in ('n','s','inlineStr','str','b','e','d'):
                    raise AdjudicationBlocked('UNSUPPORTED_SELECTED_RAW_CELL_TYPE')
                self.current=dict(address=address,present=True,type=attrs.get('t','n'),style=attrs.get('s'),
                    formula=False,formula_text='',value_text='',value_element_present=False,text_element_present=False)
                self.cells[address]=self.current
        elif self.current is not None:
            if name=='f':self.current['formula']=True;self.capture='formula_text'
            elif name=='v':self.current['value_element_present']=True;self.capture='value_text'
            elif name=='t':self.current['text_element_present']=True;self.capture='value_text'
    def characters(self,value):
        if self.current is not None and self.capture:self.current[self.capture]+=value
    def endElement(self,name):
        name=name.split(':')[-1]
        if name in ('f','v','t'):self.capture=None
        elif name=='c':self.current=None;self.capture=None
        elif name=='row':self.row=None


class SelectedStrings(ContentHandler):
    def __init__(self,requested):
        super().__init__();self.requested=requested;self.index=-1;self.capture=False;self.values={}
    def startElement(self,name,attrs):
        name=name.split(':')[-1]
        if name=='si':
            self.index+=1
            if self.index in self.requested:self.values[self.index]=''
        elif name=='t':self.capture=self.index in self.requested
    def characters(self,value):
        if self.capture:self.values[self.index]+=value
    def endElement(self,name):
        if name.split(':')[-1]=='t':self.capture=False


def read_selected_workbook(path,expected_sheet):
    """Only six fixed cells converted to strings; no numeric/date parser."""
    ledger=dict(worksheet_XML_bytes=0,auxiliary_XML_bytes=0,selected_cell_coordinates=list(HEADERS)+list(TARGETS),
        resolved_header_cells=0,resolved_target_cells=0,other_cell_values_collected=0,numeric_or_datetime_conversions=0,workbooks_opened=1)
    with ZipFile(path) as archive:
        def small_xml(member):
            if archive.namelist().count(member)!=1:raise AdjudicationBlocked('AMBIGUOUS_OR_MISSING_XML_MEMBER')
            if archive.getinfo(member).file_size+ledger['auxiliary_XML_bytes']>MAX_AUXILIARY:raise AdjudicationBlocked('AUXILIARY_XML_BYTE_BUDGET')
            with archive.open(member) as stream:return MeasuredXML(stream,ledger,'auxiliary_XML_bytes',MAX_AUXILIARY).read()
        workbook=ET.fromstring(small_xml('xl/workbook.xml'));relationships=ET.fromstring(small_xml('xl/_rels/workbook.xml.rels'))
        sheets=workbook.find(f'{{{MAIN}}}sheets')
        if sheets is None or len(sheets)==0 or sheets[0].attrib.get('name')!=expected_sheet:raise AdjudicationBlocked('REGISTERED_FIRST_SHEET_CHANGED')
        relation=sheets[0].attrib.get(f'{{{REL}}}id');entries=[x for x in relationships if x.attrib.get('Id')==relation]
        if len(entries)!=1 or entries[0].attrib.get('TargetMode')=='External':raise AdjudicationBlocked('AMBIGUOUS_OR_EXTERNAL_SHEET')
        target=entries[0].attrib['Target'];member=posixpath.normpath(target[1:] if target.startswith('/xl/') else posixpath.join('xl',target))
        if not member.startswith('xl/worksheets/') or '..' in member.split('/') or archive.namelist().count(member)!=1:
            raise AdjudicationBlocked('NONLOCAL_OR_AMBIGUOUS_WORKSHEET')
        if archive.getinfo(member).file_size>MAX_WORKSHEET:raise AdjudicationBlocked('WORKSHEET_XML_BYTE_BUDGET')
        cells=SelectedCells()
        with archive.open(member) as stream:parser(cells).parse(MeasuredXML(stream,ledger,'worksheet_XML_bytes',MAX_WORKSHEET))
        requested=set()
        for cell in cells.cells.values():
            if cell['type']=='s' and (cell['value_element_present'] or cell['text_element_present']):
                if not cell['value_text'].isdigit():raise AdjudicationBlocked('INVALID_SELECTED_SHARED_STRING_REFERENCE')
                requested.add(int(cell['value_text']))
        strings=SelectedStrings(requested)
        if requested:
            member='xl/sharedStrings.xml'
            if archive.namelist().count(member)!=1 or archive.getinfo(member).file_size+ledger['auxiliary_XML_bytes']>MAX_AUXILIARY:raise AdjudicationBlocked('SELECTED_SHARED_STRINGS_MISSING_OR_OVERSIZE')
            with archive.open(member) as stream:parser(strings).parse(MeasuredXML(stream,ledger,'auxiliary_XML_bytes',MAX_AUXILIARY))
            if set(strings.values)!=requested:raise AdjudicationBlocked('SELECTED_SHARED_STRING_UNRESOLVED')
        evidence={}
        for address in (*HEADERS,*TARGETS):
            if address not in cells.cells:evidence[address]=dict(address=address,present=False,value=None,formula=False,style_only=False)
            else:
                cell=cells.cells[address]
                has_value=cell['value_element_present'] or cell['text_element_present']
                value=strings.values[int(cell['value_text'])] if cell['type']=='s' and has_value else cell['value_text'] if has_value else None
                evidence[address]=dict(**cell,value=value,style_only=cell['style'] is not None and value is None and not cell['formula'])
        for address,expected in HEADERS.items():
            if evidence[address]['formula'] or evidence[address]['value']!=expected:raise AdjudicationBlocked('THREE_REGISTERED_HEADERS_NOT_EXACT')
        ledger.update(resolved_header_cells=3,resolved_target_cells=3,selected_shared_string_indices=len(requested))
    target_evidence={key:evidence[key] for key in TARGETS}
    empty=all(not cell['formula'] and (cell['value'] is None or cell['value']=='') for cell in target_evidence.values())
    return dict(status='STRUCTURAL_EMPTY_NON_OBSERVATION' if empty else 'NONEMPTY_STOP',all_three_strictly_empty_no_formula=empty,
                target_evidence=target_evidence,header_evidence={key:evidence[key] for key in HEADERS},ledger=ledger)


def run(*,data_root=DATA,prefix_private=PREFIX_PRIVATE,prefix_public=PREFIX_PUBLIC,private=PRIVATE,public=PUBLIC):
    private,public=Path(private),Path(public)
    if (private/'CLAIM.json').exists():raise AdjudicationBlocked('ADJUDICATION_ALREADY_ATTEMPTED_NO_RETRY')
    lock=read_json(private/'LOCK.json');pub=read_json(public/'EXECUTION_LOCK.json')
    if lock['identity']!=identity() or pub['private_lock_sha']!=sha(private/'LOCK.json') or pub['identity']!=identity():raise AdjudicationBlocked('ADJUDICATION_EXECUTION_IDENTITY_CHANGED')
    if source_binding(prefix_private,prefix_public)!=lock['source']:raise AdjudicationBlocked('ORIGINAL_SOURCE_OR_STOP_CHANGED')
    file=lock['source']['file'];path=(Path(data_root)/file['path']).resolve()
    if not path.is_relative_to(Path(data_root).resolve()) or path.suffix.lower()!='.xlsx':raise AdjudicationBlocked('LOCKED_WORKBOOK_PATH_INVALID')
    with (private/'CLAIM.json').open('x',encoding='utf8') as claim:json.dump(dict(identity=identity()),claim)
    stage='SINGLE_WORKBOOK_OPAQUE_IDENTITY'
    try:
        if path.stat().st_size!=file['bytes'] or sha(path)!=file['sha256']:raise AdjudicationBlocked('LOCKED_WORKBOOK_CHANGED')
        stage='SIX_CELL_TARGETED_XML_READ'
        evidence=read_selected_workbook(path,file['schema']['first_sheet_name']);write_json(private/'RAW_CELL_EVIDENCE.json',evidence)
        result=dict(status=evidence['status'],unit='F07',worksheet_row=15,old_target_index=13,identity=identity(),
            source_private_lock_sha=lock['source']['source_private_lock_sha'],old_STOP_certificate_sha=lock['source']['old_STOP_certificate_sha'],
            original_workbook_sha=file['sha256'],private_lock_sha=sha(private/'LOCK.json'),private_evidence_sha=sha(private/'RAW_CELL_EVIDENCE.json'),
            all_three_strictly_empty_no_formula=evidence['all_three_strictly_empty_no_formula'],
            target_cells={k:dict(present=v['present'],formula=v['formula'],style_only=v['style_only'],strict_empty=not v['formula'] and (v['value'] is None or v['value']=='')) for k,v in evidence['target_evidence'].items()},
            ledger=evidence['ledger'],old_STOP_preserved=True,original_rows_cohort_inputs_masks_modified=False,
            other_unread_columns_declared_empty=False,fit_authorized=False,fits=0,Parquet_files_opened=0)
        write_json(public/'ADJUDICATION.json',result);write_json(private/'DONE.json',dict(status=result['status'],public_result_sha=sha(public/'ADJUDICATION.json')))
        return result
    except BaseException as error:
        write_json(private/'FAILURE.json',dict(stage=stage,error_class=type(error).__name__,automatic_retry=False));raise


def main():
    parser_=argparse.ArgumentParser(description=__doc__);group=parser_.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true');group.add_argument('--run',action='store_true');args=parser_.parse_args()
    try:
        result=prepare() if args.prepare else run();print(json.dumps(dict(status=result.get('status','PREPARED'),fits=0)))
    except BaseException as error:
        print(json.dumps(dict(status='ADJUDICATION_STOPPED',error_class=type(error).__name__)));raise SystemExit(2)


if __name__=='__main__':main()
