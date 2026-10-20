"""F07 only: <=64 header metadata cells locate three raw row15 fields. No fits."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import xml.etree.ElementTree as ET
import xml.sax
from pathlib import Path
from xml.sax.handler import ContentHandler,feature_external_ges,feature_external_pes
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
PREFIX_PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/provided_capacity_prefixes'
PREFIX_PUBLIC=ROOT/'report/autonomous_research_20261020/farasis_contract'
FIRST_PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/structural_empty_adjudication'
FIRST_PUBLIC=PREFIX_PUBLIC/'structural_empty_adjudication'
PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/structural_empty_adjudication_v2'
PUBLIC=PREFIX_PUBLIC/'structural_empty_adjudication_v2'
DATA=ROOT.parent.parent/'BatteryLife/dataset/DATA'
PROTOCOL=PUBLIC/'PROTOCOL.md'
TESTS=ROOT/'tests/test_farasis_structural_empty_adjudication_v2.py'
ACCEPTANCE=PUBLIC/'ACCEPTANCE.json'
MAIN='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
MAX_HEADERS=64
MAX_WORKSHEET=16*1024*1024
MAX_AUXILIARY=1024*1024


class AdjudicationBlocked(RuntimeError):pass
class HeaderComplete(Exception):pass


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


def source_binding(prefix_private,prefix_public,first_private,first_public):
    prefix_private,prefix_public,first_private,first_public=map(Path,(prefix_private,prefix_public,first_private,first_public))
    lock=read_json(prefix_private/'LOCK.json');pub=read_json(prefix_public/'PROVIDED_CAPACITY_PREFIX_LOCK.json')
    if pub['private_lock_sha256']!=sha(prefix_private/'LOCK.json'):raise AdjudicationBlocked('SOURCE_LOCK_CHANGED')
    units=[u for u in lock['units'] if u['unit']=='F07']
    if len(units)!=1 or units[0]['record']['mapping']['audit_role']!='source' or len(units[0]['record']['rpt'])!=1:
        raise AdjudicationBlocked('FIXED_F07_SINGLE_SOURCE_RPT_REQUIRED')
    file=units[0]['record']['rpt'][0];contract=file['header_contract']
    names={k:contract[k+'_header_original'] for k in ('identifier','timestamp','capacity')}
    if names['capacity']!='discharge_cap' or len(set(names.values()))!=3 or any(file['schema']['headers'].count(v)!=1 for v in names.values()):
        raise AdjudicationBlocked('REGISTERED_HEADER_METADATA_NOT_UNIQUE')
    old=prefix_public/'PRODUCT_CONTRACT_QUALIFICATION.json';failure=read_json(first_public/'ENGINEERING_FAILURE.json')
    if read_json(old).get('status')!='STOP' or failure.get('status')!='FAILED_ENGINEERING_CAUSE_UNRECOVERED' or failure.get('workbook_attempts')!=1:
        raise AdjudicationBlocked('ORIGINAL_STOP_AND_ONE_FAILED_ATTEMPT_REQUIRED')
    for key,name in (('private_failure_sha','FAILURE.json'),('private_claim_sha','CLAIM.json'),('private_lock_sha','LOCK.json')):
        if failure[key]!=sha(first_private/name):raise AdjudicationBlocked('FIRST_FAILURE_PRIVATE_BINDING_CHANGED')
    if failure['old_STOP_certificate_sha']!=sha(old) or failure['original_workbook_sha']!=file['sha256']:
        raise AdjudicationBlocked('FIRST_FAILURE_SOURCE_BINDING_CHANGED')
    return dict(unit='F07',worksheet_row=15,old_target_index=13,file=file,registered_headers=names,
        source_private_lock_sha=sha(prefix_private/'LOCK.json'),source_public_lock_sha=sha(prefix_public/'PROVIDED_CAPACITY_PREFIX_LOCK.json'),
        old_STOP_certificate_sha=sha(old),first_attempt_failure_public_sha=sha(first_public/'ENGINEERING_FAILURE.json'),
        first_attempt_failure_private_sha=failure['private_failure_sha'],first_attempt_claim_private_sha=failure['private_claim_sha'],
        first_attempt_lock_private_sha=failure['private_lock_sha'])


def prepare(*,prefix_private=PREFIX_PRIVATE,prefix_public=PREFIX_PUBLIC,first_private=FIRST_PRIVATE,first_public=FIRST_PUBLIC,private=PRIVATE,public=PUBLIC):
    private,public=Path(private),Path(public)
    if (private/'LOCK.json').exists():raise AdjudicationBlocked('V2_LOCK_ALREADY_EXISTS')
    accepted=read_json(ACCEPTANCE)
    expected={str(Path(p).relative_to(ROOT)).replace('\\','/'):sha(p) for p in (Path(__file__),TESTS,PROTOCOL)}
    if accepted.get('acceptance_pass') is not True or accepted.get('source_sha256')!=expected:raise AdjudicationBlocked('PREFLIGHT_IDENTITY_CHANGED')
    lock=dict(identity=identity(),source=source_binding(prefix_private,prefix_public,first_private,first_public),
        maximum_header_metadata_cells=MAX_HEADERS,maximum_cumulative_worksheet_XML_bytes=MAX_WORKSHEET,
        maximum_cumulative_auxiliary_XML_bytes=MAX_AUXILIARY,additional_workbook_attempts=1,total_workbook_attempts_limit=2)
    write_json(private/'LOCK.json',lock)
    result=dict(identity=lock['identity'],private_lock_sha=sha(private/'LOCK.json'),
        **{k:v for k,v in lock['source'].items() if k!='file'},original_workbook_sha=lock['source']['file']['sha256'],
        new_XLSX_files_opened=0,fits=0)
    write_json(public/'EXECUTION_LOCK.json',result);return result


def parser(handler):
    result=xml.sax.make_parser()
    for flag in (feature_external_ges,feature_external_pes):
        try:result.setFeature(flag,False)
        except xml.sax.SAXNotSupportedException:pass
    result.setContentHandler(handler);return result


def new_ledger():
    return dict(worksheet_XML_bytes=0,auxiliary_XML_bytes=0,header_metadata_cells_decoded=0,resolved_target_cells=0,
        header_metadata_cells_collected=0,target_raw_cells_collected=0,other_row_values_collected=0,
        other_cell_values_collected=0,target_numeric_or_datetime_conversions=0,numeric_or_datetime_conversions=0,
        workbook_attempts=1,prior_workbook_attempts=1,total_workbook_attempts=2,workbook_archives_opened=0,workbooks_opened=0,XML_passes=[])


class BoundedXML:
    def __init__(self,stream,size,ledger,category,limit,entry):
        self.stream,self.size,self.ledger,self.category,self.limit,self.entry=stream,size,ledger,category,limit,entry;self.local=0
    def read(self,size=-1):
        if size==0:return b''
        if self.local==self.size:return b''
        remaining=self.limit-self.ledger[self.category]
        if remaining<=0:raise AdjudicationBlocked('CUMULATIVE_XML_BUDGET_EXCEEDED')
        count=min(remaining,self.size-self.local) if size<0 else min(size,remaining,self.size-self.local)
        value=self.stream.read(count);self.local+=len(value);self.ledger[self.category]+=len(value);self.entry['bytes_read']+=len(value)
        if not value and self.local<self.size:raise AdjudicationBlocked('TRUNCATED_XML_MEMBER')
        return value
    def close(self):pass


class Cells(ContentHandler):
    def __init__(self,*,header=False,addresses=(),ledger=None):
        super().__init__();self.header=header;self.addresses=set(addresses);self.cells={};self.row=None;self.seen_rows=set();self.current=None;self.capture=None;self.ledger=ledger
    def startElement(self,name,attrs):
        name=name.split(':')[-1]
        if name=='row':
            self.row=attrs.get('r')
            if self.row==('1' if self.header else '15'):
                if self.row in self.seen_rows:raise AdjudicationBlocked('DUPLICATE_SELECTED_ROW')
                self.seen_rows.add(self.row)
        elif name=='c':
            self.current=None;address=attrs.get('r','');selected_row=self.row==('1' if self.header else '15')
            if selected_row or address in self.addresses:
                matched=re.fullmatch(r'([A-Z]+)([1-9][0-9]*)',address)
                if matched is None or matched.group(2)!=self.row:raise AdjudicationBlocked('UNKNOWN_OR_INCONSISTENT_SELECTED_CELL_REFERENCE')
            allowed=selected_row if self.header else address in self.addresses
            if allowed:
                if address in self.cells:raise AdjudicationBlocked('DUPLICATE_SELECTED_CELL')
                if self.header and len(self.cells)>=MAX_HEADERS:raise AdjudicationBlocked('HEADER_METADATA_LIMIT_EXCEEDED')
                kind=attrs.get('t','n')
                if kind not in ('n','s','inlineStr','str','b','e','d'):raise AdjudicationBlocked('UNSUPPORTED_SELECTED_RAW_CELL_TYPE')
                self.current=dict(address=address,present=True,type=kind,style=attrs.get('s'),formula=False,formula_text='',value_text='',has_value=False)
                self.cells[address]=self.current
                if self.ledger is not None:self.ledger['header_metadata_cells_collected' if self.header else 'target_raw_cells_collected']=len(self.cells)
        elif self.current is not None:
            if name=='f':self.current['formula']=True;self.capture='formula_text'
            elif name in ('v','t'):self.current['has_value']=True;self.capture='value_text'
    def characters(self,value):
        if self.current is not None and self.capture:self.current[self.capture]+=value
    def endElement(self,name):
        name=name.split(':')[-1]
        if name in ('f','v','t'):self.capture=None
        elif name=='c':self.current=None;self.capture=None
        elif name=='row':
            if self.header and self.row=='1':raise HeaderComplete()
            self.row=None


class Strings(ContentHandler):
    def __init__(self,requested):
        super().__init__();self.requested=requested;self.values={};self.index=-1;self.capture=False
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


def read_workbook(path,expected_sheet,registered_headers,*,ledger=None):
    ledger=new_ledger() if ledger is None else ledger
    with ZipFile(path) as archive:
        ledger['workbook_archives_opened']+=1;ledger['workbooks_opened']+=1
        def consume(member,category,label,handler=None):
            if archive.namelist().count(member)!=1:raise AdjudicationBlocked('MISSING_OR_AMBIGUOUS_XML_MEMBER')
            size=archive.getinfo(member).file_size;limit=MAX_WORKSHEET if category=='worksheet_XML_bytes' else MAX_AUXILIARY
            if size+ledger[category]>limit:raise AdjudicationBlocked('XML_MEMBER_EXCEEDS_CUMULATIVE_BUDGET')
            entry=dict(pass_name=label,category=category,bytes_read=0,completed=False);ledger['XML_passes'].append(entry)
            with archive.open(member) as stream:
                bounded=BoundedXML(stream,size,ledger,category,limit,entry)
                if handler is None:result=bounded.read()
                else:
                    try:parser(handler).parse(bounded)
                    except HeaderComplete:
                        if not isinstance(handler,Cells) or not handler.header:raise
                    result=None
            entry['completed']=True;return result
        workbook=ET.fromstring(consume('xl/workbook.xml','auxiliary_XML_bytes','workbook_metadata'))
        relations=ET.fromstring(consume('xl/_rels/workbook.xml.rels','auxiliary_XML_bytes','worksheet_relationship'))
        sheets=workbook.find(f'{{{MAIN}}}sheets')
        if sheets is None or not len(sheets) or sheets[0].attrib.get('name')!=expected_sheet:raise AdjudicationBlocked('REGISTERED_FIRST_SHEET_CHANGED')
        relationship=sheets[0].attrib.get(f'{{{REL}}}id');found=[r for r in relations if r.attrib.get('Id')==relationship]
        if len(found)!=1 or found[0].attrib.get('TargetMode')=='External':raise AdjudicationBlocked('AMBIGUOUS_OR_EXTERNAL_SHEET')
        target=found[0].attrib['Target'].replace('\\','/')
        parts=target.split('/')
        if '..' in parts or ':' in target:raise AdjudicationBlocked('UNSAFE_WORKSHEET_RELATIONSHIP')
        member=posixpath.normpath(target[1:] if target.startswith('/xl/') else posixpath.join('xl',target))
        if not member.startswith('xl/worksheets/'):raise AdjudicationBlocked('NONLOCAL_WORKSHEET_RELATIONSHIP')
        cache={}
        def resolve(cells,label):
            requested=set()
            for c in cells.values():
                if c['type']=='s' and c['has_value']:
                    if not c['value_text'].isdigit():raise AdjudicationBlocked('INVALID_SHARED_STRING_REFERENCE')
                    requested.add(int(c['value_text']))
            unknown=requested-set(cache)
            if unknown:
                strings=Strings(unknown);consume('xl/sharedStrings.xml','auxiliary_XML_bytes',label,strings)
                if set(strings.values)!=unknown:raise AdjudicationBlocked('MISSING_SELECTED_SHARED_STRING')
                cache.update(strings.values)
            result={}
            for address,c in cells.items():
                value=cache[int(c['value_text'])] if c['type']=='s' and c['has_value'] else c['value_text'] if c['has_value'] else None
                result[address]=dict(**c,value=value,style_only=c['style'] is not None and value is None and not c['formula'])
            return result
        headers=Cells(header=True,ledger=ledger);consume(member,'worksheet_XML_bytes','header_metadata_pass',headers)
        decoded=resolve(headers.cells,'header_selected_shared_strings');ledger['header_metadata_cells_decoded']=len(decoded)
        if not decoded or any(c['formula'] for c in decoded.values()):raise AdjudicationBlocked('HEADER_MISSING_OR_FORMULA')
        columns={}
        for role,name in registered_headers.items():
            matches=[a[:-1] for a,c in decoded.items() if c['value']==name]
            if len(matches)!=1:raise AdjudicationBlocked('REGISTERED_HEADER_NOT_UNIQUE')
            columns[role]=matches[0]
        if len(set(columns.values()))!=3:raise AdjudicationBlocked('REGISTERED_THREE_DISTINCT_COLUMNS_REQUIRED')
        ledger['header_columns']=columns
        addresses={k:column+'15' for k,column in columns.items()}
        selected=Cells(addresses=addresses.values(),ledger=ledger);consume(member,'worksheet_XML_bytes','three_target_fields_pass',selected)
        resolved=resolve(selected.cells,'target_selected_shared_strings');ledger['resolved_target_cells']=3
        targets={role:resolved.get(address,dict(address=address,present=False,value=None,formula=False,style_only=False)) for role,address in addresses.items()}
        empty=all(not c['formula'] and (c['value'] is None or c['value']=='') for c in targets.values())
        return dict(status='STRUCTURAL_EMPTY_NON_OBSERVATION' if empty else 'NONEMPTY_STOP',all_three_strictly_empty_no_formula=empty,
            header_columns=columns,target_evidence=targets,header_evidence=decoded,ledger=ledger)


def run(*,data_root=DATA,prefix_private=PREFIX_PRIVATE,prefix_public=PREFIX_PUBLIC,first_private=FIRST_PRIVATE,first_public=FIRST_PUBLIC,private=PRIVATE,public=PUBLIC):
    private,public=Path(private),Path(public)
    if (private/'CLAIM.json').exists():raise AdjudicationBlocked('V2_ALREADY_ATTEMPTED_NO_RETRY')
    lock=read_json(private/'LOCK.json');pub=read_json(public/'EXECUTION_LOCK.json')
    if lock['identity']!=identity() or pub['identity']!=identity() or pub['private_lock_sha']!=sha(private/'LOCK.json'):raise AdjudicationBlocked('V2_EXECUTION_IDENTITY_CHANGED')
    if source_binding(prefix_private,prefix_public,first_private,first_public)!=lock['source']:raise AdjudicationBlocked('SOURCE_OR_PRIOR_FAILURE_CHANGED')
    file=lock['source']['file'];path=(Path(data_root)/file['path']).resolve()
    if not path.is_relative_to(Path(data_root).resolve()) or path.suffix.lower()!='.xlsx':raise AdjudicationBlocked('INVALID_LOCKED_WORKBOOK_PATH')
    with (private/'CLAIM.json').open('x',encoding='utf8') as claim:json.dump(dict(identity=identity()),claim)
    stage='WORKBOOK_OPAQUE_IDENTITY';ledger=new_ledger()
    try:
        if path.stat().st_size!=file['bytes'] or sha(path)!=file['sha256']:raise AdjudicationBlocked('LOCKED_WORKBOOK_CHANGED')
        stage='HEADER_METADATA_AND_THREE_TARGET_FIELDS'
        evidence=read_workbook(path,file['schema']['first_sheet_name'],lock['source']['registered_headers'],ledger=ledger)
        write_json(private/'RAW_CELL_EVIDENCE.json',evidence)
        result=dict(status=evidence['status'],identity=identity(),**{k:v for k,v in lock['source'].items() if k not in ('file','registered_headers')},
            original_workbook_sha=file['sha256'],private_lock_sha=sha(private/'LOCK.json'),private_evidence_sha=sha(private/'RAW_CELL_EVIDENCE.json'),
            all_three_strictly_empty_no_formula=evidence['all_three_strictly_empty_no_formula'],header_columns=evidence['header_columns'],
            target_cells={k:dict(address=v['address'],present=v['present'],formula=v['formula'],style_only=v['style_only'],strict_empty=not v['formula'] and (v['value'] is None or v['value']=='')) for k,v in evidence['target_evidence'].items()},
            ledger=ledger,old_STOP_preserved=True,first_failed_attempt_preserved=True,original_rows_cohort_inputs_masks_modified=False,
            other_unread_columns_declared_empty=False,fit_authorized=False,fits=0,Parquet_files_opened=0)
        write_json(public/'ADJUDICATION.json',result);write_json(private/'DONE.json',dict(status=result['status'],public_result_sha=sha(public/'ADJUDICATION.json')))
        return result
    except BaseException as error:
        write_json(private/'FAILURE.json',dict(stage=stage,error_class=type(error).__name__,error_message=str(error),read_ledger=ledger,automatic_retry=False))
        code=str(error) if isinstance(error,AdjudicationBlocked) and re.fullmatch('[A-Z0-9_]+',str(error)) else 'UNEXPECTED_XLSX_PARSE_ERROR'
        write_json(public/'ENGINEERING_FAILURE.json',dict(status='FAILED_SINGLE_V2_ATTEMPT',error_code=code,stage=stage,
            private_failure_sha=sha(private/'FAILURE.json'),old_STOP_certificate_sha=lock['source']['old_STOP_certificate_sha'],
            first_attempt_failure_public_sha=lock['source']['first_attempt_failure_public_sha'],original_workbook_sha=file['sha256'],ledger=ledger,fits=0))
        raise
    finally:write_json(private/'READ_LEDGER.json',ledger)


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--run',action='store_true');a=p.parse_args()
    try:
        result=prepare() if a.prepare else run();print(json.dumps(dict(status=result.get('status','PREPARED'),fits=0)))
    except BaseException as error:
        print(json.dumps(dict(status='V2_ADJUDICATION_STOPPED',error_class=type(error).__name__)));raise SystemExit(2)


if __name__=='__main__':main()
