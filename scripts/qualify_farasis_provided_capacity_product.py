"""Single-attempt, cache-only product qualification; no raw/Arrow decoding/fit."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts import prepare_farasis_provided_capacity_prefixes as source

PUBLIC=source.PUBLIC
PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/product_qualification'
PROTOCOL=PUBLIC/'PRODUCT_CONTRACT_QUALIFICATION_PROTOCOL.md'
TESTS=ROOT/'tests/test_farasis_provided_capacity_product.py'
ACCEPTANCE=PUBLIC/'PRODUCT_CONTRACT_QUALIFICATION_ACCEPTANCE.json'
CERTIFICATE='PRODUCT_CONTRACT_QUALIFICATION.json'
PUBLIC_LOCK='PRODUCT_CONTRACT_QUALIFICATION_LOCK.json'
UNITS=tuple(f'F{i:02}' for i in range(1,33))
CONFLICT_KEYS=('incomplete_table','duplicate_ID','unsupported_ID','invalid_table_time',
               'identifier_metadata_conflict','repeated_count_metadata_conflict',
               'unique_ID_metadata_conflict','initial_zero_contract','target_validity_metadata_conflict')


class QualificationBlocked(RuntimeError):pass


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def identity():
    return dict(script_sha=sha(__file__),protocol_sha=sha(PROTOCOL),tests_sha=sha(TESTS),acceptance_sha=sha(ACCEPTANCE))


def _digest(value):return isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value) is not None


def barrier(source_private,public):
    """Hash-only TARGETS barrier; do not decode TARGETS until this returns."""
    source_private,public=Path(source_private),Path(public)
    lock_path=source_private/'LOCK.json';public_lock_path=public/'PROVIDED_CAPACITY_PREFIX_LOCK.json'
    completion_path=public/'PROVIDED_CAPACITY_PREFIX_COMPLETION.json'
    # Check every required existence before reading even one TARGETS byte.
    required=[lock_path,public_lock_path,completion_path]
    for name in UNITS:required.extend((source_private/name/'DONE.json',source_private/name/'TARGETS.json',
                                      public/'provided_capacity_prefix_units'/f'{name}.json'))
    if not all(path.is_file() for path in required):raise QualificationBlocked('ALL_32_SOURCE_BARRIER_NOT_COMPLETE')
    public_lock=read_json(public_lock_path);lock=read_json(lock_path);completion=read_json(completion_path)
    if public_lock['private_lock_sha256']!=sha(lock_path) or public_lock['identity']!=lock['identity'] or lock['identity']!=source.identity():
        raise QualificationBlocked('SOURCE_LOCK_IDENTITY_CHANGED')
    source.check_helpers()
    units=lock['units']
    if [u['unit'] for u in units]!=list(UNITS) or len({u['record']['mapping']['group'] for u in units})!=18:
        raise QualificationBlocked('FIXED_SOURCE_COHORT_CHANGED')
    groups=sorted({u['record']['mapping']['group'] for u in units},key=lambda g:hashlib.sha256((source.FOLD_SALT+g).encode()).hexdigest())
    expected_public=[]
    for u in units:
        source.assert_selected(u)
        if u['fold']!=groups.index(u['record']['mapping']['group'])%4:raise QualificationBlocked('FIXED_FOLD_CHANGED')
        expected_public.append(dict(unit=u['unit'],fold=u['fold'],official_updated_selected=u['official_updated_selected']))
    if public_lock['units']!=expected_public or completion.get('units_finished')!=32:
        raise QualificationBlocked('SOURCE_PUBLIC_COMPLETION_OR_UNITS_CHANGED')
    snapshot=dict(source_lock_sha=sha(public_lock_path),source_private_lock_sha=sha(lock_path),
                  source_completion_sha=sha(completion_path),source_support_gate_pass=completion.get('support_gate_pass') is True,
                  unit_targets_sha256={},unit_done_sha256={},unit_public_receipt_sha256={},unit_artifact_sha256={})
    for u in units:
        name=u['unit'];directory=source_private/name;done=read_json(directory/'DONE.json')
        receipt_path=public/'provided_capacity_prefix_units'/f'{name}.json';receipt=read_json(receipt_path)
        if receipt!=source.public_receipt(done,directory):raise QualificationBlocked('SOURCE_RECEIPT_BINDING_CHANGED')
        artifacts=done['artifacts']
        if 'TARGETS.json' not in artifacts:raise QualificationBlocked('TARGETS_HASH_NOT_REGISTERED')
        for filename,digest in artifacts.items():
            if Path(filename).name!=filename or not _digest(digest):raise QualificationBlocked('UNSAFE_ARTIFACT_METADATA')
            path=directory/filename
            if not path.is_file():raise QualificationBlocked('SOURCE_ARTIFACT_MISSING')
            # Arrow is never opened. Its pre-existing hash is bound in both receipts.
            if path.suffix.lower()!='.arrow' and sha(path)!=digest:raise QualificationBlocked('SOURCE_NONARROW_ARTIFACT_CHANGED')
        snapshot['unit_targets_sha256'][name]=artifacts['TARGETS.json']
        snapshot['unit_done_sha256'][name]=sha(directory/'DONE.json')
        snapshot['unit_public_receipt_sha256'][name]=sha(receipt_path)
        snapshot['unit_artifact_sha256'][name]=artifacts
    return snapshot


def prepare(*,source_private=source.PRIVATE,private=PRIVATE,public=PUBLIC):
    private,public=Path(private),Path(public)
    if (private/'LOCK.json').exists():raise QualificationBlocked('QUALIFICATION_LOCK_ALREADY_EXISTS')
    accepted=read_json(ACCEPTANCE)
    expected={str(Path(p).relative_to(ROOT)).replace('\\','/'):sha(p) for p in (Path(__file__),TESTS,PROTOCOL)}
    if accepted.get('acceptance_pass') is not True or accepted.get('source_sha256')!=expected:
        raise QualificationBlocked('ARTIFICIAL_ACCEPTANCE_NOT_CURRENT')
    lock=dict(identity=identity(),snapshot=barrier(source_private,public),units=list(UNITS),
              raw_or_Arrow_values_read=0,targets_JSON_decoded=False,fits=0)
    write_json(private/'LOCK.json',lock)
    result=dict(identity=lock['identity'],private_lock_sha=sha(private/'LOCK.json'),snapshot=lock['snapshot'],
                units=list(UNITS),single_attempt=True,targets_JSON_decoded=False,fits=0)
    write_json(public/PUBLIC_LOCK,result)
    return result


def inspect_targets(targets,done):
    """All original rows retained; values used only to verify old validity mask."""
    issues={key:0 for key in CONFLICT_KEYS};details=[]
    complete=targets.get('RPT_table_complete') is True and done.get('RPT_table_complete') is True
    issues['incomplete_table']=int(not complete)
    rows=targets.get('provided_records')
    if not isinstance(rows,list):raise QualificationBlocked('PROVIDED_RECORDS_SCHEMA_INVALID')
    canonical=[];parsed_times=[];valid_count=0
    for index,row in enumerate(rows):
        original=row.get('identifier',{}).get('original')
        recalculated=source.ids.canonical(original);saved=row.get('identifier',{})
        key=recalculated['canonical'];canonical.append(key)
        if key is None:issues['unsupported_ID']+=1;details.append(dict(row=index,kind='unsupported_ID',original=original))
        if saved!=recalculated:issues['identifier_metadata_conflict']+=1
        stamp=row.get('timestamp')
        try:
            if not isinstance(stamp,str):raise ValueError()
            parsed_times.append(datetime.fromisoformat(stamp.replace('Z','+00:00')))
        except (ValueError,TypeError):issues['invalid_table_time']+=1
        capacity=row.get('capacity')
        valid=isinstance(capacity,(float,int)) and not isinstance(capacity,bool) and math.isfinite(capacity) and capacity>0
        if row.get('capacity_valid') is not valid:issues['target_validity_metadata_conflict']+=1
        valid_count+=int(row.get('capacity_valid') is True)
    counts=Counter(key for key in canonical if key is not None)
    repeated={key:value for key,value in counts.items() if value>1}
    issues['duplicate_ID']=sum(repeated.values())
    issues['initial_zero_contract']=int(counts.get('0',0)!=1)
    if targets.get('repeated_identifier_counts')!=repeated:issues['repeated_count_metadata_conflict']=1
    if len({t.tzinfo is None for t in parsed_times})>1:issues['invalid_table_time']+=1
    for row,key in zip(rows,canonical):
        if row.get('unique_ID') is not (key is not None and counts[key]==1):issues['unique_ID_metadata_conflict']+=1
    details.append(dict(kind='recomputed_repeated_identifiers',counts=repeated))
    return dict(issues=issues,table_complete=complete,rows=len(rows),old_capacity_valid_mask_count=valid_count),details


def run(*,source_private=source.PRIVATE,private=PRIVATE,public=PUBLIC):
    private,public=Path(private),Path(public)
    if (private/'CLAIM.json').exists():raise QualificationBlocked('QUALIFICATION_ALREADY_ATTEMPTED_NO_RETRY')
    public_lock=read_json(public/PUBLIC_LOCK);lock=read_json(private/'LOCK.json')
    if public_lock['private_lock_sha']!=sha(private/'LOCK.json') or public_lock['identity']!=identity() or lock['identity']!=identity():
        raise QualificationBlocked('QUALIFICATION_EXECUTION_IDENTITY_CHANGED')
    with (private/'CLAIM.json').open('x',encoding='utf8') as claim:json.dump(dict(identity=identity()),claim)
    stage='COMPLETE_SOURCE_HASH_BARRIER'
    try:
        if barrier(source_private,public)!=lock['snapshot']:raise QualificationBlocked('SOURCE_SNAPSHOT_CHANGED')
        summaries={};private_details={};stage='QUALIFICATION_ONLY_TARGETS_JSON_DECODE'
        for name in UNITS:
            summaries[name],private_details[name]=inspect_targets(read_json(Path(source_private)/name/'TARGETS.json'),
                                                                read_json(Path(source_private)/name/'DONE.json'))
        conflicts={key+'_cases':sum(s['issues'][key]>0 for s in summaries.values()) for key in CONFLICT_KEYS}
        passed=not any(conflicts.values()) and lock['snapshot']['source_support_gate_pass']
        result=dict(status='PASS' if passed else 'STOP',all_32_RPT_tables_complete=all(s['table_complete'] for s in summaries.values()),
                    **conflicts,**lock['snapshot'],units=list(UNITS),unit_summaries=summaries,script_sha=identity()['script_sha'],
                    protocol_sha=identity()['protocol_sha'],private_lock_sha=sha(private/'LOCK.json'),
                    qualification_public_lock_sha=sha(public/PUBLIC_LOCK),targets_JSON_decoded_qualification_only=True,
                    raw_or_Arrow_values_read=0,fits=0,scalers_fitted=0,predictor_inputs_modified=False,
                    source_standard_C3_status='NO_GO_UNCHANGED',online_instrument_or_standard_SOH_certified=False,
                    Arrow_hash_scope='BOUND_TO_EXISTING_DONE_AND_PUBLIC_RECEIPT_NOT_REOPENED')
        write_json(private/'DETAILS.json',private_details)
        write_json(public/CERTIFICATE,result)
        write_json(private/'DONE.json',dict(certificate_sha=sha(public/CERTIFICATE),status=result['status'],fits=0))
        return result
    except BaseException as error:
        write_json(private/'FAILURE.json',dict(stage=stage,error_class=type(error).__name__,automatic_retry=False))
        raise


def verify_public_certificate_binding(public=PUBLIC):
    """Prepare-time public metadata/hash only. Never opens TARGETS/raw/Arrow."""
    public=Path(public);path=public/CERTIFICATE;certificate=read_json(path);lock=read_json(public/PUBLIC_LOCK)
    if lock.get('identity')!=identity():raise QualificationBlocked('QUALIFICATION_CURRENT_PREFLIGHT_IDENTITY_CHANGED')
    if certificate.get('status')!='PASS' or certificate.get('all_32_RPT_tables_complete') is not True:
        raise QualificationBlocked('PRODUCT_QUALIFICATION_NOT_PASS')
    if any(certificate.get(k+'_cases')!=0 for k in CONFLICT_KEYS) or certificate.get('source_support_gate_pass') is not True:
        raise QualificationBlocked('PRODUCT_CONFLICT_OR_SOURCE_SUPPORT_NOT_CLEAR')
    if certificate.get('script_sha')!=sha(__file__) or certificate.get('protocol_sha')!=sha(PROTOCOL):
        raise QualificationBlocked('QUALIFICATION_CODE_OR_PROTOCOL_CHANGED')
    if certificate.get('qualification_public_lock_sha')!=sha(public/PUBLIC_LOCK) or certificate.get('private_lock_sha')!=lock['private_lock_sha']:
        raise QualificationBlocked('QUALIFICATION_LOCK_BINDING_CHANGED')
    if certificate.get('source_lock_sha')!=sha(public/'PROVIDED_CAPACITY_PREFIX_LOCK.json') or certificate.get('source_completion_sha')!=sha(public/'PROVIDED_CAPACITY_PREFIX_COMPLETION.json'):
        raise QualificationBlocked('SOURCE_PUBLIC_IDENTITY_CHANGED')
    for key in ('unit_targets_sha256','unit_done_sha256','unit_public_receipt_sha256','unit_artifact_sha256'):
        if set(certificate.get(key,{}))!=set(UNITS):raise QualificationBlocked('CERTIFICATE_32_UNIT_BINDING_MISSING')
    for name in UNITS:
        p=public/'provided_capacity_prefix_units'/f'{name}.json';r=read_json(p)
        if sha(p)!=certificate['unit_public_receipt_sha256'][name] or r['private_done_sha256']!=certificate['unit_done_sha256'][name] or r['artifact_sha256']!=certificate['unit_artifact_sha256'][name] or r['artifact_sha256']['TARGETS.json']!=certificate['unit_targets_sha256'][name]:
            raise QualificationBlocked('CERTIFICATE_UNIT_RECEIPT_BINDING_CHANGED')
    return dict(certificate_sha256=sha(path),source_lock_sha=certificate['source_lock_sha'],
                source_completion_sha=certificate['source_completion_sha'],status='PASS')


def main():
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true');group.add_argument('--run',action='store_true');args=parser.parse_args()
    try:
        result=prepare() if args.prepare else run()
        print(json.dumps(dict(status=result.get('status','PREPARED'),units=32,fits=0)))
    except BaseException as error:
        print(json.dumps(dict(status='QUALIFICATION_STOPPED',error_class=type(error).__name__)))
        raise SystemExit(2)


if __name__=='__main__':main()
