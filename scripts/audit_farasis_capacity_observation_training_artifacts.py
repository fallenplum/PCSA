"""Read-only training receipts/artifacts; no model, metric or label decoding."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/provided_capacity_observation_information_v2'
PUBLIC=ROOT/'results/autonomous_research_20261020/farasis_capacity_observation_information_v2'
REPORT=ROOT/'report/autonomous_research_20261020/farasis_contract/observation_product_v2/INFORMATION_TRAINING_ARTIFACT_AUDIT.json'
DONE_FIELDS={'unit','arm','fold','selected_candidate','identity','private_lock_sha256','completed_fits','attempted_fits',
             'inner_fits','final_refits','joblib_models','replay_models','heldout_cells','artifacts'}
RECEIPT_FIELDS={'unit','arm','fold','selected_candidate','completed_fits','attempted_fits','inner_fits','final_refits',
                'joblib_models','replay_models','heldout_cells','status','private_done_sha256','artifact_sha256',
                'heldout_targets_read','grid_days','neural_training','optimizer_updates','automatic_retries'}


class AuditBlocked(RuntimeError):pass


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf8'))


def project_json(path,allowed):
    """Skip unselected JSON values lexically, without numeric/string decoding."""
    text=Path(path).read_text(encoding='utf8');decoder=json.JSONDecoder();i=0;result={};opaque={};seen=set()
    def whitespace(j):
        while j<len(text) and text[j].isspace():j+=1
        return j
    def skip(j):
        start=j;depth=0;quoted=False;escape=False
        while j<len(text):
            c=text[j]
            if quoted:
                if escape:escape=False
                elif c=='\\':escape=True
                elif c=='"':quoted=False
            elif c=='"':quoted=True
            elif c in '[{':depth+=1
            elif c in ']}':
                if depth==0:break
                depth-=1
            elif c==',' and depth==0:break
            j+=1
        if j==start or quoted or depth:raise AuditBlocked('MALFORMED_PROJECTED_JSON')
        return j
    i=whitespace(i)
    if text[i]!='{':raise AuditBlocked('EXPECTED_TOP_LEVEL_JSON_OBJECT')
    i+=1
    while True:
        i=whitespace(i)
        if text[i]=='}':break
        key,i=decoder.raw_decode(text,i)
        if not isinstance(key,str) or key in seen:raise AuditBlocked('DUPLICATE_OR_NONSTRING_JSON_KEY')
        seen.add(key);i=whitespace(i)
        if text[i]!=':':raise AuditBlocked('PROJECTED_JSON_COLON_MISSING')
        i=whitespace(i+1);start=i
        if key in allowed:result[key],i=decoder.raw_decode(text,i)
        else:
            i=skip(i);opaque[key]=hashlib.sha256(text[start:i].strip().encode()).hexdigest()
        i=whitespace(i)
        if text[i]==',':i+=1
        elif text[i]!='}':raise AuditBlocked('PROJECTED_JSON_SEPARATOR_MISSING')
    if text[i+1:].strip():raise AuditBlocked('PROJECTED_JSON_TRAILING_CONTENT')
    return result,opaque


def headers_npz(path):
    result={}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith('.npy') or name[:-4] in result:raise AuditBlocked('NPZ_MEMBER_UNEXPECTED_OR_DUPLICATE')
            with archive.open(name) as stream:
                version=np.lib.format.read_magic(stream)
                if version==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(stream)
                elif version==(2,0):shape,order,dtype=np.lib.format.read_array_header_2_0(stream)
                else:raise AuditBlocked('UNREGISTERED_NPY_VERSION')
            if dtype.hasobject:raise AuditBlocked('OBJECT_ARRAY_FORBIDDEN')
            result[name[:-4]]=dict(shape=list(shape),dtype=str(dtype),fortran=bool(order))
    return result


def require(value,code):
    if not value:raise AuditBlocked(code)


def audit_unit(task,lock,private,public):
    name=task['unit'];directory=private/name;done_path=directory/'DONE.json'
    if not done_path.is_file():return None
    done,skipped=project_json(done_path,DONE_FIELDS)
    rpath=public/'units'/f'{name}.json';receipt,rskipped=project_json(rpath,RECEIPT_FIELDS)
    require(all(done[k]==task[k] for k in ('unit','arm','fold')),'DONE_TASK_IDENTITY_CHANGED')
    require(done['identity']==lock['identity'] and done['private_lock_sha256']==sha(private/'LOCK.json'),'DONE_EXECUTION_IDENTITY_CHANGED')
    require(all(done[k]==16 for k in ('completed_fits','attempted_fits','joblib_models','replay_models')),'UNIT_FIT_COUNT_NOT_16')
    require(done['inner_fits']==15 and done['final_refits']==1 and done['heldout_cells']==len(task['heldout']),'UNIT_SPLIT_OR_REFIT_COUNT_CHANGED')
    for key in ('unit','arm','fold','selected_candidate','completed_fits','attempted_fits','inner_fits','final_refits','joblib_models','replay_models','heldout_cells'):
        require(receipt.get(key)==done[key],'PUBLIC_RECEIPT_COUNT_OR_IDENTITY_CHANGED')
    require(receipt['private_done_sha256']==sha(done_path) and receipt['artifact_sha256']==done['artifacts'],'PUBLIC_RECEIPT_HASH_GRAPH_CHANGED')
    require(skipped.get('inner_selection_mae')==rskipped.get('inner_selection_mae') and 'inner_selection_mae' in skipped,'OPAQUE_SELECTION_SUMMARY_CHANGED')
    require(receipt.get('status')=='COMPLETE' and all(receipt.get(k)==0 for k in ('heldout_targets_read','neural_training','optimizer_updates','automatic_retries')),'RECEIPT_SCOPE_CHANGED')
    tags=[f'INNER_{candidate[0]}_S{part}' for candidate in lock['candidates'] for part in range(3)]+['FINAL']
    expected={tag+suffix for tag in tags for suffix in ('.joblib','_GRIDS.npz')}
    expected.update(('SCALERS.npz','REPLAY.json','TRAINING_LEDGER.json','INTERNAL_SELECTION.json'))
    require(len(tags)==16 and set(done['artifacts'])==expected,'EXPECTED_36_ARTIFACTS_REQUIRED')
    for filename,digest in done['artifacts'].items():
        require(Path(filename).name==filename and bool(re.fullmatch('[a-f0-9]{64}',digest)),'UNSAFE_ARTIFACT_NAME_OR_SHA')
        require(sha(directory/filename)==digest,'ARTIFACT_OPAQUE_SHA_CHANGED')
    ledger=read_json(directory/'TRAINING_LEDGER.json');replay=read_json(directory/'REPLAY.json')
    require(ledger['expected_fits']==16 and ledger['attempted_fits']==16 and ledger['completed_fits']==16,'TRAINING_LEDGER_COUNTS_CHANGED')
    require(ledger['heldout_targets_read']==0 and ledger['synthetic'] is False,'TRAINING_LEDGER_SCOPE_CHANGED')
    require([r['tag'] for r in ledger['records']]==tags and all(r['status']=='FITTED' for r in ledger['records']),'TRAINING_RECORDS_NOT_EXACT_16')
    for record in ledger['records']:
        tag=record['tag']
        if tag=='FINAL':keys=list(task['training']);candidate=done['selected_candidate']
        else:
            _,rest=tag.split('INNER_',1);candidate,part=rest.rsplit('_S',1)
            keys=[k for k in task['training'] if task['inner_group_folds'][lock['metadata'][k]['group']]!=int(part)]
        keys=[k for k in keys if lock['support_certificates'][k]['valid_points']>0]
        require(record['candidate']==candidate and record['fitting_cells']==len(keys) and record['fitting_groups']==len({lock['metadata'][k]['group'] for k in keys}),'FIT_RECORD_DIFFERS_FROM_FROZEN_SPLIT_COUNTS')
    require(replay['all_exact'] is True and replay['forward_only_no_fits'] is True and replay['model_restorations']==16,'REPLAY_SCOPE_OR_COUNT_CHANGED')
    require([r['tag'] for r in replay['models']]==tags and all(r['exact_replay'] is True and r['maximum_absolute_difference']==0 for r in replay['models']),'REPLAY_RECORDS_NOT_EXACT_16')
    for record in replay['models']:
        expected_cells=len(task['heldout']) if record['tag']=='FINAL' else sum(task['inner_group_folds'][lock['metadata'][k]['group']]==int(record['tag'].rsplit('_S',1)[1]) for k in task['training'])
        require(record['cells']==expected_cells,'REPLAY_PREDICTION_COHORT_COUNT_CHANGED')
    final=headers_npz(directory/'FINAL_GRIDS.npz')
    require(set(final)=={'units','grid','predictions'} and final['units']['shape']==[len(task['heldout'])] and final['grid']['shape']==[366] and final['predictions']['shape']==[len(task['heldout']),366],'FINAL_GRID_HEADER_SHAPE_CHANGED')
    scalers=headers_npz(directory/'SCALERS.npz');features=len(lock['feature_names'][task['arm']])
    require(set(scalers)=={tag+suffix for tag in tags for suffix in ('_mean','_scale')},'SCALER_KEYS_CHANGED')
    require(all(v['shape']==[features] for v in scalers.values()),'SCALER_FEATURE_SHAPE_CHANGED')
    require(not (directory/'FAILURE.json').exists(),'UNIT_FAILURE_FILE_PRESENT')
    return dict(unit=name,arm=task['arm'],fold=task['fold'],attempted_fits=16,completed_fits=16,
        inner_fits=15,final_refits=1,joblib_files_hashed=16,grid_files_hashed=16,restoration_records=16,
        done_sha256=sha(done_path),public_receipt_sha256=sha(rpath),artifact_sha256=done['artifacts'],
        inner_selection_values_decoded=False,joblib_loaded=False,new_model_forward_calls=0,scaler_and_final_grid_headers_checked=True)


def audit(*,private=PRIVATE,public=PUBLIC,final=False,report=REPORT):
    private,public=Path(private),Path(public);lock=read_json(private/'LOCK.json');pub=read_json(public/'INFORMATION_LOCK.json')
    require(pub['private_lock_sha256']==sha(private/'LOCK.json') and pub['identity']==lock['identity'],'PUBLIC_PRIVATE_LOCK_CHANGED')
    names=[f'{arm}_F{fold}' for fold in range(4) for arm in ('H','IT','ITV')]
    require([t['unit'] for t in lock['tasks']]==names and lock['fit_budget']==192 and len(lock['candidates'])==5,'FIXED_12_UNIT_192_BUDGET_CHANGED')
    units=[u for t in lock['tasks'] if (u:=audit_unit(t,lock,private,public)) is not None]
    if not final:return dict(status='PARTIAL_READ_ONLY_NO_FORMAL_REPORT',completed_units_checked=len(units),completed_fits_checked=16*len(units),units=units)
    require(len(units)==12 and (public/'PREDICTION_BARRIER.json').is_file() and (public/'PUBLICATION_ATTESTATION.json').is_file(),'ALL_12_AND_PUBLISHED_BARRIER_REQUIRED')
    barrier=read_json(public/'PREDICTION_BARRIER.json');attestation=read_json(public/'PUBLICATION_ATTESTATION.json')
    require(barrier['public_receipt_sha256']=={u['unit']:u['public_receipt_sha256'] for u in units} and barrier['completed_fits']==192 and barrier['units']==12,'COMPLETE_BARRIER_RECEIPTS_CHANGED')
    require(barrier['private_lock_sha256']==sha(private/'LOCK.json') and barrier['public_lock_sha256']==sha(public/'INFORMATION_LOCK.json'),'BARRIER_LOCK_GRAPH_CHANGED')
    require(barrier['direct_grids_sha256']==lock['direct_grids_sha256']==sha(private/'DIRECT_GRIDS.npz'),'DIRECT_GRID_SHA_CHANGED')
    require(attestation['status']=='PUBLISHED' and attestation['prediction_barrier_sha256']==sha(public/'PREDICTION_BARRIER.json') and attestation['public_lock_sha256']==sha(public/'INFORMATION_LOCK.json'),'ROOT_PUBLICATION_HASH_CHANGED')
    controller=read_json(private/'controller/LEDGER.json')
    require(controller['status']=='ALL_PREDICTIONS_PUBLISHED_NOT_SCORED' and controller['units_published']==12 and controller['formal_fits_completed']==192 and controller['fit_retries']==controller['git_retries']==0,'CONTROLLER_NOT_COMPLETE_OR_RETRIED')
    require(not (private/'HALT.json').exists() and not (private/'controller/HALT.json').exists(),'FAILURE_HALT_PRESENT')
    result=dict(status='PASS_INDEPENDENT_LEDGER_AND_OPAQUE_ARTIFACT_AUDIT',auditor_sha256=sha(__file__),
        information_private_lock_sha256=sha(private/'LOCK.json'),information_public_lock_sha256=sha(public/'INFORMATION_LOCK.json'),
        prediction_barrier_sha256=sha(public/'PREDICTION_BARRIER.json'),root_attestation_sha256=sha(public/'PUBLICATION_ATTESTATION.json'),
        controller_ledger_sha256=sha(private/'controller/LEDGER.json'),completed_units=12,attempted_fits=192,completed_fits=192,
        inner_fits=180,final_refits=12,joblib_files_hashed=192,restoration_records=192,failed_units=0,unstarted_units=0,
        fit_retries=0,Git_retries=0,units=units,new_fits=0,new_model_forward_calls=0,joblib_models_loaded=0,
        real_TARGETS_or_RAW_decoded=False,inner_selection_values_decoded=False,NPZ_scope='headers_only_no_prediction_or_scaler_array_values',
        restoration_evidence_scope='192 saved exact-replay records from reviewed execution code, matched to hashed files; auditor did not independently forward or restore models',
        scoring_or_scientific_result_verified=False)
    path=Path(report);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--final',action='store_true');args=parser.parse_args()
    result=audit(final=args.final)
    print(json.dumps({k:result[k] for k in ('status',)}|dict(units=result.get('completed_units',result.get('completed_units_checked')),fits_checked=result.get('completed_fits',result.get('completed_fits_checked')))))


if __name__=='__main__':main()
