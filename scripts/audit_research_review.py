"""Read-only review checks. No battery data loader, fitting or new selection.

The optional ShifTS probe extracts only two classes from a hash-verified public
source snapshot and supplies a deterministic dummy forecaster. It never imports
the official experiment module or executes its training/data code.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report/research_review_20261017'
BASE='6e78844d3cf22fcde40e55189c13c29fe533e533'


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def probe():
    import torch
    import torch.nn as nn
    source=ROOT/'.cache/research_review_20261017/shifts/source/exp/exp_causal_forecasting.py'
    expected='3fdd1b8f9c3a1dcbf42bc293498af226b5bb957d5e8d1cbff177ff509aacd3b5'
    if sha(source)!=expected:
        raise ValueError('Public source probe identity changed')
    tree=ast.parse(source.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('RevIN','Warpper')]
    if len(nodes)!=2:
        raise ValueError('Expected isolated RevIN/Warpper classes missing')
    namespace={'torch':torch,'nn':nn}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
    torch.manual_seed(47017)
    class Dummy(nn.Module):
        def forward(self,x,*args):
            return x[:,-1:,:].repeat(1,5,1)
    model=namespace['Warpper'](3,5,1,3,Dummy()).eval()
    prefix=torch.randn(2,3,3)
    a=torch.randn(2,4,5,3);b=a.clone()+100.
    with torch.no_grad():
        first=model.foward_feature(a,prefix,None,None,None)
        second=model.foward_feature(b,prefix,None,None,None)
        target_a,_,pred_a,weights=model.foward_causal(a,prefix,None,None,None)
        target_b,_,pred_b,_=model.foward_causal(b,prefix,None,None,None)
        _,_,_,other_weights=model.foward_causal(a,prefix+torch.randn_like(prefix),None,None,None)
        exact=torch.equal(first,second) and torch.equal(pred_a,pred_b)
        changed=float((target_a-target_b).abs().max())
        fixed_weights=torch.equal(weights,other_weights)
        model.mask.zero_()
        zero_target,_,_,zero_weights=model.foward_causal(a,prefix,None,None,None)
        edge_nonfinite=not bool(torch.isfinite(zero_weights).all()) and not bool(torch.isfinite(zero_target).all())
        inference_after_uniform_is_finite=bool(torch.isfinite(model.foward_feature(a,prefix,None,None,None)).all())
    if not (exact and changed>1. and fixed_weights and edge_nonfinite and inference_after_uniform_is_finite):
        raise ValueError('ShifTS audit probe differs from inspected source contract')
    result={'status':'PASS','purpose':'Synthetic source-contract verification, not a forecasting result',
            'official_commit':'0589ecb8ed47623161253262b7970c31f771e002','official_source_sha256':expected,
            'inference_ignores_future_containing_auxiliary_tensor':exact,
            'surrogate_supervision_changes_when_future_tensor_changes':changed,
            'learned_lag_channel_weights_are_global_not_input_dependent':fixed_weights,
            'strict_threshold_uniform_logit_training_edge_is_nonfinite':edge_nonfinite,
            'uniform_logit_edge_does_not_break_feature_only_inference':inference_after_uniform_is_finite,
            'dummy_forecaster_only':True,'real_battery_data_read':False,'optimizer_steps':0,
            'paper_forecasting_performance_reproduced':False}
    save(OUT/'C_SHIFTS_SYNTHETIC_CONTRACT_CHECK.json',result)
    print(json.dumps(result,ensure_ascii=False))


def verify():
    expected=('A_DATA_LABEL_AUDIT.md','A_INFORMATION_LABEL_MATRIX.csv','A_SOURCE_EVIDENCE.json',
              'B_FAILURE_MECHANISM_AUDIT.md','B_HYPOTHESIS_EVIDENCE.csv','B_EVIDENCE_INPUTS.json',
              'C_BATLINET_IC2ML_AUDIT.md','C_BATLINET_IC2ML_MODULES.csv','C_BATLINET_IC2ML_SOURCES.json',
              'C_SHIFTS_AUDIT.md','C_SHIFTS_MODULES.csv','C_SHIFTS_SOURCES.json','C_SHIFTS_SYNTHETIC_CONTRACT_CHECK.json',
              'C_TRANSFER_DIFFERENCE_MATRIX.csv','D_CANDIDATE_REVIEW.md','D_REVIEW_DECISION.json',
              'PEER_REVIEW.json','REPRODUCE.md','REVIEW_REPORT.md')
    missing=[name for name in expected if not (OUT/name).is_file()]
    if missing:
        raise ValueError(f'Incomplete stage deliverables: {missing}')
    if subprocess.run(['git','merge-base','--is-ancestor',BASE,'HEAD'],cwd=ROOT).returncode:
        raise ValueError('Review is not based on the verified SMHT archive')
    decision=read(OUT/'D_REVIEW_DECISION.json')
    if decision['new_training_fits']!=0 or decision['outer_test_evaluated'] or decision['new_split_created']:
        raise ValueError('Review scope changed to new experiments')
    peer=read(OUT/'PEER_REVIEW.json')
    if peer['reviewed_D_sha256']!=sha(OUT/'D_CANDIDATE_REVIEW.md') or peer['new_training_fits']!=0:
        raise ValueError('Candidate changed after peer review')
    a=read(OUT/'A_SOURCE_EVIDENCE.json')
    for item in a['source_evidence']:
        if sha(item['path'])!=item['sha256']:
            raise ValueError(f"A evidence changed: {item['path']}")
    if a['judgments']['online_K100_prefix_causality']!='CAUSALITY_NOT_ESTABLISHED':
        raise ValueError('Unresolved prefix contract was silently promoted')
    if len(a['opaque_fold_identity_checks'])!=4 or not all(r['exact_match'] and not r['array_opened'] for r in a['opaque_fold_identity_checks']):
        raise ValueError('Opaque fold identity evidence incomplete')
    b=read(OUT/'B_EVIDENCE_INPUTS.json')
    for item in b['inputs']:
        if sha(item['path'])!=item['sha256']:
            raise ValueError(f"B evidence changed: {item['path']}")
    if len(b['checks'])!=1329 or not all(r['status']=='PASS' and abs(r['difference'])<=b['tolerance'] for r in b['checks']):
        raise ValueError('Historical numerical recomputation incomplete')
    c=read(OUT/'C_BATLINET_IC2ML_SOURCES.json')
    cache=ROOT/'.cache/research_review_20261017'
    for item in c['code_sources']:
        repository='BatLiNet' if item['repo']=='fingertap/BatLiNet' else 'IC2ML'
        if sha(cache/repository/item['path'])!=item['local_bytes_sha256']:
            raise ValueError(f"Pinned literature code changed: {item['path']}")
    for item in c['papers']:
        if sha(cache/item['file'])!=item['sha256']:
            raise ValueError('Literature PDF identity changed')
    for name,id_key,count in (('A_INFORMATION_LABEL_MATRIX.csv','id',16),('B_HYPOTHESIS_EVIDENCE.csv','id',16)):
        with (OUT/name).open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        if len(rows)!=count or len({r[id_key] for r in rows})!=count:
            raise ValueError('Review matrix has missing or duplicate entries')
    original=read(ROOT/'report/smht/DELIVERY_MANIFEST.json')
    # Two presentation files receive a new review link; all scientific evidence
    # and earlier SMHT/N46 states remain byte-for-byte unchanged.
    exclusions={'.gitattributes','README.md'}
    for path,expected_sha in original['artifact_sha256'].items():
        if path not in exclusions and sha(ROOT/path)!=expected_sha:
            raise ValueError(f'Original SMHT/N46 evidence modified: {path}')
    names=subprocess.check_output(['git','diff',BASE,'--name-only'],cwd=ROOT,text=True).splitlines()
    permitted=lambda p: p in ('.gitignore','.gitattributes','README.md') or p.startswith(('report/research_review_20261017/','configs/RESEARCH_REVIEW')) or p=='scripts/audit_research_review.py'
    if any(not permitted(p) for p in names):
        raise ValueError('Review modified files outside the audit delivery scope')
    if len(list((ROOT/'results/smht/S0').glob('**/DONE.json')))!=40:
        raise ValueError('Archived SMHT result inventory changed')
    sources=read(OUT/'C_SHIFTS_SOURCES.json')
    for item in sources['files']:
        if sha(cache/'shifts/source'/item['path'])!=item['sha256']:
            raise ValueError('ShifTS source identity changed')
    if sha(cache/'shifts/paper_v2.pdf')!=sources['paper']['pdf_sha256']:
        raise ValueError('ShifTS PDF identity changed')
    synthetic=read(OUT/'C_SHIFTS_SYNTHETIC_CONTRACT_CHECK.json')
    if synthetic['status']!='PASS' or synthetic['optimizer_steps']!=0:
        raise ValueError('Synthetic probe not complete')
    files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('DELIVERY_AUDIT.json','REMOTE_RECEIPT.json')]
    files += [ROOT/'scripts/audit_research_review.py',ROOT/'configs/RESEARCH_REVIEW_SCOPE_LOCK.json']
    payload={'status':'PASS_FOR_READ_ONLY_REVIEW_DELIVERY','review_base':BASE,
             'new_training_fits':0,'outer_test_evaluated':False,'new_split_created':False,
             'archived_scientific_artifacts_unchanged':len(original['artifact_sha256'])-len(exclusions),
             'original_SMHT_DONE_count':40,'ShifTS_official_commit':sources['official_commit'],
             'A_source_records_verified':len(a['source_evidence']),'A_opaque_fold_records':4,
             'B_source_records_verified':len(b['inputs']),'historical_recomputation_checks':len(b['checks']),
             'literature_code_files_verified':len(c['code_sources'])+len(sources['files']),'primary_PDF_files_verified':3,
             'training_eligible_candidates':decision['training_eligible_candidates'],
             'artifact_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}}
    save(OUT/'DELIVERY_AUDIT.json',payload)
    print({k:v for k,v in payload.items() if k!='artifact_sha256'})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('probe','verify'))
    args=parser.parse_args();probe() if args.action=='probe' else verify()
