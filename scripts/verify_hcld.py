"""Validate real HCLD P0 prerequisites and complete P1 artifact identities."""
from __future__ import annotations
import argparse
import subprocess
import xml.etree.ElementTree as ET
from hcld_common import *


def git(*args):return subprocess.run(['git',*args],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip()


def verify_p0():
    checks={};detail={}
    manifest=read_json(PACKAGE/'MANIFEST.json')
    checks['complete_original_package_matches']=all((PACKAGE/k).is_file() and sha(PACKAGE/k)==v['sha256'] and (PACKAGE/k).stat().st_size==v['bytes'] for k,v in manifest['files'].items())
    root=ET.parse(REPORT/'ENGINEERING_TESTS.xml').getroot();suites=list(root.iter('testsuite'))
    totals={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    checks['all_engineering_tests_pass']=totals['tests']>=100 and all(totals[k]==0 for k in ('failures','errors','skipped'))
    detail['tests']=totals;detail['tests_xml_sha256']=sha(REPORT/'ENGINEERING_TESTS.xml')
    data=read_json(REPORT/'DATA_CONTRACT.json')
    checks['real_C_contract_pass']=data.get('status')=='PASS' and data.get('prefix_causality_verified') is True
    learning=read_json(REPORT/'P0_SOURCE_LEARNING.json')
    checks['seven_real_source_learning_checks']=learning.get('status')=='PASS_SOURCE_LEARNABILITY_ONLY' and learning.get('debug_fits')==7 and learning.get('all_states_discarded') is True
    profile=read_json(REPORT/'BATCH32_PROFILE.json')
    checks['seven_physical32_profile_pass']=profile['status']=='PASS_SYNTHETIC_ONLY' and len(profile['models'])==7 and all(r['effective_batch_training']['microbatch']==32 for r in profile['models'])
    current=source_hashes();names=[k for k in current if k.startswith('src/models/hcld/') or k in ('scripts/hcld_factory.py','configs/HCLD_IMPLEMENTATION_SCOPE.json')]
    checks['profile_deployed_graph_identity']=all(profile['source_sha256'].get(k)==current[k] for k in names)
    mac=read_json(REPORT/'MATRIX_CONV_MAC_COUNTS.json')
    checks['runtime_MAC_count_pass']=mac['status']=='PASS_RUNTIME_MATRIX_CONV_MAC_ACCOUNTING' and len(mac['models'])==14 and all(x['MACs']>0 for x in mac['models'])
    checks['MAC_graph_identity']=all(mac['source_sha256'].get(k)==current[k] for k in names)
    old=git('diff','--name-only',BASE,'--','configs/N46*','configs/SMHT*','report/n46','report/smht','report/research_review_20261017','src/models/smht','baselines/BatteryMFormer')
    checks['old_archives_vendor_preserved']=not old;detail['old_changed_paths']=old.splitlines()
    changed=set(git('diff','--name-only',BASE).splitlines()+git('ls-files','--others','--exclude-standard').splitlines())
    forbidden=[k for k in changed if k.lower().endswith(('.pt','.pth','.npz','.npy','.pkl','.ckpt','.zip'))]
    checks['no_private_arrays_weights_zip_in_delivery']=not forbidden;detail['forbidden_paths']=forbidden
    checks['no_new_inner_scoring']=data.get('inner_future_opened') is False and data.get('outer_test_accessed') is False
    report=dict(status='PASS_P0_READY_FOR_REGISTRATION' if all(checks.values()) else 'FAIL_P0',
        checks=checks,detail=detail,data_contract_sha256=sha(REPORT/'DATA_CONTRACT.json'),
        source_sha256=current,new_formal_fits=0,new_source_debug_fits=learning.get('debug_fits'),new_inner_evaluations=0,new_outer_evaluations=0)
    write_json(REPORT/'P0_VERIFICATION.json',report);print(report['status'],checks)
    if not all(checks.values()):raise SystemExit(1)


def verify_final():
    from finalize_hcld import verify_barrier,verify_inner_done
    require_execution_ready();verify_barrier(ROOT);cells=[]
    barrier_sha=sha(REPORT/'ALL_SOURCE_SELECTIONS_COMPLETE.json')
    for task in TASKS:
        key=f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        for variant in VARIANTS:
            for sd in SEEDS:
                public=RESULTS/'P1'/key/variant/f'seed_{sd}';private=STATE/'P1'/key/variant/f'seed_{sd}'
                selected=read_json(public/'SELECTED.json');source=read_json(public/'SOURCE_DONE.json');done=read_json(public/'DONE.json')
                if source['execution_identity']!=selected['execution_identity'] or selected['weight_sha256']!=sha(private/'selected.pt'):
                    raise RuntimeError('Selected source identity changed')
                if source['replay']['status']!='PASS' or done.get('status')!='INNER_COMPLETE_REPLAYED_SOURCE_SELECTED_WEIGHTS':
                    raise RuntimeError('Source replay/inner completion not passed')
                verify_inner_done(ROOT,public,private,barrier_sha)
                if selected['execution_identity']['execution_lock_sha256']!=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json'):
                    raise RuntimeError('Fit execution lock mismatch')
                cells.append(dict(task=key,variant=variant,seed=sd,selected_sha256=sha(public/'SELECTED.json'),source_done_sha256=sha(public/'SOURCE_DONE.json'),done_sha256=sha(public/'DONE.json')))
    final=read_json(REPORT/'FINALIZE_STATUS.json')
    if final.get('verified_inner_neural_completions')!=56 or final.get('verified_inner_ensemble_completions')!=8:
        raise RuntimeError('Final summary is incomplete')
    for name,digest in final['public_artifacts'].items():
        if sha(RESULTS/name)!=digest:raise RuntimeError('Final report artifact changed')
    write_json(REPORT/'P1_DELIVERY_VERIFICATION.json',dict(status='PASS_COMPLETE_P1_IDENTITIES',formal_fits=len(cells),cells=cells,
        execution_lock_sha256=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json'),outer_evaluations=0))
    print('PASS_COMPLETE_P1_IDENTITIES',len(cells))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('p0','final'),default='p0',nargs='?');a=p.parse_args()
    verify_p0() if a.action=='p0' else verify_final()
