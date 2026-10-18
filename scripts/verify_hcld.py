"""Verify an explicitly partial HCLD engineering delivery, without a fit claim."""
from __future__ import annotations
import subprocess
import xml.etree.ElementTree as ET
from hcld_common import ROOT,REPORT,PACKAGE,BASE,read_json,sha,source_hashes,write_json,require_execution_ready


def git(*args):
    return subprocess.run(['git',*args],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip()


def main():
    checks={};detail={}
    receipt=read_json(REPORT/'PACKAGE_RECEIPT.json')
    snapshots={row['name']:sha(PACKAGE/row['name'])==row['sha256'] for row in receipt['files']}
    checks['four_supplied_documents_byte_identical']=all(snapshots.values());detail['supplied_documents']=snapshots
    tree=ET.parse(REPORT/'ENGINEERING_TESTS.xml');suites=list(tree.getroot().iter('testsuite'))
    tests=sum(int(e.attrib.get('tests',0)) for e in suites)
    failures=sum(int(e.attrib.get('failures',0))+int(e.attrib.get('errors',0)) for e in suites)
    skipped=sum(int(e.attrib.get('skipped',0)) for e in suites)
    checks['engineering_tests_pass']=tests>=80 and failures==0 and skipped==0
    detail['engineering_tests']=dict(total=tests,failures_or_errors=failures,skipped=skipped,
        xml_sha256=sha(REPORT/'ENGINEERING_TESTS.xml'),scope='THIS_IMPLEMENTATION_SYNTHETIC_TESTS_NOT_SUPPLIED_ORIGINAL_MODEL_TESTS')
    profile=read_json(REPORT/'SYNTHETIC_PROFILE.json')
    checks['seven_models_profiled']=len(profile['models'])==7 and profile['status']=='PASS_SYNTHETIC_ONLY'
    checks['profile_code_identity_matches']=profile['source_sha256']==source_hashes()
    checks['synthetic_states_discarded']=profile.get('debug_states_discarded') is True
    old_changed=git('diff','--name-only',BASE,'--','configs/N46*','configs/SMHT*','report/n46','report/smht',
        'report/research_review_20261017','src/models/smht','baselines/BatteryMFormer')
    checks['archived_scopes_and_vendor_unchanged']=not old_changed;detail['changed_archive_paths']=old_changed.splitlines()
    allowed_prefixes=('scripts/','src/models/hcld/','tests/test_hcld','experiment_packages/hcld_v1/',
                      'report/hcld_v1/','results/hcld_v1/','configs/HCLD')
    changed=git('diff','--name-only',BASE).splitlines()+git('ls-files','--others','--exclude-standard').splitlines()
    unexpected=[p for p in changed if p not in ('.gitignore','.gitattributes','README.md') and not p.startswith(allowed_prefixes)]
    checks['changes_within_new_scope']=not unexpected;detail['unexpected_changed_paths']=unexpected
    forbidden=[p for p in changed if p.lower().endswith(('.pt','.pth','.pkl','.npz','.npy','.ckpt'))]
    checks['no_private_arrays_or_weights_in_delivery']=not forbidden;detail['forbidden_paths']=forbidden
    identity=read_json(REPORT/'BMF_SOURCE_IDENTITY.json')
    checks['pinned_BMF_source_hashes_match']=all(sha(ROOT/path)==value for path,value in identity['local_sha256'].items())
    data=read_json(REPORT/'DATA_READINESS.json');bounds=data['read_boundaries']
    checks['no_C_data_or_inner_outer_scoring']=bounds['new_C_records_materialized']==0 and bounds['inner_future_values_read']==0 and bounds['outer_future_values_read']==0
    experiment=read_json(REPORT/'EXPERIMENT_STATUS.json')
    checks['no_formal_results_claimed']=experiment['source_selected']==experiment['completion_markers']==experiment['verified_formal_completions']==0
    checks['no_fabricated_execution_lock']=not (ROOT/'configs/HCLD_EXECUTION_LOCK.json').exists()
    try:
        require_execution_ready();checks['formal_fit_fails_closed']=False
    except RuntimeError as error:
        checks['formal_fit_fails_closed']=str(error).startswith('BLOCKED_');detail['formal_blocker']=str(error)
    report=dict(status='PASS_PARTIAL_ENGINEERING_DELIVERY' if all(checks.values()) else 'FAIL',
        scientific_status='BLOCKED_MISSING_C_DATA_CONTRACT_NO_P1_EVIDENCE',checks=checks,detail=detail,
        source_sha256=source_hashes(),new_source_debug_fits=0,new_formal_fits=0,new_inner_evaluations=0,new_outer_evaluations=0)
    write_json(REPORT/'DELIVERY_VERIFICATION.json',report)
    print(report['status'],checks)
    if not all(checks.values()):raise SystemExit(1)


if __name__=='__main__':main()
