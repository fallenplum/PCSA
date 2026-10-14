"""Delivery scope and completeness, including immutable parent evidence."""
import subprocess
from pathlib import Path
from n41_common import ROOT,OUT,LOCK,sha,json,jwrite


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    lock=json.loads(LOCK.read_text())
    verification=json.loads((OUT/'DELIVERY_VERIFICATION.json').read_text())
    gate=json.loads((OUT/'MECHANISM_GATE.json').read_text())
    status=json.loads((OUT/'RUN_STATUS.json').read_text())
    assert verification['status']=='PASS' and status['status']=='COMPLETE' and status['entries']==180
    assert gate['outer_test_assessments']==0
    required=['report/n41/N41_MECHANISM_REPORT.md','report/n41/THEORY_AND_LITERATURE.md',
              'report/n41/PRIMARY_SOURCES.json','results/n41/SELECTED_CHECKPOINT_MECHANISM_DIAGNOSTICS.json']
    for name in required:assert (ROOT/name).is_file()
    assert git('branch','--show-current')=='codex/n41-e3-mechanism-validation'
    assert not list((ROOT/'.cache/n40_resume/mechanism').rglob('*.pt'))
    changed=git('diff','--name-only',lock['parent_commit']).splitlines()
    untracked=git('ls-files','--others','--exclude-standard').splitlines()
    def allowed(p):
        return (p in ('.gitignore','.gitattributes','src/models/n41_mechanism.py') or
                p.startswith(('results/n41/','report/n41/','configs/N41')) or
                (p.startswith('scripts/') and p.endswith('.py') and 'n41' in p))
    unexpected=[p for p in changed+untracked if p and not allowed(p)]
    assert not unexpected,('OUT_OF_SCOPE_CHANGES',unexpected)
    forbidden=[p for p in changed+untracked if Path(p).suffix.lower() in ('.pt','.pth','.npz','.npy','.pkl','.pdf')]
    assert not forbidden,('CACHE_OR_DATA_IN_DELIVERY',forbidden)
    primary=json.loads((ROOT/'report/n41/PRIMARY_SOURCES.json').read_text())
    assert all(s['status']=='CAPTURED' for s in primary['sources'])
    selected=json.loads((OUT/'SELECTED_CHECKPOINT_MECHANISM_DIAGNOSTICS.json').read_text())
    assert len(selected)==126
    no_attention=[s['other_nodes_response_soh_pp'] for s in selected if s['cell']=='A4']
    assert len(no_attention)==18 and max(no_attention)==0
    out=dict(verification,branch=git('branch','--show-current'),parent_commit=lock['parent_commit'],
             primary_sources_captured=len(primary['sources']),selected_diagnostics_count=len(selected),
             exact_pointwise_other_node_zero_response=True,no_parent_results_modified=True,
             no_cached_data_or_weights_in_delivery=True,gate=gate['status'])
    jwrite(OUT/'FINAL_DELIVERY_CHECK.json',out)
    print(json.dumps(out))


if __name__=='__main__':
    main()
