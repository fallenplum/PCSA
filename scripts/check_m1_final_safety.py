"""M1-only scope and original corpus/split hashes; reads no target values."""
import subprocess
from verify_m1_delivery import ROOT,AUDIT,read,write,sha,audit

def git(*args): return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def main():
    audit(False); parent=read(AUDIT/'M1_GIT_PROVENANCE.json')['baseline_head']
    p0=read(AUDIT/'M1_PREFLIGHT.json'); execution=read(AUDIT/'M1_EXECUTION_SOURCE_COMMIT.json')
    assert git('rev-parse','main')==read(AUDIT/'M1_GIT_PROVENANCE.json')['local_main_head_observed_at_final_audit']
    last_main=git('reflog','show','main','-1','--date=iso')
    assert '2026-09-24 02:11:36 +0800' in last_main
    assert git('rev-parse','codex/m0-anchored-mamba2-fair-revalidation')==parent
    changed=set(git('diff',parent,'--name-only').splitlines())|set(git('ls-files','--others','--exclude-standard').splitlines())
    def allowed(n):
        return n in ('.gitattributes','.gitignore','THIRD_PARTY_M1.md','licenses/MAMBA_APACHE_2_0.txt') or n.startswith((
            'audit/M1_','report/M1_','report/figures/m1_selective_state_audit/','results/m1_selective_state_audit/',
            'results/m1_state_audit_smoke/','configs/M1_','src/models/m1_state_audit/')) or (n.startswith(('scripts/','tests/')) and 'm1' in n)
    assert all(allowed(n) for n in changed),[n for n in changed if not allowed(n)]
    for n,h in p0['source_sha256'].items():
        committed=subprocess.check_output(['git','show',execution['head']+':'+n],cwd=ROOT)
        import hashlib
        assert hashlib.sha256(committed).hexdigest()==h,'executed source differs from preregistered commit: '+n
    corpus=ROOT.parent/'battery-tsfm-bdtf-paper/data/paper_canonical_data_v1'
    assert sha(corpus/'corpus.npz')==p0['lineage']['HUST']['corpus_sha256']
    for f,lineage in p0['lineage'].items():
        assert sha(corpus/f'splits/li_lodo/{f}.json')==lineage['split_sha256']
        old=read(AUDIT/'M0_DATA_LINEAGE.json')['folds'][f]
        for k in ('corpus_sha256','split_sha256','statistics_sha256','split_id_hashes','source_only_indices_sha256'):
            assert lineage[k]==old[k]
    assert read(AUDIT/'M1_RESUME_REPLAY_AUDIT.json')['status']=='PASS'
    write(AUDIT/'M1_FINAL_SCOPE_AND_DATA_AUDIT.json',{'status':'PASS','parent_commit':parent,
        'execution_source_commit':execution['head'],'M0_ref_unchanged':True,'local_main_no_M1_period_reflog_update':True,
        'local_main_reflog_evidence':last_main,'remote_main_verified_separately_in_release':True,'changed_paths_checked':sorted(changed),
        'executed_source_bytes_equal_pretraining_commit':True,'canonical_corpus_and_split_hashes_match_preflight':True,
        'normalization_and_source_indices_equal_M0':True,'raw_labels_evaluated_by_this_check':False,
        'outer_test':'SEALED_NOT_RUN','Na_Zn':'NOT_RUN','P2':'NOT_RUN_UPSTREAM_GATE_FAILED'})
    print('M1 scope, pretraining source bytes, unchanged M0/main and original data hashes PASS')
if __name__=='__main__': main()
