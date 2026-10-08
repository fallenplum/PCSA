"""Fail-closed staged-file whitelist; never stages files or weights itself."""
import subprocess
import hashlib
from verify_m1_delivery import ROOT,AUDIT,sha,write
def main():
    names=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    allowed_ext={'.json','.csv','.log','.xml','.md','.py','.svg','.pdf','.png'}
    entries={}
    for n in names:
        p=ROOT/n
        assert p.suffix.lower() in allowed_ext,n
        assert n.startswith(('audit/M1_','report/M1_','report/figures/m1_selective_state_audit/',
            'results/m1_selective_state_audit/','results/m1_state_audit_smoke/')) or (n.startswith('scripts/') and 'm1' in n),n
        assert p.stat().st_size<1_000_000,(n,p.stat().st_size)
        staged=subprocess.check_output(['git','show',':'+n],cwd=ROOT)
        entries[n]={'working_file_bytes':p.stat().st_size,'working_file_sha256':sha(p),
            'git_blob_bytes':len(staged),'git_blob_sha256':hashlib.sha256(staged).hexdigest()}
    assert len(entries)>800
    write(AUDIT/'M1_GIT_WHITELIST_AUDIT.json',{'status':'PASS','method':'explicit extension pathspecs, inspected staged index',
        'staged_files':len(entries),'total_bytes':sum(e['git_blob_bytes'] for e in entries.values()),'maximum_file_bytes':max(e['git_blob_bytes'] for e in entries.values()),
        'selected_and_resume_weights_staged':False,'raw_data_or_cache_staged':False,'entries':entries})
    print(f'Whitelist PASS: {len(entries)} files, {sum(e["git_blob_bytes"] for e in entries.values())} bytes, no weights/raw/cache')
if __name__=='__main__': main()
