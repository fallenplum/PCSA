"""Classify exact cleanup targets, preserving unique local assets and corrected evidence."""
import hashlib,json,os,stat,subprocess,collections
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent;OUT=ROOT/'report/cleanup'
REMOVE_WORKTREES=['_m1_selective_state_audit_worktree','_m2_trend_horizon_transfer_worktree','_m4_local_selective_mixing_worktree',
    '_m5_local_gating_worktree','_m6_gate_information_audit_worktree','_m7_local_mixing_oof_worktree',
    '_n34_info_worktree','_n35_dual_axis_worktree','_n36_change_context_worktree','_n37_physical_change_worktree',
    '_n38_multiscale_encoder_worktree','_n39_joint_trajectory_decoder_worktree','_n44_batterymformer_core_worktree',
    '_n44_mechanism_followup_worktree','pcsa_metric_fix_push_worktree']
PROTECTED_BRANCHES={'main','codex/n45-forecast-space-retrieval','codex/m8-cross-architecture-audit',
    'codex/n44-literature-guided-mechanism-screen','codex/li-lodo-anchor-baselines','codex/server-reference-108-final'}
INVALID_DIRS={'_invalid_attempts','invalid_attempts_20260905','_invalid_archive','_unused_cache',
    'seed42_failed_concurrent_20260926_2240','m2_initial_smoke_before_replay_tolerance','m4_initial_cuda_rng_mismatch',
    'm5_initial_aggregate_reference','m6_gate_information_smoke','b6_invalid_pre_audit'}
INVALID_REL=['results/n7r','results/n39/HORIZON_RESULTS_INVALID_SUPPLEMENTAL.csv',
    'results/n34_batch/P1','results/n34_batch/P1_v2_global_rk4','results/n34_batch/P1_v3_matched_controls','results/n34_batch/P2_confirmation']
N45_INVALID_NAMES={'CANDIDATE_ID_AND_FUTURE_DIAGNOSTICS.csv','SIMILARITY_ERROR_CORRELATIONS.csv',
    'INNER_QUERY_SIMILARITY_ERROR.csv','VAL_QUERY_SIMILARITY_ERROR.csv','ALL_SIMILARITY_CORRELATIONS.csv'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def has_reparse_ancestor(path):
    for p in [path,*path.parents]:
        if p==BASE:break
        try:
            if p.lstat().st_file_attributes&0x400:return True
        except OSError:return True
    return False

def files(top):
    stack=[top]
    while stack:
        directory=stack.pop()
        try:
            with os.scandir(directory) as it:entries=list(it)
        except OSError:continue
        for item in entries:
            p=Path(item.path)
            try:s=item.stat(follow_symlinks=False)
            except OSError:continue
            if getattr(s,'st_file_attributes',0)&0x400:continue
            if stat.S_ISDIR(s.st_mode):
                if item.name not in ('.git','.ssh','.aws','.codex','.agents'):stack.append(p)
            elif stat.S_ISREG(s.st_mode):yield p,s

def git(*args,cwd=ROOT,check=True):
    r=subprocess.run(['git','-C',str(cwd),*args],capture_output=True)
    if check and r.returncode:raise RuntimeError(r.stderr.decode(errors='replace'))
    return r

def complete_resume(p):
    if p.name!='resume.pt' or not (p.parent/'selected_model.pt').exists():return False
    for n in ('COMPLETE.json','DONE.json','run_manifest.json'):
        f=p.parent/n
        if not f.exists():continue
        try:
            if str(json.loads(f.read_text(encoding='utf-8-sig')).get('status','')).upper() in ('COMPLETE','COMPLETED','DONE'):return True
        except (ValueError,OSError):pass
    return False

def reason(p):
    rel=p.relative_to(BASE);parts=rel.parts;low=[x.lower() for x in parts]
    if any(x in INVALID_DIRS for x in parts):return 'Explicit invalid/smoke/failed/unused experiment directory'
    for i in range(len(parts)):
        if any('/'.join(parts[i:])==v or '/'.join(parts[i:]).startswith(v+'/') for v in INVALID_REL):return 'Superseded invalid experiment; repaired evidence retained'
    if 'results' in parts and 'n45' in parts and p.name in N45_INVALID_NAMES and 'diagnostics_corrected' not in parts:return 'N45 erroneous supplemental diagnostics replaced by corrected tables'
    if '__pycache__' in parts or '.pytest_cache' in parts:return 'Regenerable Python bytecode/test cache'
    if any(x in low for x in ('n41_literature','n42_literature','n44_literature','n44_bmf_sources')):return 'Temporary downloaded literature/source snapshots; URL/hash receipts retained'
    if any(x.startswith('runtime_benchmark_') for x in low) and ('checkpoints' in parts or p.suffix in ('.safetensors','.pt','.pth')):return 'Performance benchmark model weights; timing and summaries retained'
    if complete_resume(p):return 'Completed fit optimizer/resume state; selected model and metrics retained'
    return None

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    refs=git('for-each-ref','--format=%(refname) %(objectname)','refs/remotes/pcsa').stdout.decode().splitlines()
    remote=[]
    for line in refs:
        name,h=line.split();branch=name.removeprefix('refs/remotes/pcsa/')
        if branch=='HEAD':continue
        remote.append({'branch':branch,'sha':h,'action':'keep' if branch in PROTECTED_BRANCHES else 'archive_tag_then_delete',
            'archive_tag':'archive/2026-10-16/'+branch})
    locals=[]
    for line in git('for-each-ref','--format=%(refname:short) %(objectname)','refs/heads').stdout.decode().splitlines():
        name,h=line.split()
        locals.append({'branch':name,'sha':h,'archive_tag':'archive/local-2026-10-16/'+name})
    delete={};moves=[];worktrees=[];ignored_reparse=[]
    # Exact targets across all visible local copies; no raw-data junction traversal.
    for top in BASE.iterdir():
        if not top.is_dir() or top.name in ('.git','.ssh','.aws','.codex','.agents','_local_research_assets'):continue
        for p,s in files(top):
            why=reason(p)
            if why:delete[str(p)]={'path':str(p),'bytes':s.st_size,'reason':why}
    for name in REMOVE_WORKTREES:
        tree=BASE/name
        if not tree.exists():continue
        status=git('status','--porcelain','--untracked-files=all',cwd=tree).stdout.decode().splitlines()
        assert not any(not line.startswith('??') for line in status),(name,status[:5])
        head=git('rev-parse','HEAD',cwd=tree).stdout.decode().strip()
        # Preserve every remaining nontracked/nonignored unique local asset before removing a worktree.
        extra=git('ls-files','--others','--exclude-standard','-z',cwd=tree).stdout.decode().split('\0')
        extra+=git('ls-files','--others','--ignored','--exclude-standard','-z',cwd=tree).stdout.decode().split('\0')
        for rel in sorted(set(extra)):
            if not rel:continue
            p=tree/rel
            try:s=p.lstat()
            except OSError:continue
            if has_reparse_ancestor(p):ignored_reparse.append(str(p));continue
            if not stat.S_ISREG(s.st_mode) or str(p) in delete:continue
            # Disposable copies of source tree/package validation and frozen fold-cache duplicates.
            rp=Path(rel).parts
            if rp[0]=='cache' and any(t in rel for t in ('package_validation','git_index_replay','portable_evidence_replay','m0_test_dependencies')):
                delete[str(p)]={'path':str(p),'bytes':s.st_size,'reason':'Temporary package/replay validation copy'};continue
            destination=BASE/'_local_research_assets'/name/rel
            assert not destination.exists(),destination
            moves.append({'source':str(p),'destination':str(destination),'bytes':s.st_size})
        worktrees.append({'path':str(tree),'name':name,'head':head,'tracked_files':len(git('ls-files','-z',cwd=tree).stdout.split(b'\0'))-1,
            'archive_tag':'archive/local-2026-10-16/'+git('branch','--show-current',cwd=tree).stdout.decode().strip()})
    # Existing reports from the fixed protocol remain directly available in current checkout.
    for p in list(delete):
        assert str(BASE) in p and Path(p).is_relative_to(BASE)
    plan={'base':str(BASE),'active_checkout':str(ROOT),'parent_commit':'c0c03a1f9ee4951080e4b5cceb727f361e783256',
        'remote_branches':remote,'local_branches':locals,'worktrees_to_remove':worktrees,
        'delete_files':list(delete.values()),'preserve_moves':moves,'reparse_entries_inside_retired_worktrees':ignored_reparse,
        'preserve_policy':['Raw BatteryLife data and data junction targets','Six formal baseline results and selected checkpoints',
            'Valid negative experiments and corrected protocol evidence','Unique nontracked local results, states and corpora'],
        'no_history_rewrite':True,'remote_archives_before_deletion':True}
    (OUT/'CLEANUP_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps({'delete_files':len(delete),'explicit_delete_GiB':sum(r['bytes'] for r in delete.values())/1024**3,
        'preserve_move_files':len(moves),'preserve_move_GiB':sum(r['bytes'] for r in moves)/1024**3,
        'remove_worktrees':len(worktrees),'archive_remote_branches':sum(r['action']!='keep' for r in remote)}))

if __name__=='__main__':main()
