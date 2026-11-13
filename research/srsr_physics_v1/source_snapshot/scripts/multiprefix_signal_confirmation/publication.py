"""Publish the exact reviewed new-study file set, never private artifacts."""
from copy import deepcopy
from pathlib import Path
import os,subprocess,math
from . import common as c
from scripts.causal_delta_bridge.common import public_guard
METRICS={'MAPE','MAE','RMSE','signed_bias','level_MSE','centered_MSE'}
COUNTS={'cells','points'}
WINDOWS={'full','near','mid','far800','far1000','tail'}
EVAL_FIELDS={'status','unit','reused_archives','source_selection_seal_sha256','selected_checkpoint_sha256','outputs','target_used_for_selection','independent_checks','maximum_scoring_difference','maximum_restored_query_encoded_difference','restored_prediction_check','validation_snapshots_replayed','main_prediction_forward_calls','source_analysis_forward_calls','new_optimizer_updates','seconds'}

def scalar_metrics(row,keys):
    assert set(row)==keys
    for key in METRICS:
        value=row[key];assert value is None or (type(value) in (int,float) and math.isfinite(value))
    for key in COUNTS:assert type(row[key]) is int and row[key]>=0

BRANCH='codex/multiprefix-signal-confirmation-v1'
BASE='cbc5399b4471bee8484879809afe8375c0e00051'
REMOTE='https://github.com/fallenplum/PCSA.git'

def allowed():
    paths=[c.ROOT/'.gitignore']
    for root in [c.ROOT/'scripts/multiprefix_signal_confirmation',c.REPORT,c.PUBLIC]:
        paths += [p for p in root.rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv')]
    paths += list((c.ROOT/'tests').glob('test_multiprefix_signal_confirmation*.py'))+list((c.ROOT/'tests').glob('test_multiprefix_runtime_guards.py'))
    return sorted(set(paths))

def review():
    known={u['name']:u for u in c.units()};paths=allowed()
    for p in paths:
        raw=p.read_bytes();assert b'\r' not in raw,p
        public_guard(raw.decode('utf-8'))
        if p.suffix!='.json':continue
        value=c.read(p)
        if p.parent==c.PUBLIC/'evaluation_receipts':
            assert set(value)==EVAL_FIELDS
            assert value['unit']==known[p.stem] and value['status']=='COMPLETE'
            assert value['new_optimizer_updates']==0 and value['target_used_for_selection'] is False
            assert set(value['outputs'])=={'source','target'}
            for block in value['outputs'].values():
                assert set(block)=={'scoring','archive_sha256','cells'}
                assert set(block['scoring'])==WINDOWS
                for row in block['scoring'].values():
                    scalar_metrics(row,METRICS|COUNTS|{'sources','source_count','point_MAPE'})
                    assert row['source_count']==len(row['sources'])
                    for source in row['sources'].values():scalar_metrics(source,METRICS|COUNTS)
            value=deepcopy(value);value['outputs']['heldout_domain_aggregates']=value['outputs'].pop('target')
        public_guard(value)
    return paths

def git(*args):
    p=subprocess.run(['git','-c','core.autocrlf=false','-c','http.version=HTTP/1.1',*args],cwd=c.ROOT,capture_output=True,text=True,timeout=55,env=dict(os.environ,GIT_TERMINAL_PROMPT='0'))
    if p.returncode:
        c.write(c.PRIVATE/'PUBLICATION_ERROR.json',dict(command=list(args),returncode=p.returncode,stderr=p.stderr))
        raise RuntimeError('GIT_TRANSPORT_OR_IDENTITY_FAILURE')
    return p.stdout.strip()

def publish(message):
    assert git('branch','--show-current')==BRANCH
    git('merge-base','--is-ancestor',BASE,'HEAD')
    relative=[p.relative_to(c.ROOT).as_posix() for p in review()]
    changes=set(git('diff','--name-only').splitlines())|set(git('diff','--cached','--name-only').splitlines())
    assert not changes-set(relative),'UNREVIEWED_TRACKED_CHANGE'
    path=c.PRIVATE/'REVIEWED_GIT_PATHSPEC.bin';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(('\0'.join(relative)+'\0').encode('utf-8'))
    git('--literal-pathspecs','add','--pathspec-from-file='+str(path),'--pathspec-file-nul')
    if git('diff','--cached','--name-only'):git('commit','-m','research: '+message)
    head=git('rev-parse','HEAD');git('push',REMOTE,head+':refs/heads/'+BRANCH)
    assert git('ls-remote','--heads',REMOTE,'refs/heads/'+BRANCH).split()[0]==head
    c.write(c.PRIVATE/'PUBLICATION_RECEIPT.json',dict(status='PUSHED_VERIFIED',commit=head,remote_sha=head,branch=BRANCH,shared_files=len(relative)))
    print('PUSHED_VERIFIED',head,flush=True)

if __name__=='__main__':
    import sys
    publish(' '.join(sys.argv[1:]))
