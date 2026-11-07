"""Share only audit code, tests, nonidentifying aggregates and Chinese report."""
import csv,io,json,os,subprocess
from . import common as c
from scripts.common_flow_state_encoder_factorial import publication as original


def review():
    record=c.read(c.REPORT/'AUDIT_EXECUTION_RECORD.json')
    for relative,digest in record['code_sha256'].items():
        assert c.sha(c.ROOT/relative)==digest
    paths=[]
    for folder in (c.ROOT/'scripts/prefix_cycle_audit',c.PUBLIC,c.REPORT):
        paths.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.csv','.md'))
    paths.extend((c.ROOT/'tests').glob('test_prefix_cycle_audit*.py'))
    snapshots={}
    for path in sorted(set(paths)):
        content=path.read_bytes()
        assert b'\r' not in content
        text=content.decode('utf-8')
        original.public_guard(text)
        if path.suffix=='.json':
            original.private_guard(json.loads(text))
        if path.suffix=='.csv':
            fields=set(csv.DictReader(io.StringIO(text)).fieldnames)
            assert not fields.intersection(original.PRIVATE_FIELDS|{'id'})
        snapshots[path]=content
    original._REVIEWED_BYTES=snapshots
    return sorted(snapshots)


def git(*args,input_bytes=None,index=None):
    environment=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    if index is not None:
        environment['GIT_INDEX_FILE']=str(index.resolve())
    flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
    result=subprocess.run(['git','-c','core.autocrlf=false','-c','http.version=HTTP/1.1',*args],
        cwd=c.ROOT,capture_output=True,input=input_bytes,timeout=55,env=environment,creationflags=flags)
    if result.returncode:
        c.write(c.PRIVATE/'PUBLICATION_ERROR.json',dict(command=list(args),returncode=result.returncode,
            stderr=result.stderr.decode('utf-8',errors='replace')))
        raise RuntimeError('AUDIT_GIT_OPERATION_FAILED')
    return result.stdout.decode('utf-8').strip('\r\n')


def publish():
    original.c=c;original.BASE=c.BASE;original.BRANCH=c.BRANCH
    original.git=git;original.review=review
    return original.publish('Audit provided-record to original-cycle coordinates before strict-prefix reconstruction')


if __name__=='__main__':publish()
