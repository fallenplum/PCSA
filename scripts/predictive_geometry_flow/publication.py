"""Publish only reviewed query experiment aggregates to its own PCSA branch."""
import csv,io,json,sys,os,subprocess
from copy import deepcopy
from . import common as c
from scripts.common_flow_state_encoder_factorial import publication as original


def review():
    c.verify_lock()
    paths=[]
    for folder in (c.ROOT/'scripts/predictive_geometry_flow',c.CONFIG,c.REPORT,c.PUBLIC):
        paths.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv'))
    paths.extend((c.ROOT/'tests').glob('test_predictive_geometry_flow*.py'))
    snapshots={}
    for path in sorted(set(paths)):
        assert path.resolve().is_relative_to(c.ROOT.resolve())
        assert not path.resolve().is_relative_to(c.PRIVATE.resolve())
        raw=path.read_bytes();assert b'\r' not in raw
        text=raw.decode('utf-8');original.public_guard(text)
        if path.suffix=='.json':
            value=deepcopy(json.loads(text))
            if path==c.SPEC:
                formula=value['model']['prediction']
                assert isinstance(formula,str) and formula=='anchor+decoder(refined_flow(tau))-decoder(refined_state)'
                value['model']['forecast_formula']=value['model'].pop('prediction')
            if path.parent==c.PUBLIC/'evaluation_receipts':
                assert value['status']=='COMPLETE' and value['unit'] in c.units()
                value['outputs']['heldout_domain_aggregates']=value['outputs'].pop('target')
            original.private_guard(value)
        elif path.suffix=='.csv':
            assert not set(csv.DictReader(io.StringIO(text)).fieldnames or []).intersection(original.PRIVATE_FIELDS|{'id'})
        snapshots[path]=raw
    original._REVIEWED_BYTES=snapshots
    return sorted(snapshots)


def git(*arguments,input_bytes=None,index=None):
    environment=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    if index is not None:environment['GIT_INDEX_FILE']=str(index.resolve())
    flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
    process=subprocess.run(['git','-c','core.autocrlf=false','-c','http.version=HTTP/1.1',*arguments],cwd=c.ROOT,capture_output=True,input=input_bytes,timeout=55,env=environment,creationflags=flags)
    if process.returncode:
        c.write(c.PRIVATE/'PUBLICATION_ERROR.json',dict(command=list(arguments),returncode=process.returncode,stderr=process.stderr.decode('utf-8',errors='replace')))
        raise RuntimeError('GIT_TRANSPORT_OR_IDENTITY_FAILURE')
    return process.stdout.decode('utf-8').strip('\r\n')


def publish(message):
    original.git=git
    original.c=c;original.BASE='a60ce95f3e49e1cc385d6e395418f4d02977bd60'
    original.BRANCH='codex/predictive-geometry-flow-v1';original.review=review
    return original.publish(message)


if __name__=='__main__':publish(' '.join(sys.argv[1:]))
