"""Publish only reviewed query experiment aggregates to its own PCSA branch."""
import csv,io,json,sys
from copy import deepcopy
from . import common as c
from scripts.common_flow_state_encoder_factorial import publication as original


def review():
    c.verify_lock()
    paths=[]
    for folder in (c.ROOT/'scripts/pm16_flow_vs_query',c.CONFIG,c.REPORT,c.PUBLIC):
        paths.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv'))
    paths.extend((c.ROOT/'tests').glob('test_pm16_flow_vs_query*.py'))
    snapshots={}
    for path in sorted(set(paths)):
        assert path.resolve().is_relative_to(c.ROOT.resolve())
        assert not path.resolve().is_relative_to(c.PRIVATE.resolve())
        raw=path.read_bytes();assert b'\r' not in raw
        text=raw.decode('utf-8');original.public_guard(text)
        if path.suffix=='.json':
            value=deepcopy(json.loads(text))
            if path==c.SPEC:
                formula=value['model']['query_control'].pop('prediction')
                assert formula=='anchor + query_mlp(features(tau)) - query_mlp(features(0))'
                value['model']['query_control']['prediction_formula']=formula
            if path.parent==c.PUBLIC/'evaluation_receipts':
                assert value['status']=='COMPLETE' and value['unit'] in c.units()
                value['outputs']['heldout_domain_aggregates']=value['outputs'].pop('target')
            original.private_guard(value)
        elif path.suffix=='.csv':
            assert not set(csv.DictReader(io.StringIO(text)).fieldnames or []).intersection(original.PRIVATE_FIELDS|{'id'})
        snapshots[path]=raw
    original._REVIEWED_BYTES=snapshots
    return sorted(snapshots)


def publish(message):
    original.c=c;original.BASE='a292a215310ffc80cbf6cd15291741fcc6ea4c28'
    original.BRANCH='codex/pm16-flow-vs-query-v1';original.review=review
    return original.publish(message)


if __name__=='__main__':publish(' '.join(sys.argv[1:]))
