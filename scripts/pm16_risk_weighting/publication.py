"""Publish only this bounded stage through the existing isolated Git writer."""
from copy import deepcopy
import csv
import io
import json
import sys

from . import common as c
from scripts.common_flow_state_encoder_factorial import publication as original


def review():
    c.verify_lock()
    paths = []
    for directory in (c.ROOT/'scripts/pm16_risk_weighting', c.CONFIG, c.REPORT, c.PUBLIC):
        paths.extend(path for path in directory.rglob('*') if path.is_file()
                     and path.suffix in ('.py', '.md', '.json', '.csv'))
    paths.extend((c.ROOT/'tests').glob('test_pm16_risk_weighting*.py'))
    snapshots = {}
    for path in sorted(set(paths)):
        assert path.resolve().is_relative_to(c.ROOT.resolve())
        assert not path.resolve().is_relative_to(c.PRIVATE.resolve())
        raw = path.read_bytes()
        assert b'\r' not in raw, 'PUBLIC_UTF8_LF_REQUIRED'
        text = raw.decode('utf-8')
        original.public_guard(text)
        if path.suffix == '.json':
            value = deepcopy(json.loads(text))
            if path == c.REPORT/'EXPERIMENT_LOCK.json':
                identity=value.pop('weights')
                assert set(identity)==set(c.FOLDS)
                for fold,row in identity.items():
                    assert set(row)=={'archive_sha256','receipt_sha256'}
                    original.digest(row['archive_sha256']);original.digest(row['receipt_sha256'])
                    assert row['archive_sha256']==c.sha(c.PRIVATE/'weights'/(fold+'.npz'))
                    assert row['receipt_sha256']==c.sha(c.PUBLIC/'weights'/(fold+'.json'))
                value['source_risk_coefficient_identity']=identity
            if path == c.PUBLIC/'P0_ACCEPTANCE.json':
                identity=value.pop('weights')
                assert set(identity)==set(c.FOLDS)
                for fold,row in identity.items():
                    assert row==c.read(c.PUBLIC/'weights'/(fold+'.json'))
                    original.private_guard(row)
                value['source_risk_coefficient_identity']=identity
            if path.parent == c.PUBLIC/'evaluation_receipts':
                assert value['status'] == 'COMPLETE' and value['unit'] in c.units()
                value['outputs']['heldout_domain_aggregates'] = value['outputs'].pop('target')
            original.private_guard(value)
        elif path.suffix == '.csv':
            fields = csv.DictReader(io.StringIO(text)).fieldnames or []
            assert not set(fields).intersection(original.PRIVATE_FIELDS | {'id'})
        snapshots[path] = raw
    original._REVIEWED_BYTES = snapshots
    return sorted(snapshots)


def publish(message):
    original.c = c
    original.BASE = '6e08b59ff1d58267c68c5c781343dd33de604a53'
    original.BRANCH = 'codex/pm16-risk-weighting-v1'
    original.review = review
    return original.publish(message)


if __name__ == '__main__':
    publish(' '.join(sys.argv[1:]))
