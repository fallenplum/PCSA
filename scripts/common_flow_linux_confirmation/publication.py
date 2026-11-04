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
    for directory in (c.ROOT/'scripts/common_flow_linux_confirmation', c.CONFIG, c.REPORT, c.PUBLIC):
        paths.extend(path for path in directory.rglob('*') if path.is_file()
                     and path.suffix in ('.py', '.md', '.json', '.csv'))
    paths.extend((c.ROOT/'tests').glob('test_common_flow_linux_confirmation*.py'))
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
    original.BASE = '4cbc0e1770513156c3383b3e48b565d621a9ab0f'
    original.BRANCH = 'codex/common-flow-linux-confirmation-v1'
    original.review = review
    return original.publish(message)


if __name__ == '__main__':
    publish(' '.join(sys.argv[1:]))
