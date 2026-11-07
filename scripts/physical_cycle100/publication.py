"""Publish only this stage's code, nonidentifying aggregates and deferred report."""
import csv
import io
import json

from . import common as c
from scripts.prefix_cycle_audit import publication as prior
from scripts.common_flow_state_encoder_factorial import publication as original


def review():
    record = c.read(c.REPORT / 'DEFERRED_EXECUTION_RECORD.json')
    for field in ('code_sha256', 'aggregate_and_config_sha256'):
        for relative, expected in record[field].items():
            assert c.sha(c.ROOT / relative) == expected
    assert c.sha(c.REPORT / 'FINAL_DEFERRED_REPORT.md') == record['final_report_sha256']
    paths = []
    for folder in (c.ROOT / 'scripts/physical_cycle100', c.CONFIG, c.PUBLIC, c.REPORT):
        paths.extend(p for p in folder.rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.json', '.csv', '.md'))
    paths.extend((c.ROOT / 'tests').glob('test_physical_cycle100*.py'))
    snapshots = {}
    for path in sorted(set(paths)):
        assert path.resolve().is_relative_to(c.ROOT.resolve())
        assert not path.resolve().is_relative_to(c.PRIVATE.resolve())
        content = path.read_bytes()
        assert b'\r' not in content
        text = content.decode('utf-8')
        original.public_guard(text)
        if path.suffix == '.json':
            original.private_guard(json.loads(text))
        if path.suffix == '.csv':
            fields = set(csv.DictReader(io.StringIO(text)).fieldnames or [])
            assert not {field.lower() for field in fields}.intersection(original.PRIVATE_FIELDS | {'id'})
        snapshots[path] = content
    original._REVIEWED_BYTES = snapshots
    return sorted(snapshots)


def publish():
    prior.c = c
    original.c, original.BASE, original.BRANCH = c, c.BASE, c.BRANCH
    original.git, original.review = prior.git, review
    return original.publish('Archive strict physical-cycle recovery as deferred with fixed cohort and closed training gate')


if __name__ == '__main__':
    publish()
