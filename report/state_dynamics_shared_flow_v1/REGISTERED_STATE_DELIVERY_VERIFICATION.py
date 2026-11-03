"""Verify every immutable diagnostic archive and extract inside its private root."""
from pathlib import Path, PurePosixPath
import sys, tarfile
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.state_dynamics_shared_flow import common as c

m = c.read(c.PRIVATE / 'REGISTERED_STATE_TRANSFER_MANIFEST.json')
assert m['source_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
assert m['diagnostic_script_sha256'] == c.sha(c.REPORT / 'COMPLETE_REGISTERED_STATE_DIAGNOSTICS.py')
archive = ROOT / m['archive']
assert c.sha(archive) == m['archive_sha256']
assert len(m['files']) == 128
base = c.PRIVATE / 'state_diagnostic_completion'
expected = {row['path']: row for row in m['files']}
assert len(expected) == 128
with tarfile.open(archive, 'r:gz') as tar:
    members = tar.getmembers()
    assert len(members) == 128 and {p.name for p in members} == set(expected)
    for member in members:
        relative = PurePosixPath(member.name)
        assert member.isfile() and not relative.is_absolute() and '..' not in relative.parts
        destination = (ROOT / member.name).resolve()
        assert destination.is_relative_to(base.resolve())
        assert member.size == expected[member.name]['bytes']
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            assert c.sha(destination) == expected[member.name]['sha256']
            continue
        with tar.extractfile(member) as stream, destination.open('xb') as output:
            while data := stream.read(4 * 1024 * 1024):
                output.write(data)
    for name, row in expected.items():
        path = ROOT / name
        assert c.sha(path) == row['sha256']
        with np.load(path, allow_pickle=False) as z:
            assert {'lambda_h','lambda_f','mu_h','mu_f','kappa','gate','state','valid',
                    'ids','domains','near','mid','far1000','tail'} == set(z.files)
            assert np.isfinite(z['state']).all() and np.isfinite(z['gate']).all()
            assert np.isfinite(z['lambda_h']).all() and (z['lambda_h'] > 0).all()
c.write(c.PUBLIC / 'REGISTERED_STATE_DIAGNOSTICS_LOCAL_VERIFICATION.json', dict(
    status='PASS', private_archives_verified=128, source_seal_sha256=m['source_seal_sha256'],
    diagnostic_script_sha256=m['diagnostic_script_sha256'],
    private_manifest_sha256=c.sha(c.PRIVATE / 'REGISTERED_STATE_TRANSFER_MANIFEST.json'),
    verifier_sha256=c.sha(Path(__file__)), new_optimizer_updates=0, new_model_forward_calls=0,
    labels_identifiers_and_private_arrays_published=False))
print('REGISTERED_STATE_DIAGNOSTICS_ALL_LOCAL_PASS', flush=True)
