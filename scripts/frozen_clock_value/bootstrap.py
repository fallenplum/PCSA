"""Prepare an isolated remote package using authenticated existing data."""
import json
import re
import zipfile

from . import common as c
from scripts.state_dynamics_shared_flow.transport import mkdirs


def bootstrap(bridge):
    paths = set()
    for directory in (c.ROOT / 'scripts/frozen_clock_value', c.CONFIG, c.REPORT):
        paths.update(p for p in directory.rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.md', '.json'))
    paths.update((c.ROOT / 'tests').glob('test_frozen_clock*.py'))
    paths.update(p for p in c.PUBLIC.glob('*.json') if p.name.endswith('AUTHENTICATION.json'))
    for directory in (c.PRIVATE / 'base_models', c.PRIVATE / 'initializations'):
        paths.update(p for p in directory.rglob('*') if p.is_file())
    for name in ('BASE_BINDINGS.json', 'INITIALIZER_BINDINGS.json'):
        paths.add(c.PRIVATE / name)
    archive = c.PRIVATE / 'bootstrap.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
        for path in sorted(paths):
            assert path.resolve().is_relative_to(c.ROOT.resolve())
            output.write(path, path.relative_to(c.ROOT).as_posix())
    mkdirs(bridge.sftp, bridge.binding['remote_root'])
    relative_archive = '.cache/' + c.STAGE + '/bootstrap.zip'
    bridge.upload(archive, relative_archive)
    source = '''import pathlib,zipfile,hashlib,json,shutil
root=pathlib.Path.cwd()
old=pathlib.Path(OLD_ROOT)
for name in ('scripts','src','configs','report','results','tests'):
    origin=old/name
    if origin.is_dir():
        shutil.copytree(origin,root/name,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
archive=root/ARCHIVE
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA
with zipfile.ZipFile(archive) as bundle:
    for item in bundle.infolist():
        p=pathlib.PurePosixPath(item.filename)
        assert not p.is_absolute() and '..' not in p.parts
        assert ':' not in item.filename and '\\\\' not in item.filename
    bundle.extractall(root)
private=root/'.cache'/STAGE
def read(path):return json.loads(pathlib.Path(path).read_text())
def write(path,value):pathlib.Path(path).write_text(json.dumps(value,sort_keys=True,indent=2)+'\\n')
write(private/'DATA_BINDINGS.json',read(old/'.cache/normalized_clock_flow_v1/DATA_BINDINGS.json'))
aux={fold:LEGACY_ROOT+'/.cache/state_dynamics_shared_flow_v1/data/'+fold+'/aux_support.npz'
     for fold in FOLDS}
write(private/'AUXILIARY_BINDINGS.json',aux)
from scripts.frozen_clock_value import common as c
assert c.ROOT==root and len(c.units())==24
for unit in c.units():
    binding=c.base_binding(unit)
    for field,key in (('selected_path','selected_checkpoint_sha256'),
                      ('source_archive','source_archive_sha256'),
                      ('target_archive','target_archive_sha256'),
                      ('fit_receipt_path','fit_receipt_sha256')):
        assert c.sha(binding[field])==binding[key]
for seed in c.SEEDS:
    binding=c.initializer_binding(seed)
    assert binding['archive_path'].is_file() and binding['base_archive_path'].is_file()
print('FNC_REMOTE_PACKAGE_EIGHT_BASES_AND_FIXED_DATA_BINDINGS_AUTHENTICATED')
'''
    replacements = dict(
        OLD_ROOT=repr(bridge.binding['normalized_clock_remote_root']),
        ARCHIVE=repr(relative_archive),
        ARCHIVE_SHA=repr(c.sha(archive)),
        STAGE=repr(c.STAGE),
        LEGACY_ROOT=repr(bridge.binding['historical_roots']['legacy_root']),
        FOLDS=repr(c.FOLDS),
    )
    for key, value in replacements.items():
        source = re.sub(r'\b' + key + r'\b', lambda match: value, source)
    result = bridge.python(source, 300)
    print(result, flush=True)
    c.write(c.PRIVATE / 'REMOTE_BOOTSTRAP_RECEIPT.json', dict(
        status='PASS', bootstrap_archive_sha256=c.sha(archive),
        inherited_source_inputs_reused=True, raw_VIQ_uploads=0,
        optimizer_updates=0, neural_forward_calls=0,
    ))
