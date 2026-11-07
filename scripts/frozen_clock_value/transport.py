"""Authenticated, bounded transfers for the frozen-controller experiment."""
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import tarfile
import time

from . import common as c
from .publication import publish
from scripts.common_flow_state_encoder_factorial import migration_bridge as previous
from scripts.state_dynamics_shared_flow.transport import mkdirs


previous.c = c


class Bridge(previous.Bridge):
    def reconnect(self):
        for attempt in range(6):
            try:
                return super().reconnect()
            except Exception as error:
                c.write(c.PRIVATE / 'SSH_RECONNECT_EVENT.json', dict(
                    attempt=attempt + 1,
                    exception_type=type(error).__name__,
                    new_optimizer_updates=0,
                ))
                if attempt == 5:
                    raise
                time.sleep(5)

    def download(self, relative, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.downloading')
        self.sftp.get_channel().settimeout(60)
        self.sftp.get(self.remote(relative), str(temporary), prefetch=False)
        c.atomic_replace(temporary, destination)


def publish_retry(message):
    for attempt in range(3):
        try:
            publish(message)
            return
        except Exception as error:
            c.write(c.PRIVATE / 'PUBLICATION_PENDING.json', dict(
                attempt=attempt + 1,
                exception_type=type(error).__name__,
                all_local_artifacts_retained=True,
            ))
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def output_layout(unit, phase):
    name = unit['name']
    private = '.cache/' + c.STAGE + '/'
    public = 'results/' + c.STAGE + '/'
    mode = 'train' if phase == 'source' else phase
    public_kind = dict(source='fits', source_diagnostic='source_diagnostic_receipts',
                       evaluate='evaluation_receipts')[phase]
    directories = [private + ('fits/' if phase == 'source' else 'evaluations/') + name]
    if phase == 'source_diagnostic':
        directories.append(private + 'source_clock_diagnostics/' + name)
    if phase == 'evaluate' and unit['action'] == 'new_train':
        directories.append(private + 'base_cache/' + c.base_name(unit) + '/test')
    files = {
        private + 'runtime_actual/' + name + '_' + mode + '.json',
        public + public_kind + '/' + name + '.json',
        public + 'runtime_actual/' + name + '_' + mode + '.json',
        public + 'remote_runtime_receipts/' + name + '_' + phase + '.json',
    }
    return directories, files, public_kind, mode


def download_unit(bridge, unit, phase):
    directories, files, public_kind, mode = output_layout(unit, phase)
    archive = '.cache/' + c.STAGE + '/transfer_archives/' + unit['name'] + '_' + phase + '.tar.gz'
    mkdirs(bridge.sftp, str(PurePosixPath(bridge.remote(archive)).parent))
    inspection = (
        'import pathlib,json\n'
        'root=pathlib.Path.cwd()\n'
        'directories=' + repr(directories) + '\n'
        'files=' + repr(sorted(files)) + '\n'
        'missing=[p for p in directories if not (root/p).is_dir()]\n'
        'missing += [p for p in files if not (root/p).is_file()]\n'
        'print(json.dumps(dict(missing=missing)))\n'
    )
    inspected = json.loads(bridge.python(inspection, 60))
    if inspected['missing']:
        c.write(c.PRIVATE / 'TRANSFER_MISSING_OUTPUT.json', dict(
            unit=unit, phase=phase, missing=inspected['missing'], unix=time.time(),
        ))
        raise RuntimeError('MANDATORY_UNIT_OUTPUT_MISSING_SEE_PRIVATE_RECEIPT')
    bridge.command('cd ' + shlex.quote(bridge.binding['remote_root']) + ' && tar -czf ' +
                   shlex.quote(bridge.remote(archive)) + ' ' +
                   ' '.join(shlex.quote(p) for p in directories + sorted(files)), 300)
    digest = bridge.command('sha256sum ' + shlex.quote(bridge.remote(archive)), 120).split()[0]
    local = c.PRIVATE / 'transfer_archives' / Path(archive).name
    bridge.download(archive, local)
    assert c.sha(local) == digest
    with tarfile.open(local, 'r:gz') as packed:
        members = packed.getmembers()
        assert len(members) <= 20000 and sum(m.size for m in members) <= 4 * 2**30
        seen = set()
        for member in members:
            path = PurePosixPath(member.name)
            relative = path.as_posix().rstrip('/')
            assert not path.is_absolute() and '..' not in path.parts
            assert '\\' not in member.name and ':' not in member.name
            assert relative.casefold() not in seen
            seen.add(relative.casefold())
            assert member.isfile() or member.isdir()
            assert relative in files or any(relative == d or relative.startswith(d + '/')
                                            for d in directories)
            target = c.ROOT / relative
            permitted = c.PRIVATE if relative.startswith('.cache/') else c.PUBLIC
            assert target.resolve().is_relative_to(permitted.resolve())
        for member in members:
            target = c.ROOT / PurePosixPath(member.name).as_posix()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.extracting')
            with packed.extractfile(member) as source, temporary.open('wb') as destination:
                shutil.copyfileobj(source, destination, 1024 * 1024)
            c.atomic_replace(temporary, target)
    receipt_path = c.PUBLIC / public_kind / (unit['name'] + '.json')
    receipt = c.read(receipt_path)
    assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
    assert receipt['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    runtime = c.read(c.PUBLIC / 'remote_runtime_receipts' / (unit['name'] + '_' + phase + '.json'))
    assert runtime['status'] == 'COMPLETE' and runtime['unit'] == unit
    actual = c.read(c.PUBLIC / 'runtime_actual' / (unit['name'] + '_' + mode + '.json'))
    assert actual['status'] == 'COMPLETE' and actual['unit'] == unit
    assert actual['runtime_entry_sha256'] == c.sha(c.ROOT / 'scripts/frozen_clock_value/runtime_entry.py')
    private_actual = c.PRIVATE / 'runtime_actual' / (unit['name'] + '_' + mode + '.json')
    assert c.sha(private_actual) == actual['private_runtime_receipt_sha256']
    if phase == 'source':
        for filename, key in (('selected.pt', 'selected_checkpoint_sha256'),
                              ('last.pt', 'resume_checkpoint_sha256'),
                              ('history.json', 'history_sha256'),
                              ('source_validation.npz', 'validation_archive_sha256')):
            assert c.sha(c.PRIVATE / 'fits' / unit['name'] / filename) == receipt[key]
    elif phase == 'source_diagnostic':
        assert c.sha(c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz') == receipt['source_archive_sha256']
    else:
        for role in ('source', 'target'):
            assert c.sha(c.PRIVATE / 'evaluations' / unit['name'] / (role + '.npz')) == receipt['outputs'][role]['archive_sha256']
    c.write(c.PRIVATE / 'verified_transfers' / (unit['name'] + '_' + phase + '.json'), dict(
        status='PASS', phase=phase, unit=unit, tar_sha256=digest,
        receipt_sha256=c.sha(receipt_path),
    ))
    return receipt
