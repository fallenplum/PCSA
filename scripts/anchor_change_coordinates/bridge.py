"""Return 16 complete fits and 32 evaluations; publish reviewed aggregates.

Credentials stay in process memory. Tar files are temporary transport objects;
extracted checkpoints, histories, snapshots, labels and masks are retained.
"""
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import argparse
import base64
import getpass
import hashlib
import json
import os
import re
import shlex
import stat
import sys
import tarfile
import tempfile
import time
from . import common as c
from .publication import publish, validate_diagnostic_receipt
from scripts.state_dynamics_shared_flow.transport import connect, execute

REMOTE_TEMP = '/dev/shm/pcsa_anchorcoord_transfer_archives'
LOCAL_TEMP = Path(tempfile.gettempdir()) / 'pcsa_anchorcoord_transfer_archives'
UNIT_PATTERN = re.compile(r'(HUST|RWTH|ISU_ILCC|MATR)_(O|P)-(COORD|BOTH)_seed(3407|2024)')
SUFFIXES = {'.py', '.json', '.md', '.csv'}


def require_unit(name, kind):
    assert isinstance(name, str) and UNIT_PATTERN.fullmatch(name), 'INVALID_TRANSFER_UNIT'
    assert kind in ('fits', 'evaluations'), 'UNREGISTERED_TRANSFER_KIND'
    unit = next((unit for unit in c.units() if unit['name'] == name), None)
    assert unit is not None and (kind != 'fits' or unit['action'] == 'new_train')
    return unit


@contextmanager
def bridge_lock():
    path = c.PRIVATE / 'LOCAL_BRIDGE_LOCK'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            if handle.tell() == 0:
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def walk(sftp, root):
    for entry in sftp.listdir_attr(root):
        assert entry.filename not in ('', '.', '..') and '/' not in entry.filename and '\\' not in entry.filename
        path = root + '/' + entry.filename
        if stat.S_ISDIR(entry.st_mode):
            yield from walk(sftp, path)
        else:
            assert stat.S_ISREG(entry.st_mode), 'REMOTE_METADATA_SYMLINK_OR_SPECIAL_FILE'
            yield path


def get_file(sftp, remote, local, immutable=False):
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    temporary = local.with_name(local.name + '.download')
    sftp.get(remote, str(temporary))
    if immutable and local.exists():
        assert c.sha(local) == c.sha(temporary), 'IMMUTABLE_LOCAL_IDENTITY_CHANGED'
        temporary.unlink()
    else:
        c.atomic_replace(temporary, local)


def sync_metadata(sftp, remote):
    records = []
    for relative_root in ('results/' + c.STAGE, 'report/' + c.STAGE):
        for remote_path in walk(sftp, remote + '/' + relative_root):
            relative = PurePosixPath(remote_path[len(remote)+1:])
            assert not relative.is_absolute() and '..' not in relative.parts
            if relative.suffix not in SUFFIXES:
                continue
            text = relative.as_posix()
            priority = 0 if text.startswith('results/' + c.STAGE + '/fits/') else 2
            if relative.name == 'SOURCE_SELECTIONS_SEALED.json':
                priority = 1
            if text.startswith('results/' + c.STAGE + '/evaluation_receipts/'):
                priority = 3
            if text.startswith('results/' + c.STAGE + '/diagnostic_receipts/') and relative.stem.endswith('_heldout'):
                priority = 3
            if relative.name == 'COMPLETE.json':
                priority = 4
            records.append((priority, text, remote_path))
    frozen = {'EXPERIMENT_LOCK.json', 'SUPPLIED_SPEC.json', 'TASK_SPEC.md',
        'INITIALIZATION_AUTHENTICATION.json', 'INPUT_REUSE_AUTHENTICATION.json',
        'REUSE_AUTHENTICATION.json', 'SOURCE_SELECTIONS_SEALED.json', 'COMPLETE.json'}
    for priority, relative, remote_path in sorted(records):
        if priority == 3:
            c.verify_source_seal()
        local = c.ROOT / Path(relative)
        immutable = (local.name in frozen or local.parent == c.PUBLIC / 'fits'
                     or local.parent == c.PUBLIC / 'evaluation_receipts'
                     or local.parent == c.PUBLIC / 'diagnostic_receipts')
        get_file(sftp, remote_path, local, immutable=immutable)
    c.verify_lock()


def validate_members(members, kind, name):
    """Reject links, traversal, duplicates and files outside this exact unit."""
    require_unit(name, kind)
    prefix = PurePosixPath('.cache') / c.STAGE / kind / name
    seen, size = set(), 0
    for member in members:
        text = member.name
        assert isinstance(text, str) and '\\' not in text and ':' not in text and '\0' not in text
        path = PurePosixPath(text)
        assert member.isfile() and not path.is_absolute() and '..' not in path.parts
        assert text == path.as_posix() and path.is_relative_to(prefix) and path != prefix
        assert text not in seen, 'DUPLICATE_TAR_MEMBER'
        seen.add(text)
        assert type(member.size) is int and member.size >= 0
        size += member.size
        assert size <= 16 * 1024**3, 'UNEXPECTED_TRANSFER_EXPANDED_SIZE'
        destination = (c.ROOT / Path(text)).resolve()
        assert destination.is_relative_to((c.PRIVATE / kind / name).resolve())
    assert seen, 'EMPTY_COMPLETED_UNIT_ARCHIVE'
    return len(seen)


def core_identity(name, kind):
    unit = require_unit(name, kind)
    folder = 'fits' if kind == 'fits' else 'evaluation_receipts'
    receipt_path = c.PUBLIC / folder / (name + '.json')
    receipt = c.read(receipt_path)
    assert receipt['unit'] == unit and receipt['status'] == 'COMPLETE'
    assert receipt['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    root = c.PRIVATE / kind / name
    verified = {}
    if kind == 'fits':
        entries = (('selected.pt', 'selected_checkpoint_sha256'),
                   ('last.pt', 'resume_checkpoint_sha256'),
                   ('history.json', 'history_sha256'),
                   ('source_validation.npz', 'validation_archive_sha256'))
        for filename, key in entries:
            assert c.sha(root / filename) == receipt[key]
            verified[filename] = receipt[key]
        assert len(list((root / 'steps').glob('*.json'))) == receipt['attempts']
    else:
        c.verify_source_seal()
        assert receipt['source_selection_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
        for role in ('source', 'target'):
            filename = role + '.npz'
            expected = receipt['outputs'][role]['archive_sha256']
            assert c.sha(root / filename) == expected
            assert (root / (role + '_cells.json')).is_file()
            verified[filename] = expected
    return verified


def archive_download(client, sftp, remote, name, kind, remote_python):
    require_unit(name, kind)
    receipt_folder = 'fits' if kind == 'fits' else 'evaluation_receipts'
    receipt_path = c.PUBLIC / receipt_folder / (name + '.json')
    receipt_sha = c.sha(receipt_path)
    marker = c.PRIVATE / 'bridge_receipts' / (kind + '_' + name + '.json')
    if marker.exists():
        prior = c.read(marker)
        assert prior['status'] == 'DOWNLOADED_HASH_VERIFIED' and prior['unit'] == name and prior['kind'] == kind
        assert prior['receipt_sha256'] == receipt_sha, 'COMPLETED_TRANSFER_RECEIPT_CHANGED'
        return False
    # Constants are encoded as Python values, then the complete command is
    # shell-quoted. No shell interpolation is performed on paths or unit names.
    code = '''from pathlib import Path
import hashlib,json,os,tarfile
root=Path(REMOTE)
private=root/'.cache'/STAGE
folder=private/KIND/UNIT
receipt=root/'results'/STAGE/('fits' if KIND=='fits' else 'evaluation_receipts')/(UNIT+'.json')
assert folder.is_dir() and folder.resolve().is_relative_to(private.resolve())
out=Path(TEMP)/(KIND+'_'+UNIT+'.tar.gz')
out.parent.mkdir(parents=True,exist_ok=True)
if not out.exists():
 temporary=out.with_name(out.name+'.tmp')
 with tarfile.open(temporary,'w:gz',compresslevel=1) as archive:
  for path in sorted(folder.rglob('*')):
   if path.is_file():
    assert not path.is_symlink() and path.resolve().is_relative_to(folder.resolve())
    archive.add(path,arcname=path.relative_to(root).as_posix(),recursive=False)
 os.replace(temporary,out)
def sha(path):
 digest=hashlib.sha256()
 with path.open('rb') as handle:
  for chunk in iter(lambda:handle.read(4194304),b''):digest.update(chunk)
 return digest.hexdigest()
print(json.dumps(dict(archive=str(out),sha256=sha(out),bytes=out.stat().st_size,receipt_sha256=sha(receipt))))
'''
    header = '\n'.join(key + '=' + repr(value) for key, value in dict(
        REMOTE=remote, STAGE=c.STAGE, KIND=kind, UNIT=name, TEMP=REMOTE_TEMP).items()) + '\n'
    payload = base64.b64encode((header + code).encode('utf-8')).decode('ascii')
    assert isinstance(remote_python, str) and remote_python.startswith('/')
    command = shlex.quote(remote_python) + ' -c ' + shlex.quote("import base64;exec(base64.b64decode('" + payload + "'))")
    status, output, error = execute(client, command, timeout=240)
    assert status == 0, 'REMOTE_UNIT_ARCHIVE_CREATION_FAILED'
    record = json.loads(output)
    expected_remote = REMOTE_TEMP + '/' + kind + '_' + name + '.tar.gz'
    assert set(record) == {'archive', 'sha256', 'bytes', 'receipt_sha256'}
    assert record['archive'] == expected_remote and record['receipt_sha256'] == receipt_sha
    assert type(record['bytes']) is int and record['bytes'] > 0
    assert isinstance(record['sha256'], str) and re.fullmatch('[0-9a-f]{64}', record['sha256'])
    downloaded = LOCAL_TEMP / (kind + '_' + name + '.tar.gz')
    get_file(sftp, record['archive'], downloaded)
    assert downloaded.stat().st_size == record['bytes'] and c.sha(downloaded) == record['sha256']
    with tarfile.open(downloaded, 'r:gz') as archive:
        members = archive.getmembers()
        member_count = validate_members(members, kind, name)
        archive.extractall(c.ROOT, members=members)
    verified = core_identity(name, kind)
    c.write(marker, dict(status='DOWNLOADED_HASH_VERIFIED', unit=name, kind=kind,
        **record, member_count=member_count, verified_core_files=verified,
        private_entity_artifacts_retained=True, temporary_archive_cleanup_permitted=True))
    # Delete only our exact verified tar transport objects, after the durable
    # marker and complete entity files exist. Never recursively remove folders.
    assert downloaded.parent.resolve() == LOCAL_TEMP.resolve()
    downloaded.unlink()
    try:
        sftp.remove(expected_remote)
    except FileNotFoundError:
        pass
    return True


def diagnostic_identity(name, role):
    assert role in ('source', 'heldout'), 'UNREGISTERED_DIAGNOSTIC_ROLE'
    return require_unit(name, 'evaluations')


def diagnostic_download(sftp, remote, name, role):
    unit = diagnostic_identity(name, role)
    if role == 'heldout':
        c.verify_source_seal()
    stem = name + '_' + role
    receipt_path = c.PUBLIC / 'diagnostic_receipts' / (stem + '.json')
    value = c.read(receipt_path)
    validate_diagnostic_receipt(value, unit, role, c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'))
    receipt_sha = c.sha(receipt_path)
    marker = c.PRIVATE / 'bridge_receipts' / ('diagnostics_' + stem + '.json')
    if marker.exists():
        prior = c.read(marker)
        assert prior['unit'] == name and prior['role'] == role and prior['receipt_sha256'] == receipt_sha
        assert prior['status'] == ('DOWNLOADED_HASH_VERIFIED' if value['status'] == 'COMPLETE' else 'NA_NO_ARCHIVE')
        return prior['status']
    path = c.PRIVATE / 'diagnostics' / (stem + '.npz')
    if value['status'] != 'COMPLETE':
        assert not path.exists(), 'NA_DIAGNOSTIC_CONTRADICTS_EXISTING_ARCHIVE'
        c.write(marker, dict(status='NA_NO_ARCHIVE', unit=name, role=role,
            kind='diagnostics', receipt_sha256=receipt_sha, archive_sha256=None,
            reason='authenticated_checkpoint_unavailable;no_retraining_or_zero_imputation'))
        return 'NA_NO_ARCHIVE'
    remote_path = remote + '/.cache/' + c.STAGE + '/diagnostics/' + stem + '.npz'
    get_file(sftp, remote_path, path, immutable=True)
    assert c.sha(path) == value['archive_sha256'], 'DIAGNOSTIC_ARCHIVE_SHA_MISMATCH'
    c.write(marker, dict(status='DOWNLOADED_HASH_VERIFIED', unit=name, role=role,
        kind='diagnostics', receipt_sha256=receipt_sha, archive_sha256=value['archive_sha256'],
        bytes=path.stat().st_size, array_decodes=0, private_entity_artifact_retained=True))
    return 'DOWNLOADED_HASH_VERIFIED'


def run(host, port, user, password, remote, remote_python):
    assert isinstance(remote, str) and remote.startswith('/') and not any(x in remote for x in ('\n', '\r', '\0'))
    remote = remote.rstrip('/')
    previous = None
    with bridge_lock():
        while True:
            client = None
            try:
                client = connect(host, port, user, password)
                sftp = client.open_sftp()
                sync_metadata(sftp, remote)
                units = c.units()
                new = {unit['name'] for unit in units if unit['action'] == 'new_train'}
                all_names = {unit['name'] for unit in units}
                fitnames = {path.stem for path in (c.PUBLIC / 'fits').glob('*.json')}
                evalnames = {path.stem for path in (c.PUBLIC / 'evaluation_receipts').glob('*.json')}
                assert len(new) == 16 and len(all_names) == 32 and fitnames <= new and evalnames <= all_names
                for name in sorted(fitnames):
                    if archive_download(client, sftp, remote, name, 'fits', remote_python):
                        print('LOCAL_FIT_ARCHIVED', name, flush=True)
                for name in sorted(evalnames):
                    if archive_download(client, sftp, remote, name, 'evaluations', remote_python):
                        print('LOCAL_EVALUATION_ARCHIVED', name, flush=True)
                expected_diagnostics = {name + '_' + role for name in all_names for role in ('source', 'heldout')}
                diagnostic_names = {path.stem for path in (c.PUBLIC / 'diagnostic_receipts').glob('*.json')}
                assert diagnostic_names <= expected_diagnostics
                diagnostic_complete, diagnostic_na = 0, 0
                for stem in sorted(diagnostic_names):
                    name, role = stem.rsplit('_', 1)
                    state = diagnostic_download(sftp, remote, name, role)
                    diagnostic_complete += int(state == 'DOWNLOADED_HASH_VERIFIED')
                    diagnostic_na += int(state == 'NA_NO_ARCHIVE')
                for relative in ('SCHEDULER_EVENTS_train.json', 'SCHEDULER_EVENTS_evaluate.json', 'preflight/pytest.txt'):
                    try:
                        get_file(sftp, remote + '/.cache/' + c.STAGE + '/' + relative, c.PRIVATE / relative)
                    except FileNotFoundError:
                        pass
                progress = {path.relative_to(c.ROOT).as_posix(): c.sha(path) for path in
                    list((c.PUBLIC / 'fits').glob('*.json')) + list((c.PUBLIC / 'evaluation_receipts').glob('*.json'))
                    + list((c.PUBLIC / 'diagnostic_receipts').glob('*.json'))}
                for name in ('SOURCE_SELECTIONS_SEALED.json', 'COMPLETE.json'):
                    path = c.PUBLIC / name
                    if path.exists():
                        progress[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
                stamp = hashlib.sha256(json.dumps(progress, sort_keys=True).encode('utf-8')).hexdigest()[:12]
                if progress and stamp != previous:
                    publish('Anchor coordinates milestone ' + stamp)
                    previous = stamp
                c.write(c.PRIVATE / 'LOCAL_BRIDGE_STATUS.json', dict(status='SYNCED',
                    completed_fits=len(fitnames), completed_evaluations=len(evalnames),
                    completed_diagnostic_archives=diagnostic_complete, unavailable_diagnostics=diagnostic_na,
                    last_sync_unix=time.time(), milestone=stamp))
                if (c.PUBLIC / 'COMPLETE.json').exists():
                    assert fitnames == new and evalnames == all_names
                    assert diagnostic_names == expected_diagnostics and diagnostic_complete + diagnostic_na == 64
                    c.verify_source_seal()
                    # The final report and outputs must be the immutable server
                    # versions, not a locally regenerated approximation.
                    sync_metadata(sftp, remote)
                    complete = c.read(c.PUBLIC / 'COMPLETE.json')
                    assert complete['status'] == 'COMPLETE_VERIFIED'
                    for row in complete['outputs']:
                        relative = PurePosixPath(row['path'])
                        assert not relative.is_absolute() and '..' not in relative.parts
                        path = (c.ROOT / Path(relative.as_posix())).resolve()
                        assert path.is_relative_to(c.PUBLIC.resolve()) or path.is_relative_to(c.REPORT.resolve())
                        assert c.sha(path) == row['sha256']
                    c.write(c.PRIVATE / 'LOCAL_BRIDGE_COMPLETE.json', dict(
                        status='ALL_COMPLETED_UNIT_ARCHIVES_LOCAL', fits=16, evaluations=32,
                        private_fit_and_evaluation_entities_retained=True,
                        diagnostic_archives=diagnostic_complete, diagnostic_unavailable=diagnostic_na,
                        diagnostic_receipts=64, diagnostics_or_cutoff_transfers=diagnostic_complete,
                        cutoff_transfers=0, complete_receipt_sha256=c.sha(c.PUBLIC / 'COMPLETE.json')))
                    print('ALL_RESULTS_LOCAL 16_FITS 32_EVALUATIONS', flush=True)
                    return
                sftp.close()
            except Exception as error:
                c.write(c.PRIVATE / 'LOCAL_BRIDGE_STATUS.json', dict(status='RETRY_TRANSPORT_ONLY',
                    exception_type=type(error).__name__, detail=str(error), training_restarted=False))
                print('BRIDGE_RETRY', type(error).__name__, flush=True)
            finally:
                if client is not None:
                    client.close()
            time.sleep(30)


def selftest():
    name = 'HUST_O-COORD_seed3407'
    root = '.cache/' + c.STAGE + '/fits/' + name + '/'
    member = tarfile.TarInfo(root + 'selected.pt')
    member.size = 3
    assert validate_members([member], 'fits', name) == 1
    rejected = 0
    for bad in (root + '../escape', '/absolute/selected.pt', root.replace('/fits/', '/evaluations/') + 'selected.pt', root + 'bad\\name'):
        candidate = tarfile.TarInfo(bad)
        try:
            validate_members([candidate], 'fits', name)
        except AssertionError:
            rejected += 1
        else:
            raise AssertionError('UNSAFE_TAR_PATH_ACCEPTED')
    link = tarfile.TarInfo(root + 'link')
    link.type = tarfile.SYMTYPE
    link.linkname = 'elsewhere'
    for members in ([link], [member, member]):
        try:
            validate_members(members, 'fits', name)
        except AssertionError:
            rejected += 1
        else:
            raise AssertionError('UNSAFE_TAR_MEMBER_ACCEPTED')
    assert rejected == 6
    assert diagnostic_identity(name, 'source')['name'] == name
    for bad_name, bad_role in (('../' + name, 'source'), (name, 'target'), (name, '../heldout')):
        try:
            diagnostic_identity(bad_name, bad_role)
        except AssertionError:
            pass
        else:
            raise AssertionError('UNSAFE_DIAGNOSTIC_IDENTITY_ACCEPTED')
    print('BRIDGE_SYNTHETIC_GUARD_PASS 7_TAR_4_DIAGNOSTIC_CASES REAL_TRANSFER_0 ARRAY_DECODES_0', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--user')
    parser.add_argument('--remote')
    parser.add_argument('--remote-python', '--python', dest='remote_python', help='Explicit remote Anaconda Python3.11 executable.')
    parser.add_argument('--password-stdin', action='store_true', help='Read one secret line; never persist it.')
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    assert args.host and args.port and args.user and args.remote and args.remote_python, 'SSH_AND_REMOTE_PYTHON_ARGUMENTS_REQUIRED'
    password = sys.stdin.readline().rstrip('\r\n') if args.password_stdin else getpass.getpass('SSH password: ')
    assert password, 'SSH_PASSWORD_REQUIRED'
    run(args.host, args.port, args.user, password, args.remote, args.remote_python)


if __name__ == '__main__':
    main()
