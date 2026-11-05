"""Private authenticated transfer and bounded remote-stage orchestration."""
from pathlib import Path, PurePosixPath
import argparse
import json
import os
import shlex
import shutil
import tarfile
import time
import zipfile

from . import common as c
from .publication import publish
from scripts.common_flow_state_encoder_factorial import migration_bridge as previous_transport
from scripts.state_dynamics_shared_flow.transport import mkdirs


previous_transport.c = c
class Bridge(previous_transport.Bridge):
    def download(self,relative,destination):
        destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_name(destination.name+'.downloading')
        self.sftp.get_channel().settimeout(60)
        self.sftp.get(self.remote(relative),str(temporary),prefetch=False)
        c.atomic_replace(temporary,destination)

MODULE = 'scripts.backbone_flow_factorial_closure.'


def bootstrap(bridge):
    old_lock = c.read(c.HISTORY_REPORT/'EXPERIMENT_LOCK.json')
    paths = {c.ROOT/relative for relative in old_lock['code_sha256']}
    for directory in (c.ROOT/'scripts/backbone_flow_factorial_closure', c.CONFIG, c.REPORT, c.PUBLIC,
                      c.ROOT/'configs/common_flow_state_encoder_factorial_v1', c.OLD_REPORT, c.OLD_PUBLIC,
                      c.ROOT/'report/common_flow_state_encoder_factorial_v1',
                      c.ROOT/'results/common_flow_state_encoder_factorial_v1', c.HISTORY_REPORT,c.HISTORY_PUBLIC,c.ROOT/'configs/pm16_flow_vs_query_v1'):
        paths.update(path for path in directory.rglob('*') if path.is_file()
                     and path.suffix in ('.py', '.md', '.json', '.csv'))
    paths.update((c.ROOT/'tests').glob('test_backbone_flow_factorial_closure*.py'))
    paths.update((c.ROOT/'tests').glob('test_common_flow_state_encoder_factorial*.py'))
    paths.update(path for path in (c.ROOT/'scripts/common_flow_state_encoder_factorial').glob('*.py'))
    for path in list(paths):
        for parent in path.parents:
            if parent == c.ROOT:
                break
            initializer = parent/'__init__.py'
            if initializer.is_file():
                paths.add(initializer)
    archive = c.PRIVATE/'bootstrap.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as output:
        for path in sorted(paths):
            output.write(path, path.relative_to(c.ROOT).as_posix())
    mkdirs(bridge.sftp, bridge.binding['remote_root'])
    bridge.upload(archive, '.cache/'+c.STAGE+'/bootstrap.zip')
    source = '''import hashlib,json,os,pathlib,zipfile
root=pathlib.Path.cwd()
archive=root/ARCHIVE
assert hashlib.sha256(archive.read_bytes()).hexdigest()==EXPECTED
with zipfile.ZipFile(archive) as z:
    for item in z.infolist():
        p=pathlib.PurePosixPath(item.filename)
        assert not p.is_absolute() and '..' not in p.parts and '\\\\' not in item.filename
        assert p.parts[0] in ('scripts','src','tests','configs','report','results')
        target=root/item.filename
        assert target.resolve().is_relative_to(root.resolve())
    z.extractall(root)
private=root/'.cache'/STAGE
private.mkdir(parents=True,exist_ok=True)
old_private=pathlib.Path(PREVIOUS)/'.cache/common_flow_linux_confirmation_v1'
link=root/'.cache/common_flow_linux_confirmation_v1'
if not link.exists(): link.symlink_to(old_private,target_is_directory=True)
assert link.resolve()==old_private.resolve()
initial_private=pathlib.Path(INITIALIZER)/'.cache/common_flow_state_encoder_factorial_v1'
initial_link=root/'.cache/common_flow_state_encoder_factorial_v1'
if not initial_link.exists(): initial_link.symlink_to(initial_private,target_is_directory=True)
assert initial_link.resolve()==initial_private.resolve()
def read(p): return json.loads(pathlib.Path(p).read_text())
def write(p,v): pathlib.Path(p).write_text(json.dumps(v,sort_keys=True,indent=2)+'\\n')
write(private/'BINDING.json',HISTORICAL)
write(private/'DATA_BINDINGS.json',read(old_private/'DATA_BINDINGS.json'))
query_root=pathlib.Path(QUERY_ROOT)
query_private=query_root/'.cache/pm16_flow_vs_query_v1'
query_link=root/'.cache/pm16_flow_vs_query_v1'
if not query_link.exists():query_link.symlink_to(query_private,target_is_directory=True)
assert query_link.resolve()==query_private.resolve()
auth=read(root/'results'/STAGE/'REUSE_AUTHENTICATION.json')
linux_bindings=read(old_private/'REUSE_BINDINGS.json')
bindings={}
for name,a in auth.items():
    oldname=a['reference_unit_name']
    if a['reference_stage']=='pm16_flow_vs_query_v1':
        reference_private=query_private
        fit_root=str(query_private/'fits'/oldname)
        selected=str(pathlib.Path(fit_root)/'selected.pt')
        fit_path=str(root/'results/pm16_flow_vs_query_v1/fits'/(oldname+'.json'))
    else:
        reference_private=old_private
        if oldname in linux_bindings:
            prior=linux_bindings[oldname]
            fit_root=prior['fit_root'];selected=prior['selected_path'];fit_path=prior['fit_receipt_path']
        else:
            fit_root=str(old_private/'fits'/oldname)
            selected=str(pathlib.Path(fit_root)/'selected.pt')
            fit_path=str(root/'results/common_flow_linux_confirmation_v1/fits'/(oldname+'.json'))
    entry=dict(selected_path=selected,fit_receipt_path=fit_path,fit_root=fit_root,
      evaluation_receipt_path=str(root/'results'/a['reference_stage']/'evaluation_receipts'/(oldname+'.json')),
      source_archive=str(reference_private/'evaluations'/oldname/'source.npz'),target_archive=str(reference_private/'evaluations'/oldname/'target.npz'))
    for key,h in [('selected_path','selected_checkpoint_sha256'),('fit_receipt_path','old_fit_receipt_sha256'),('evaluation_receipt_path','old_evaluation_receipt_sha256'),('source_archive','source_archive_sha256'),('target_archive','target_archive_sha256')]:
        assert hashlib.sha256(pathlib.Path(entry[key]).read_bytes()).hexdigest()==a[h],(name,key)
    bindings[name]=entry
assert len(bindings)==24
write(private/'REUSE_BINDINGS.json',bindings)
from scripts.backbone_flow_factorial_closure import common as c
authentication=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
for key,path in c.read(private/'DATA_BINDINGS.json').items():
    assert c.sha(pathlib.Path(path))==authentication['archives'][key]['sha256']
legacy=pathlib.Path(HISTORICAL['legacy_root'])/'.cache/state_dynamics_shared_flow_v1'
assert c.sha(legacy/'DATA_AUTHENTICATION.json')==authentication['legacy_data_authentication_sha256']
for fold,entry in authentication['folds'].items():
    assert c.sha(legacy/'data'/fold/'aux_support.npz')==entry['aux_support_sha256']
print('BOOTSTRAP_24_FIXED_CONTROLS_AND_ORIGINAL_DATA_AUTHENTICATED')
'''
    replacements = dict(ARCHIVE=repr('.cache/'+c.STAGE+'/bootstrap.zip'), EXPECTED=repr(c.sha(archive)),
        STAGE=repr(c.STAGE), PREVIOUS=repr(bridge.binding['previous_remote_root']),
        INITIALIZER=repr(bridge.binding['initializer_remote_root']), QUERY_ROOT=repr(bridge.binding['query_remote_root']),
        HISTORICAL=repr(bridge.binding['historical_roots']))
    for key, value in replacements.items():
        source = source.replace(key, value)
    print(bridge.python(source, 300), flush=True)


def publish_retry(message):
    for attempt in range(3):
        try:
            publish(message)
            return
        except Exception as error:
            c.write(c.PRIVATE/'publication_pending.json', dict(attempt=attempt+1,
                exception_type=type(error).__name__, all_local_artifacts_retained=True))
            if attempt == 2:
                raise
            time.sleep(5*(attempt+1))


def download_unit(bridge, unit, phase):
    private_kind = {'source':'fits', 'source_replay':'source_replays', 'evaluate':'evaluations'}[phase]
    public_kind = {'source':'fits', 'source_replay':'source_replay_receipts', 'evaluate':'evaluation_receipts'}[phase]
    mode = 'train' if phase == 'source' else phase
    name = unit['name']
    private_prefix = '.cache/'+c.STAGE+'/'+private_kind+'/'+name
    private_prefixes = [private_prefix]
    if phase == 'source_replay':
        private_prefixes.append('.cache/'+c.STAGE+'/evaluations/'+name)
        if not unit['arm'].endswith('-QUERY'):
            private_prefixes.append('.cache/'+c.STAGE+'/source_flow_diagnostics/'+name)
    private_files = {'.cache/'+c.STAGE+'/runtime_actual/'+name+'_'+mode+'.json'}
    public_files = {'results/'+c.STAGE+'/'+public_kind+'/'+name+'.json',
        'results/'+c.STAGE+'/runtime_actual/'+name+'_'+mode+'.json',
        'results/'+c.STAGE+'/remote_runtime_receipts/'+name+'_'+phase+'.json'}
    if phase=='source_replay' and not unit['arm'].endswith('-QUERY'):
        public_files.add('results/'+c.STAGE+'/source_flow_timescales/'+name+'.json')
    if phase == 'source':
        public_files.add('results/'+c.STAGE+'/progress/'+name+'.json')
    archive = '.cache/'+c.STAGE+'/transfer_archives/'+name+'_'+phase+'.tar.gz'
    mkdirs(bridge.sftp, str(PurePosixPath(bridge.remote(archive)).parent))
    available = [prefix for prefix in private_prefixes if bridge.command(
        'test ! -d '+shlex.quote(bridge.remote(prefix))+' || printf present').strip() == 'present']
    assert private_prefixes[-1] in available, 'MANDATORY_PRIVATE_UNIT_OUTPUT_MISSING'
    bridge.command('cd '+shlex.quote(bridge.binding['remote_root'])+' && tar -czf '+
        shlex.quote(bridge.remote(archive))+' '+ ' '.join(shlex.quote(item) for item in available+sorted(public_files | private_files)), 300)
    digest = bridge.command('sha256sum '+shlex.quote(bridge.remote(archive)), 120).split()[0]
    local = c.PRIVATE/'transfer_archives'/Path(archive).name
    bridge.download(archive, local)
    assert c.sha(local) == digest
    with tarfile.open(local, 'r:gz') as archive_file:
        members = archive_file.getmembers()
        assert len(members) <= 20000 and sum(item.size for item in members) <= 4*2**30
        seen = set()
        for member in members:
            path = PurePosixPath(member.name)
            relative = path.as_posix().rstrip('/')
            assert not path.is_absolute() and '..' not in path.parts and '\\' not in member.name and ':' not in member.name
            assert relative.casefold() not in seen
            seen.add(relative.casefold())
            assert any(relative == prefix or relative.startswith(prefix+'/') for prefix in private_prefixes) or relative in public_files | private_files
            assert member.isfile() or member.isdir()
            target = c.ROOT/relative
            allowed = c.PRIVATE if relative.startswith('.cache/') else c.PUBLIC
            assert target.resolve().is_relative_to(allowed.resolve())
        for member in members:
            target = c.ROOT/PurePosixPath(member.name).as_posix()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name+'.extracting')
                with archive_file.extractfile(member) as source, temporary.open('wb') as destination:
                    shutil.copyfileobj(source, destination, 1048576)
                c.atomic_replace(temporary, target)
    receipt_path = c.PUBLIC/public_kind/(name+'.json')
    receipt = c.read(receipt_path)
    assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
    assert receipt['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    runtime = c.read(c.PUBLIC/'remote_runtime_receipts'/(name+'_'+phase+'.json'))
    assert runtime['status'] == 'COMPLETE' and runtime['unit'] == unit and runtime['phase'] == phase
    actual = c.read(c.PUBLIC/'runtime_actual'/(name+'_'+mode+'.json'))
    assert actual['status'] == 'COMPLETE' and actual['unit'] == unit and actual['mode'] == mode
    assert actual['runtime_entry_sha256'] == c.sha(c.ROOT/'scripts/backbone_flow_factorial_closure/runtime_entry.py')
    assert c.sha(c.PRIVATE/'runtime_actual'/(name+'_'+mode+'.json')) == actual['private_runtime_receipt_sha256']
    if phase == 'source':
        root = c.PRIVATE/'fits'/name
        assert receipt['build']['initial_state_sha256'] == c.verify_lock()['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
        for filename, key in (('selected.pt','selected_checkpoint_sha256'),('last.pt','resume_checkpoint_sha256'),
                              ('history.json','history_sha256'),('source_validation.npz','validation_archive_sha256')):
            assert c.sha(root/filename) == receipt[key]
        assert receipt['successful_updates'] <= 4000
    elif phase == 'evaluate':
        for role in ('source', 'target'):
            assert c.sha(c.PRIVATE/'evaluations'/name/(role+'.npz')) == receipt['outputs'][role]['archive_sha256']
    else:
        assert c.sha(c.PRIVATE/'evaluations'/name/'source.npz') == receipt['source_archive_sha256']
        if receipt.get('linux_replay_available'):
            assert c.sha(c.PRIVATE/'source_replays'/name/'source.npz') == receipt['linux_source_archive_sha256']
    c.write(c.PRIVATE/'verified_transfers'/(name+'_'+phase+'.json'), dict(status='PASS', phase=phase,
        unit=unit, tar_sha256=digest, receipt_sha256=c.sha(receipt_path)))
    return receipt


def acceptance(bridge):
    source = '''import json,os,pathlib,subprocess,sys
from scripts.common_flow_state_encoder_factorial.remote_worker import gpu_cards
cards=[row for row in gpu_cards() if row['model']=='NVIDIA RTX A6000' and row['free_MiB']>=8192]
assert cards,'NO_AUTHORIZED_A6000_WITH_REQUIRED_HEADROOM'
card=sorted(cards,key=lambda r:(r['utilization_percent'],-r['free_MiB'],r['index']))[0]
env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUTF8='1')
path=pathlib.Path('.cache')/STAGE/'acceptance.log'
with path.open('ab',buffering=0) as out:
    result=subprocess.run([sys.executable,'-u','-m','scripts.backbone_flow_factorial_closure.runtime_entry','--mode','acceptance'],env=env,stdout=out,stderr=subprocess.STDOUT)
print(json.dumps(dict(returncode=result.returncode,gpu=card)))
assert result.returncode==0,'ACCEPTANCE_FAILED_SEE_PRIVATE_LOG'
'''.replace('STAGE', repr(c.STAGE))
    try:
        print(bridge.python(source, 900), flush=True)
    finally:
        for relative in ('.cache/'+c.STAGE+'/acceptance.log',
                         'results/'+c.STAGE+'/P0_ACCEPTANCE.json',
                         'results/'+c.STAGE+'/runtime_actual/ACCEPTANCE_acceptance.json'):
            try:
                destination = c.ROOT/relative if relative.startswith('results/') else c.PRIVATE/Path(relative).name
                bridge.download(relative, destination)
            except FileNotFoundError:
                pass
    assert c.read(c.PUBLIC/'P0_ACCEPTANCE.json')['status'] == 'PASS'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'run'), required=True)
    arguments = parser.parse_args()
    bridge = Bridge()
    try:
        if arguments.mode == 'prepare':
            bootstrap(bridge)
            acceptance(bridge)
        else:
            from .controller import run
            run(bridge)
    finally:
        bridge.close()


if __name__ == '__main__':
    main()
