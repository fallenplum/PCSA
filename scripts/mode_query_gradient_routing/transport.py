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
    def reconnect(self):
        for attempt in range(6):
            try:
                return super().reconnect()
            except Exception as error:
                c.write(c.PRIVATE/'SSH_RECONNECT_EVENT.json',dict(attempt=attempt+1,exception_type=type(error).__name__,new_optimizer_updates=0))
                if attempt==5:raise
                time.sleep(5)
    def download(self,relative,destination):
        destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_name(destination.name+'.downloading')
        self.sftp.get_channel().settimeout(60)
        self.sftp.get(self.remote(relative),str(temporary),prefetch=False)
        c.atomic_replace(temporary,destination)

MODULE = 'scripts.mode_query_gradient_routing.'


from .bootstrap import bootstrap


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
        if unit['arm'] in ('MQ-FLOW','MQ-SG'):
            private_prefixes.append('.cache/'+c.STAGE+'/source_query_diagnostics/'+name)
    private_files = {'.cache/'+c.STAGE+'/runtime_actual/'+name+'_'+mode+'.json'}
    public_files = {'results/'+c.STAGE+'/'+public_kind+'/'+name+'.json',
        'results/'+c.STAGE+'/runtime_actual/'+name+'_'+mode+'.json',
        'results/'+c.STAGE+'/remote_runtime_receipts/'+name+'_'+phase+'.json'}
    if phase=='source_replay' and unit['arm'] in ('MQ-FLOW','MQ-SG'):
        public_files.add('results/'+c.STAGE+'/query_usage/'+name+'.json')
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
    assert actual['runtime_entry_sha256'] == c.sha(c.ROOT/'scripts/mode_query_gradient_routing/runtime_entry.py')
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
    result=subprocess.run([sys.executable,'-u','-m','scripts.mode_query_gradient_routing.runtime_entry','--mode','acceptance'],env=env,stdout=out,stderr=subprocess.STDOUT)
print(json.dumps(dict(returncode=result.returncode,gpu=card)))
assert result.returncode==0,'ACCEPTANCE_FAILED_SEE_PRIVATE_LOG'
'''.replace('STAGE', repr(c.STAGE))
    try:
        print(bridge.python(source, 900), flush=True)
    finally:
        for relative in ('.cache/'+c.STAGE+'/acceptance.log',
                         'results/'+c.STAGE+'/P0_ACCEPTANCE.json',
                         'results/'+c.STAGE+'/INITIALIZER_AUTHENTICATION.json',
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
