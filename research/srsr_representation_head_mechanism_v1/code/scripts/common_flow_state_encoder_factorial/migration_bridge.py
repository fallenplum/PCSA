"""Hash-bound transport for the remaining original source trajectories."""
import argparse
import ctypes
import getpass
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import tarfile
import time

from . import common as c
from scripts.state_dynamics_shared_flow.transport import connect, execute, mkdirs


class Bridge:
    def __init__(self):
        self.binding=c.read(c.PRIVATE/'MIGRATION_BINDING.json')
        self.password=getpass.getpass('SSH password (memory only): ')
        self.client=None
        self.sftp=None
        self.reconnect()

    def reconnect(self):
        if self.client is not None:
            self.client.close()
        self.client=connect(self.binding['host'],self.binding['port'],
            self.binding['user'],self.password)
        self.client.get_transport().set_keepalive(20)
        self.sftp=self.client.open_sftp()

    def close(self):
        if self.client is not None:
            self.client.close()
        self.password=None

    def remote(self, relative):
        path=PurePosixPath(relative)
        assert not path.is_absolute() and '..' not in path.parts
        return self.binding['remote_root']+'/'+path.as_posix()

    def command(self, command, timeout=600):
        status,out,error=execute(self.client,command,timeout)
        if status:
            path=c.PRIVATE/'migration_errors'/('remote_'+str(time.time_ns())+'.json')
            c.write(path,dict(command=command,status=status,stdout=out,stderr=error))
            raise RuntimeError('REMOTE_OPERATION_FAILED_SEE_PRIVATE_LOG')
        return out

    def python(self, source, timeout=600):
        command='cd '+shlex.quote(self.binding['remote_root'])+' && '+shlex.quote(
            self.binding['remote_python'])+' -'
        stdin,stdout,stderr=self.client.exec_command(command,timeout=timeout)
        stdin.write(source)
        stdin.channel.shutdown_write()
        out,error=stdout.read().decode(),stderr.read().decode()
        status=stdout.channel.recv_exit_status()
        if status:
            c.write(c.PRIVATE/'migration_errors'/('python_'+str(time.time_ns())+'.json'),
                dict(status=status,stdout=out,stderr=error))
            raise RuntimeError('REMOTE_PYTHON_FAILED_SEE_PRIVATE_LOG')
        return out

    def upload(self, local, relative):
        local=Path(local)
        remote=self.remote(relative)
        mkdirs(self.sftp,str(PurePosixPath(remote).parent))
        self.sftp.put(str(local),remote+'.uploading')
        self.sftp.posix_rename(remote+'.uploading',remote)

    def upload_json(self, relative, value):
        remote=self.remote(relative)
        mkdirs(self.sftp,str(PurePosixPath(remote).parent))
        with self.sftp.file(remote+'.uploading','w') as handle:
            handle.write(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
        self.sftp.posix_rename(remote+'.uploading',remote)

    def download(self, relative, destination):
        destination=Path(destination)
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_name(destination.name+'.downloading')
        self.sftp.get(self.remote(relative),str(temporary))
        c.atomic_replace(temporary,destination)


def bootstrap(bridge):
    lock=c.verify_lock()
    for relative,destination in (
        ('scripts/common_flow_state_encoder_factorial/platform_acceptance.py',
         c.PRIVATE/'migration/platform_acceptance_before_pooled_restore.py'),
        ('.cache/'+c.STAGE+'/platform_acceptance/pytest.txt',
         c.PRIVATE/'migration/pytest_before_pooled_restore.txt')):
        if not destination.exists():
            try:
                bridge.download(relative,destination)
            except FileNotFoundError:
                pass
    paths={c.ROOT/relative for relative in lock['code_sha256']}
    for root in (c.CONFIG,c.ROOT/'scripts/common_flow_state_encoder_factorial'):
        paths.update(path for path in root.rglob('*') if path.is_file() and
            path.suffix in ('.py','.md','.json'))
    paths.update((c.ROOT/'tests').glob('test_common_flow_state_encoder_factorial*.py'))
    for path in list(paths):
        for parent in path.parents:
            if parent==c.ROOT:
                break
            initializer=parent/'__init__.py'
            if initializer.is_file():
                paths.add(initializer)
    report_files=('EXPERIMENT_LOCK.json','INITIALIZATION_AUTHENTICATION.json',
        'LOCAL_CONSTRUCTOR_INITIALIZATION_DIFFERENCE.json','INITIALIZER_PLATFORM_DIFFERENCES.json')
    public_files=('P0_ACCEPTANCE.json','INPUT_REUSE_AUTHENTICATION.json',
        'REUSE_AUTHENTICATION.json','RUN_REGISTRY.json','CANONICAL_INITIALIZER_AUTHENTICATION.json',
        'CANONICAL_INITIALIZER_PROVENANCE.json','POOLED_PROJECTION_INITIALIZER_AUTHENTICATION.json',
        'SERVER_PLATFORM_ACCEPTANCE_BEFORE_POOLED_RESTORE.json')
    paths.update(c.REPORT/name for name in report_files)
    paths.update(c.PUBLIC/name for name in public_files)
    for path in sorted(paths):
        bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    canonical=c.read(c.PRIVATE/'initializations/manifest.json')
    for name in ['manifest.json']+[row['file'] for row in canonical['entries'].values()]:
        bridge.upload(c.PRIVATE/'initializations'/name,'.cache/'+c.STAGE+'/initializations/'+name)
    pooled=c.read(c.PRIVATE/'initializations/pooled_projection_manifest.json')
    for name in ['pooled_projection_manifest.json']+[row['file'] for row in pooled['entries'].values()]:
        bridge.upload(c.PRIVATE/'initializations'/name,'.cache/'+c.STAGE+'/initializations/'+name)
    for unit in c.units():
        if unit['action']=='new_train':
            receipt=c.PUBLIC/'fits'/(unit['name']+'.json')
            if receipt.exists():
                bridge.upload(receipt,receipt.relative_to(c.ROOT).as_posix())
    failed=c.PRIVATE/'fits/RWTH_OA16_seed3407'
    for path in failed.rglob('*'):
        if path.is_file() and not path.name.endswith('.tmp'):
            bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    remote_private=bridge.remote('.cache/'+c.STAGE)
    bridge.upload_json('.cache/'+c.STAGE+'/BINDING.json',bridge.binding['historical_roots'])
    data={name:bridge.binding['historical_roots']['legacy_root']+
        '/.cache/state_dynamics_shared_flow_v1/data/'+name+'.npz'
        for name in c.read(c.PRIVATE/'DATA_BINDINGS.json')}
    bridge.upload_json('.cache/'+c.STAGE+'/DATA_BINDINGS.json',data)
    reuse=c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    remote_reuse={}
    for name,row in reuse.items():
        folder='.cache/'+c.STAGE+'/authenticated_reuse/'+name
        field_names={'source_archive':'source.npz','target_archive':'target.npz',
            'evaluation_receipt_path':'evaluation.json','fit_receipt_path':'fit.json',
            'selected_path':'selected.pt'}
        mapped={}
        for field,filename in field_names.items():
            if row.get(field) is None:
                mapped[field]=None
                continue
            bridge.upload(row[field],folder+'/'+filename)
            mapped[field]=bridge.remote(folder+'/'+filename)
        mapped['fit_root']=remote_private+'/authenticated_reuse/'+name
        remote_reuse[name]=mapped
    bridge.upload_json('.cache/'+c.STAGE+'/REUSE_BINDINGS.json',remote_reuse)
    verification="""from scripts.common_flow_state_encoder_factorial import common as c
c.verify_lock()
auth=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
paths=c.read(c.PRIVATE/'DATA_BINDINGS.json')
for name,path in paths.items():assert c.sha(path)==auth['archives'][name]['sha256']
for fold in c.FOLDS:
    root=c.legacy_root()/'.cache/state_dynamics_shared_flow_v1/data'/fold
    assert c.sha(root/'scaler.json')==auth['folds'][fold]['scaler_sha256']
    assert c.sha(root/'aux_support.npz')==auth['folds'][fold]['aux_support_sha256']
print('ORIGINAL_CORE_AND_12_CACHE_IDENTITIES_VERIFIED')
"""
    print(bridge.python(verification),flush=True)
    log='.cache/'+c.STAGE+'/logs/platform_acceptance.log'
    mkdirs(bridge.sftp,str(PurePosixPath(bridge.remote(log)).parent))
    command='cd '+shlex.quote(bridge.binding['remote_root'])+' && CUDA_VISIBLE_DEVICES=0 '+\
        'OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '+shlex.quote(bridge.binding['remote_python'])+\
        ' -u -m scripts.common_flow_state_encoder_factorial.runtime_entry --mode platform_acceptance > '+\
        shlex.quote(bridge.remote(log))+' 2>&1'
    try:
        bridge.command(command,900)
    finally:
        bridge.download(log,c.PRIVATE/'migration/platform_acceptance.log')
        output='results/'+c.STAGE+'/SERVER_PLATFORM_ACCEPTANCE.json'
        try:
            bridge.download(output,c.PUBLIC/'SERVER_PLATFORM_ACCEPTANCE.json')
        except FileNotFoundError:
            pass
    acceptance=c.read(c.PUBLIC/'SERVER_PLATFORM_ACCEPTANCE.json')
    assert acceptance['status']=='PASS' and acceptance.get('migration_ready',True)
    print('SERVER_BOOTSTRAP_ACCEPTANCE_PASS',flush=True)


def extract_unit_archive(path, unit, mode):
    private_kind='fits' if mode=='source' else 'evaluations'
    public_kind='fits' if mode=='source' else 'evaluation_receipts'
    private_prefix='.cache/'+c.STAGE+'/'+private_kind+'/'+unit['name']
    public_files={'results/'+c.STAGE+'/'+public_kind+'/'+unit['name']+'.json',
        'results/'+c.STAGE+'/remote_runtime_receipts/'+unit['name']+'_'+mode+'.json'}
    if mode=='source':
        public_files.add('results/'+c.STAGE+'/progress/'+unit['name']+'.json')
    with tarfile.open(path,'r:gz') as archive:
        members=archive.getmembers()
        assert len(members)<=20000 and sum(member.size for member in members)<=4*2**30
        seen=set()
        for member in members:
            name=PurePosixPath(member.name)
            assert not name.is_absolute() and '..' not in name.parts and '\\' not in member.name and ':' not in member.name
            relative=name.as_posix().rstrip('/')
            assert relative.casefold() not in seen and member.size>=0
            seen.add(relative.casefold())
            allowed=relative==private_prefix or relative.startswith(private_prefix+'/') or relative in public_files
            assert allowed, 'UNREGISTERED_MIGRATION_ARCHIVE_MEMBER'
            assert member.isdir() or member.isfile(), 'MIGRATION_LINK_OR_DEVICE_REJECTED'
            target=c.ROOT/relative
            permitted=c.PRIVATE.resolve() if relative.startswith('.cache/') else c.PUBLIC.resolve()
            assert target.resolve().is_relative_to(permitted)
        for member in members:
            relative=PurePosixPath(member.name).as_posix().rstrip('/')
            target=c.ROOT/relative
            if member.isdir():
                target.mkdir(parents=True,exist_ok=True)
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_name(target.name+'.extracting')
            with archive.extractfile(member) as source,temporary.open('wb') as destination:
                shutil.copyfileobj(source,destination,1024*1024)
            c.atomic_replace(temporary,target)


def download_unit(bridge, unit, mode):
    name=unit['name']
    private_kind='fits' if mode=='source' else 'evaluations'
    public_kind='fits' if mode=='source' else 'evaluation_receipts'
    receipt='results/'+c.STAGE+'/'+public_kind+'/'+name+'.json'
    archive='.cache/'+c.STAGE+'/transfer_archives/'+name+'_'+mode+'.tar.gz'
    mkdirs(bridge.sftp,str(PurePosixPath(bridge.remote(archive)).parent))
    members=['.cache/'+c.STAGE+'/'+private_kind+'/'+name,receipt]
    if mode=='source':
        members+=['results/'+c.STAGE+'/progress/'+name+'.json',
            'results/'+c.STAGE+'/remote_runtime_receipts/'+name+'_source.json']
    else:
        members.append('results/'+c.STAGE+'/remote_runtime_receipts/'+name+'_evaluate.json')
    command='cd '+shlex.quote(bridge.binding['remote_root'])+' && tar -czf '+\
        shlex.quote(bridge.remote(archive))+' '+ ' '.join(shlex.quote(x) for x in members)
    bridge.command(command,300)
    remote_sha=bridge.command('sha256sum '+shlex.quote(bridge.remote(archive)),120).split()[0]
    assert len(remote_sha)==64
    local=c.PRIVATE/'transfer_archives'/Path(archive).name
    bridge.download(archive,local)
    assert c.sha(local)==remote_sha,'TRANSFER_ARCHIVE_SHA_MISMATCH'
    extract_unit_archive(local,unit,mode)
    row=c.read(c.ROOT/receipt)
    assert row['status']=='COMPLETE' and row['unit']==unit
    assert row['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    runtime=c.read(c.PUBLIC/'remote_runtime_receipts'/(name+'_'+mode+'.json'))
    assert runtime['status']=='COMPLETE' and runtime['unit']==unit and runtime['mode']==mode
    assert runtime['original_lock_sha256']==row['lock_sha256']
    assert runtime['worker_source_sha256']==c.sha(c.ROOT/'scripts/common_flow_state_encoder_factorial/remote_worker.py')
    root=c.PRIVATE/private_kind/name
    if mode=='source':
        lock=c.verify_lock()
        assert row['configuration']==lock['configurations'][unit['arm']]
        assert row['build']['initial_state_sha256']==lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
        for filename,key in (('selected.pt','selected_checkpoint_sha256'),
            ('last.pt','resume_checkpoint_sha256'),('history.json','history_sha256'),
            ('source_validation.npz','validation_archive_sha256')):
            assert c.sha(root/filename)==row[key]
        assert len(list((root/'steps').glob('*.json')))==row['attempts']
    else:
        for role in ('source','target'):
            assert c.sha(root/(role+'.npz'))==row['outputs'][role]['archive_sha256']
    c.write(c.PRIVATE/'migration/verified_transfers'/(name+'_'+mode+'.json'),dict(
        status='COMPLETE_VERIFIED',unit=unit,mode=mode,tar_sha256=remote_sha,
        receipt_sha256=c.sha(c.ROOT/receipt),runtime_receipt_sha256=c.sha(
            c.PUBLIC/'remote_runtime_receipts'/(name+'_'+mode+'.json')),
        original_lock_sha256=row['lock_sha256']))
    return row


def publish(message):
    from .publication import publish as publish_stage
    for attempt in range(3):
        try:
            publish_stage(message)
            return
        except Exception as error:
            c.write(c.PRIVATE/'migration/publication_pending.json',dict(
                message=message,attempt=attempt+1,exception_type=type(error).__name__))
            if attempt<2:
                time.sleep(5*(attempt+1))
    c.write(c.PUBLIC/'PUBLICATION_STATUS.json',dict(status='LOCAL_PRESERVED_PUSH_PENDING',
        reason='transport_or_publication_failure_retained',attempts=3))


def source(bridge):
    planpath=c.PUBLIC/'MIGRATION_SOURCE_PLAN.json'
    plan=c.read(planpath)
    assert plan['original_lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    assert plan['migration_bridge_sha256']==c.sha(Path(__file__))
    relative=planpath.relative_to(c.ROOT).as_posix()
    bridge.upload(planpath,relative)
    # Read-only precheck catches upload, registry, code and acceptance failures
    # before a background process can be launched.
    for filename,key in (('migration_bridge.py','migration_bridge_sha256'),
                         ('remote_worker.py','remote_worker_sha256')):
        path=c.ROOT/'scripts/common_flow_state_encoder_factorial'/filename
        assert c.sha(path)==plan[key]
        bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    precheck="""from pathlib import Path
from scripts.common_flow_state_encoder_factorial.remote_worker import load_plan
load_plan(Path(%s),%s,'source')
print('MIGRATION_SOURCE_PRECHECK_PASS')
""" % (repr(relative),repr(c.sha(planpath)))
    print(bridge.python(precheck),flush=True)
    log='.cache/'+c.STAGE+'/logs/migration_source_controller.log'
    mkdirs(bridge.sftp,str(PurePosixPath(bridge.remote(log)).parent))
    command='cd '+shlex.quote(bridge.binding['remote_root'])+' && nohup '+\
        shlex.quote(bridge.binding['remote_python'])+\
        ' -u -m scripts.common_flow_state_encoder_factorial.remote_worker --plan '+\
        shlex.quote(relative)+' --plan-sha256 '+c.sha(planpath)+' --mode source >> '+\
        shlex.quote(bridge.remote(log))+' 2>&1 < /dev/null &'
    bridge.command(command,60)
    remaining={unit['name']:unit for unit in plan['remote_source_units']}
    # Every assigned remote unit is authenticated again on bridge recovery.
    # An existing partial extraction alone never marks a transferred unit done.
    while remaining:
        try:
            for name,unit in list(remaining.items()):
                receipt='results/'+c.STAGE+'/fits/'+name+'.json'
                try:
                    bridge.sftp.stat(bridge.remote(receipt))
                    with bridge.sftp.file(bridge.remote('results/'+c.STAGE+
                        '/remote_runtime_receipts/'+name+'_source.json'),'r') as handle:
                        metadata=json.loads(handle.read())
                    if metadata['status']!='COMPLETE':
                        continue
                except FileNotFoundError:
                    continue
                download_unit(bridge,unit,'source')
                runtime=c.read(c.PUBLIC/'remote_runtime_receipts'/(name+'_source.json'))
                assert runtime['plan_sha256']==c.sha(planpath)
                del remaining[name]
                print('MIGRATED_SOURCE_COMPLETE',name,'REMAINING',len(remaining),flush=True)
                publish('Complete migrated source '+name)
            c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='SERVER_SOURCE_TRAINING',
                completed_new_source_fits=24-len(remaining),remaining_server_source_fits=len(remaining),
                target_evaluations=0,unix=time.time()))
            # The remote controller's explicit fail-stop status is authoritative.
            statuspath='results/'+c.STAGE+'/REMOTE_WORKER_STATUS.json'
            try:
                bridge.download(statuspath,c.PUBLIC/'REMOTE_SOURCE_STATUS.json')
                status=c.read(c.PUBLIC/'REMOTE_SOURCE_STATUS.json')
                assert status['plan_sha256']==c.sha(planpath),'REMOTE_STATUS_PLAN_IDENTITY'
                if status.get('status')=='FAILED_RETAINED_UNSTARTED_PRESERVED':
                    raise RuntimeError('REMOTE_SOURCE_CONTROLLER_FAILED')
            except FileNotFoundError:
                pass
        except (EOFError,OSError) as error:
            c.write(c.PRIVATE/'migration/network_last_error.json',dict(
                exception_type=type(error).__name__,remaining_units=sorted(remaining),unix=time.time()))
            time.sleep(10)
            bridge.reconnect()
        if remaining:
            time.sleep(20)
    completion='.cache/'+c.STAGE+'/REMOTE_WORKER_COMPLETE_source.json'
    while True:
        try:
            bridge.download(completion,c.PRIVATE/'migration/REMOTE_WORKER_COMPLETE_source.json')
            receipt=c.read(c.PRIVATE/'migration/REMOTE_WORKER_COMPLETE_source.json')
            assert receipt['status']=='REMOTE_SOURCE_SELECTIONS_COMPLETE'
            assert receipt['plan_sha256']==c.sha(planpath)
            assert receipt['original_lock_sha256']==plan['original_lock_sha256']
            assert receipt['assigned_units']==14
            assert set(receipt['completed_units'])=={u['name'] for u in plan['remote_source_units']}
            break
        except FileNotFoundError:
            time.sleep(2)
    bridge.download(log,c.PRIVATE/'migration/source_controller.log')
    print('ALL_14_SERVER_SOURCE_UNITS_TRANSFERRED_NO_TARGET_EVALUATION',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('bootstrap','source'))
    phase=parser.parse_args().phase
    bridge=None
    power=None
    try:
        if os.name=='nt':
            power=ctypes.windll.kernel32.SetThreadExecutionState
            if not power(0x80000001):
                raise OSError('SYSTEM_EXECUTION_REQUEST_FAILED')
        bridge=Bridge()
        bootstrap(bridge) if phase=='bootstrap' else source(bridge)
    finally:
        if bridge is not None:
            bridge.close()
        if power is not None:
            power(0x80000000)


if __name__=='__main__':
    main()
