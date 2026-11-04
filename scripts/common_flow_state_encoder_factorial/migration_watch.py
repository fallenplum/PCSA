"""Attach to the sealed source migration without repeating the shell launcher."""
import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import time

from paramiko import AuthenticationException, SSHException
from paramiko.ssh_exception import NoValidConnectionsError

from . import common as c
from .migration_bridge import Bridge, download_unit, publish
from .remote_worker import completed, digest, require


MODULE = 'scripts.common_flow_state_encoder_factorial.'
SOURCE_PLAN = c.PUBLIC / 'MIGRATION_SOURCE_PLAN.json'
CONTROLLER_LOG = '.cache/' + c.STAGE + '/logs/migration_source_controller.log'
NETWORK_ERRORS = (EOFError, OSError, SSHException)


def network_error(error):
    if isinstance(error, AuthenticationException):
        return False
    return (isinstance(error, (EOFError, SSHException, NoValidConnectionsError, TimeoutError, ConnectionError))
            or isinstance(error, OSError) and error.errno in
            (errno.ECONNRESET, errno.ECONNABORTED, errno.ETIMEDOUT, errno.EPIPE,
             errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.ENOTCONN))


def authenticate_transport(path, expected_sha):
    digest(expected_sha)
    require(c.sha(path) == expected_sha, 'MIGRATION_TRANSPORT_PLAN_SHA')
    transport = c.read(path)
    for key, file in (
        ('original_source_plan_sha256', SOURCE_PLAN),
        ('original_experiment_lock_sha256', c.REPORT / 'EXPERIMENT_LOCK.json'),
        ('migration_bridge_sha256', c.ROOT / 'scripts/common_flow_state_encoder_factorial/migration_bridge.py'),
        ('migration_watch_sha256', Path(__file__))):
        digest(transport[key])
        require(c.sha(file) == transport[key], 'MIGRATION_TRANSPORT_BOUND_IDENTITY')
    source = c.read(SOURCE_PLAN)
    require(source['original_lock_sha256'] == transport['original_experiment_lock_sha256']
            and source['migration_bridge_sha256'] == transport['migration_bridge_sha256'],
            'SOURCE_TRANSPORT_LINEAGE')
    registry = {unit['name']: unit for unit in c.units()}
    remote = source['remote_source_units']
    local = source['local_source_completed']
    require(len(remote) == 14 and len(local) == 10
            and len({unit['name'] for unit in remote + local}) == 24
            and {unit['name'] for unit in remote + local}
            == {unit['name'] for unit in registry.values() if unit['action'] == 'new_train'}
            and all(unit == registry.get(unit['name']) for unit in remote + local),
            'ORIGINAL_24_SOURCE_REGISTRY_REQUIRED')
    c.verify_lock()
    return transport, source


def remote_prelude(source_sha):
    relative = SOURCE_PLAN.relative_to(c.ROOT).as_posix()
    return """import json,os,subprocess,sys,time
from pathlib import Path
import psutil
from scripts.common_flow_state_encoder_factorial import common as c
source_path=Path(%s)
source_sha=%s
assert c.sha(source_path)==source_sha,'REMOTE_SOURCE_PLAN_SHA'
source_plan=c.read(source_path)
assert c.sha(c.REPORT/'EXPERIMENT_LOCK.json')==source_plan['original_lock_sha256']
remote_units={unit['name']:unit for unit in source_plan['remote_source_units']}
prefix='scripts.common_flow_state_encoder_factorial.'
def argument(command,flag):
    assert command.count(flag)==1 and command.index(flag)+1<len(command),'PROCESS_ARGUMENT_SCHEMA'
    return command[command.index(flag)+1]
def live_sources():
    controllers,trains=[],[]
    for process in psutil.process_iter(['pid','cmdline']):
        try:
            command=process.info['cmdline'] or []
            modules=[item for item in command if item in (prefix+'remote_worker',prefix+'runtime_entry',prefix+'train',prefix+'evaluate')]
            if not modules or Path(process.cwd()).resolve()!=c.ROOT.resolve():continue
            assert len(modules)==1,'AMBIGUOUS_STAGE_PROCESS'
            module=modules[0]
            if module==prefix+'remote_worker':
                assert argument(command,'--mode')=='source' and argument(command,'--plan-sha256')==source_sha,'FOREIGN_CONTROLLER_IN_STAGE_ROOT'
                controllers.append(dict(pid=process.pid))
            else:
                assert module!=prefix+'evaluate','TARGET_EVALUATION_DURING_SOURCE_MIGRATION'
                if module==prefix+'runtime_entry':
                    assert argument(command,'--mode')=='train','NON_SOURCE_RUNTIME_ENTRY_IN_STAGE_ROOT'
                    unit=json.loads(argument(command,'--unit-json'))
                else:
                    unit=json.loads(command[command.index(module)+1])
                assert unit==remote_units.get(unit.get('name')),'UNREGISTERED_REMOTE_SOURCE_PROCESS'
                trains.append(dict(pid=process.pid,unit=unit['name']))
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            raise RuntimeError('STAGE_PROCESS_IDENTITY_NOT_READABLE') from None
    assert len(controllers)<=1 and len({row['unit'] for row in trains})==len(trains),'DUPLICATE_SOURCE_PROCESS'
    return controllers,trains
""" % (repr(relative), repr(source_sha))


def probe(bridge, source_sha):
    script = remote_prelude(source_sha) + """
controllers,trains=live_sources()
status_path=c.PUBLIC/'REMOTE_WORKER_STATUS.json'
status=c.read(status_path) if status_path.exists() else None
if status is not None:assert status['plan_sha256']==source_sha,'REMOTE_STATUS_PLAN_IDENTITY'
completion_path=c.PRIVATE/'REMOTE_WORKER_COMPLETE_source.json'
completion=c.read(completion_path) if completion_path.exists() else None
ready=[]
for name,unit in remote_units.items():
    path=c.PUBLIC/'remote_runtime_receipts'/(name+'_source.json')
    if not path.exists():continue
    row=c.read(path)
    assert row['unit']==unit and row['mode']=='source' and row['plan_sha256']==source_sha,'REMOTE_RUNTIME_UNIT_IDENTITY'
    assert row['original_lock_sha256']==source_plan['original_lock_sha256'],'REMOTE_RUNTIME_LOCK_IDENTITY'
    assert row['worker_source_sha256']==source_plan['remote_worker_sha256'],'REMOTE_RUNTIME_WORKER_IDENTITY'
    assert row['runtime_entry_sha256']==source_plan['runtime_entry_sha256'],'REMOTE_RUNTIME_ENTRY_IDENTITY'
    assert row['pooled_projection_manifest_sha256']==source_plan['pooled_projection_manifest_sha256'],'REMOTE_RUNTIME_PROJECTION_IDENTITY'
    if row['status']=='COMPLETE':
        receipt=c.read(c.PUBLIC/'fits'/(name+'.json'))
        assert receipt['status']=='COMPLETE' and receipt['unit']==unit and receipt['lock_sha256']==source_plan['original_lock_sha256'],'REMOTE_SOURCE_FIT_IDENTITY'
        ready.append(name)
print(json.dumps(dict(controllers=controllers,trains=trains,status=status,completion=completion,ready=sorted(ready))))
"""
    return json.loads(bridge.python(script, 120))


def launch_detached(bridge, source_sha):
    script = remote_prelude(source_sha) + """
with c.process_lock(c.PRIVATE/'MIGRATION_WATCH_LAUNCH_LOCK'):
    controllers,trains=live_sources()
    if controllers or trains:
        print(json.dumps(dict(status='ATTACHED_EXISTING_PROCESSES',controllers=controllers,trains=trains)))
    else:
        from scripts.common_flow_state_encoder_factorial.remote_worker import load_plan
        load_plan(source_path,source_sha,'source')
        log_path=c.PRIVATE/'logs/migration_source_controller.log'
        log_path.parent.mkdir(parents=True,exist_ok=True)
        environment=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        with log_path.open('ab',buffering=0) as log:
            process=subprocess.Popen([sys.executable,'-u','-m',prefix+'remote_worker','--plan',str(source_path),
                '--plan-sha256',source_sha,'--mode','source'],cwd=c.ROOT,env=environment,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        print(json.dumps(dict(status='DETACHED_SOURCE_CONTROLLER_STARTED',pid=process.pid)))
"""
    return json.loads(bridge.python(script, 120))


def decision(snapshot):
    require(len(snapshot['controllers']) <= 1, 'DUPLICATE_REMOTE_SOURCE_CONTROLLERS')
    if snapshot['status'] and snapshot['status'].get('status') == 'FAILED_RETAINED_UNSTARTED_PRESERVED':
        return 'failed'
    if snapshot['completion']:
        return 'complete'
    if snapshot['controllers']:
        return 'attached'
    if snapshot['trains']:
        return 'waiting_for_orphan_sources'
    return 'launch' if len(snapshot['ready']) < 14 else 'missing_controller_completion'


def validate_completion(row, source, source_sha):
    require(row['status'] == 'REMOTE_SOURCE_SELECTIONS_COMPLETE'
            and row['plan_sha256'] == source_sha
            and row['original_lock_sha256'] == source['original_lock_sha256']
            and row['assigned_units'] == 14 and len(row['completed_units']) == 14
            and set(row['completed_units']) == {unit['name'] for unit in source['remote_source_units']},
            'REMOTE_COMPLETE_SOURCE_IDENTITY')


def local_transfer_verified(unit, source, source_sha):
    marker = c.PRIVATE / 'migration/verified_transfers' / (unit['name'] + '_source.json')
    if not marker.exists():
        return False
    row = c.read(marker)
    receipt = c.PUBLIC / 'fits' / (unit['name'] + '.json')
    runtime_path = c.PUBLIC / 'remote_runtime_receipts' / (unit['name'] + '_source.json')
    require(row['status'] == 'COMPLETE_VERIFIED' and row['unit'] == unit and row['mode'] == 'source'
            and row['original_lock_sha256'] == source['original_lock_sha256']
            and row['receipt_sha256'] == c.sha(receipt)
            and row['runtime_receipt_sha256'] == c.sha(runtime_path), 'LOCAL_TRANSFER_MARKER_IDENTITY')
    runtime = c.read(runtime_path)
    require(runtime['status'] == 'COMPLETE' and runtime['unit'] == unit and runtime['mode'] == 'source'
            and runtime['plan_sha256'] == source_sha
            and runtime['worker_source_sha256'] == source['remote_worker_sha256']
            and runtime['runtime_entry_sha256'] == source['runtime_entry_sha256']
            and runtime['pooled_projection_manifest_sha256'] == source['pooled_projection_manifest_sha256'],
            'LOCAL_TRANSFER_RUNTIME_IDENTITY')
    return completed(unit, 'source', source['original_lock_sha256'], verify_core=True)


def watch(bridge, path, expected_sha):
    transport, source = authenticate_transport(path, expected_sha)
    source_sha = transport['original_source_plan_sha256']
    assigned = {unit['name']: unit for unit in source['remote_source_units']}
    finished = set()
    events_path = c.PRIVATE / 'migration/MIGRATION_WATCH_EVENTS.json'
    events = c.read(events_path) if events_path.exists() else []
    last_action = None
    with c.process_lock(c.PRIVATE / 'MIGRATION_WATCH_LOCK'):
        while True:
            require(c.sha(path) == expected_sha and c.sha(SOURCE_PLAN) == source_sha,
                    'ACTIVE_TRANSPORT_OR_SOURCE_PLAN_CHANGED')
            try:
                snapshot = probe(bridge, source_sha)
                c.write(c.PRIVATE / 'migration/MIGRATION_WATCH_LATEST_PROBE.json', snapshot)
                if snapshot['status']:
                    c.write(c.PUBLIC / 'REMOTE_SOURCE_STATUS.json', snapshot['status'])
                for name in snapshot['ready']:
                    require(name in assigned, 'UNREGISTERED_COMPLETED_SOURCE_UNIT')
                    if name in finished:
                        continue
                    unit = assigned[name]
                    if not local_transfer_verified(unit, source, source_sha):
                        download_unit(bridge, unit, 'source')
                        require(local_transfer_verified(unit, source, source_sha), 'DOWNLOADED_SOURCE_CORE_VERIFICATION')
                    finished.add(name)
                    events.append(dict(event='SOURCE_UNIT_TRANSFER_VERIFIED', unit=name,
                        source_plan_sha256=source_sha, unix=time.time()))
                    c.write(events_path, events)
                    print('MIGRATION_WATCH_SOURCE_TRANSFERRED', name, 'REMAINING', 14-len(finished), flush=True)
                    publish('Verify migrated source ' + name)
                action = decision(snapshot)
                c.write(c.PUBLIC / 'MIGRATION_TRANSPORT_STATUS.json', dict(status=action,
                    transport_plan_sha256=expected_sha, original_source_plan_sha256=source_sha,
                    completed_source_transfers=sorted(finished), remaining_source_transfers=14-len(finished),
                    remote_controller_count=len(snapshot['controllers']),
                    orphan_source_process_count=len(snapshot['trains']) if not snapshot['controllers'] else 0,
                    target_evaluations_started_by_watcher=0, unix=time.time()))
                c.write(c.PUBLIC / 'RUN_STATUS.json', dict(status='SERVER_SOURCE_TRAINING',
                    completed_new_source_fits=10+len(finished), remaining_server_source_fits=14-len(finished),
                    target_evaluations=0, unix=time.time()))
                if action != last_action:
                    print('MIGRATION_WATCH_STATE', action, 'TRANSFERRED', len(finished), flush=True)
                    last_action = action
                if action == 'failed':
                    raise RuntimeError('REMOTE_SOURCE_CONTROLLER_FAILED_RETAINED')
                if action == 'missing_controller_completion':
                    raise RuntimeError('ALL_REMOTE_FITS_COMPLETE_WITHOUT_CONTROLLER_COMPLETION_REQUIRES_REVIEW')
                if action == 'complete':
                    validate_completion(snapshot['completion'], source, source_sha)
                    require(len(finished) == 14 and not snapshot['trains'], 'REMOTE_COMPLETION_TRANSFER_OR_PROCESS_MISMATCH')
                    c.write(c.PRIVATE / 'migration/REMOTE_WORKER_COMPLETE_source.json', snapshot['completion'])
                    bridge.download(CONTROLLER_LOG, c.PRIVATE / 'migration/source_controller.log')
                    c.write(c.PUBLIC / 'MIGRATION_TRANSPORT_COMPLETE.json', dict(status='PASS',
                        original_source_plan_sha256=source_sha, transport_plan_sha256=expected_sha,
                        original_experiment_lock_sha256=source['original_lock_sha256'],
                        verified_remote_source_transfers=14, original_local_source_completed=10,
                        watcher_target_evaluations=0, global_source_seal_created_by_watcher=False))
                    publish('Complete verified transport for all 14 migrated source fits')
                    print('ALL_14_SERVER_SOURCES_VERIFIED_NO_TARGET_EVALUATION', flush=True)
                    return
                if action == 'launch':
                    outcome = launch_detached(bridge, source_sha)
                    events.append(dict(event='DETACHED_SOURCE_LAUNCH_OR_ATTACH', outcome=outcome,
                        source_plan_sha256=source_sha, unix=time.time()))
                    c.write(events_path, events)
            except NETWORK_ERRORS as error:
                if not network_error(error):
                    raise
                c.write(c.PRIVATE / 'migration/watch_network_last_error.json', dict(
                    exception_type=type(error).__name__, source_plan_sha256=source_sha, unix=time.time()))
                time.sleep(10)
                # A lost launch response is resolved by the next read-only
                # process probe. Never replay a launch during reconnection.
                try:
                    bridge.reconnect()
                except NETWORK_ERRORS as reconnect_error:
                    if not network_error(reconnect_error):
                        raise
                    time.sleep(10)
            time.sleep(20)


def selftest():
    class CompileOnlyBridge:
        def python(self, source, timeout):
            compile(source, '<synthetic_remote_body>', 'exec')
            return '{}'

    empty = dict(controllers=[], trains=[], status=None, completion=None, ready=[])
    require(decision(empty) == 'launch', 'EMPTY_REGISTERED_RUNTIME_MAY_START')
    require(decision(dict(empty, controllers=[dict(pid=1)])) == 'attached', 'LIVE_CONTROLLER_MUST_ATTACH')
    require(decision(dict(empty, trains=[dict(pid=2)])) == 'waiting_for_orphan_sources', 'LIVE_ORPHAN_MUST_DRAIN')
    require(decision(dict(empty, status=dict(status='FAILED_RETAINED_UNSTARTED_PRESERVED'))) == 'failed', 'EXPLICIT_FAILURE_MUST_STOP')
    require(decision(dict(empty, ready=[str(i) for i in range(14)])) == 'missing_controller_completion', 'COMPLETE_FITS_MUST_NOT_RESTART')
    require(decision(dict(empty, completion=dict(status='synthetic'))) == 'complete', 'COMPLETION_REQUIRES_IDENTITY_CHECK')
    try:
        decision(dict(empty, controllers=[dict(pid=1), dict(pid=2)]))
    except AssertionError:
        pass
    else:
        raise AssertionError('DUPLICATE_CONTROLLERS_ACCEPTED')
    compile(remote_prelude('0'*64), '<synthetic_remote_probe>', 'exec')
    require(network_error(ConnectionResetError()), 'DISCONNECTED_TRANSPORT_MUST_REPROBE')
    require(not network_error(OSError(errno.ENOSPC, 'synthetic')), 'LOCAL_DISK_FAILURE_IS_NOT_NETWORK_FAILURE')
    require(not network_error(AuthenticationException('synthetic')), 'AUTHENTICATION_FAILURE_IS_NOT_TRANSIENT')
    probe(CompileOnlyBridge(), '0'*64)
    launch_detached(CompileOnlyBridge(), '0'*64)
    print('MIGRATION_WATCH_SYNTHETIC_GUARDS_PASS 13_CASES;TRAINING_0;TARGET_ARRAY_READS_0', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan')
    parser.add_argument('--plan-sha256')
    parser.add_argument('--selftest', action='store_true')
    arguments = parser.parse_args()
    if arguments.selftest:
        selftest()
        return
    require(arguments.plan and arguments.plan_sha256, 'TRANSPORT_PLAN_AND_SHA_REQUIRED')
    bridge = None
    power = None
    try:
        if os.name == 'nt':
            power = ctypes.windll.kernel32.SetThreadExecutionState
            require(power(0x80000001), 'SYSTEM_EXECUTION_REQUEST_FAILED')
        authenticate_transport(Path(arguments.plan), arguments.plan_sha256)
        bridge = Bridge()
        watch(bridge, Path(arguments.plan), arguments.plan_sha256)
    finally:
        if bridge is not None:
            bridge.close()
        if power is not None:
            power(0x80000000)


if __name__ == '__main__':
    main()
