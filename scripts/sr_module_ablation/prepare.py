"""Restore the existing Linux data identities, accept and seal the 16-fit run."""
from pathlib import Path
import json
import shlex
from . import common as c


def bootstrap(bridge):
    binding = bridge.binding
    source = binding['previous_remote_root']
    target = binding['remote_root']
    code = '''import pathlib,shutil,json
old=pathlib.Path(OLD)
new=pathlib.Path(NEW)
assert old.is_dir() and new!=old and new.parent==old.parent
new.mkdir(mode=0o700,exist_ok=True)
for folder in ('scripts','src','tests'):
 shutil.copytree(old/folder,new/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for folder in ('.cache/'+STAGE,'results/'+STAGE,'report/'+STAGE,'configs/'+STAGE):
 (new/folder).mkdir(parents=True,exist_ok=True)
stage=old/'.cache/self_reference_selection_factorial_v1'
def read(path):return json.loads(path.read_text())
def resolve(value):
 path=pathlib.Path(value)
 return str(path if path.is_absolute() else old/path)
legacy=read(stage/'DATA_BINDINGS.json')
physical=read(stage/'PHYSICAL_BINDINGS.json')
for row in physical['cells'].values():row['path']=resolve(row['path'])
old_input=read(old/'results/self_reference_selection_factorial_v1/INPUT_REUSE_AUTHENTICATION.json')
roles={}
for fold in FOLDS:
 for role in ('train','val','test'):
  view=stage/'views'/fold/(role+'.npz')
  receipt=read(view.with_suffix('.json'))
  roles[fold+'/'+role]=dict(archive_path=resolve(legacy[fold+'/'+role]),archive_sha256=old_input['archives'][fold+'/'+role]['sha256'],reference_path=str(view),reference_sha256=receipt['archive_sha256'])
old_scalers=read(stage/'ORIGINAL_SCALER_BINDINGS.json')
old_aux=read(stage/'AUXILIARY_BINDINGS.json')
import hashlib
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
scalers={};auxiliary={}
for fold in FOLDS:
 original=resolve(old_scalers[fold]['path'])
 reference=str(stage/'reference_scalers'/(fold+'.json'))
 scalers[fold]=dict(original=dict(path=original,sha256=sha(original)),reference=dict(path=reference,sha256=sha(reference)))
 auxiliary[fold]=dict(path=resolve(old_aux[fold]),sha256=old_input['folds'][fold]['aux_support_sha256'])
for name,value in (('INPUT_BINDINGS.json',dict(roles=roles,scalers=scalers,auxiliary=auxiliary)),('PHYSICAL_BINDINGS.json',physical)):
 (new/'.cache'/STAGE/name).write_text(json.dumps(value,sort_keys=True,indent=2))
print(json.dumps(dict(status='REMOTE_LEGACY_INPUT_BINDINGS_RESTORED',physical_cells=len(physical['cells']))))
'''
    for key, value in dict(OLD=repr(source), NEW=repr(target), STAGE=repr(c.STAGE), FOLDS=repr(c.FOLDS)).items():
        import re
        code = re.sub(r'\b' + key + r'\b', lambda match: value, code)
    command = shlex.quote(binding['remote_python']) + ' -'
    stdin, stdout, stderr = bridge.client.exec_command(command, timeout=180)
    stdin.write(code)
    stdin.channel.shutdown_write()
    output, error = stdout.read().decode(), stderr.read().decode()
    if stdout.channel.recv_exit_status():
        c.write(c.PRIVATE / 'BOOTSTRAP_ERROR.json', dict(stdout=output, stderr=error))
        raise RuntimeError('REMOTE_INPUT_BOOTSTRAP_FAILED')
    print(output.strip(), flush=True)
    for folder in (c.ROOT / 'scripts/sr_module_ablation', c.CONFIG):
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.json', '.md'):
                bridge.upload(path, path.relative_to(c.ROOT).as_posix())
    for path in (c.ROOT / 'tests').glob('test_sr_module_ablation*.py'):
        bridge.upload(path, path.relative_to(c.ROOT).as_posix())
    for path in (c.PRIVATE / 'initializations').glob('*.pt'):
        bridge.upload(path, path.relative_to(c.ROOT).as_posix())
    for name in ('INITIALIZER_AUTHENTICATION.json', 'INPUT_REUSE_AUTHENTICATION.json', 'SOURCE_DATA_IDENTITIES.json'):
        bridge.upload(c.PUBLIC / name, (c.PUBLIC / name).relative_to(c.ROOT).as_posix())
    bridge.upload(c.PRIVATE / 'PHYSICAL_IDENTITIES.json', '.cache/' + c.STAGE + '/PHYSICAL_IDENTITIES.json')
    for path in (c.PRIVATE / 'global_scales').glob('*.json'):
        if not path.name.endswith('_fit_references.json'):
            bridge.upload(path, path.relative_to(c.ROOT).as_posix())
    print('REMOTE_BOOTSTRAP_READY', flush=True)


def acceptance_and_freeze(bridge):
    code = '''import pathlib,subprocess,sys,os,json
from scripts.common_flow_state_encoder_factorial.remote_worker import gpu_cards
cards=[card for card in gpu_cards() if card['model']=='NVIDIA RTX A6000' and card['free_MiB']>=4096]
assert cards,'A6000_HEADROOM_REQUIRED'
card=sorted(cards,key=lambda row:(row['utilization_percent'],-row['free_MiB']))[0]
log=pathlib.Path('.cache/'+STAGE+'/acceptance.log')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUTF8='1',PYTHONUNBUFFERED='1')
with log.open('ab',buffering=0) as out:
 tests=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_sr_module_ablation_views.py'],env=env,stdout=out,stderr=subprocess.STDOUT)
 assert tests.returncode==0,'FINITE_TESTS_FAILED'
 prepare=subprocess.run([sys.executable,'-u','-m','scripts.sr_module_ablation.views'],env=env,stdout=out,stderr=subprocess.STDOUT)
 assert prepare.returncode==0,'SOURCE_GLOBAL_VIEWS_FAILED'
 accepted=subprocess.run([sys.executable,'-u','-m','scripts.sr_module_ablation.runtime_entry','--mode','acceptance'],env=env,stdout=out,stderr=subprocess.STDOUT)
print(json.dumps(dict(returncode=accepted.returncode,gpu_index=card['index'])))
assert accepted.returncode==0,'FINITE_GPU_ACCEPTANCE_FAILED'
'''.replace('STAGE', repr(c.STAGE))
    attempts = c.read(c.PUBLIC / 'P0_ATTEMPT_HISTORY.json') if (c.PUBLIC / 'P0_ATTEMPT_HISTORY.json').exists() else []
    attempts.append(dict(attempt=len(attempts)+1,status='STARTED',optimizer_updates=0))
    c.write(c.PUBLIC / 'P0_ATTEMPT_HISTORY.json', attempts)
    try:
        print('GPU_ACCEPTANCE', bridge.python(code, 1800), flush=True)
        attempts[-1]['status'] = 'PASS'
    except BaseException:
        attempts[-1]['status'] = 'FAILED_RETAINED'
        raise
    finally:
        c.write(c.PUBLIC / 'P0_ATTEMPT_HISTORY.json', attempts)
        for relative in ('.cache/'+c.STAGE+'/acceptance.log',
                         'results/'+c.STAGE+'/P0_ACCEPTANCE.json',
                         'results/'+c.STAGE+'/SOURCE_GLOBAL_REFERENCE_VIEW_AUDIT.json'):
            try:
                bridge.download(relative, c.ROOT / relative)
            except FileNotFoundError:
                pass
    accepted = c.read(c.PUBLIC / 'P0_ACCEPTANCE.json')
    assert accepted['status'] == 'PASS' and accepted['optimizer_updates'] == 0
    scientific = ('common.py','model.py','views.py','train.py','io.py','losses.py','worker.py','worker_entry.py','runtime_entry.py','acceptance.py','evaluate.py')
    code_sha = {('scripts/sr_module_ablation/' + name): c.sha(c.ROOT / 'scripts/sr_module_ablation' / name) for name in scientific}
    for relative, digest in accepted['loaded_project_modules_sha256'].items():
        assert c.sha(c.ROOT / relative) == digest, relative
        code_sha[relative] = digest
    artifacts = [c.SPEC, c.TASK, c.PUBLIC/'P0_ACCEPTANCE.json',
                 c.PUBLIC/'SOURCE_GLOBAL_REFERENCE_VIEW_AUDIT.json',
                 c.PUBLIC/'INITIALIZER_AUTHENTICATION.json',c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json',
                 c.PUBLIC/'REUSE_AUTHENTICATION.json',c.PUBLIC/'P0_ATTEMPT_HISTORY.json',
                 c.PUBLIC/'SOURCE_DATA_IDENTITIES.json',c.PRIVATE/'PHYSICAL_IDENTITIES.json']
    artifacts += list((c.PRIVATE/'initializations').glob('*.pt'))
    artifacts += [path for path in (c.PRIVATE/'global_scales').glob('*.json') if not path.name.endswith('_fit_references.json')]
    initials = dict(accepted['initializations'])
    for unit in c.units():
        initials[unit['name']] = initials[unit['arm']+'/'+str(unit['seed'])]
    from .train import configuration
    from .worker import POLICY
    lock = dict(status='FROZEN_BEFORE_16_NEW_SOURCE_FITS',new_fits=16,
        reused_selected_models=32,main_evaluation_units=48,max_new_successful_updates=64000,
        units=c.units(),initializations=initials,
        configurations={arm:configuration(arm) for arm in c.NEW_ARMS},
        code_sha256=code_sha,artifact_sha256={path.relative_to(c.ROOT).as_posix():c.sha(path) for path in artifacts},
        target_results_used_for_configuration=False,update0_selected_allowed=False,
        data_coordinate='provided_record;physical100_unresolved')
    c.write(c.REPORT/'EXPERIMENT_LOCK.json',lock)
    c.verify_lock()
    plan = dict(status='FROZEN',lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        worker_sha256=c.sha(c.ROOT/'scripts/sr_module_ablation/worker.py'),
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/sr_module_ablation/runtime_entry.py'),
        platform_acceptance_relative_path='results/'+c.STAGE+'/P0_ACCEPTANCE.json',
        platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        all_units=c.units(),source_units=c.units(),resource_policy=POLICY,
        all_source_selection_before_target=True)
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan)
    for relative in code_sha:
        bridge.upload(c.ROOT/relative,relative)
    for path in artifacts + [c.REPORT/'EXPERIMENT_LOCK.json',c.PUBLIC/'WORKER_EXECUTION_PLAN.json']:
        bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    print('REMOTE_LOCK',bridge.python('from scripts.sr_module_ablation import common as c; c.verify_lock(); print("MODULE_16_SOURCE_LOCK_VERIFIED")',120),flush=True)
