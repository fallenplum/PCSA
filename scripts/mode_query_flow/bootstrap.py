"""Copy shareable source and authenticate existing private server artifacts in place."""
import zipfile,re
from . import common as c
from scripts.state_dynamics_shared_flow.transport import mkdirs
def bootstrap(bridge):
    paths=set()
    for folder in ('scripts','src','configs','report','results'):
        paths.update(p for p in (c.ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv'))
    paths.update((c.ROOT/'tests').glob('test_mode_query_flow*.py'))
    paths.update(c.ROOT/rel for rel in c.read(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json')['code_sha256'])
    archive=c.PRIVATE/'bootstrap.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as out:
        for path in sorted(paths):out.write(path,path.relative_to(c.ROOT).as_posix())
    mkdirs(bridge.sftp,bridge.binding['remote_root']);bridge.upload(archive,'.cache/'+c.STAGE+'/bootstrap.zip')
    code='''import json,pathlib,zipfile,hashlib
root=pathlib.Path.cwd();archive=root/ARCHIVE
assert hashlib.sha256(archive.read_bytes()).hexdigest()==EXPECTED
with zipfile.ZipFile(archive) as f:
    for item in f.infolist():
        p=pathlib.PurePosixPath(item.filename)
        assert not p.is_absolute() and '..' not in p.parts and p.parts[0] in ('scripts','src','tests','configs','report','results')
    f.extractall(root)
private=root/'.cache'/STAGE;private.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,v):pathlib.Path(p).write_text(json.dumps(v,sort_keys=True,indent=2)+'\\n')
fsd=pathlib.Path(FSD_ROOT);oldprivate=fsd/'.cache/future_subspace_distillation_v1'
links={'common_flow_state_encoder_factorial_v1':pathlib.Path(INITIAL_ROOT)/'.cache/common_flow_state_encoder_factorial_v1',
'common_flow_linux_confirmation_v1':pathlib.Path(LINUX_ROOT)/'.cache/common_flow_linux_confirmation_v1',
'backbone_flow_factorial_closure_v1':pathlib.Path(CLOSURE_ROOT)/'.cache/backbone_flow_factorial_closure_v1'}
for name,destination in links.items():
    link=root/'.cache'/name
    if not link.exists():link.symlink_to(destination,target_is_directory=True)
    assert link.resolve()==destination.resolve()
write(private/'BINDING.json',HISTORICAL)
write(private/'DATA_BINDINGS.json',read(oldprivate/'DATA_BINDINGS.json'))
oldbindings=read(oldprivate/'REUSE_BINDINGS.json');auth=read(root/'results'/STAGE/'REUSE_AUTHENTICATION.json');bindings={}
for name,a in auth.items():
    previous=a['reference_unit_name'];b=oldbindings[previous]
    entry=dict(fit_root=b['fit_root'],selected_path=b['selected_path'],fit_receipt_path=b['fit_receipt_path'],
        evaluation_receipt_path=str(fsd/'results/future_subspace_distillation_v1/evaluation_receipts'/(previous+'.json')),
        source_archive=str(oldprivate/'evaluations'/previous/'source.npz'),target_archive=str(oldprivate/'evaluations'/previous/'target.npz'))
    for key,h in [('selected_path','selected_checkpoint_sha256'),('fit_receipt_path','old_fit_receipt_sha256'),('evaluation_receipt_path','old_evaluation_receipt_sha256'),('source_archive','source_archive_sha256'),('target_archive','target_archive_sha256')]:
        assert hashlib.sha256(pathlib.Path(entry[key]).read_bytes()).hexdigest()==a[h],(name,key)
    bindings[name]=entry
write(private/'REUSE_BINDINGS.json',bindings)
from scripts.mode_query_flow import common as c
for key,path in c.read(private/'DATA_BINDINGS.json').items():assert c.sha(path)==c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][key]['sha256']
print('MQ_16_SELECTED_AND_ALL_DATA_AUTHENTICATED')
'''
    values=dict(ARCHIVE=repr('.cache/'+c.STAGE+'/bootstrap.zip'),EXPECTED=repr(c.sha(archive)),STAGE=repr(c.STAGE),FSD_ROOT=repr(bridge.binding['fsd_remote_root']),INITIAL_ROOT=repr(bridge.binding['initializer_remote_root']),LINUX_ROOT=repr(bridge.binding['previous_remote_root']),CLOSURE_ROOT=repr(bridge.binding['closure_remote_root']),HISTORICAL=repr(bridge.binding['historical_roots']))
    for key,value in values.items():code=re.sub(r'\b'+key+r'\b',lambda m:value,code)
    print(bridge.python(code,300),flush=True)
