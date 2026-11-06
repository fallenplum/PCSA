"""Authenticate existing data/teacher/forty selected models in a new remote root."""
import zipfile,re
from . import common as c
from scripts.state_dynamics_shared_flow.transport import mkdirs
def bootstrap(bridge):
    paths={c.ROOT/rel for rel in c.read(c.FSD_REPORT/'EXPERIMENT_LOCK.json')['code_sha256']}
    for relative in ('scripts/fsd_conditional_evidence','scripts/future_subspace_distillation',
        'scripts/backbone_flow_factorial_closure','scripts/common_flow_state_encoder_factorial',
        'report/common_flow_state_encoder_factorial_v1','results/common_flow_state_encoder_factorial_v1','configs/common_flow_state_encoder_factorial_v1',
        'report/common_flow_linux_confirmation_v1','results/common_flow_linux_confirmation_v1',
        'report/pm16_flow_vs_query_v1','results/pm16_flow_vs_query_v1','configs/pm16_flow_vs_query_v1',
        'report/backbone_flow_factorial_closure_v1','results/backbone_flow_factorial_closure_v1','configs/backbone_flow_factorial_closure_v1',
        'report/future_subspace_distillation_v1','results/future_subspace_distillation_v1','configs/future_subspace_distillation_v1',
        c.CONFIG.relative_to(c.ROOT).as_posix(),c.REPORT.relative_to(c.ROOT).as_posix(),c.PUBLIC.relative_to(c.ROOT).as_posix()):
        paths.update(p for p in (c.ROOT/relative).rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv'))
    paths.update((c.ROOT/'tests').glob('test_fsd_conditional_evidence*.py'))
    for path in list(paths):
        for parent in path.parents:
            if parent==c.ROOT:break
            if (parent/'__init__.py').is_file():paths.add(parent/'__init__.py')
    archive=c.PRIVATE/'bootstrap.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as out:
        for path in sorted(paths):out.write(path,path.relative_to(c.ROOT).as_posix())
    mkdirs(bridge.sftp,bridge.binding['remote_root']);bridge.upload(archive,'.cache/'+c.STAGE+'/bootstrap.zip')
    source='''import json,pathlib,zipfile,hashlib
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
'backbone_flow_factorial_closure_v1':pathlib.Path(CLOSURE_ROOT)/'.cache/backbone_flow_factorial_closure_v1',
'future_subspace_distillation_v1':oldprivate}
for name,destination in links.items():
    link=root/'.cache'/name
    if not link.exists():link.symlink_to(destination,target_is_directory=True)
    assert link.resolve()==destination.resolve()
write(private/'BINDING.json',dict(HISTORICAL,fsd_root=str(fsd)))
write(private/'DATA_BINDINGS.json',read(oldprivate/'DATA_BINDINGS.json'))
oldbindings=read(oldprivate/'REUSE_BINDINGS.json');auth=read(root/'results'/STAGE/'REUSE_AUTHENTICATION.json');bindings={}
for name,a in auth.items():
    if a['old_unit']['action']=='new_train':
        fitroot=oldprivate/'fits'/name;selected=fitroot/'selected.pt';fitpath=fsd/'results/future_subspace_distillation_v1/fits'/(name+'.json')
    else:
        b=oldbindings[name];fitroot=pathlib.Path(b['fit_root']);selected=pathlib.Path(b['selected_path']);fitpath=pathlib.Path(b['fit_receipt_path'])
    entry=dict(fit_root=str(fitroot),selected_path=str(selected),fit_receipt_path=str(fitpath),
        evaluation_receipt_path=str(fsd/'results/future_subspace_distillation_v1/evaluation_receipts'/(name+'.json')),
        source_archive=str(oldprivate/'evaluations'/name/'source.npz'),target_archive=str(oldprivate/'evaluations'/name/'target.npz'))
    for key,h in [('selected_path','selected_checkpoint_sha256'),('fit_receipt_path','old_fit_receipt_sha256'),('evaluation_receipt_path','old_evaluation_receipt_sha256'),('source_archive','source_archive_sha256'),('target_archive','target_archive_sha256')]:
        assert hashlib.sha256(pathlib.Path(entry[key]).read_bytes()).hexdigest()==a[h],(name,key)
    bindings[name]=entry
write(private/'REUSE_BINDINGS.json',bindings)
from scripts.fsd_conditional_evidence import common as c
for key,path in c.read(private/'DATA_BINDINGS.json').items():assert c.sha(path)==c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][key]['sha256']
print('EVID_40_SELECTED_DATA_TEACHER_BINDINGS_AUTHENTICATED')
'''
    replacements=dict(ARCHIVE=repr('.cache/'+c.STAGE+'/bootstrap.zip'),EXPECTED=repr(c.sha(archive)),STAGE=repr(c.STAGE),
        FSD_ROOT=repr(bridge.binding['fsd_remote_root']),INITIAL_ROOT=repr(bridge.binding['initializer_remote_root']),
        LINUX_ROOT=repr(bridge.binding['previous_remote_root']),CLOSURE_ROOT=repr(bridge.binding['closure_remote_root']),HISTORICAL=repr(bridge.binding['historical_roots']))
    for key,value in replacements.items():source=re.sub(r'\b'+key+r'\b',lambda m:value,source)
    print(bridge.python(source,300),flush=True)
