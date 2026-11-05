"""Reuse the authenticated Linux data and sixteen selected instances in place."""
import zipfile
from . import common as c
from scripts.state_dynamics_shared_flow.transport import mkdirs


def bootstrap(bridge):
    paths={c.ROOT/relative for relative in c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['code_sha256']}
    for relative in ('scripts/correspondence_transport_mamba','scripts/backbone_flow_factorial_closure',
        'scripts/common_flow_state_encoder_factorial','configs/common_flow_state_encoder_factorial_v1',
        'report/common_flow_state_encoder_factorial_v1','results/common_flow_state_encoder_factorial_v1',
        'report/common_flow_linux_confirmation_v1','results/common_flow_linux_confirmation_v1',
        'report/pm16_flow_vs_query_v1','results/pm16_flow_vs_query_v1','configs/pm16_flow_vs_query_v1',
        'report/backbone_flow_factorial_closure_v1','results/backbone_flow_factorial_closure_v1',
        'configs/backbone_flow_factorial_closure_v1',c.CONFIG.relative_to(c.ROOT).as_posix(),
        c.REPORT.relative_to(c.ROOT).as_posix(),c.PUBLIC.relative_to(c.ROOT).as_posix()):
        paths.update(p for p in (c.ROOT/relative).rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv'))
    paths.update((c.ROOT/'tests').glob('test_correspondence_transport_mamba*.py'))
    for path in list(paths):
        assert path.is_file(),path
        for parent in path.parents:
            if parent==c.ROOT:break
            initializer=parent/'__init__.py'
            if initializer.is_file():paths.add(initializer)
    archive=c.PRIVATE/'bootstrap.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as target:
        for path in sorted(paths):target.write(path,path.relative_to(c.ROOT).as_posix())
    mkdirs(bridge.sftp,bridge.binding['remote_root'])
    bridge.upload(archive,'.cache/'+c.STAGE+'/bootstrap.zip')
    source='''import hashlib,json,pathlib,zipfile
root=pathlib.Path.cwd();archive=root/ARCHIVE
assert hashlib.sha256(archive.read_bytes()).hexdigest()==EXPECTED
with zipfile.ZipFile(archive) as handle:
    for item in handle.infolist():
        path=pathlib.PurePosixPath(item.filename)
        assert not path.is_absolute() and '..' not in path.parts and '\\\\' not in item.filename
        assert path.parts[0] in ('scripts','src','tests','configs','report','results')
        assert (root/item.filename).resolve().is_relative_to(root.resolve())
    handle.extractall(root)
private=root/'.cache'/STAGE;private.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,v):pathlib.Path(p).write_text(json.dumps(v,sort_keys=True,indent=2)+'\\n')
links={'common_flow_linux_confirmation_v1':pathlib.Path(LINUX_ROOT)/'.cache/common_flow_linux_confirmation_v1',
'common_flow_state_encoder_factorial_v1':pathlib.Path(INITIAL_ROOT)/'.cache/common_flow_state_encoder_factorial_v1',
'pm16_flow_vs_query_v1':pathlib.Path(QUERY_ROOT)/'.cache/pm16_flow_vs_query_v1',
'backbone_flow_factorial_closure_v1':pathlib.Path(CLOSURE_ROOT)/'.cache/backbone_flow_factorial_closure_v1'}
for name,destination in links.items():
    link=root/'.cache'/name
    if not link.exists():link.symlink_to(destination,target_is_directory=True)
    assert link.resolve()==destination.resolve()
old_root=pathlib.Path(CLOSURE_ROOT);old_private=links['backbone_flow_factorial_closure_v1']
write(private/'BINDING.json',HISTORICAL)
write(private/'DATA_BINDINGS.json',read(old_private/'DATA_BINDINGS.json'))
old_bindings=read(old_private/'REUSE_BINDINGS.json');auth=read(root/'results'/STAGE/'REUSE_AUTHENTICATION.json');bindings={}
for name,a in auth.items():
    oldname=a['reference_unit_name']
    if oldname in old_bindings:
        old=old_bindings[oldname]
        fit_root=old['fit_root'];selected=old['selected_path'];fit_path=old['fit_receipt_path']
    else:
        fit_root=str(old_private/'fits'/oldname);selected=str(pathlib.Path(fit_root)/'selected.pt')
        fit_path=str(old_root/'results/backbone_flow_factorial_closure_v1/fits'/(oldname+'.json'))
    entry=dict(selected_path=selected,fit_root=fit_root,fit_receipt_path=fit_path,
      evaluation_receipt_path=str(old_root/'results/backbone_flow_factorial_closure_v1/evaluation_receipts'/(oldname+'.json')),
      source_archive=str(old_private/'evaluations'/oldname/'source.npz'),target_archive=str(old_private/'evaluations'/oldname/'target.npz'))
    for key,h in [('selected_path','selected_checkpoint_sha256'),('fit_receipt_path','old_fit_receipt_sha256'),('evaluation_receipt_path','old_evaluation_receipt_sha256'),('source_archive','source_archive_sha256'),('target_archive','target_archive_sha256')]:
        assert hashlib.sha256(pathlib.Path(entry[key]).read_bytes()).hexdigest()==a[h],(name,key)
    bindings[name]=entry
assert len(bindings)==16;write(private/'REUSE_BINDINGS.json',bindings)
from scripts.correspondence_transport_mamba import common as c
authentication=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
for key,path in c.read(private/'DATA_BINDINGS.json').items():assert c.sha(path)==authentication['archives'][key]['sha256']
legacy=pathlib.Path(HISTORICAL['legacy_root'])/'.cache/state_dynamics_shared_flow_v1'
assert c.sha(legacy/'DATA_AUTHENTICATION.json')==authentication['legacy_data_authentication_sha256']
for fold,entry in authentication['folds'].items():assert c.sha(legacy/'data'/fold/'aux_support.npz')==entry['aux_support_sha256']
print('PG_BOOTSTRAP_16_FIXED_CONTROLS_AND_FROZEN_DATA_AUTHENTICATED')
'''
    replacements=dict(ARCHIVE=repr('.cache/'+c.STAGE+'/bootstrap.zip'),EXPECTED=repr(c.sha(archive)),
        STAGE=repr(c.STAGE),LINUX_ROOT=repr(bridge.binding['previous_remote_root']),
        INITIAL_ROOT=repr(bridge.binding['initializer_remote_root']),QUERY_ROOT=repr(bridge.binding['query_remote_root']),
        CLOSURE_ROOT=repr(bridge.binding['closure_remote_root']),HISTORICAL=repr(bridge.binding['historical_roots']))
    import re
    for key,value in replacements.items():source=re.sub(r'\b'+key+r'\b',lambda match:value,source)
    print(bridge.python(source,300),flush=True)
