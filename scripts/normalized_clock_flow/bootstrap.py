"""Authenticate existing remote caches and controls before any GPU dispatch."""
import re,zipfile
from . import common as c
from scripts.state_dynamics_shared_flow.transport import mkdirs

def bootstrap(bridge):
    paths=set()
    for folder in ('scripts','src','configs','report','results','tests'):
        paths.update(p for p in (c.ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv'))
    static={'INPUT_REUSE_AUTHENTICATION.json','REUSE_AUTHENTICATION.json','INITIALIZER_AUTHENTICATION.json','P0_ACCEPTANCE.json'}
    paths={p for p in paths if not p.is_relative_to(c.PUBLIC) or p.name in static}
    archive=c.PRIVATE/'bootstrap.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as out:
        for p in sorted(paths):out.write(p,p.relative_to(c.ROOT).as_posix())
    mkdirs(bridge.sftp,bridge.binding['remote_root']);bridge.upload(archive,'.cache/'+c.STAGE+'/bootstrap.zip')
    source='''import pathlib,zipfile,hashlib,json
root=pathlib.Path.cwd();arc=root/ARCHIVE;assert hashlib.sha256(arc.read_bytes()).hexdigest()==EXPECTED
with zipfile.ZipFile(arc) as z:z.extractall(root)
private=root/'.cache'/STAGE;private.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,v):pathlib.Path(p).write_text(json.dumps(v,sort_keys=True,indent=2)+'\\n')
for name,dest in LINKS.items():
 link=root/'.cache'/name;dest=pathlib.Path(dest)
 if not link.exists():link.symlink_to(dest,target_is_directory=True)
 assert link.resolve()==dest.resolve()
write(private/'BINDING.json',HISTORICAL)
write(private/'DATA_BINDINGS.json',read(pathlib.Path(FSD)/'.cache/future_subspace_distillation_v1/DATA_BINDINGS.json'))
oldprivate=pathlib.Path(REUSE_ROOT)/'.cache/mode_query_gradient_routing_v1'
old=read(oldprivate/'REUSE_BINDINGS.json');auth=read(root/'results'/STAGE/'REUSE_AUTHENTICATION.json');bindings={}
for name,a in auth.items():
 b=old[name]
 for field,expected in [('selected_path','selected_checkpoint_sha256'),('source_archive','source_archive_sha256'),('target_archive','target_archive_sha256'),('fit_receipt_path','old_fit_receipt_sha256'),('evaluation_receipt_path','old_evaluation_receipt_sha256')]:
  assert hashlib.sha256(pathlib.Path(b[field]).read_bytes()).hexdigest()==a[expected],(name,field)
 bindings[name]=b
write(private/'REUSE_BINDINGS.json',bindings)
assert (root/'scripts/__init__.py').is_file()
from scripts.normalized_clock_flow import common as c
assert c.ROOT==root and len(c.units())==40
print('NC_REMOTE_PACKAGE_DATA_AND_16_CONTROLS_AUTHENTICATED')
'''
    b=bridge.binding
    values=dict(ARCHIVE=repr('.cache/'+c.STAGE+'/bootstrap.zip'),EXPECTED=repr(c.sha(archive)),STAGE=repr(c.STAGE),
        LINKS=repr({'common_flow_state_encoder_factorial_v1':b['initializer_remote_root']+'/.cache/common_flow_state_encoder_factorial_v1',
            'common_flow_linux_confirmation_v1':b['previous_remote_root']+'/.cache/common_flow_linux_confirmation_v1',
            'backbone_flow_factorial_closure_v1':b['closure_remote_root']+'/.cache/backbone_flow_factorial_closure_v1',
            'future_subspace_distillation_v1':b['fsd_remote_root']+'/.cache/future_subspace_distillation_v1'}),
        HISTORICAL=repr(b['historical_roots']),FSD=repr(b['fsd_remote_root']),REUSE_ROOT=repr(b['reuse_remote_root']))
    for key,val in values.items():source=re.sub(r'\b'+key+r'\b',lambda m:val,source)
    print(bridge.python(source,300),flush=True)
