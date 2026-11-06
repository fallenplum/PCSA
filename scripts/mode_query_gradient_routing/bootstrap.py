"""Bootstrap authenticated data and reuse bindings for the gradient-routing stage."""
import zipfile,re
from . import common as c
from scripts.state_dynamics_shared_flow.transport import mkdirs

def bootstrap(bridge):
 paths=set()
 for folder in ('scripts','src','configs','report','results','tests'):
  paths.update(p for p in (c.ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv'))
 paths={p for p in paths if not p.is_relative_to(c.PUBLIC) or p.name in ('INPUT_REUSE_AUTHENTICATION.json','REUSE_AUTHENTICATION.json','INITIALIZER_AUTHENTICATION.json','P0_ACCEPTANCE.json')}
 archive=c.PRIVATE/'bootstrap.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as out:
  for path in sorted(paths):out.write(path,path.relative_to(c.ROOT).as_posix())
 mkdirs(bridge.sftp,bridge.binding['remote_root']);bridge.upload(archive,'.cache/'+c.STAGE+'/bootstrap.zip')
 oldquery=bridge.binding['query_remote_root'];fsd=bridge.binding['fsd_remote_root'];initial=bridge.binding['initializer_remote_root'];linux=bridge.binding['previous_remote_root'];closure=bridge.binding['closure_remote_root']
 source="""import pathlib,zipfile,hashlib,json
root=pathlib.Path.cwd();arc=root/ARCHIVE;assert hashlib.sha256(arc.read_bytes()).hexdigest()==EXPECTED
with zipfile.ZipFile(arc) as f:f.extractall(root)
private=root/'.cache'/STAGE;private.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,v):pathlib.Path(p).write_text(json.dumps(v,sort_keys=True,indent=2)+'\\n')
for name,dest in {'common_flow_state_encoder_factorial_v1':pathlib.Path(INITIAL_ROOT)/'.cache/common_flow_state_encoder_factorial_v1','common_flow_linux_confirmation_v1':pathlib.Path(LINUX_ROOT)/'.cache/common_flow_linux_confirmation_v1','backbone_flow_factorial_closure_v1':pathlib.Path(CLOSURE_ROOT)/'.cache/backbone_flow_factorial_closure_v1','future_subspace_distillation_v1':pathlib.Path(FSD_ROOT)/'.cache/future_subspace_distillation_v1'}.items():
 link=root/'.cache'/name
 if not link.exists():link.symlink_to(dest,target_is_directory=True)
 assert link.resolve()==dest.resolve()
oldroot=pathlib.Path(QUERY_ROOT);oldprivate=oldroot/'.cache/mode_query_flow_v1'
initialauth=read(root/'results'/STAGE/'INITIALIZER_AUTHENTICATION.json')
for key,entry in initialauth['untrained_archives'].items():
 if key.startswith('MQ-SG/'):continue
 source=oldprivate/'initializations'/entry['filename'];dest=private/'initializations'/entry['filename']
 assert hashlib.sha256(source.read_bytes()).hexdigest()==entry['sha256']
 dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():dest.write_bytes(source.read_bytes())
 assert hashlib.sha256(dest.read_bytes()).hexdigest()==entry['sha256']
write(private/'BINDING.json',HISTORICAL)
dataprivate=pathlib.Path(FSD_ROOT)/'.cache/future_subspace_distillation_v1'
write(private/'DATA_BINDINGS.json',json.loads((dataprivate/'DATA_BINDINGS.json').read_text()))
oldreuse=read(dataprivate/'REUSE_BINDINGS.json');auth=read(root/'results'/STAGE/'REUSE_AUTHENTICATION.json');bindings={}
for name,a in auth.items():
 ref=a['reference_unit_name']
 if ref.startswith(('HUST_MQ','RWTH_MQ','ISU_ILCC_MQ','MATR_MQ')):
  fitname=ref;b=dict(fit_root=str(oldprivate/'fits'/fitname),selected_path=str(oldprivate/'fits'/fitname/'selected.pt'),fit_receipt_path=str(oldroot/'results/mode_query_flow_v1/fits'/(fitname+'.json')),evaluation_receipt_path=str(oldroot/'results/mode_query_flow_v1/evaluation_receipts'/(fitname+'.json')),source_archive=str(oldprivate/'evaluations'/fitname/'source.npz'),target_archive=str(oldprivate/'evaluations'/fitname/'target.npz'))
 else:
  refkey=ref.replace('_PM16_','_M-F_').replace('_PA16_QUERY_','_A-Q_')
  b=oldreuse[refkey]
 for key,hkey in [('selected_path','selected_checkpoint_sha256'),('source_archive','source_archive_sha256')]:assert hashlib.sha256(pathlib.Path(b[key]).read_bytes()).hexdigest()==a[hkey],(name,key)
 bindings[name]=b
write(private/'REUSE_BINDINGS.json',bindings)
print('MQ_SG_REMOTE_BOOTSTRAP_AUTHENTICATED')
"""
 vals=dict(ARCHIVE=repr('.cache/'+c.STAGE+'/bootstrap.zip'),EXPECTED=repr(c.sha(archive)),STAGE=repr(c.STAGE),QUERY_ROOT=repr(oldquery),FSD_ROOT=repr(fsd),INITIAL_ROOT=repr(initial),LINUX_ROOT=repr(linux),CLOSURE_ROOT=repr(closure),HISTORICAL=repr(bridge.binding['historical_roots']))
 for k,v in vals.items():source=re.sub(r'\b'+k+r'\b',lambda m:v,source)
 print(bridge.python(source,300),flush=True)
