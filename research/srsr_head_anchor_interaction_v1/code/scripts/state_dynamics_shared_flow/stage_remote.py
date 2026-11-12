"""Stage authenticated opaque caches and code, never persist SSH passwords."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shlex
import sys
from . import common as c
from .transport import connect, execute, mkdirs, upload_file


def stage(host,port,user,password,remote,code_only=False):
    client=connect(host,port,user,password)
    command='/usr/bin/python3 - <<\'PY\'\nimport os,json\np='+repr(remote)+"\nif not os.path.exists(p):\n os.mkdir(p,0o700)\n open(p+'/PCSA_RUN_ID','w').write('state_dynamics_shared_flow_v1_20261103')\nelse:\n assert open(p+'/PCSA_RUN_ID').read()=='state_dynamics_shared_flow_v1_20261103'\nPY"
    rc,out,err=execute(client,command);assert rc==0,(out,err)
    inherited=c.read(c.REPORT.parent/'mamba_flow_fair_confirmation_v1/FAIR_COMPARISON_LOCK.json')
    files=set(inherited['code_sha256'])
    files.update(p.relative_to(c.ROOT).as_posix() for p in (c.ROOT/'scripts/state_dynamics_shared_flow').glob('*.py'))
    files.add('tests/test_state_dynamics_shared_flow.py')
    files.add('configs/state_dynamics_shared_flow_v1.json')
    files.update(p.relative_to(c.ROOT).as_posix() for p in c.REPORT.glob('*') if p.is_file())
    if not code_only:
        files.update(p.relative_to(c.ROOT).as_posix() for p in c.PUBLIC.glob('*.json'))
    files.add('report/mamba_flow_fair_confirmation_v1/FAIR_COMPARISON_LOCK.json')
    for rel in list(files):
        for parent in (c.ROOT/rel).parents:
            if parent==c.ROOT:break
            init=parent/'__init__.py'
            if init.is_file():files.add(init.relative_to(c.ROOT).as_posix())
    sftp=client.open_sftp()
    for rel in sorted(files):
        assert rel.endswith(('.py','.md','.json')) and not rel.startswith('.cache/')
        mkdirs(sftp,remote+'/'+rel.rsplit('/',1)[0]);sftp.put(str(c.ROOT/rel),remote+'/'+rel)
    if code_only:
        sftp.close();client.close()
        print('CODE_ONLY_STAGED',len(files),'private_data_and_weights_opened',0,flush=True)
        return
    jobs=[]
    for row in c.read(c.PRIVATE/'UPLOAD_SOURCES.json'):
        jobs.append((Path(row['source']),'.cache/'+c.STAGE+'/'+row['destination']))
    for p in sorted((c.PRIVATE/'data').rglob('*')):
        if p.is_file():jobs.append((p,p.relative_to(c.ROOT).as_posix()))
    for p in sorted((c.PRIVATE/'reused').rglob('*')):
        if p.is_file():jobs.append((p,p.relative_to(c.ROOT).as_posix()))
    jobs.append((c.PRIVATE/'DATA_AUTHENTICATION.json','.cache/'+c.STAGE+'/DATA_AUTHENTICATION.json'))
    # Historical target predictions remain local. Only necessary selected
    # weights and source-validation evidence are staged for permitted reuse.
    prior=c.ROOT.parent/'_mamba_flow_fair_confirmation_worktree'
    for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
        for fold in c.FOLDS:
            oldname=fold+'_'+arm+'_seed42'
            for filename in ['selected.pt','source_validation.npz','history.json','per_cell_source_validation.json']:
                jobs.append((prior/'.cache/mamba_flow_fair_confirmation_v1/fits'/oldname/filename,
                    '.cache/'+c.STAGE+'/reused_baselines/'+oldname+'/'+filename))
            jobs.append((prior/'results/mamba_flow_fair_confirmation_v1/fits'/(oldname+'.json'),
                '.cache/'+c.STAGE+'/reused_baselines/'+oldname+'/receipt.json'))
    sftp.close();client.close()
    def transfer(job):
        cl=connect(host,port,user,password);sf=cl.open_sftp()
        try:upload_file(sf,job[0],remote+'/'+job[1])
        finally:sf.close();cl.close()
        return job[0].stat().st_size
    total=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(transfer,j) for j in jobs]
        for count,f in enumerate(as_completed(futures),1):
            total+=f.result()
            if count%8==0:print('TRANSFER',count,'/',len(jobs),'MiB',round(total/2**20,1),flush=True)
    print('STAGING_COMPLETE','files',len(files)+len(jobs),'bytes',total,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--host',required=True);parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--user',required=True);parser.add_argument('--remote',required=True)
    parser.add_argument('--code-only',action='store_true')
    a=parser.parse_args();password=sys.stdin.readline().rstrip('\r\n')
    stage(a.host,a.port,a.user,password,a.remote,a.code_only)
