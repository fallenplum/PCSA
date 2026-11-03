"""SHA-verified return of completed units and aggregate milestone publication."""
import argparse,getpass,inspect,tempfile
from pathlib import Path
from . import common as c
from .publication import publish
from scripts.state_dynamics_shared_flow import local_bridge as old

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--user',required=True);p.add_argument('--remote',required=True);a=p.parse_args()
    # Reuse the audited transport and member-path guard; only stage/cache paths
    # and the reviewed publisher are rebound in this isolated process.
    old.c=c;old.publish=lambda message:publish('Multiprefix '+message.replace('SD-Flow ',''))
    source=inspect.getsource(old.archive_download).replace('state_dynamics_shared_flow_v1',c.STAGE)
    before="out=root/'.cache/"+c.STAGE+"/transfer_archives'/(KIND+'_'+UNIT+'.tar.gz')"
    assert source.count(before)==1
    source=source.replace(before,"out=Path('/dev/shm/pcsa_multiprefix_transfer_archives')/(KIND+'_'+UNIT+'.tar.gz')")
    source=source.replace('str(out.relative_to(root))','str(out)')
    source=source.replace("remote+'/'+record['archive']","record['archive']")
    source=source.replace("downloaded=c.PRIVATE/'download_archives'/(kind+'_'+unit+'.tar.gz')","downloaded=Path(tempfile.gettempdir())/'pcsa_multiprefix_transfer_archives'/(kind+'_'+unit+'.tar.gz')")
    # Multiprefix has a limited source cutoff analysis instead of old diagnostics.
    source=source.replace("folder=root/'.cache/"+c.STAGE+"'/KIND/UNIT","folder=root/'.cache/"+c.STAGE+"'/('cutoff_analysis' if KIND=='diagnostics' else KIND)/UNIT")
    # Reused units have no additional diagnostic files: package an empty folder.
    source=source.replace("out.parent.mkdir(parents=True,exist_ok=True)","out.parent.mkdir(parents=True,exist_ok=True)\nfolder.mkdir(parents=True,exist_ok=True)")
    namespace=dict(vars(old),tempfile=tempfile);exec(compile(source,__file__,'exec'),namespace)
    old.archive_download=namespace['archive_download']
    old.run(a.host,a.port,a.user,getpass.getpass('SSH password: '),a.remote)

if __name__=='__main__':main()
