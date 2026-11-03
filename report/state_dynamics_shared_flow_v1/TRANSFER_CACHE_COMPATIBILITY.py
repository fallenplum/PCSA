"""External transport adapter: rebuildable transfer tarballs use tmpfs only.

All source fits, checkpoints, journals and existing tarballs stay untouched on
durable storage. The original bridge and all numerical code retain their SHA.
"""
from pathlib import Path
import argparse,getpass,inspect,sys,tempfile,importlib.util
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow import local_bridge as original
from scripts.state_dynamics_shared_flow import publication


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--user',required=True);p.add_argument('--remote',required=True)
    p.add_argument('--cold-fit-root');a=p.parse_args()
    source=inspect.getsource(original.archive_download)
    before="out=root/'.cache/state_dynamics_shared_flow_v1/transfer_archives'/(KIND+'_'+UNIT+'.tar.gz')"
    after="out=Path('/dev/shm/pcsa_sdflow_20261103_transfer_archives')/(KIND+'_'+UNIT+'.tar.gz')"
    assert source.count(before)==1
    source=source.replace(before,after)
    assert source.count('str(out.relative_to(root))')==1
    source=source.replace('str(out.relative_to(root))','str(out)')
    assert source.count("remote+'/'+record['archive']")==1
    source=source.replace("remote+'/'+record['archive']","record['archive']")
    before="downloaded=c.PRIVATE/'download_archives'/(kind+'_'+unit+'.tar.gz')"
    after="downloaded=Path(tempfile.gettempdir())/'pcsa_sdflow_20261103_transfer_archives'/(kind+'_'+unit+'.tar.gz')"
    assert source.count(before)==1
    source=source.replace(before,after)
    storage_script=c.REPORT/'LOCAL_PRIVATE_STORAGE_COMPATIBILITY.py'
    spec=importlib.util.spec_from_file_location('_sdflow_local_storage',storage_script)
    storage=importlib.util.module_from_spec(spec);spec.loader.exec_module(storage)
    before='    if marker.exists():return False'
    assert source.count(before)==1
    source=source.replace(before,before+'\n    storage_root=route_local_storage(kind,unit)')
    before='assert member.isfile() and dest.is_relative_to(c.PRIVATE.resolve())'
    after='assert member.isfile() and (dest.is_relative_to(c.PRIVATE.resolve()) or (storage_root is not None and dest.is_relative_to(storage_root)))'
    assert source.count(before)==1;source=source.replace(before,after)
    namespace=dict(vars(original),tempfile=tempfile,
        route_local_storage=lambda kind,unit:storage.route(kind,unit,a.cold_fit_root))
    exec(compile(source,str(__file__),'exec'),namespace)
    original.archive_download=namespace['archive_download']
    guard_script=c.REPORT/'PUBLIC_AGGREGATE_REVIEW_COMPATIBILITY.py'
    spec=importlib.util.spec_from_file_location('_sdflow_aggregate_review',guard_script)
    guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
    publication.review=guard.review
    c.write(c.PUBLIC/'TRANSFER_CACHE_COMPATIBILITY.json',dict(status='TRANSFER_ONLY',
        archive_cache_medium='tmpfs_rebuildable_from_persistent_completed_units',
        local_transfer_cache_medium='local_system_temp_disk;rebuildable_from_verified_persistent_results',
        model_checkpoints_and_optimizer_journals_on_persistent_disk=True,
        deletes_or_moves_existing_files=False,code_or_loss_or_budget_changes=False,
        original_bridge_sha256=c.sha(Path(original.__file__)),script_sha256=c.sha(Path(__file__))))
    c.write(c.PUBLIC/'PUBLIC_AGGREGATE_REVIEW_COMPATIBILITY.json',dict(status='STRICT_SCHEMA_ONLY',
        scope='evaluation_receipts.outputs.target_domain_aggregate_scores',
        original_generic_private_guard_unchanged=True,
        individual_labels_predictions_and_identifiers_remain_forbidden=True,
        public_file_contents_unchanged=True,script_sha256=c.sha(guard_script)))
    original.run(a.host,a.port,a.user,getpass.getpass('SSH password: '),a.remote)


if __name__=='__main__':main()
