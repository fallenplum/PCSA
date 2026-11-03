"""UNEXECUTED, REJECTED STORAGE PROPOSAL. Entry point intentionally disabled.

Automatic approval rejected the proposed active-directory alias exchange and
redundant-copy deletion. This proposal was never executed. The retained source
documents that proposal only; authoritative training paths were unchanged.
"""
from pathlib import Path
import ctypes
import json
import os
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c


def owned_directory(path):
    path=Path(path).resolve()
    if not path.exists():path.mkdir(mode=0o700)
    marker=path/'PCSA_SD_FLOW_STORAGE_ID'
    if marker.exists():assert marker.read_text()=='state_dynamics_shared_flow_v1_20261103'
    else:
        assert not list(path.iterdir()),'NONEMPTY_UNOWNED_STORAGE_DIRECTORY'
        marker.write_text('state_dynamics_shared_flow_v1_20261103')
    return path


def main(ram_path,persistent_path):
    ram=owned_directory(ram_path);durable=owned_directory(persistent_path)
    assert str(ram).startswith('/dev/shm/') and not str(durable).startswith('/dev/shm/')
    libc=ctypes.CDLL(None,use_errno=True)
    assert hasattr(libc,'renameat2'),'ATOMIC_RENAME_EXCHANGE_UNAVAILABLE'
    proofs=[]
    for name in ['data','reused','reused_baselines']:
        source=c.PRIVATE/name;destination=ram/name
        if source.is_symlink():
            assert source.resolve()==destination.resolve();continue
        assert source.is_dir() and source.resolve().parent==c.PRIVATE.resolve()
        expected={p.relative_to(source).as_posix():c.sha(p) for p in source.rglob('*') if p.is_file()}
        needed=sum(p.stat().st_size for p in source.rglob('*') if p.is_file())
        assert shutil.disk_usage(ram).free>needed+2**30
        shutil.copytree(source,destination,dirs_exist_ok=True)
        for rel,digest in expected.items():assert c.sha(destination/rel)==digest
        alias=c.PRIVATE/(name+'.verified_ram_exchange')
        assert not alias.exists() and not alias.is_symlink()
        alias.symlink_to(destination,target_is_directory=True)
        rc=libc.renameat2(-100,os.fsencode(source),-100,os.fsencode(alias),2)
        if rc:raise OSError(ctypes.get_errno(),'ATOMIC_STORAGE_EXCHANGE_FAILED')
        assert source.is_symlink() and source.resolve()==destination.resolve()
        assert not alias.is_symlink() and alias.resolve().parent==c.PRIVATE.resolve()
        for rel,digest in expected.items():assert c.sha(source/rel)==digest and c.sha(alias/rel)==digest
        proofs.append(dict(group=name,files=len(expected),bytes=needed,all_SHA_equal=True))
        # Only remove the authenticated redundant server copy. Original local
        # master inputs and all mutable source checkpoints remain untouched.
        shutil.rmtree(alias)
    selected=c.read(c.PUBLIC/'P1_SOURCE_DECISION.json')['selected_backbone']
    made=[];existing=[]
    for u in c.units('P2',selected)+c.units('P3',selected):
        assert Path(u['name']).name==u['name']
        source=c.PRIVATE/'fits'/u['name'];target=durable/'fits'/u['name']
        if source.exists() or source.is_symlink():existing.append(u['name']);continue
        target.mkdir(parents=True,exist_ok=True)
        try:source.symlink_to(target,target_is_directory=True);made.append(u['name'])
        except FileExistsError:existing.append(u['name'])
    c.write(c.PUBLIC/'STORAGE_COMPATIBILITY_VERIFICATION.json',dict(status='PASS',
        immutable_copy_proofs=proofs,immutable_inputs_alias='verified_tmpfs_copy;local_masters_retained',
        new_fit_directory_aliases=made,already_existing_fit_directories_untouched=existing,
        mutable_checkpoint_and_journal_storage='persistent_disk',
        model_or_loss_or_optimizer_or_budget_changes=False,workers_stopped_or_restarted=0,
        script_sha256=c.sha(Path(__file__))))
    print('STORAGE_COMPATIBILITY_PASS',len(proofs),len(made),flush=True)


if __name__=='__main__':raise RuntimeError('UNEXECUTED_REJECTED_STORAGE_PROPOSAL_DISABLED')
