"""Pre-formal metadata registration after source-only GPU batch acceptance."""
from pathlib import Path
import shutil
import torch
from . import common as c
from .model import _native_paths,_native_constructor,_configuration_hash
from .train_native import _atomic_torch_save
from scripts.signal_only_4lodo_epo.model import parameter_hash

def register_native_microbatch():
    if list((c.PRIVATE/'fits').glob('*/BEGIN.json')) or list((c.PUBLIC/'fits').glob('*.json')):
        raise RuntimeError('NATIVE_BATCH_REGISTRATION_FORBIDDEN_AFTER_FORMAL_START')
    old_lock_path=c.REPORT/'EXPERIMENT_LOCK.json'
    old_sha=c.sha(old_lock_path) if old_lock_path.exists() else 'preformal'
    snapshot=c.PRIVATE/'preformal_locks'/old_sha;snapshot.mkdir(parents=True,exist_ok=True)
    if old_lock_path.exists():shutil.copyfile(old_lock_path,snapshot/'EXPERIMENT_LOCK.json')
    aggregate=c.read(c.PUBLIC/'NATIVE_INITIALIZER_AUTHENTICATION.json');changed=[]
    for unit in c.units():
        if unit['arm'] not in c.NATIVE_ARMS:continue
        archive,receipt_path=_native_paths(unit);receipt=c.read(receipt_path)
        assert aggregate['entries'][unit['name']]==receipt and c.sha(archive)==receipt['archive_sha256']
        saved=torch.load(archive,map_location='cpu',weights_only=True)
        oldcfg=saved['configuration'];newcfg=c.configurations()[unit['arm']]
        if oldcfg==newcfg:continue
        assert [k for k in newcfg if newcfg[k]!=oldcfg.get(k)]==['microbatch']
        assert oldcfg['microbatch']==8 and newcfg['microbatch']==128
        accepted=c.read(c.PUBLIC/'finite_acceptance'/(unit['arm'].replace('-','_')+'__outer_HUST__seed_3407.json'))
        assert accepted['source_forward_backward_microbatch']==128 and accepted['optimizer_updates']==0
        backup=snapshot/'native'/archive.name;backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(archive,backup);shutil.copyfile(receipt_path,backup.with_suffix('.json'))
        network,_=_native_constructor(unit,newcfg);network.load_state_dict(saved['model'],strict=True)
        assert parameter_hash(network)==receipt['initial_state_sha256']
        original_sha=receipt['archive_sha256'];saved['configuration']=newcfg
        _atomic_torch_save(archive,saved)
        receipt.update(archive_sha256=c.sha(archive),configuration_sha256=_configuration_hash(newcfg),preformal_microbatch_registration=dict(previous_archive_sha256=original_sha,previous_microbatch=8,registered_microbatch=128,parameter_and_buffer_values_unchanged=True,formal_optimizer_updates=0,target_arrays_read=False))
        c.write(receipt_path,receipt);aggregate['entries'][unit['name']]=receipt
        changed.append(dict(name=unit['name'],previous_archive_sha256=original_sha,archive_sha256=receipt['archive_sha256'],initial_state_sha256=receipt['initial_state_sha256']))
    c.write(c.PUBLIC/'NATIVE_INITIALIZER_AUTHENTICATION.json',aggregate)
    # The GPU test used exactly these tensors. Only training metadata changed.
    for p in (c.PUBLIC/'finite_acceptance').glob('*.json'):
        r=c.read(p);unit=r['unit'];new=aggregate['entries'][unit['name']]
        r['accepted_archive_sha256_before_metadata_registration']=r['initialization_archive_sha256']
        r['initialization_archive_sha256']=new['archive_sha256']
        r['parameter_and_buffer_state_unchanged_by_registration']=True
        assert r['initial_state_sha256']==new['initial_state_sha256']
        c.write(p,r)
    result=dict(status='OFFICIAL_NATIVE_MICROBATCH128_REGISTERED_BEFORE_FORMAL_TRAINING',models=len(changed),microbatch=128,effective_batch_or_optimizer_or_epoch_budget_changed=False,parameter_and_buffer_values_unchanged=True,old_archives_retained_privately=True,formal_updates=0,target_arrays_read=False,entries=changed)
    c.write(c.PUBLIC/'NATIVE_MICROBATCH_REGISTRATION.json',result)
    if old_lock_path.exists():old_lock_path.unlink()
    return result

if __name__=='__main__':
    print(register_native_microbatch()['status'],flush=True)
