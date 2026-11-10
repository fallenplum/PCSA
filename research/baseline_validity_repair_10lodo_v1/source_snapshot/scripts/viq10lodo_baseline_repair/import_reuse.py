"""Bind the independently audited forty seed2024 source results without refitting."""
import argparse
from pathlib import Path

from . import common as c
from .evaluate import canonical_json_sha256, authenticated_reuse


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',type=Path,required=True)
    args=parser.parse_args()
    audit=c.read(args.audit)
    if audit['status']!='SOURCE_ONLY_REUSE_AUTHENTICATED_40' or len(audit['units'])!=40:
        raise ValueError('EXPECTED_FORTY_INDEPENDENT_SOURCE_AUTHENTICATIONS')
    old_public=c.ROOT/'results/viq_only_10lodo_extension_v1'
    old_private=c.ROOT/'.cache/viq_only_10lodo_v1/extensions/four_baselines_v1'
    entries,bindings,receipts={},{},{}
    for row in audit['units']:
        unit=next(item for item in c.units() if item['name']==row['unit']['name'])
        if unit['seed']!=2024 or row['current_action']!='REUSE':
            raise ValueError('ONLY_AUDITED_SEED2024_REUSE')
        name=unit['name']
        fit_path=old_public/'fits'/(name+'.json')
        evaluation_path=old_public/'evaluation_receipts'/(name+'.json')
        if c.sha(fit_path)!=row['fit_receipt_sha256'] or c.sha(evaluation_path)!=row['evaluation_receipt_sha256']:
            raise ValueError('ORIGINAL_AUDITED_RECEIPTS_CHANGED')
        original=c.read(fit_path)
        source=old_private/'evaluations'/name/'source.npz'
        if c.sha(source)!=row['source_archive_sha256']:
            raise ValueError('SERVER_HISTORICAL_SOURCE_ARCHIVE_CHANGED')
        role=row['source_role_authentication']
        data=c.ROOT/'.cache/viq_only_10lodo_v1/data/folds'/unit['fold']
        for filename,key in (('roles.json','roles_sha256'),('scaler.json','scaler_sha256'),
                             ('val.json','val_receipt_sha256')):
            if c.sha(data/filename)!=role[key]:
                raise ValueError('AUDITED_SOURCE_CONTRACT_CHANGED_'+filename)
        entry=dict(status='PASS',unit=unit,
            original_fit_receipt_sha256=row['fit_receipt_sha256'],
            original_evaluation_receipt_sha256=row['evaluation_receipt_sha256'],
            canonical_selected_restore_receipt_sha256=row['canonical_receipt_sha256'],
            selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
            history_sha256=original['history_sha256'],
            original_validation_archive_sha256=original['validation_archive_sha256'],
            source_archive_sha256=row['source_archive_sha256'],
            target_archive_sha256=row['historical_target_archive_expected_sha256'],
            target_hash_source='audited_original_evaluation_receipt_metadata',
            validation_snapshots_replayed=row['compact_source_score_replay']['candidates'],
            all_saved_candidates_independently_replayed=True,
            historical_selected_source_restore_certified=True,
            selected_weight_location='authenticated_authorized_local_archive',
            full_audit_sha256=c.sha(args.audit),source_contract=role)
        entries[name]=entry
        bindings[name]=dict(original_fit_receipt_path=str(fit_path),
            original_evaluation_receipt_path=str(evaluation_path),old_unit=original['unit'],
            source_archive_path=str(source),target_archive_path=str(source.with_name('target.npz')),
            target_archive_sha256=entry['target_archive_sha256'])
        # Transported original archives use test.npz in some historical stages.
        # Existence is inspected, while target content and hashes stay unopened.
        if not Path(bindings[name]['target_archive_path']).exists():
            bindings[name]['target_archive_path']=str(source.with_name('test.npz'))
        receipts[name]=dict(status='AUTHENTICATED_REUSE',unit=unit,configuration=c.configurations()[unit['arm']],
            selected_checkpoint_sha256=entry['selected_checkpoint_sha256'],
            selected_epoch=original['selected_epoch'],selected_update=original['selected_update'],
            successful_updates=original['successful_updates'],attempts=original['attempts'],
            history_sha256=original['history_sha256'],source_validation=original['source_validation'],
            lock_sha256=c.sha(c.arm_lock_path(unit['arm'])),
            source_authentication_entry_sha256=canonical_json_sha256(entry),
            target_scored=False,new_fit=False,new_optimizer_updates=0,
            current_round_selected_model_forward=False,
            restore_evidence='historical canonical forward and current independent all-candidate source audit')
    c.write(c.PUBLIC/'SOURCE_REUSE_AUTHENTICATION.json',dict(status='PASS',entries=entries,
        independent_full_audit_sha256=c.sha(args.audit),target_arrays_opened=False))
    c.write(c.PRIVATE/'REUSE_BINDINGS.json',bindings)
    for name,receipt in receipts.items():
        authenticated_reuse(receipt['unit'],receipt)
        path=c.PUBLIC/'fits'/(name+'.json')
        if path.exists() and c.read(path)!=receipt:
            raise ValueError('EXISTING_REUSE_RECEIPT_CHANGED')
        c.write(path,receipt)
    print('AUTHENTICATED_REUSE_IMPORTED',len(receipts),flush=True)


if __name__=='__main__':
    main()
