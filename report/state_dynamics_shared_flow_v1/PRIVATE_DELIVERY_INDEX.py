"""Private complete-artifact index; absolute paths never enter public reports."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c


def main():
    assert c.read(c.PUBLIC/'LOCAL_FINAL_IDENTITY_AND_SUPPORT_VERIFICATION.json')['status']=='PASS'
    seal=c.read(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json');rows=[]
    for name,expected in seal['unit_receipts'].items():
        r=c.read(c.PUBLIC/'fits'/(name+'.json'));root=c.PRIVATE/'fits'/name
        for filename,key in [('selected.pt','selected_checkpoint_sha256'),('last.pt','resume_checkpoint_sha256'),
            ('history.json','history_sha256'),('source_validation.npz','validation_archive_sha256')]:
            p=root/filename;assert c.sha(p)==r[key]
            rows.append(dict(kind='new_fit_'+filename,unit=name,path=str(p.resolve()),sha256=r[key]))
    old=ROOT.parent/'_mamba_flow_fair_confirmation_worktree'
    for fold in c.FOLDS:
        row=c.read(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json')[fold]
        p=c.PRIVATE/'reused'/fold/'selected.pt';assert c.sha(p)==row['selected_checkpoint_sha256']
        rows.append(dict(kind='reused_C0_selected_weight',unit=fold,path=str(p.resolve()),sha256=c.sha(p)))
    for name,row in c.read(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json').items():
        p=old/'.cache/mamba_flow_fair_confirmation_v1/fits'/name/'selected.pt'
        assert c.sha(p)==row['selected_checkpoint_sha256']
        rows.append(dict(kind='reused_strong_selected_weight',unit=name,path=str(p.resolve()),sha256=c.sha(p)))
    for row in c.read(c.PRIVATE/'UPLOAD_SOURCES.json'):
        p=Path(row['source']);assert c.sha(p)==row['sha256']
        rows.append(dict(kind='immutable_processed_data',role=row['role'],path=str(p.resolve()),sha256=row['sha256']))
    auth=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
    for fold in c.FOLDS:
        for filename,key in [('scaler.json','scaler_sha256'),('aux_support.npz','aux_support_sha256')]:
            p=c.PRIVATE/'data'/fold/filename;assert c.sha(p)==auth['folds'][fold][key]
            rows.append(dict(kind=filename,fold=fold,path=str(p.resolve()),sha256=c.sha(p)))
    evaluations=[]
    for p in sorted((c.PUBLIC/'evaluation_receipts').glob('*.json')):
        receipt=c.read(p)
        for role in ['source','target']:
            path=c.PRIVATE/'evaluations'/p.stem/(role+'.npz')
            assert c.sha(path)==receipt['outputs'][role]['archive_sha256']
            evaluations.append(dict(unit=p.stem,role=role,path=str(path.resolve()),sha256=c.sha(path)))
    assert len(evaluations)==200
    diagnostic_root=c.PRIVATE/'state_diagnostic_completion'
    assert len(list(diagnostic_root.rglob('*.npz')))==128
    value=dict(status='PRIVATE_FULL_DELIVERY_INDEX',artifacts=rows,evaluation_archives=evaluations,
        complete_new_fit_folders=str((c.PRIVATE/'fits').resolve()),
        complete_diagnostics=str((c.PRIVATE/'diagnostics').resolve()),
        complete_state_distributions=str(diagnostic_root.resolve()),
        ordinary_source_validation_snapshot_count=sum(c.read(p)['validation_count'] for p in (c.PUBLIC/'fits').glob('*.json')),
        prediction_scale='encoded;native_FP32=FP32(0.8)+FP32(0.2)*encoded_FP32',
        main_dense_prediction='128_future_query_linear_interpolation;not_original_direct_head_dense_output',
        anchor='learned_anchor_field;interpolated_dense_column99_is_not_the_model_anchor',
        raw_dense='original_5000_direct_outputs_for_CP_BMF_only;not_the_primary_score',
        private_labels_masks_identifiers_and_model_weights_must_not_be_published=True)
    index=c.PRIVATE/'LOCAL_DELIVERY_INDEX.json';c.write(index,value)
    c.write(c.PUBLIC/'LOCAL_DELIVERY_SUMMARY.json',dict(status='ALL_PRIMARY_PRIVATE_ARTIFACTS_LOCAL_SHA_VERIFIED',
        private_index_sha256=c.sha(index),new_selected_checkpoints=88,new_resume_checkpoints=88,
        reused_selected_weights=12,evaluation_archives_with_labels_and_masks=200,
        registered_state_distribution_archives=128,scalers=4,auxiliary_support_archives=4,
        new_optimizer_updates=0,verifier_sha256=c.sha(Path(__file__)),
        raw_labels_predictions_weights_and_private_paths_uploaded_to_Git=False))
    print('PRIVATE_LOCAL_DELIVERY_INDEX_COMPLETE',flush=True)


if __name__=='__main__':main()
