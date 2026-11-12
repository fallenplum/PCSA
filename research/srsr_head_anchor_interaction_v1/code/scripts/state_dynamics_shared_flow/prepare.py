"""Authenticate old caches and bounded C0 reuse; no new real-data training."""
import shutil
import numpy as np
from . import common as c
from scripts.mamba_flow_fair_confirmation import data as old_data
from scripts.state_dynamics_shared_flow.model import build


def run():
    identity=old_data._old_identity(full=False)
    manifest=identity['manifest']
    old=c.ROOT.parent/'_mamba_flow_fair_confirmation_worktree'
    lock=c.read(old/'report/mamba_flow_fair_confirmation_v1/FAIR_COMPARISON_LOCK.json')
    complete=c.read(old/'results/mamba_flow_fair_confirmation_v1/COMPLETE.json')
    assert complete['status']=='COMPLETE_VERIFIED'
    archives,folds,reuse={}, {}, {}
    private_sources=[]
    for fold in c.FOLDS:
        records=manifest['folds'][fold]
        scaler=old_data._authenticated(identity['epo'],records['scaler'])
        assert c.read(scaler)['fit_role']=='source_train_only'
        folds[fold]={'scaler_sha256':c.sha(scaler),'roles_sha256':records['roles']['sha256'],
            'capacity_states_sha256':records['capacity_states']['sha256']}
        with np.load(old_data._authenticated(identity['epo'],records['capacity_states']),allow_pickle=False) as z:
            states=z['capacity_state'].copy();table={str(n):i for i,n in enumerate(z['names'])}
        for role in ['train','val','test']:
            meta,source=old_data._role_files(identity,fold,role)
            archives[fold+'/'+role]={'sha256':c.sha(source),'bytes':source.stat().st_size}
            private_sources.append({'source':str(source),'destination':'data/'+fold+'/'+role+'.npz',
                'role':role,'sha256':c.sha(source)})
            if role=='train':
                with np.load(source,allow_pickle=False) as z:
                    names=z['ids'].astype(str)
                aux=c.PRIVATE/'data'/fold/'aux_support.npz'
                c.save_npz(aux,capacity_state=states[[table[n] for n in names]])
        out=c.PRIVATE/'data'/fold;out.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(scaler,out/'scaler.json')
        folds[fold]['aux_support_sha256']=c.sha(out/'aux_support.npz')
        name=fold+'_B0-FAIR_seed42'
        receipt=old/'results/mamba_flow_fair_confirmation_v1/fits'/(name+'.json')
        rr=c.read(receipt);src=old/'.cache/mamba_flow_fair_confirmation_v1/fits'/name
        network,meta=build('C0',42)
        assert meta['initial_state_sha256']==rr['initial_sha256']
        assert rr['lock_sha256']==complete['lock_sha256']
        assert c.sha(src/'selected.pt')==rr['selected_checkpoint_sha256']
        assert c.sha(src/'source_validation.npz')==rr['validation_archive_sha256']
        assert c.sha(src/'history.json')==rr['history_sha256']
        reuse[fold]={'status':'EXACT_REUSE','receipt_sha256':c.sha(receipt),
            'selected_checkpoint_sha256':rr['selected_checkpoint_sha256'],
            'initial_state_sha256':rr['initial_sha256'],'history_sha256':rr['history_sha256'],
            'validation_archive_sha256':rr['validation_archive_sha256'],
            'selected_update':rr['selected_update'],'prior_successful_updates':rr['optimizer_updates'],
            'source_validation':rr['source_validation'],'new_optimizer_updates':0}
        out=c.PRIVATE/'reused'/fold;out.mkdir(parents=True,exist_ok=True)
        for n in ['selected.pt','source_validation.npz','history.json','per_cell_source_validation.json']:
            shutil.copyfile(src/n,out/n)
        shutil.copyfile(receipt,out/'receipt.json')
    auth={'status':'FROZEN_ARCHIVES_AUTHENTICATED','archives':archives,'folds':folds,
        'previous_FAIR_lock_sha256':complete['lock_sha256'],
        'previous_FAIR_complete_sha256':c.sha(old/'results/mamba_flow_fair_confirmation_v1/COMPLETE.json'),
        'new_labels':0,'new_scalers':0,'new_splits':0,'target_labels_decoded':False,
        'auxiliary_anchor_support':'original_projected_capacity_state;old_target_encoded_at_K'}
    c.write(c.PRIVATE/'DATA_AUTHENTICATION.json',auth)
    c.write(c.PRIVATE/'UPLOAD_SOURCES.json',private_sources)
    c.write(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json',auth)
    c.write(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json',reuse)
    c.write(c.PUBLIC/'FACTORIAL_REPLACEMENT.json',dict(status='NO_STARTED_OLD_FACTORIAL_FOUND',
        search_scope='registered_worktrees_named_factorial_and_FAIR_result_private_ledger_directories',
        historical_N5_N6_not_reclassified_as_current_factorial=True,
        old_factorial_new_fits_added=0,prior_branches_unchanged=True))
    print('AUTHENTICATED',len(archives),'C0_REUSED',len(reuse),flush=True)


if __name__=='__main__': run()
