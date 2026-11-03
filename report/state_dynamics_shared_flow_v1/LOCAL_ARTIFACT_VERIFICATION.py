"""Local independent identity/support/transfer check, only after full completion."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow.train import configuration
from scripts.state_dynamics_shared_flow.preflight import verify_lock


def main():
    verify_lock()
    complete=c.read(c.PUBLIC/'COMPLETE.json');assert complete['status']=='COMPLETE_VERIFIED'
    assert c.read(c.PRIVATE/'LOCAL_BRIDGE_COMPLETE.json')['status']=='ALL_COMPLETED_UNIT_ARCHIVES_LOCAL'
    seal=c.read(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json');assert seal['selected_backbone']=='M'
    planned=c.units('P1')+c.units('P2','M')+c.units('P3','M')
    expected={u['name']:u for u in planned if not(u['arm']=='C0' and u['seed']==42)}
    actual={p.stem:c.read(p) for p in (c.PUBLIC/'fits').glob('*.json')}
    assert set(actual)==set(expected) and len(actual)==88
    initialization_groups={}
    locked_initial=c.read(c.REPORT/'EXPERIMENT_LOCK.json')['initializations']
    for name,u in expected.items():
        r=actual[name];assert r['unit']==u and r['configuration']==configuration(u['arm'])
        assert r['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        assert c.sha(c.PUBLIC/'fits'/(name+'.json'))==seal['unit_receipts'][name]
        assert 2500<=r['successful_updates']<=4000 and r['successful_updates']%100==0
        init=r['build']['initial_state_sha256'];key=(u['arm'],u['seed'])
        initialization_groups.setdefault(key,set()).add(init)
        locked_key=u['arm']+'/'+str(u['seed'])
        if locked_key in locked_initial:assert init==locked_initial[locked_key]['initial_state_sha256']
    assert all(len(v)==1 for v in initialization_groups.values())
    units=list(seal['all_units'])
    for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
        for fold in c.FOLDS:
            units.append(dict(stage='P3',arm=arm,fold=fold,seed=42,name=f'P3_{fold}_{arm}_seed42',action='EXACT_FAIR_SELECTED_WEIGHT_REUSE'))
    ev={p.stem:c.read(p) for p in (c.PUBLIC/'evaluation_receipts').glob('*.json')}
    assert set(ev)=={u['name'] for u in units} and len(ev)==100
    reference={};arrays_checked=0
    keys=['target_encoded','score_mask','loss_mask','ids','domains','legacy_score_mask','anchor_label_encoded','anchor_capacity_state']
    for u in units:
        for role in ['source','target']:
            p=c.PRIVATE/'evaluations'/u['name']/(role+'.npz')
            assert c.sha(p)==ev[u['name']]['outputs'][role]['archive_sha256']
            with np.load(p,allow_pickle=False) as z:
                x={key:z[key] for key in keys}
                assert z['queries'].shape==(len(x['ids']),128) and np.isfinite(z['queries']).all()
                assert np.isfinite(z['prediction']).all()
            key=(u['fold'],role)
            if key not in reference:reference[key]=x
            else:
                for k in keys:np.testing.assert_array_equal(x[k],reference[key][k]);arrays_checked+=1
    # Recheck archived labels and scoring/loss support against frozen inputs.
    for (fold,role),x in reference.items():
        label='val' if role=='source' else 'test'
        p=ROOT.parent/'_signal_only_4lodo_epo_worktree/.cache/signal_only_4lodo_epo_v1/features'/fold/(label+'.npz')
        auth=c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold+'/'+label]
        assert c.sha(p)==auth['sha256']
        with np.load(p,allow_pickle=False) as z:
            for k in ['target_encoded','score_mask','loss_mask','ids','domains']:
                np.testing.assert_array_equal(x[k],z[k]);arrays_checked+=1
    audit=c.read(c.PUBLIC/'SOURCE_LEDGER_INDEPENDENT_AUDIT.json')
    assert audit['status']=='PASS_ALL_NEW_SOURCE_UNITS' and len(audit['units'])==88
    value=dict(status='PASS',new_training_units=88,reused_selected_weight_units=12,evaluation_units=100,
        successful_updates=sum(r['successful_updates'] for r in actual.values()),
        attempted_updates=sum(r['attempts'] for r in actual.values()),AMP_skips=sum(r['amp_skips'] for r in actual.values()),
        support_arrays_checked=arrays_checked,identical_support_for_every_method=True,
        immutable_cache_identity_verified=True,all_new_training_configs_exact=True,
        source_selection_receipts_match_seal=True,all_200_local_prediction_archives_SHA_verified=True,
        same_arm_seed_initialization_identical_across_folds=True,
        new_optimizer_updates=0,new_model_forward_calls=0,verifier_sha256=c.sha(Path(__file__)))
    c.write(c.PUBLIC/'LOCAL_FINAL_IDENTITY_AND_SUPPORT_VERIFICATION.json',value)
    events=c.read(c.PRIVATE/'SCHEDULER_EVENTS_train.json')
    starts=[e['unix'] for e in events if e['event']=='START']
    exits=[e['unix'] for e in events if e['event']=='EXIT']
    worker=sum(r['seconds_this_invocation'] for r in actual.values())
    fb=sum(r['training_seconds'] for r in actual.values())
    validation=sum(r['validation_seconds'] for r in actual.values())
    eval_events=c.read(c.PRIVATE/'SCHEDULER_EVENTS_evaluate.json')
    failed_eval=[e for e in eval_events if e['event']=='EXIT' and e.get('returncode',0)!=0]
    assert all(ev[e['unit']]['unit']['seed']==42 and ev[e['unit']]['unit']['arm'].endswith('-FAIR') for e in failed_eval)
    source_legacy=c.read(c.PUBLIC/'LEGACY_WEIGHT_REEVALUATION.json')
    full_source_legacy=c.read(c.PUBLIC/'FP16_SOURCE_REPLAY_COMPATIBILITY.json')
    c.write(c.PUBLIC/'COMPUTE_AND_REPLAY_ACCOUNTING.json',dict(
        status='ACTUAL_COMPLETED_RECEIPTS',successful_updates=value['successful_updates'],
        attempted_updates=value['attempted_updates'],AMP_skips=value['AMP_skips'],
        formal_source_scheduler_elapsed_seconds=max(exits)-min(starts),
        formal_source_worker_start_events=len(starts),
        formal_source_worker_exit_events=len(exits),
        formal_source_worker_nonzero_exit_events=sum(e.get('returncode',0)!=0 for e in events if e['event']=='EXIT'),
        summed_worker_loop_seconds=worker,summed_forward_backward_recorded_seconds=fb,
        summed_validation_recorded_seconds=validation,
        summed_other_worker_loop_seconds=worker-fb-validation,
        other_loop_includes='optimizer_step;lossless_gradient_journal;checkpoint_serialization;hashing;miscellaneous',
        initial_model_construction_and_data_load_not_in_worker_loop=True,
        summed_worker_seconds_are_not_parallel_wall_time=True,
        formal_real_data_debug_updates=0,
        synthetic_acceptance_calls_recorded_separately_from_formal_training=True,
        same_4000_update_cap_is_not_equal_FLOPs_for_multicutoff_or_strong_baselines=True,
        formal_trajectory_recovery_materializations=sum(r['recovery']['materialized'] for r in actual.values()),
        new_fit_cap_only=sum(r['cap_reached'] and not r['patience_reached'] for r in actual.values()),
        new_fit_patience_only=sum(r['patience_reached'] and not r['cap_reached'] for r in actual.values()),
        new_fit_cap_and_patience=sum(r['cap_reached'] and r['patience_reached'] for r in actual.values()),
        selected_checkpoints_before_update1500=sum(r['selected_update']<1500 for r in actual.values()),
        selected_evaluation_main_batch_forward_calls=sum(
            (block['cells']+7)//8 for r in ev.values() for block in r['outputs'].values()),
        frozen_diagnostic_batch_forward_calls=sum(r['diagnostic_forward_calls'] for r in ev.values()),
        frozen_diagnostic_Jacobian_calls=sum(r['diagnostic_backward_calls'] for r in ev.values()),
        additional_registered_state_distribution_batch_forward_calls=sum(
            c.read(p)['forward_calls'] for p in (c.PUBLIC/'state_diagnostic_completion').glob('shard_*.json')),
        preseal_legacy_two_sample_forward_calls=c.read(c.PUBLIC/'BASELINE_SERVER_COMPATIBILITY.json')['forward_calls'],
        preseal_legacy_full_source_compatibility_batch_forward_calls=sum((r['source_samples']+7)//8 for r in full_source_legacy['rows']),
        preseal_legacy_same_environment_repeat_batch_forward_calls=2*sum((r['source_samples']+7)//8 for r in source_legacy['rows']),
        original_evaluation_worker_start_events=sum(e['event']=='START' for e in eval_events),
        original_evaluation_nonzero_exit_events=len(failed_eval),
        original_failed_legacy_evaluation_source_batch_forward_calls=sum(
            (ev[e['unit']]['outputs']['source']['cells']+7)//8 for e in failed_eval),
        original_failed_legacy_evaluation_target_batch_forward_calls=0,
        disclosed_legacy_completion_evaluation_workers=sum(
            r.get('historical_source_array_identity_not_claimed',False) for r in ev.values()),
        restored_legacy_historical_array_identity_not_claimed=sum(
            r.get('historical_source_array_identity_not_claimed',False) for r in ev.values()),
        inference_call_counts_are_batch_calls_not_samples_or_training_updates=True,
        local_verification_new_optimizer_updates=0))
    print('LOCAL_FINAL_VERIFICATION_PASS',value,flush=True)


if __name__=='__main__':main()
