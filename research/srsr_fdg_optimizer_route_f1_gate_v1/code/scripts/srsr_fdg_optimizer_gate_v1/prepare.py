"""Freeze the finite source training scope after data and GPU acceptance."""
from __future__ import annotations

from dataclasses import asdict
import json

from . import common as c
from . import diagnostics
from .data import directory, verify_context


def freeze():
    path = c.REPORT / 'EXPERIMENT_LOCK.json'
    if path.exists():
        return dict(status='EXISTING_LOCK_VERIFIED', lock_sha256=c.verify_lock())
    acceptance = c.read(c.REPORT / 'ENGINEERING_ACCEPTANCE.json')
    assert acceptance['status'] == 'PASS_FINITE_SOURCE_ONLY_PRELOCK_ACCEPTANCE'
    inherited = c.read(c.ROOT / 'report/srsr_federated_domain_generalization_f0_v1/EXPERIMENT_LOCK.json')
    code = dict(inherited['code_sha256'])
    for name, digest in code.items():
        assert c.sha(c.ROOT / name) == digest, name
    for source in sorted((c.ROOT / 'scripts/srsr_fdg_optimizer_gate_v1').glob('*.py')):
        code[source.relative_to(c.ROOT).as_posix()] = c.sha(source)
    artifacts = {}
    for fold in c.FOLDS:
        for context in ('proxy', 'full'):
            identity = verify_context(fold, context)
            folder = directory(fold, context)
            for name, digest in identity['files_sha256'].items():
                artifacts[(folder / name).relative_to(c.ROOT).as_posix()] = digest
            artifacts[(folder / 'CONTEXT.json').relative_to(c.ROOT).as_posix()] = c.sha(folder / 'CONTEXT.json')
    from scripts.viq10lodo.common import initializer
    initializations = {}
    for seed in c.SEEDS:
        source, receipt = initializer(seed)
        artifacts[source.relative_to(c.ROOT).as_posix()] = c.sha(source)
        initializations[str(seed)] = receipt
    spec = dict(stage=c.STAGE, base_commit='211974abf7c97bfab16be35b0018b54ac41e92e5',
        folds=list(c.FOLDS), seeds=list(c.SEEDS), architectures=['SR-000', 'SR-111'],
        main_cells=[dict(arm=arm, architecture=architecture) for arm, architecture in c.MAIN_CELLS],
        deployment_inputs=['first100_provided_record_VIQ', 'point_mask'], original_cohort=576,
        physical_cycle_mapping_certified=False, upstream_static_capacity_phase_mask_disclosed=True,
        reference_records=[1, 20], query_coordinates=c.QUERY.tolist(),
        full_train_clients=9, proxy_train_clients=5, proxy_heldout_sources=list(c.HOLDOUT),
        proxy_heldout_battery_roles='all_original_source_train_and_val_batteries_of_these_four_sources',
        pseudo_unseen_statistics_excluded=True, client_local_summary_fields=['count', 'mean', 'M2', 'minimum', 'maximum'],
        scaler_fit='actual_training_clients_only_FP64_parallel_Welford',
        target_inputs_or_statistics_used_for_selection=False, original_roles_labels_masks_unchanged=True,
        loss='original_BOTH_complete_client_effective_batch_denominators',
        client_weights='source_train_battery_count_nk_over_N', main_cutoff=100, auxiliary_cutoffs=[40, 60, 80],
        auxiliary_weight=.25, rounds=c.ROUNDS, local_steps=c.LOCAL_STEPS, batch=c.BATCH, microbatch=c.MICROBATCH,
        precision='FP32_TF32_off', sample_with_replacement=True, full_client_participation=True,
        shared_sample_keys_across_architectures_and_optimizers=True, formal_early_stopping=False,
        sgd=dict(momentum=0., weight_decay=0., clipping=None, learning_rate_candidates=[.003, .01]),
        adamw=dict(betas=[.9, .999], eps=1e-8, weight_decay=0., clipping=None,
                   learning_rate_candidates=[.0001, .0003], note='zero_weight_decay_AdamW_equals_Adam_update'),
        fedadam=dict(formula='ICLR2021_Algorithm5_sample_weighted_deltas_no_bias_correction',
                     client_optimizer='same_plain_SGD_as_FedAvg', client_lr='source_selected_common_SGD_lr',
                     beta1=.9, beta2=.99, tau=.001, initial_v='tau_squared', server_lr_candidates=[.01, .1]),
        hyperparameter_selection_seed=2024,
        sgd_lr_selection='mean_of_best_four_proxy_cells_SR000_SR111_CENTSGD_FedAvg_tie_smaller_lr',
        proxy_checkpoint_selection='four_heldout_source_equal_cell_MAPE_each_round_tolerance1e-12_earliest_tie_no_update0',
        seed3407_hyperparameters='fixed_from_seed2024_source_choices_with_own_proxy_checkpoint_round',
        primary_full_checkpoint_selection='transfer_round_from_matching_source_proxy',
        secondary_full_checkpoint_selection='native_point_weighted_seen_source_validation_MAPE_earliest_tie',
        target_selection_track_fixed_before_scores=True,
        primary_formal_models=36, tuning_proxy_models=36, seed3407_confirm_proxy_models=18,
        primary_new_models=90, target_evaluation_queues=72,
        primary_optimizer_updates_maximum=1368000, primary_client_gradient_batches_maximum=2376000,
        primary_sample_presentations_maximum=76032000, main_and_auxiliary_encodings_per_sample=2,
        central_updates_per_unit=4000, proxy_federated_local_updates_per_unit=20000,
        full_federated_local_updates_per_unit=36000,
        optimizer_updates_server_updates_and_sample_visits_accounted_separately=True,
        source_diagnostic_model_points=['SR111_CENT_SGD_proxy_selected', 'SR111_FEDAVG_proxy_selected'],
        source_gradient_probe_batches=4, source_gradient_probe_auxiliary_cutoff=40,
        source_gradient_probe_dropout=False, source_gradient_probe_optimizer_updates=0,
        matched_random_partition_seeds=list(diagnostics.RANDOM_PARTITION_SEEDS),
        source_affinity_feature='pseudo_unseen_selection_affinity_minus_twenty_matched_random_mean',
        source_association_risk='FedAvg_minus_CENT_SGD_per_source_MAPE',
        source_association_unit='seed_and_pseudo_unseen_source_mean_over_overlapping_outer_contexts',
        f1_thresholds=asdict(diagnostics.F1Thresholds()),
        f1_convergence_gate='central_AdamW_proxy_best_after_round160_with_last20_round_improvement_ge0.02pp_is_unresolved',
        generic_control_trigger='source_strong_gap_and_supernoise_route_effect_same_two_of_three_folds_both_seeds_and_negative_LOO_stable_source_association',
        generic_controls='source_proxy_only_FedProx_mu_candidates_0.01_0.1_1_seed2024_and_selected_mu_seed3407_plus_SCAFFOLD_both_seeds',
        generic_control_models_maximum=18, generic_control_optimizer_updates_maximum=360000,
        generic_control_gradient_batches_maximum=360000, generic_control_sample_presentations_maximum=11520000,
        generic_controls_target_evaluations=0, new_selective_aggregation_training=0,
        main_four_grid_interaction='(FedAvg000-CENTSGD000)-(FedAvg111-CENTSGD111)',
        main_statistical_comparisons=['CENTSGD111_minus_CENTADAM111', 'FEDAVG111_minus_CENTSGD111',
                                     'FEDAVG111_minus_FEDADAM111', 'federation_penalty000_minus_penalty111'],
        bootstrap=dict(iterations=10000, seed=20261113, unit='paired_battery_within_fixed_outer_domain',
                       seed_average_before_resampling=True, intervals=[.95, .9875],
                       scope='conditional_on_fitted_seeds_and_exposed_domains'),
        historical_central_AdamW='secondary_only_original_different_optimizer_loss_aggregation_budget_and_selection',
        source_statistics_communication='serialized_JSON_counts_and_network_equivalent_bytes_recorded',
        model_communication='logical_FP32_parameter_payload_bytes_per_upload_download_no_network_overhead',
        execution_environment='authorized_Linux_A6000_simulated_cross_silo',
        historical_target_development_exposure=True, target_used_for_design=False,
        private_battery_arrays_checkpoints_and_gradients_publication=False,
        post_training_drivers='separate_source_only_registration_before_any_target_arrays_are_opened')
    c.write(c.CONFIG / 'SPEC.json', spec)
    for source in (c.CONFIG / 'SPEC.json', c.REPORT / 'ENGINEERING_ACCEPTANCE.json'):
        artifacts[source.relative_to(c.ROOT).as_posix()] = c.sha(source)
    lock = dict(status='FROZEN_BEFORE_FIRST_NEW_OPTIMIZER_UPDATE', code_sha256=code,
                artifact_sha256=artifacts, initializations=initializations,
                spec_sha256=c.sha(c.CONFIG / 'SPEC.json'), target_used_for_design=False)
    c.write(path, lock)
    return dict(status=lock['status'], lock_sha256=c.sha(path), source_code_files=len(code), artifacts=len(artifacts))


if __name__ == '__main__':
    print(json.dumps(freeze()), flush=True)
