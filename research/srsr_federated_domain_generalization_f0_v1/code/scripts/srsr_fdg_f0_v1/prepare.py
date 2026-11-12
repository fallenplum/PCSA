"""Freeze source-only inputs, shared initialization and the entire pilot policy."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from . import common as c


def freeze():
    assert not (c.REPORT / 'EXPERIMENT_LOCK.json').exists()
    acceptance = c.read(c.REPORT / 'ENGINEERING_ACCEPTANCE.json')
    assert acceptance['status'] == 'PASS_FINITE_ENGINEERING_ACCEPTANCE'
    inherited = c.read(c.ROOT / 'report/viq_only_10lodo_representation_head_mechanism_v1/EXPERIMENT_LOCK.json')
    for name, digest in inherited['code_sha256'].items():
        assert c.sha(c.ROOT / name) == digest
    code = dict(inherited['code_sha256'])
    for path in sorted((c.ROOT / 'scripts/srsr_fdg_f0_v1').glob('*.py')):
        code[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    artifacts, counts, support_rows = {}, {}, []
    for fold in c.FOLDS:
        folder = c.ROOT / '.cache/viq_only_10lodo_v1/data/folds' / fold
        counts[fold] = {}
        for filename in ('roles.json', 'scaler.json', 'reference_scaler.json',
                         'train.json', 'val.json', 'train.npz', 'val.npz'):
            path = folder / filename
            artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
        for role in ('train', 'val'):
            with np.load(folder / (role + '.npz'), allow_pickle=False) as archive:
                domains = archive['domains'].astype(str)
                counts[fold][role] = {name: int((domains == name).sum()) for name in sorted(set(domains))}
                loss = archive['loss_mask'][:, c.QUERY - 1]
                capacity = archive['capacity_state']
                for client in sorted(set(domains)):
                    selected = domains == client
                    support_rows.append(dict(fold=fold, role=role, client=client,
                        batteries=int(selected.sum()), legal_query_labels=int(loss[selected].sum()),
                        legal_anchor_by_cutoff={str(k): int((capacity[selected, k - 1] == 1).sum())
                                                for k in (40, 60, 80, 100)}))
    c.write(c.REPORT / 'READONLY_CLIENT_COUNTS.json', dict(source_only=True, contexts=counts,
            archive_sha256={key: value for key, value in artifacts.items() if key.endswith('.npz')}))
    c.write(c.REPORT / 'SOURCE_SUPERVISION_SUPPORT.json', dict(source_only=True, rows=support_rows))
    for filename in ('READONLY_CLIENT_COUNTS.json', 'SOURCE_SUPERVISION_SUPPORT.json'):
        path = c.REPORT / filename
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    from scripts.viq10lodo.common import initializer
    initial_path, initial_receipt = initializer(c.SEED)
    artifacts[initial_path.relative_to(c.ROOT).as_posix()] = c.sha(initial_path)
    spec = dict(stage=c.STAGE, seed=c.SEED, folds=list(c.FOLDS), arms=list(c.ARMS),
                scope='three_prespecified_folds_one_seed_technical_screening',
                fold_selection='minimum_upper_median_maximum_frozen_corpus_sizes_independent_of_target_scores',
                model='unchanged_SR111_Flow', parameters=100525, inputs='VIQ_and_point_mask_only',
                prefix_coordinates='first100_provided_records_physical_cycles_unverified',
                source_clients=9, full_client_participation=True, original_cohort=576,
                seeds_or_splits_reselected=False, source_client_counts=counts,
                rounds=c.ROUNDS, local_steps=c.LOCAL_STEPS, batch=c.BATCH, microbatch=c.MICROBATCH,
                sample_with_replacement=True, shared_batch_and_dropout_keys=True,
                optimizer='SGD', momentum=0., weight_decay=0., gradient_clipping=None,
                local_loss='original_BOTH_client_effective_batch_legal_denominators',
                global_objective='train_battery_count_weighted_mean_of_client_batch_ratio_objectives',
                centralized_steps_per_round=20, centralized_gradient_batches_per_step=9,
                local_predictor='nine_models_train_count_weighted_prediction_ensemble_synchronous_selection',
                client_weights='source_train_batteries_nk_over_N',
                source_selection='K100_native_point_weighted_MAPE_at_every_round_no_update0_candidate',
                formal_early_stopping=False, learning_rate_candidates=[.001, .003, .01],
                learning_rate_pilot='per_fold_two_rounds_central_and_fedavg_mean_of_best_source_MAPE_tie_smaller_lr',
                proximal_mu_candidates=[.01, .1, 1.],
                proximal_pilot='per_fold_two_rounds_at_selected_common_lr_minimum_source_MAPE_tie_smaller_mu',
                pilot_models_discarded=True, formal_restart_from_authenticated_untrained_initialization=True,
                formal_units=15, formal_neural_instances=39, pilot_units=27,
                formal_gradient_batches=59400, pilot_gradient_batches=9720,
                total_gradient_batches=69120, formal_optimizer_updates=48840,
                pilot_optimizer_updates=6840, total_optimizer_updates=55680,
                total_training_sample_presentations=2211840,
                source_gradient_probe_optimizer_updates=0, source_gradient_probe_cost_reported_separately=True,
                diagnostic_random_partition_seed=20261113,
                source_diagnostics_before_any_target=True, target_used_for_design=False,
                phase_mask_static_capacity_threshold_disclosure_retained=True,
                historical_target_exposure=True, simulated_cross_silo_not_real_privacy_deployment=True,
                private_data_predictions_and_weights_publication=False)
    c.write(c.CONFIG / 'SPEC.json', spec)
    artifacts[(c.CONFIG / 'SPEC.json').relative_to(c.ROOT).as_posix()] = c.sha(c.CONFIG / 'SPEC.json')
    artifacts[(c.REPORT / 'ENGINEERING_ACCEPTANCE.json').relative_to(c.ROOT).as_posix()] = c.sha(c.REPORT / 'ENGINEERING_ACCEPTANCE.json')
    lock = dict(status='FROZEN_BEFORE_FIRST_REAL_F0_OPTIMIZER_UPDATE', target_used_for_design=False,
                code_sha256=code, artifact_sha256=artifacts, model_initialization=initial_receipt,
                spec_sha256=c.sha(c.CONFIG / 'SPEC.json'), formal_units=15, pilot_units=27)
    c.write(c.REPORT / 'EXPERIMENT_LOCK.json', lock)
    print(json.dumps(dict(status=lock['status'], lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
                          files=len(code), artifacts=len(artifacts))), flush=True)


if __name__ == '__main__':
    freeze()
