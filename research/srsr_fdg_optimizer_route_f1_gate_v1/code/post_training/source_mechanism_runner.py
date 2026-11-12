"""Lock-external, source-only repeated-gradient analysis after primary refits.

The registered training code remains unchanged. Raw named gradients, source
indices and per-battery validation files are retained in the private stage.
Only source-level diagnostics, hash receipts and source gate records are public.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import io
import math
from pathlib import Path
import re
from statistics import mean, stdev
import sys
import time

import numpy as np
import torch


ARMS = ('CENT_SGD', 'CENT_ADAM0', 'FEDAVG', 'FEDADAM')
DIAGNOSTIC_ARMS = ('CENT_SGD', 'FEDAVG')
VERSION = 'source_pseudo_unseen_repeated_gradient_alignment_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def safe_unit(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', value)
            and value not in ('.', '..'), 'SAFE_SOURCE_UNIT_REQUIRED')
    return value


def before_target(c):
    require(not (c.PUBLIC / 'FINAL_RESULTS.json').exists(), 'TARGET_FINAL_RESULTS_ALREADY_EXIST')
    require(not any((c.PUBLIC / 'evaluations').glob('*.json')), 'TARGET_EVALUATION_RECEIPTS_ALREADY_EXIST')
    require(not any((c.PRIVATE / 'data').glob('*/full/test.npz')), 'NEW_STAGE_TARGET_PACK_ALREADY_CREATED')


def source_bindings(c, choices, lock_sha):
    require(choices.get('status') == 'ALL36_PRIMARY_REFITS_COMPLETE_WITH_SOURCE_CANDIDATE_ACCOUNTING'
            and choices.get('lock_sha256') == lock_sha and choices.get('target_used_for_selection') is False,
            'ALL36_COMPLETED_SOURCE_REFITS_REQUIRED')
    require(len(choices['source_pairs']) == len(choices['formal_units']) == 36,
            'EXACT36_SOURCE_PROXY_REFIT_PAIRS_REQUIRED')
    result, seen = {}, set()
    for pair in choices['source_pairs']:
        formal, proxy = safe_unit(pair['formal']), safe_unit(pair['proxy'])
        formal_path = c.PUBLIC / 'fits' / (formal + '.json')
        proxy_path = c.PUBLIC / 'proxies' / (proxy + '.json')
        require(formal not in seen and digest(formal_path) == choices['formal_units'][formal],
                'FORMAL_RECEIPT_CHANGED_OR_DUPLICATE')
        seen.add(formal)
        receipt, selected = c.read(formal_path), c.read(proxy_path)
        require(receipt['source_proxy_unit'] == proxy
                and receipt['source_proxy_receipt_sha256'] == digest(proxy_path)
                and receipt['status'] == selected['status'] == 'COMPLETE'
                and receipt['lock_sha256'] == selected['lock_sha256'] == lock_sha
                and receipt['target_labels_read'] == selected['target_labels_read'] == 0,
                'SOURCE_PROXY_RECEIPT_IDENTITY_CHANGED')
        for name in ('fold', 'seed', 'architecture', 'arm', 'lr', 'server_lr', 'mu'):
            require(receipt[name] == selected[name], 'SOURCE_PROXY_REFIT_CONFIGURATION_CHANGED/' + name)
        require(receipt['selected_round'] == selected['best_round']
                and receipt['fold'] in c.FOLDS and receipt['seed'] in c.SEEDS
                and receipt['phase'] == 'formal' and selected['phase'] in ('tune', 'confirm_proxy'),
                'SOURCE_PROXY_SELECTION_ROUND_OR_ROLE_CHANGED')
        key = receipt['fold'], int(receipt['seed']), receipt['architecture'], receipt['arm']
        require(key not in result, 'DUPLICATE_SOURCE_MODEL_CONFIGURATION')
        result[key] = dict(formal=receipt, proxy=selected, proxy_path=proxy_path,
                           proxy_receipt_sha256=digest(proxy_path))
    expected = {(fold, seed, architecture, arm) for fold in c.FOLDS for seed in c.SEEDS
                for arm, architecture in c.MAIN_CELLS}
    require(set(result) == expected, 'EXACT_REGISTERED_SOURCE_MATRIX_REQUIRED')
    return result


def source_scores(c, binding, val, train_module):
    receipt = binding['proxy']
    directory = c.PRIVATE / 'fits' / safe_unit(receipt['unit'])
    selected, archive = directory / 'selected.pt', directory / 'validation.npz'
    history_path, score_path = directory / 'history.json', directory / 'validation_scores.json'
    require(digest(selected) == receipt['selected_sha256']
            and digest(archive) == receipt['validation_archive_sha256']
            and digest(history_path) == receipt['history_sha256'], 'PROXY_SELECTED_ARTIFACT_IDENTITY_CHANGED')
    saved = c.read(score_path)
    require(set(saved['domain_metrics']) == set(c.HOLDOUT), 'FOUR_PSEUDO_UNSEEN_SOURCE_RISKS_REQUIRED')
    with np.load(archive, allow_pickle=False) as arrays:
        require(np.array_equal(arrays['ids'], val['ids']) and np.array_equal(arrays['domains'], val['domains'])
                and np.array_equal(arrays['score_mask'], val['score_mask'])
                and np.array_equal(arrays['target_encoded'], val['target_encoded'], equal_nan=True),
                'PROXY_VALIDATION_LABEL_OR_SCORING_SUPPORT_CHANGED')
        replay = train_module.domain_scores(arrays['queries'], val)
    for source in c.HOLDOUT:
        for field in ('MAPE', 'MAE', 'RMSE', 'cells', 'points'):
            first, second = replay[source]['full'][field], saved['domain_metrics'][source]['full'][field]
            require(math.isclose(float(first), float(second), rel_tol=1e-12, abs_tol=1e-12),
                    'SOURCE_DOMAIN_SCORE_REPLAY_CHANGED/' + source + '/' + field)
    macro = mean(saved['domain_metrics'][source]['full']['MAPE'] for source in c.HOLDOUT)
    require(math.isclose(macro, receipt['selected_source_score'], rel_tol=1e-12, abs_tol=1e-12),
            'SOURCE_SELECTED_DOMAIN_EQUAL_RISK_CHANGED')
    return dict(metrics={source: saved['domain_metrics'][source]['full'] for source in c.HOLDOUT},
                macro_MAPE=macro, history=c.read(history_path), score_json_sha256=digest(score_path),
                selected_sha256=digest(selected), selected_path=selected,
                validation_archive_sha256=digest(archive))


def convergence_diagnostic(history, best_round):
    require(len(history) == 200 and [row['round'] for row in history] == list(range(1, 201)),
            'ALL200_COMPLETED_PROXY_ROUNDS_REQUIRED_FOR_CONVERGENCE')
    values = [float(row['validation_MAPE']) for row in history]
    require(all(math.isfinite(value) for value in values), 'FINITE_SOURCE_CONVERGENCE_RISKS_REQUIRED')
    previous, final = min(values[:180]), min(values[180:])
    improvement = max(0., previous - final)
    unresolved = int(best_round) > 160 and improvement >= .02 - 1e-12
    return dict(best_round=int(best_round), previous_180_round_min_MAPE=previous,
                last20_round_min_MAPE=final, last20_new_best_improvement_pp=improvement,
                convergence_unresolved=unresolved,
                rule='CENT_ADAM0_best_round_gt160_and_final20_new_best_improvement_ge0.02pp')


def compact_context(analysis, heldout):
    groups = {}
    for group, batches in analysis['groups'].items():
        groups[group] = dict(batch_summaries=[{key: row[key] for key in
            ('client_L2_norms', 'aggregate_L2_norm', 'weighted_L2_norm_sum', 'weighted_squared_norm_sum',
             'aggregate_squared_norm', 'weighted_self_energy', 'weighted_cross_energy',
             'weighted_gradient_variance', 'cancellation_fraction', 'jensen_energy_fraction',
             'weighted_pair_cosine', 'defined_pairs', 'undefined_zero_norm_pairs')} for row in batches],
            within_client_sampling=analysis['within_client_sampling'][group])
    source_summary = {source: dict(semantic=value['semantic'],
        semantic_random_affinity_contrasts=value['semantic_random_affinity_contrasts'])
        for source, value in heldout['sources'].items()}
    return dict(canonical_groups=groups, semantic_random_contrasts=analysis['semantic_random_contrasts'],
                heldout_sources=source_summary, client_weights=analysis['client_weights'],
                random_partition_seeds=analysis['random_partition_seeds'], batches=analysis['batches'],
                unchanged_random_control_groups=analysis['unchanged_random_control_groups'],
                unchanged_group_equality_is_structural=True, optimizer_updates=0, target_data_reads=0)


def run_context(c, train_module, diagnostic_module, groups_module, binding, train, val, device, identity):
    receipt = binding['proxy']
    fold, seed, arm = receipt['fold'], receipt['seed'], receipt['arm']
    directory = c.PRIVATE / 'diagnostics' / fold / str(seed) / arm
    public_path = c.PUBLIC / 'source_mechanism_contexts' / f'{fold}__seed{seed}__{arm}.json'
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / 'COMPLETE.json'
    if completed.exists():
        cached = c.read(completed)
        require(cached['identity'] == identity, 'CACHED_SOURCE_DIAGNOSTIC_IDENTITY_CHANGED')
        for name, expected in cached['private_artifact_sha256'].items():
            require(digest(directory / name) == expected, 'CACHED_PRIVATE_DIAGNOSTIC_ARTIFACT_CHANGED')
        require(digest(public_path) == cached['public_overview_sha256'], 'CACHED_PUBLIC_DIAGNOSTIC_CHANGED')
        return c.read(public_path), cached, 0
    started = time.perf_counter()
    gradients_path, gradient_receipt = directory / 'gradients.pt', directory / 'GRADIENTS.json'
    supports_path, attempts_path = directory / 'SUPPORTS.json', directory / 'ATTEMPTS.json'
    calls_this_invocation = 0
    model, _ = c.build('SR-111', seed, device)
    selected_path = c.PRIVATE / 'fits' / safe_unit(receipt['unit']) / 'selected.pt'
    require(digest(selected_path) == identity['selected_sha256'], 'SOURCE_SELECTED_CHECKPOINT_CHANGED')
    selected = torch.load(selected_path, map_location='cpu', weights_only=False)
    require(selected['lock_sha256'] == identity['scientific_lock_sha256']
            and selected['unit'] == receipt['unit'] and selected['round'] == receipt['best_round'],
            'PROXY_CHECKPOINT_METADATA_CHANGED')
    model.load_state_dict(selected['global_model'], strict=True)
    groups_module.validate_model(model)
    before = diagnostic_module.state_hash(model)
    if gradient_receipt.exists():
        cached_gradient = c.read(gradient_receipt)
        require(cached_gradient['identity'] == identity
                and digest(gradients_path) == cached_gradient['gradients_sha256']
                and digest(supports_path) == cached_gradient['supports_sha256'],
                'CACHED_GRADIENT_PROVENANCE_CHANGED')
        saved_gradients = torch.load(gradients_path, map_location='cpu', weights_only=False)
        require(saved_gradients['identity'] == identity, 'PRIVATE_GRADIENT_ARCHIVE_IDENTITY_CHANGED')
        train_gradients, heldout_gradients = saved_gradients['train'], saved_gradients['heldout']
    else:
        attempts = c.read(attempts_path) if attempts_path.exists() else []
        attempt = dict(started_utc=utc(), status='RUNNING', identity=identity,
                       completed_effective_batch_gradient_calls=0, sample_presentations=0, optimizer_updates=0,
                       device=str(device), torch_version=torch.__version__,
                       cuda_device_name=torch.cuda.get_device_name() if str(device).startswith('cuda') else None)
        attempts.append(attempt)
        c.write(attempts_path, attempts)
        support_calls = []
        def callback(pack, role):
            def gradient_fn(active_model, client, index, auxiliary_cutoff):
                nonlocal calls_this_invocation
                gradient, loss, support = train_module.objective_gradient(active_model, pack, index, seed,
                    fold, 'proxy', client, 0, 0, device, training=False, auxiliary_cutoff=auxiliary_cutoff)
                support = dict(support, client=client, source_role=role, loss=loss,
                    distinct_batteries=len(np.unique(index)), selected_source_indices=index.tolist(),
                    selected_source_index_sha256=hashlib.sha256(np.asarray(index, np.int64).tobytes()).hexdigest())
                support_calls.append(support)
                calls_this_invocation += 1
                attempt['completed_effective_batch_gradient_calls'] += 1
                attempt['sample_presentations'] += len(index)
                c.write(attempts_path, attempts)
                return gradient, support
            return gradient_fn
        try:
            train_gradients, train_supports = diagnostic_module.collect_eval_gradients(model, c.clients(train),
                callback(train, 'train'), sampling_seed=identity['sampling_seed'], batch_size=c.BATCH, batches=4)
            heldout_gradients, heldout_supports = diagnostic_module.collect_eval_gradients(model, c.clients(val),
                callback(val, 'heldout'), sampling_seed=identity['sampling_seed'], batch_size=c.BATCH, batches=4)
            c.write(supports_path, dict(identity=identity, train=train_supports, heldout=heldout_supports,
                                       calls=support_calls, optimizer_updates=0, target_data_reads=0))
            c.atomic_torch(gradients_path, dict(identity=identity, train=train_gradients, heldout=heldout_gradients))
            c.write(gradient_receipt, dict(identity=identity, gradients_sha256=digest(gradients_path),
                supports_sha256=digest(supports_path), completed_effective_batch_gradient_calls=36,
                source_microbatch_backward_calls=36 * (c.BATCH // c.MICROBATCH),
                source_battery_presentations=36 * c.BATCH, optimizer_updates=0, target_data_reads=0))
            attempt.update(status='COMPLETE_GRADIENTS_SAVED', completed_utc=utc())
        except BaseException as error:
            attempt.update(status='FAILED_PARTIAL_DIAGNOSTIC', completed_utc=utc(), failure_type=type(error).__name__,
                           failed_partial_callback_may_include_additional_backward=True)
            raise
        finally:
            c.write(attempts_path, attempts)
    weights = {client: len(index) / len(train['ids']) for client, index in c.clients(train).items()}
    context = dict(source_only=True, target_data_reads=0, auxiliary_cutoff=40, dropout_disabled=True,
                   fold=fold, seed=seed, arm=arm, architecture='SR-111', parameter_point='source_proxy_selected',
                   parameter_state_sha256=before, selected_checkpoint_sha256=identity['selected_sha256'])
    analysis = diagnostic_module.analyze_context(train_gradients, weights, groups_module, context=context)
    heldout = diagnostic_module.heldout_alignment(heldout_gradients, train_gradients, weights, groups_module,
                                                context=context)
    require(before == diagnostic_module.state_hash(model)
            and digest(selected_path) == identity['selected_sha256'], 'SOURCE_DIAGNOSTIC_MUTATED_MODEL')
    analysis_path = directory / 'ANALYSIS.json'
    c.write(analysis_path, dict(identity=identity, training=analysis, heldout=heldout))
    overview = dict(status='COMPLETE_SOURCE_ONLY_PROXY_GRADIENT_CONTEXT', identity=identity,
                    context=context, **compact_context(analysis, heldout),
                    raw_gradients_public=False, private_gradients_sha256=digest(gradients_path),
                    private_supports_sha256=digest(supports_path), private_full_analysis_sha256=digest(analysis_path))
    c.write(public_path, overview)
    attempts = c.read(attempts_path)
    known_calls = sum(attempt['completed_effective_batch_gradient_calls'] for attempt in attempts)
    record = dict(status='COMPLETE', identity=identity, public_overview_sha256=digest(public_path),
        private_artifact_sha256={path.name: digest(path) for path in
                                (gradients_path, gradient_receipt, supports_path, analysis_path, attempts_path)},
        seconds=time.perf_counter() - started, completed_utc=utc(),
        gradient_calls_executed_this_completion=calls_this_invocation,
        known_completed_effective_batch_gradient_calls_across_attempts=known_calls,
        known_completed_microbatch_backward_calls_across_attempts=known_calls * (c.BATCH // c.MICROBATCH),
        known_source_battery_presentations_across_attempts=sum(attempt['sample_presentations'] for attempt in attempts),
        source_diagnostic_attempts=len(attempts),
        failed_source_diagnostic_attempts=sum(attempt['status'] == 'FAILED_PARTIAL_DIAGNOSTIC' for attempt in attempts),
        additional_partial_callback_cost_unresolved=any(attempt.get('failed_partial_callback_may_include_additional_backward', False)
                                                       for attempt in attempts),
        optimizer_updates=0, target_data_reads=0)
    c.write(completed, record)
    del model
    return overview, record, calls_this_invocation


def association_rows(overviews, risk_lookup, folds, seeds, heldout):
    rows = []
    for fold in folds:
        for seed in seeds:
            fedavg = overviews[fold, seed, 'FEDAVG']
            central = overviews[fold, seed, 'CENT_SGD']
            for source in heldout:
                affinity = fedavg['heldout_sources'][source]['semantic_random_affinity_contrasts']['selection']
                central_affinity = central['heldout_sources'][source]['semantic_random_affinity_contrasts']['selection']
                fedrisk = risk_lookup[fold, seed, 'FEDAVG']['metrics'][source]
                centralrisk = risk_lookup[fold, seed, 'CENT_SGD']['metrics'][source]
                require(fedrisk['cells'] == centralrisk['cells'] and fedrisk['points'] == centralrisk['points'],
                        'PAIRED_SOURCE_ERROR_SUPPORT_CHANGED')
                rows.append(dict(fold=fold, seed=seed, pseudo_unseen_source=source,
                    source_only=True, target_data_reads=0, selection_excess_cosine=affinity['mean_affinity_excess'],
                    selection_batch_SD=affinity['batch_affinity_excess_sample_SD'],
                    central_selection_excess_cosine=central_affinity['mean_affinity_excess'],
                    federation_penalty_mape_pp=fedrisk['MAPE'] - centralrisk['MAPE'],
                    FEDAVG_MAPE=fedrisk['MAPE'], CENT_SGD_MAPE=centralrisk['MAPE'],
                    source_batteries=fedrisk['cells'], source_scoring_points=fedrisk['points']))
    return rows


def gate_rows(overviews, risk_lookup, folds, seeds, heldout):
    rows = []
    for fold in folds:
        for seed in seeds:
            affinity = [overviews[fold, seed, 'FEDAVG']['heldout_sources'][source]
                        ['semantic_random_affinity_contrasts']['selection'] for source in heldout]
            batch_values = []
            for batch in range(4):
                values = [item['batch_affinity_excesses'][batch] for item in affinity]
                batch_values.append(mean(values) if all(value is not None for value in values) else None)
            complete = all(value is not None and math.isfinite(value) for value in batch_values)
            central = min(risk_lookup[fold, seed, arm]['macro_MAPE'] for arm in ('CENT_SGD', 'CENT_ADAM0'))
            federated = min(risk_lookup[fold, seed, arm]['macro_MAPE'] for arm in ('FEDAVG', 'FEDADAM'))
            rows.append(dict(seed=seed, source_context=fold, fold=fold, source_only=True, target_data_reads=0,
                strong_federated_gap_mape_pp=federated - central, strong_central_source_MAPE=central,
                strong_federated_source_MAPE=federated, selection_excess_cosine=mean(batch_values) if complete else None,
                selection_batch_SD=stdev(batch_values) if complete else None,
                domain_mean_batch_affinity_excesses=batch_values,
                fedprox_residual_gap_mape_pp=None, scaffold_residual_gap_mape_pp=None,
                matched_generic_controls_available=False))
    return rows


def generic_trigger(records, association, convergence, *, folds, seeds, thresholds):
    require(all(row.get('source_only') is True and row.get('target_data_reads', 0) == 0 for row in records)
            and association.get('target_data_reads', 0) == 0, 'SOURCE_ONLY_GENERIC_TRIGGER_REQUIRED')
    qualified, by_seed = [], {}
    for seed in seeds:
        subset = [row for row in records if row['seed'] == seed]
        complete_contexts = {row['source_context'] for row in subset} == set(folds)
        good = {row['source_context'] for row in subset
                if row['strong_federated_gap_mape_pp'] >= thresholds.minimum_gap_mape_pp
                and row['selection_excess_cosine'] is not None and row['selection_batch_SD'] is not None
                and row['selection_excess_cosine'] > max(thresholds.minimum_route_effect_abs_cosine,
                    thresholds.sampling_SD_multiplier * row['selection_batch_SD'])}
        related = association.get('per_seed', {}).get(str(seed), {})
        rho, loo = related.get('spearman'), list(related.get('leave_one_source_out', {}).values())
        associated = (related.get('sources', 0) >= 4 and rho is not None
                      and rho <= thresholds.maximum_association_spearman
                      and len(loo) == 4 and all(value is not None and value < 0 for value in loo))
        qualified.append(good)
        by_seed[str(seed)] = dict(registered_contexts_complete=complete_contexts,
                                  source_gap_and_route_effect_joint_contexts=sorted(good),
                                  source_error_association=associated)
    repeated = set.intersection(*qualified) if qualified else set()
    required = math.ceil(len(folds) * thresholds.minimum_repeat_fraction)
    unresolved = any(row['convergence_unresolved'] for row in convergence)
    trigger = (len(seeds) >= thresholds.minimum_seeds and len(repeated) >= required
               and all(row['registered_contexts_complete'] and row['source_error_association'] for row in by_seed.values())
               and not unresolved)
    return dict(status='RUN_PREDECLARED_SOURCE_GENERIC_CONTROLS' if trigger else 'SOURCE_GENERIC_TRIGGER_NOT_MET',
                trigger=trigger, per_seed=by_seed, joint_source_contexts_repeated_across_seeds=sorted(repeated),
                minimum_repeated_contexts=required, convergence_unresolved=unresolved,
                convergence=convergence, F1_admission=False, matched_generic_controls_still_required=True,
                target_data_reads=0, new_training_started_by_this_script=0)


def write_csv(path, rows):
    require(bool(rows), 'NONEMPTY_SOURCE_TABLE_REQUIRED')
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output.getvalue(), encoding='utf-8')


def run(root, device='cuda'):
    started = time.perf_counter()
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    c = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.common')
    data = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.data')
    train_module = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.train')
    diagnostic_module = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.diagnostics')
    groups_module = importlib.import_module('scripts.srsr_fdg_f0_v1.parameter_groups')
    require(c.ROOT.resolve() == root, 'EXPLICIT_SOURCE_RUNTIME_ROOT_MISMATCH')
    before_target(c)
    c.math_flags()
    lock_sha = c.verify_lock()
    choice_path = c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json'
    choices = c.read(choice_path)
    bindings = source_bindings(c, choices, lock_sha)
    identity_base = dict(version=VERSION, scientific_lock_sha256=lock_sha,
                         outside_scientific_execution_lock=True, runner_sha256=digest(__file__),
                         primary_choices_sha256=digest(choice_path), diagnostic_model_architecture='SR-111',
                         random_partition_seeds=list(diagnostic_module.RANDOM_PARTITION_SEEDS),
                         auxiliary_cutoff=40, dropout_disabled=True)
    registration_path = c.PUBLIC / 'SOURCE_MECHANISM_REGISTRATION.json'
    if registration_path.exists():
        registration = c.read(registration_path)
        require(registration['identity'] == identity_base, 'SOURCE_DIAGNOSTIC_REGISTRATION_CHANGED')
    else:
        registration = dict(status='REGISTERED_BEFORE_FIRST_SOURCE_MECHANISM_GRADIENT', identity=identity_base,
            registered_utc=utc(), expected_parameter_points=12, expected_effective_batch_gradient_calls=432,
            first_execution_device=str(device),
            expected_source_microbatch_backward_calls=1728, expected_prefix_forward_calls=3456,
            expected_source_battery_presentations=13824, expected_prefix_sample_presentations=27648,
            optimizer_updates=0, target_data_reads=0)
        c.write(registration_path, registration)
    overviews, completions, risk_lookup, risks, convergence = {}, [], {}, [], []
    calls = 0
    for fold in c.FOLDS:
        train, val = (data.load_context(fold, 'proxy', role) for role in ('train', 'val'))
        require(len(c.clients(train)) == 5 and set(c.clients(val)) == set(c.HOLDOUT)
                and set(c.clients(train)).isdisjoint(c.HOLDOUT), 'SOURCE_PROXY_FIVE_FOUR_CLIENT_CONTRACT_CHANGED')
        for seed in c.SEEDS:
            for arm in ARMS:
                binding = bindings[fold, seed, 'SR-111', arm]
                risk = source_scores(c, binding, val, train_module)
                risk_lookup[fold, seed, arm] = risk
                for source in c.HOLDOUT:
                    metric = risk['metrics'][source]
                    risks.append(dict(fold=fold, seed=seed, arm=arm, pseudo_unseen_source=source,
                        source_only=True, source_batteries=metric['cells'], source_scoring_points=metric['points'],
                        MAPE=metric['MAPE'], MAE=metric['MAE'], RMSE=metric['RMSE'],
                        proxy_unit=binding['proxy']['unit'], selected_round=binding['proxy']['best_round'],
                        selected_checkpoint_sha256=risk['selected_sha256'],
                        score_json_sha256=risk['score_json_sha256']))
                if arm == 'CENT_ADAM0':
                    convergence.append(dict(fold=fold, seed=seed, proxy_unit=binding['proxy']['unit'],
                        **convergence_diagnostic(risk['history'], binding['proxy']['best_round'])))
            for arm in DIAGNOSTIC_ARMS:
                binding = bindings[fold, seed, 'SR-111', arm]
                identity = dict(identity_base, fold=fold, seed=seed, arm=arm,
                    proxy_unit=binding['proxy']['unit'], proxy_receipt_sha256=binding['proxy_receipt_sha256'],
                    selected_sha256=binding['proxy']['selected_sha256'],
                    sampling_seed=c.stable_seed(seed, fold, 'source_diagnostic'),
                    train_archive_sha256=train['archive_sha256'], val_archive_sha256=val['archive_sha256'],
                    source_context_receipt_sha256=train['context_receipt_sha256'])
                overview, complete, new_calls = run_context(c, train_module, diagnostic_module,
                    groups_module, binding, train, val, device, identity)
                overviews[fold, seed, arm] = overview
                completions.append(complete)
                calls += new_calls
    association_records = association_rows(overviews, risk_lookup, c.FOLDS, c.SEEDS, c.HOLDOUT)
    defined_association = [row for row in association_records if row['selection_excess_cosine'] is not None]
    association = (diagnostic_module.source_risk_association(defined_association) if defined_association else
                   dict(status='NO_DEFINED_SOURCE_AFFINITY_ASSOCIATION', per_seed={}, target_data_reads=0))
    records = gate_rows(overviews, risk_lookup, c.FOLDS, c.SEEDS, c.HOLDOUT)
    defined_gate = [row for row in records if row['selection_excess_cosine'] is not None and row['selection_batch_SD'] is not None]
    preliminary_gate = diagnostic_module.f1_gate(defined_gate, association)
    preliminary_gate.update(all_registered_gate_records=records, undefined_alignment_contexts=len(records) - len(defined_gate),
        matched_generic_controls_not_yet_trained=True, F1_admission=False,
        convergence_unresolved=any(row['convergence_unresolved'] for row in convergence))
    trigger = generic_trigger(records, association, convergence, folds=c.FOLDS, seeds=c.SEEDS,
                              thresholds=diagnostic_module.F1Thresholds())
    c.write(c.PUBLIC / 'SOURCE_MECHANISM_GATE_RECORDS.json', dict(status='SOURCE_GATE_RECORDS_BEFORE_GENERIC_CONTROLS',
        records=records, convergence=convergence, source_only=True, target_data_reads=0))
    c.write(c.PUBLIC / 'SOURCE_PSEUDO_UNSEEN_ASSOCIATION.json', dict(association=association,
        original_source_records=association_records, undefined_records=len(association_records) - len(defined_association),
        source_only=True, target_data_reads=0))
    c.write(c.PUBLIC / 'F1_SOURCE_PRE_GENERIC_GATE.json', preliminary_gate)
    c.write(c.PUBLIC / 'GENERIC_TRIGGER.json', trigger)
    write_csv(c.PUBLIC / 'SOURCE_MECHANISM_SOURCE_RISKS.csv', risks)
    write_csv(c.PUBLIC / 'SOURCE_MECHANISM_ASSOCIATION_RECORDS.csv', association_records)
    before_target(c)
    require(c.verify_lock() == lock_sha and digest(choice_path) == identity_base['primary_choices_sha256'],
            'REGISTERED_SOURCE_TRAINING_IDENTITIES_CHANGED_DURING_DIAGNOSTICS')
    artifacts = ('SOURCE_MECHANISM_GATE_RECORDS.json', 'SOURCE_PSEUDO_UNSEEN_ASSOCIATION.json',
                 'F1_SOURCE_PRE_GENERIC_GATE.json', 'GENERIC_TRIGGER.json',
                 'SOURCE_MECHANISM_SOURCE_RISKS.csv', 'SOURCE_MECHANISM_ASSOCIATION_RECORDS.csv')
    result = dict(status='COMPLETE_SOURCE_MECHANISM_ANALYSIS_BEFORE_TARGET', identity=identity_base,
        contexts=len(completions), registration_sha256=digest(registration_path), completed_utc=utc(),
        effective_batch_gradient_calls_executed_this_invocation=calls,
        registered_effective_batch_gradient_calls_for_complete_matrix=432,
        registered_microbatch_backward_calls_for_complete_matrix=1728,
        registered_prefix_forward_calls_for_complete_matrix=3456,
        registered_source_battery_presentations_for_complete_matrix=13824,
        known_completed_effective_batch_gradient_calls_across_attempts=sum(
            row['known_completed_effective_batch_gradient_calls_across_attempts'] for row in completions),
        known_completed_microbatch_backward_calls_across_attempts=sum(
            row['known_completed_microbatch_backward_calls_across_attempts'] for row in completions),
        known_source_battery_presentations_across_attempts=sum(
            row['known_source_battery_presentations_across_attempts'] for row in completions),
        failed_source_diagnostic_attempts=sum(row['failed_source_diagnostic_attempts'] for row in completions),
        additional_partial_callback_cost_unresolved=any(
            row['additional_partial_callback_cost_unresolved'] for row in completions),
        actual_attempts_preserved_privately=True, optimizer_updates=0, target_data_reads=0,
        wall_seconds=time.perf_counter() - started,
        max_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
        raw_named_gradients_public=False, source_contexts=completions,
        public_source_analysis_sha256={name: digest(c.PUBLIC / name) for name in artifacts},
        generic_controls_triggered=trigger['trigger'], F1_admission=False)
    require(len(completions) == 12 and len(risks) == 96 and len(association_records) == 24,
            'COMPLETE_REGISTERED_SOURCE_MECHANISM_MATRIX_REQUIRED')
    c.write(c.PUBLIC / 'SOURCE_ROUTE_DIAGNOSTICS.json', result)
    print(result['status'], 'contexts', len(completions), 'new_gradient_calls', calls,
          'generic_trigger', trigger['trigger'], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run(args.root, args.device)
