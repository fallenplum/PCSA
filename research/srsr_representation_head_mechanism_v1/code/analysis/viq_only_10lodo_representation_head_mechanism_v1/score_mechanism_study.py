"""Independent future-risk scoring for the fixed 480-unit A--D study.

The byte-authenticated previous scorer supplies unchanged native conversion,
canonical archive checks, six-window errors and anchor/change decomposition.
This entry point adds the new source gate, sixteen-model matrix, registered B
and D contrast families, and their conditional paired-cell intervals.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


LEGACY_CORE_SHA256 = '2ad816dac9e4eeffc11c2401167608c151acf1684adb8124e464a8589e8a3d41'
SOURCE_SEAL_STATUS = 'ALL360_SOURCE_FITS_AND_A_PROBES_SEALED'
ENCODERS = ('FLOW', 'DIRECT', 'QUERY')
HEADS = ('FLOW', 'DIRECT', 'QUERY')
E2E_MODELS = tuple('E2E-' + encoder for encoder in ENCODERS)
B_MODELS = tuple('B-' + encoder + '-' + head for encoder in ENCODERS for head in HEADS)
D_MODELS = ('D-FULL-LINEAR', 'D-RAW-LINEAR', 'D-NORM-LINEAR', 'D-FULL-MLP')
MODELS = E2E_MODELS + B_MODELS + D_MODELS
NEW_MODELS = B_MODELS + D_MODELS[1:]
BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 20261113
METRICS = ('MAPE', 'MAE', 'RMSE')
FAMILIES = {'B': 6, 'D': 3}
CONTRASTS = {
    **{'B_' + encoder + '_flow_gain_over_' + head.lower():
       {'B-' + encoder + '-' + head: 1, 'B-' + encoder + '-FLOW': -1}
       for encoder in ENCODERS for head in ('DIRECT', 'QUERY')},
    'D_normalization_gain': {'D-RAW-LINEAR': 1, 'D-NORM-LINEAR': -1},
    'D_scale_recovery_gain': {'D-NORM-LINEAR': 1, 'D-FULL-LINEAR': -1},
    'D_linear_temporal_gain': {'D-FULL-MLP': 1, 'D-FULL-LINEAR': -1},
}
PAIRS = {name: tuple(weights) for name, weights in CONTRASTS.items()}


def _load_legacy_core():
    path = Path(__file__).with_name('legacy_head_anchor_score.py')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != LEGACY_CORE_SHA256:
        raise ValueError('UNCHANGED_LEGACY_SCORING_CORE_SHA_REQUIRED')
    spec = importlib.util.spec_from_file_location('_fixed_head_anchor_scoring_core', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = _load_legacy_core()
DOMAINS, SEEDS, COUNTS, WINDOWS = core.DOMAINS, core.SEEDS, core.COUNTS, core.WINDOWS
require, read_json, sha256 = core.require, core.read_json, core.sha256
authenticated_path, write_csv, write_json = core.authenticated_path, core.write_csv, core.write_json
native_decode, load_archive, score_arrays = core.native_decode, core.load_archive, core.score_arrays
average_seeds, aggregate, overall = core.average_seeds, core.aggregate, core.overall
global_cell_equal, paired_global = core.global_cell_equal, core.paired_global


def source_matrix_gate(manifest, base):
    """Verify the new source boundary before opening any target archive."""
    require(isinstance(manifest.get('source_selection_seal'), dict)
            and isinstance(manifest.get('matrix_complete'), dict), 'NEW_SOURCE_SEAL_AND_MATRIX_BINDINGS_REQUIRED')
    seal_path = authenticated_path(manifest['source_selection_seal'], base)
    seal = read_json(seal_path)
    require(seal.get('status') == SOURCE_SEAL_STATUS and seal.get('target_used_for_selection') is False,
            'ALL_NEW_SOURCE_SELECTIONS_MUST_BE_SEALED')
    require(seal.get('analytic_probe_fits') == 900, 'ALL_REGISTERED_ANALYTIC_PROBES_REQUIRED')
    require(len(seal.get('fit_receipt_sha256', {})) == len(seal.get('source_replay_sha256', {})) == 360,
            'COMPLETE360_SOURCE_FIT_AND_REPLAY_IDENTITIES_REQUIRED')
    require(seal.get('target_scored', False) is False, 'PRE_TARGET_SOURCE_SEAL_REQUIRED')
    matrix_path = authenticated_path(manifest['matrix_complete'], base)
    matrix = read_json(matrix_path)
    require(matrix.get('status') == 'COMPLETE' and matrix.get('new_fits') == 360
            and matrix.get('reused_units') == 120 and matrix.get('primary_evaluation_units') == 480
            and matrix.get('source_replays') == 360 and matrix.get('target_evaluations') == 360,
            'COMPLETE_REGISTERED_480_UNIT_MATRIX_REQUIRED')
    require(matrix.get('source_selection_seal_sha256') == manifest['source_selection_seal']['sha256'],
            'MATRIX_SOURCE_SELECTION_SEAL_BINDING_CHANGED')
    require(len(matrix.get('target_receipt_sha256', {})) == 360,
            'COMPLETE_NEW_TARGET_RECEIPT_IDENTITIES_REQUIRED')
    return seal, matrix


def receipt_output(receipt, unit):
    if unit.get('receipt_output_path') is not None:
        path = unit['receipt_output_path']
        require(isinstance(path, list) and path and all(isinstance(key, str) for key in path),
                'EXPLICIT_LEGACY_RECEIPT_OUTPUT_PATH_REQUIRED')
        output = receipt
        for key in path:
            require(isinstance(output, dict) and key in output, 'LEGACY_RECEIPT_OUTPUT_PATH_MISSING')
            output = output[key]
        return output
    return receipt.get('outputs', {}).get(unit.get('output_role', 'target'), receipt)


def verify_new_unit(unit, receipt, model_name, seal, matrix, base, seal_sha):
    fit_path = authenticated_path(unit['fit_receipt'], base)
    replay_path = authenticated_path(unit['source_replay_receipt'], base)
    selected_path = authenticated_path(unit['source_selected_checkpoint'], base)
    fit, replay = read_json(fit_path), read_json(replay_path)
    name = unit['source_name']
    require(seal['fit_receipt_sha256'].get(name) == unit['fit_receipt']['sha256']
            and seal['source_replay_sha256'].get(name) == unit['source_replay_receipt']['sha256'],
            'NEW_UNIT_NOT_BOUND_TO_COMPLETE_SOURCE_SEAL')
    require(matrix['target_receipt_sha256'].get(name) == unit['receipt']['sha256'],
            'NEW_TARGET_RECEIPT_NOT_BOUND_TO_COMPLETE_MATRIX')
    require(fit.get('status') == 'COMPLETE' and replay.get('status') == 'COMPLETE_SOURCE_ONLY',
            'NEW_FIT_OR_SOURCE_REPLAY_NOT_COMPLETE')
    identity = dict(name=name, arm=model_name, fold=unit['fold'], seed=int(unit['seed']))
    require(fit.get('unit') == replay.get('unit') == receipt.get('unit')
            and isinstance(fit.get('unit'), dict)
            and all(fit['unit'].get(key) == value for key, value in identity.items()),
            'NEW_UNIT_EXECUTION_IDENTITY_CHANGED')
    expected_checkpoint = unit['source_selected_checkpoint']['sha256']
    require(fit['selected_checkpoint_sha256'] == replay['selected_checkpoint_sha256']
            == receipt['selected_checkpoint_sha256'] == expected_checkpoint,
            'NEW_SOURCE_SELECTED_CHECKPOINT_IDENTITY_CHANGED')
    require(fit['selected_update'] == replay['selected_update'] == receipt['selected_update']
            and fit['selected_update'] > 0, 'NEW_SOURCE_SELECTED_UPDATE_CHANGED')
    require(receipt['source_selection_seal_sha256'] == seal_sha
            and replay.get('target_used_for_selection') is False
            and replay.get('new_optimizer_updates') == 0, 'NEW_UNIT_SOURCE_ONLY_BOUNDARY_CHANGED')
    require(selected_path.is_file(), 'SELECTED_CHECKPOINT_UNAVAILABLE')


def verify_manifest(manifest_path):
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = read_json(manifest_path)
    base = manifest_path.parent
    require(manifest.get('schema_version') == 1, 'MANIFEST_SCHEMA_CHANGED')
    require(tuple(manifest['domains']) == DOMAINS and tuple(manifest['seeds']) == SEEDS,
            'FROZEN_DOMAINS_OR_THREE_SEEDS_CHANGED')
    require(manifest.get('final_candidate_pool_sealed') is True
            and not manifest.get('pending_artifacts'), 'FINAL_CANDIDATE_POOL_MUST_BE_COMPLETE')
    seal, matrix = source_matrix_gate(manifest, base)
    cohort = read_json(authenticated_path(manifest['cohort_manifest'], base))['cells']
    cohort_ids = {domain: sorted(identity for identity, row in cohort.items() if row['domain'] == domain)
                  for domain in DOMAINS}
    require({domain: len(ids) for domain, ids in cohort_ids.items()} == COUNTS, 'EXACT576_COHORT_CHANGED')
    support = read_json(authenticated_path(manifest['source_query_support'], base))
    require(support.get('source_only') is True
            and {row['fold'] for row in support['folds']} == set(DOMAINS),
            'ORIGINAL_SOURCE_QUERY_SUPPORT_IDENTITY_CHANGED')
    models = {model['name']: model for model in manifest['models']}
    require(len(models) == len(manifest['models']) and set(models) == set(MODELS),
            'EXACT_SIXTEEN_MODEL_MATRIX_REQUIRED')
    expected = {(fold, seed) for fold in DOMAINS for seed in SEEDS}
    units, new_names = [], set()
    for model_name in MODELS:
        model = models[model_name]
        require(model.get('status') == 'CERTIFIED_COMPLETE', 'MODEL_GROUP_NOT_CERTIFIED')
        group = model['units']
        require(len(group) == 30 and {(unit['fold'], int(unit['seed'])) for unit in group} == expected,
                'COMPLETE_THIRTY_UNIT_MODEL_GROUP_REQUIRED')
        for unit in group:
            require(unit.get('output_role', 'target') == 'target', 'TARGET_OUTPUT_ROLE_REQUIRED')
            archive_path = authenticated_path(unit['archive'], base)
            receipt = read_json(authenticated_path(unit['receipt'], base))
            require(receipt.get('status') in ('COMPLETE', 'TARGET_COMPLETE')
                    and receipt.get('target_used_for_selection') is False,
                    'COMPLETE_SOURCE_SELECTED_TARGET_RECEIPT_REQUIRED')
            output = receipt_output(receipt, unit)
            require(isinstance(output, dict) and output.get('archive_sha256') == unit['archive']['sha256'],
                    'TARGET_RECEIPT_ARCHIVE_SHA_BINDING_CHANGED')
            identity = receipt.get('unit', {})
            if identity:
                require(identity.get('fold') == unit['fold'] and int(identity.get('seed', -1)) == int(unit['seed']),
                        'TARGET_RECEIPT_COORDINATES_CHANGED')
            if model_name in NEW_MODELS:
                verify_new_unit(unit, receipt, model_name, seal, matrix, base,
                                manifest['source_selection_seal']['sha256'])
                require(unit['source_name'] not in new_names, 'DUPLICATE_NEW_EXECUTION_UNIT')
                new_names.add(unit['source_name'])
            else:
                for field in ('source_selection_seal', 'fit_receipt', 'source_selection_certificate'):
                    if field in unit:
                        authenticated_path(unit[field], base)
            units.append(dict(unit, model=model_name, archive_path=str(archive_path)))
    require(len(units) == 480 and len(new_names) == 360, 'COMPLETE_FUTURE_EVALUATION_COUNT_CHANGED')
    return manifest, units, cohort_ids


def _contrast_values(lookup, domain, identities, window, metric, weights, seed=None):
    return core._contrast_values(lookup, domain, identities, window, metric, weights, seed)


def registered_contrasts(seed_rows, cell_rows):
    lookup = {(row['model'], row['domain'], row['id'], row['window']): row for row in cell_rows}
    seed_lookup = {(row['model'], row['domain'], row['id'], row['window'], row['seed']): row for row in seed_rows}
    columns = [(name, metric) for name in CONTRASTS for metric in METRICS]
    estimates, domains, seeds, omissions = [], [], [], []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for window in WINDOWS:
        domain_means, domain_draws, sizes = {}, {}, {}
        seed_means = defaultdict(list)
        for domain in DOMAINS:
            identities = sorted(row['id'] for row in cell_rows
                if row['model'] == 'E2E-FLOW' and row['domain'] == domain and row['window'] == window)
            if not identities:
                continue
            require(all((model, domain, identity, window) in lookup for model in MODELS for identity in identities),
                    'REGISTERED_CONTRAST_SUPPORT_NOT_IDENTICAL')
            values = np.column_stack([_contrast_values(lookup, domain, identities, window, metric, CONTRASTS[name])
                                      for name, metric in columns])
            weights = rng.multinomial(len(identities), np.full(len(identities), 1 / len(identities)),
                                      size=BOOTSTRAPS).astype(np.float64) / len(identities)
            draws = weights @ values
            domain_means[domain], domain_draws[domain], sizes[domain] = values.mean(0), draws, len(identities)
            for column, (name, metric) in enumerate(columns):
                lower, upper = np.quantile(draws[:, column], [0.025, 0.975])
                entry = dict(contrast=name, metric=metric, domain=domain, window=window,
                             cells=len(identities), effect=float(values[:, column].mean()))
                domains.append(dict(entry, lower95=float(lower), upper95=float(upper)))
                for seed in SEEDS:
                    value = float(_contrast_values(seed_lookup, domain, identities, window, metric, CONTRASTS[name], seed).mean())
                    seeds.append(dict(entry, seed=seed, effect=value))
                    seed_means[name, metric, seed].append(value)
        if not domain_means:
            continue
        means = np.stack(list(domain_means.values())).mean(0)
        draws = np.stack(list(domain_draws.values())).mean(0)
        for column, (name, metric) in enumerate(columns):
            family = name.split('_')[0]
            comparisons = FAMILIES[family]
            lower, upper = np.quantile(draws[:, column], [0.025, 0.975])
            alpha = .05 / comparisons
            corrected = np.quantile(draws[:, column], [alpha / 2, 1 - alpha / 2])
            estimates.append(dict(contrast=name, family=family, metric=metric, window=window,
                effect=float(means[column]), lower95=float(lower), upper95=float(upper),
                lower_corrected=float(corrected[0]), upper_corrected=float(corrected[1]),
                corrected_confidence=1 - alpha, family_comparisons=comparisons,
                primary_test=metric == 'MAPE' and window == 'full',
                correction_scope='registered_' + family + '_family_full_trajectory_MAPE',
                nonprimary_corrected_intervals_descriptive=not (metric == 'MAPE' and window == 'full'),
                domains=len(domain_means), complete_ten_domains=len(domain_means) == 10,
                cells=sum(sizes.values()), bootstraps=BOOTSTRAPS, seed=BOOTSTRAP_SEED,
                positive_direction='other_head_minus_Flow_or_registered_nested_control_minus_candidate'))
            for seed in SEEDS:
                seeds.append(dict(contrast=name, metric=metric, window=window, domain='ALL_DOMAIN_EQUAL', seed=seed,
                    effect=float(np.mean(seed_means[name, metric, seed])), cells=sum(sizes.values()), domains=len(domain_means)))
            for omitted in domain_means:
                retained = [value[column] for domain, value in domain_means.items() if domain != omitted]
                if retained:
                    omissions.append(dict(contrast=name, metric=metric, window=window,
                        omitted_domain=omitted, domains=len(retained), effect=float(np.mean(retained)), descriptive_only=True))
    return estimates, domains, seeds, omissions


def paired_near_far(rows):
    lookup = {(row['model'], row['domain'], row['id'], row['window']): row for row in rows}
    private, gains = [], []
    for row in rows:
        if row['model'] != 'E2E-FLOW' or row['window'] != 'near':
            continue
        domain, identity = row['domain'], row['id']
        if not all((model, domain, identity, window) in lookup for model in MODELS for window in ('near', 'tail')):
            continue
        for model in MODELS:
            near, tail = (lookup[model, domain, identity, window] for window in ('near', 'tail'))
            private.append(dict(model=model, domain=domain, id=identity,
                near_points=near['points'], far_points=tail['points'], near_MAE=near['MAE'], far_MAE=tail['MAE'],
                near_MAPE=near['MAPE'], far_MAPE=tail['MAPE']))
        for name, (control, candidate) in PAIRS.items():
            near = lookup[control, domain, identity, 'near']['MAE'] - lookup[candidate, domain, identity, 'near']['MAE']
            tail = lookup[control, domain, identity, 'tail']['MAE'] - lookup[candidate, domain, identity, 'tail']['MAE']
            gains.append(dict(comparison=name, domain=domain, id=identity, near_gain_MAE=near, far_gain_MAE=tail,
                both_improve=int(near > 0 and tail > 0), both_worsen=int(near < 0 and tail < 0),
                near_only_improves=int(near > 0 and tail < 0), far_only_improves=int(near < 0 and tail > 0),
                directional_conflict=int(near * tail < 0), has_tie=int(near == 0 or tail == 0)))
    return private, gains


def summarize_near_far(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for values, group in sorted(groups.items()):
        numeric = [name for name, value in group[0].items() if isinstance(value, (int, float))]
        output.append(dict(zip(keys, values), cells=len(group),
                          **{name: float(np.mean([row[name] for row in group])) for name in numeric}))
    return output


def paired_improvement(rows):
    lookup = {(row['model'], row['domain'], row['id'], row['window']): row for row in rows}
    output = []
    for comparison, (control, candidate) in PAIRS.items():
        for domain in DOMAINS:
            for window in WINDOWS:
                cohort = [row for row in rows if row['model'] == control and row['domain'] == domain and row['window'] == window]
                for metric in METRICS:
                    if not cohort:
                        continue
                    gain = np.asarray([row[metric] - lookup[candidate, domain, row['id'], window][metric] for row in cohort])
                    output.append(dict(comparison=comparison, domain=domain, window=window, metric=metric,
                        cells=len(gain), mean_gain=float(gain.mean()), improved_cells=int((gain > 0).sum()),
                        worsened_cells=int((gain < 0).sum()), tied_cells=int((gain == 0).sum()),
                        improved_fraction=float((gain > 0).mean())))
    return output


def descriptive_e2e_differences(cell_rows):
    lookup = {(row['model'], row['domain'], row['id'], row['window']): row for row in cell_rows}
    private = []
    for row in cell_rows:
        if row['model'] not in B_MODELS:
            continue
        _, encoder, head = row['model'].split('-')
        original = lookup['E2E-' + encoder, row['domain'], row['id'], row['window']]
        private.append(dict(model=row['model'], domain=row['domain'], id=row['id'], window=row['window'],
            points=row['points'], encoder_provenance=encoder, retrained_head=head,
            **{metric + '_frozen_minus_original_e2e': row[metric] - original[metric] for metric in METRICS}))
    domain = aggregate(private, ('model', 'domain', 'window'))
    pooled = overall(domain)
    for row in domain + pooled:
        row['descriptive_only'] = True
        row['comparison_scope'] = 'frozen_retrained_head_vs_original_encoder_producing_e2e_model'
        row['fresh_maps_and_optimization_changed'] = True
    return private, domain, pooled


def anchor_summaries(seed_rows):
    """Aggregate single-point anchor risks through MSE before taking RMSE."""
    rows = []
    for row in seed_rows:
        require(row['window'] == 'anchor' and row['points'] == 1, 'SINGLE_POINT_ANCHOR_RISK_ROWS_REQUIRED')
        error = float(row['anchor_prediction']) - float(row['anchor_target'])
        rows.append(dict(model=row['model'], domain=row['domain'], id=row['id'], seed=int(row['seed']),
            window='anchor', points=1, anchor_bias=error, anchor_MAE=abs(error), anchor_MSE=error**2))
    cells = average_seeds(rows)
    domain = aggregate(cells, ('model', 'domain', 'window'))
    domain_seed = aggregate(rows, ('model', 'domain', 'window', 'seed'))
    domain_equal = overall(domain)
    global_equal = aggregate(cells, ('model', 'window'))
    for group in (domain, domain_seed, domain_equal, global_equal):
        for row in group:
            row['anchor_RMSE'] = float(np.sqrt(row['anchor_MSE']))
            row['RMSE_definition'] = 'sqrt_of_aggregated_single_point_squared_errors'
    return dict(cell_seed=rows, cells=cells, domain=domain, domain_seed=domain_seed,
                domain_equal=domain_equal, global_cell_equal=global_equal)


def add_component_rmses(rows):
    for row in rows:
        row['anchor_RMSE_from_mean_MSE'] = float(np.sqrt(row['anchor_squared_error']))
        row['trajectory_RMSE_from_mean_MSE'] = float(np.sqrt(row['trajectory_mse']))
    return rows


def run(manifest_path, public_output, private_output):
    public_output, private_output = Path(public_output), Path(private_output)
    require(not public_output.resolve().is_relative_to(private_output.resolve())
            and not private_output.resolve().is_relative_to(public_output.resolve()), 'SEPARATE_PUBLIC_AND_PRIVATE_OUTPUT_ROOTS_REQUIRED')
    manifest, units, cohort_ids = verify_manifest(manifest_path)
    signatures, risks, components, fixed_anchors = {}, [], [], {}
    for unit in units:
        data = load_archive(unit, cohort_ids[unit['fold']])
        previous = signatures.setdefault(unit['fold'], data['support_signature'])
        require(previous == data['support_signature'], 'MODEL_OR_SEED_LABEL_MASK_SCALER_SUPPORT_CHANGED')
        if unit['model'] in B_MODELS:
            encoder = unit['model'].split('-')[1]
            anchor_key = (encoder, unit['fold'], int(unit['seed']))
            original = fixed_anchors.setdefault(anchor_key, data['anchor_prediction'].copy())
            np.testing.assert_array_equal(original, data['anchor_prediction'])
        unit_risks, unit_components = score_arrays(data, unit['model'], unit['fold'], unit['seed'])
        risks.extend(unit_risks)
        components.extend(unit_components)
    cell_risks, cell_components = average_seeds(risks), average_seeds(components)
    for model in MODELS:
        require(sum(row['model'] == model and row['window'] == 'full' for row in cell_risks) == 576,
                'MAIN_576_CELL_SCORING_COHORT_CHANGED')
        require(sum(row['model'] == model and row['window'] == 'full' for row in cell_components) == 564,
                'ORIGINAL_564_CELL_ANCHOR_SUPPORT_CHANGED')
    domain_risks = aggregate(cell_risks, ('model', 'domain', 'window'))
    domain_seed_risks = aggregate(risks, ('model', 'domain', 'window', 'seed'))
    primary = overall(domain_risks)
    effects, domain_effects, seed_effects, omissions = registered_contrasts(risks, cell_risks)
    near_far, near_far_gains = paired_near_far(cell_risks)
    descriptive_private, descriptive_domain, descriptive_overall = descriptive_e2e_differences(cell_risks)
    domain_components = aggregate(cell_components, ('model', 'domain', 'window'))
    domain_seed_components = aggregate(components, ('model', 'domain', 'window', 'seed'))
    overall_components = overall(domain_components)
    private_tables = {'CELL_SEED_RISKS.csv': risks, 'CELL_SEED_ANCHOR_CHANGE.csv': components,
        'CELL_THREE_SEED_RISKS.csv': cell_risks, 'CELL_THREE_SEED_ANCHOR_CHANGE.csv': cell_components,
        'PAIRED_NEAR_FAR_CELLS.csv': near_far, 'PAIRED_NEAR_FAR_CELL_GAINS.csv': near_far_gains,
        'DESCRIPTIVE_FROZEN_MINUS_E2E_CELLS.csv': descriptive_private}
    for name, rows in private_tables.items():
        write_csv(private_output / name, rows)
    public_tables = {
        'DOMAIN_WINDOW_METRICS.csv': domain_risks, 'DOMAIN_SEED_WINDOW_METRICS.csv': domain_seed_risks,
        'DOMAIN_EQUAL_WINDOW_METRICS.csv': primary,
        'SEED_DOMAIN_EQUAL_WINDOW_METRICS.csv': overall(domain_seed_risks, with_seed=True),
        'GLOBAL_CELL_EQUAL_WINDOW_METRICS.csv': global_cell_equal(cell_risks),
        'REGISTERED_CONTRASTS.csv': effects, 'DOMAIN_REGISTERED_CONTRASTS.csv': domain_effects,
        'SEED_REGISTERED_CONTRASTS.csv': seed_effects, 'DESCRIPTIVE_LEAVE_ONE_DOMAIN_OUT.csv': omissions,
        'DOMAIN_ANCHOR_CHANGE_COMPONENTS.csv': add_component_rmses(domain_components),
        'DOMAIN_SEED_ANCHOR_CHANGE_COMPONENTS.csv': add_component_rmses(domain_seed_components),
        'DOMAIN_EQUAL_ANCHOR_CHANGE_COMPONENTS.csv': add_component_rmses(overall_components),
        'PAIRED_NEAR_FAR_DOMAIN_METRICS.csv': summarize_near_far(near_far, ('model', 'domain')),
        'PAIRED_NEAR_FAR_DOMAIN_GAINS.csv': summarize_near_far(near_far_gains, ('comparison', 'domain')),
        'PAIRED_NEAR_FAR_GLOBAL_METRICS.csv': paired_global(near_far, 'model'),
        'PAIRED_NEAR_FAR_GLOBAL_GAINS.csv': paired_global(near_far_gains, 'comparison'),
        'PAIRED_CELL_IMPROVEMENT.csv': paired_improvement(cell_risks),
        'DESCRIPTIVE_FROZEN_MINUS_E2E_DOMAIN.csv': descriptive_domain,
        'DESCRIPTIVE_FROZEN_MINUS_E2E_DOMAIN_EQUAL.csv': descriptive_overall,
    }
    for name, rows in public_tables.items():
        write_csv(public_output / name, rows)
    summary = dict(status='COMPLETE_INDEPENDENT480_FUTURE_AND_ANCHOR_ARRAY_SCORING',
        manifest_sha256=sha256(manifest_path), scoring_code_sha256=sha256(__file__),
        reused_unchanged_core_sha256=LEGACY_CORE_SHA256, model_names=list(MODELS), units=480,
        authenticated_target_receipts=480, new_fits=360, reused_units=120,
        target_archive_decodes=480, optimizer_updates=0, frozen_cells=576,
        anchor_supported_cells_per_full_model=564, domains=list(DOMAINS), seeds=list(SEEDS), windows=WINDOWS,
        primary_metric='ten_domain_equal_mean_of_cell_three_fitted_seed_MAPE_risks',
        native_conversion='FP32(0.8+0.2*encoded)_then_FP64',
        legal_support='unchanged_score_mask_record>=101_native_target>0.01',
        future_RMSE='mean_cell_seed_RMSE_risk;global_sqrt_mean_MSE_also_reported',
        anchor_RMSE='sqrt_of_aggregated_anchor_squared_error',
        bootstrap=dict(replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED,
            unit='paired_cells_within_fixed_domains_after_three_fitted_seed_risk_mean',
            ordinary_confidence=.95, corrected_families={key: dict(comparisons=count,
                confidence=1 - .05/count) for key, count in FAMILIES.items()},
            primary_endpoint='full_trajectory_MAPE_for_each_registered_family',
            limitation='conditional_on_fitted_seeds_and_exposed_domains;no_full_training_randomness_or_new_domain_coverage'),
        contrast_formulas=CONTRASTS, main_results=[row for row in primary if row['window'] == 'full'],
        paired_near_tail_support='same_cells_with_near_and_tail_support_across_all_sixteen_models',
        fixed_anchor_checks=dict(producer_fold_seed_groups=len(fixed_anchors),
                                 three_retrained_heads_share_same_native_anchor=True),
        frozen_vs_e2e='descriptive_only;fresh_maps_feasible_functions_optimization_and_selection_differ',
        public_table_rows={name:len(rows) for name, rows in public_tables.items()},
        new_model_selection_from_target=False)
    write_json(public_output / 'PUBLIC_SUMMARY.json', summary)
    write_json(private_output / 'ARRAY_RECOMPUTATION_RECEIPT.json', dict(status='COMPLETE',
        manifest_sha256=sha256(manifest_path), scoring_code_sha256=sha256(__file__),
        archive_sha256={unit['model'] + '/' + unit['fold'] + '/' + str(unit['seed']):unit['archive']['sha256'] for unit in units},
        support_signature_by_domain=signatures, cell_seed_risk_rows=len(risks),
        cell_seed_component_rows=len(components), optimizer_updates=0))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--public-output', type=Path, required=True)
    parser.add_argument('--private-output', type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.manifest, arguments.public_output, arguments.private_output)
    print(json.dumps({key:result[key] for key in ('status', 'units', 'new_fits', 'reused_units',
        'frozen_cells', 'anchor_supported_cells_per_full_model', 'target_archive_decodes', 'optimizer_updates')}))


if __name__ == '__main__':
    main()
