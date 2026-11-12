"""Private array replay for the registered fixed linear anchor readouts.

Source results retain the outer encoder context. Readout-only source leave-out
fits reuse encoders already exposed to all nine source domains. Only target
comparisons receive paired-cell intervals, conditional on the three fitted
seeds and historically exposed ten domains. This tool fits nothing.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from assemble_final_manifest import Assembly, DOMAINS, ENCODERS, LOCK_SHA256, SEEDS, require, sha, read


COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30,
              RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
BOOTSTRAPS, BOOTSTRAP_SEED = 10000, 20261113


def native(encoded):
    values = np.asarray(encoded, dtype=np.float32)
    return (np.float32(0.8) + np.float32(0.2) * values).astype(np.float64)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def source_probe_gate(assembly):
    lock = assembly.execution_gate()
    path = assembly.public / 'A_SOURCE_PROBES_COMPLETE.json'
    entry = assembly.binding(path)
    certificate = read(path)
    expected = {unit['name'] for unit in assembly.spec['encoder_units']}
    require(certificate['status'] == 'ALL900_SOURCE_ANCHOR_PROBES_COMPLETE'
            and certificate['contexts'] == 90 and certificate['probe_fits_completed'] == 900
            and certificate['lock_sha256'] == lock['sha256']
            and certificate['target_used_for_selection'] is False
            and certificate['source_validation_used_for_hyperparameter_selection'] is False
            and certificate['target_scored'] is False and certificate['new_optimizer_updates'] == 0
            and set(certificate['context_receipt_sha256']) == expected,
            'SEALED_REGISTERED900_SOURCE_ANCHOR_PROBES_REQUIRED')
    assembly.artifact_map(certificate['artifact_sha256'])
    return certificate, entry


def rows_from_arrays(arrays, unit, mode, role):
    fields = ('prediction_encoded', 'prediction_native', 'anchor_label_encoded', 'anchor_label_native',
              'anchor_capacity_state', 'anchor_mask', 'MAPE_mask', 'ids', 'domains', 'frozen_anchor_encoded')
    require(all(key in arrays for key in fields), 'ANCHOR_PROBE_ARRAY_SCHEMA_CHANGED')
    ids, domains = arrays['ids'].astype(str), arrays['domains'].astype(str)
    count = len(ids)
    require(len(set(ids)) == count and all(np.asarray(arrays[key]).shape == (count,) for key in fields),
            'UNIQUE_ANCHOR_ROWS_AND_VECTOR_GEOMETRY_REQUIRED')
    prediction = np.asarray(arrays['prediction_native'], dtype=np.float64)
    label = np.asarray(arrays['anchor_label_native'], dtype=np.float64)
    support = arrays['anchor_mask']
    require(support.dtype == np.bool_ and arrays['MAPE_mask'].dtype == np.bool_
            and np.isfinite(prediction).all() and np.isfinite(label[support]).all(),
            'LEGAL_FINITE_ANCHOR_SUPPORT_REQUIRED')
    np.testing.assert_array_equal(support, arrays['anchor_capacity_state'] == 1)
    np.testing.assert_array_equal(arrays['MAPE_mask'], support & (label > 0.01))
    np.testing.assert_array_equal(prediction, native(arrays['prediction_encoded']))
    np.testing.assert_array_equal(label[support], native(arrays['anchor_label_encoded'][support]))
    frozen = native(arrays['frozen_anchor_encoded'])
    require(np.isfinite(frozen).all(), 'FINITE_FROZEN_ANCHOR_REQUIRED')
    result = []
    for index, identity in enumerate(ids):
        valid = bool(support[index])
        error = float(prediction[index] - label[index]) if valid else None
        base_error = float(frozen[index] - label[index]) if valid else None
        result.append(dict(encoder=unit['encoder'], context_fold=unit['fold'], seed=unit['seed'],
            mode=mode, role=role, domain=str(domains[index]), id=str(identity), anchor_support=int(valid),
            MAPE_support=int(arrays['MAPE_mask'][index]), label_native=float(label[index]) if valid else None,
            prediction_native=float(prediction[index]), signed_error=error,
            absolute_error=abs(error) if valid else None, squared_error=error ** 2 if valid else None,
            percentage_error=abs(error) / float(label[index]) * 100 if arrays['MAPE_mask'][index] else None,
            frozen_absolute_error=abs(base_error) if valid else None,
            frozen_squared_error=base_error ** 2 if valid else None))
    return result


def load_rows(assembly, path, unit, mode, role, expected):
    assembly.binding(path, expected)
    with np.load(path, allow_pickle=False) as pack:
        arrays = {key: pack[key] for key in pack.files}
    return rows_from_arrays(arrays, unit, mode, role)


def collect_source(assembly):
    certificate, entry = source_probe_gate(assembly)
    rows = []
    for unit in assembly.spec['encoder_units']:
        path = assembly.public / 'anchor_probe_receipts' / (unit['name'] + '.json')
        assembly.binding(path, certificate['context_receipt_sha256'][unit['name']])
        context = read(path)
        require(context['status'] == 'COMPLETE_SOURCE_ANCHOR_PROBE_CONTEXT'
                and context['unit'] == unit and context['probe_fits_completed'] == len(context['fits']) == 10
                and context['target_arrays_decoded'] == 0 and context['target_used_for_selection'] is False,
                'REGISTERED_SOURCE_ANCHOR_CONTEXT_CHANGED')
        expected_names = {'ALL'} | {'LEAVE_' + domain for domain in DOMAINS if domain != unit['fold']}
        require({fit['fit_name'] for fit in context['fits']} == expected_names,
                'EXACT_TEN_FIXED_ANCHOR_READOUTS_REQUIRED')
        for fit in context['fits']:
            fit_name = fit['fit_name']
            path = assembly.private / 'anchor_probes' / unit['name'] / 'source' / fit_name / 'val.npz'
            relative = path.relative_to(assembly.root).as_posix()
            expected = certificate['artifact_sha256'][relative]
            require(fit['artifact_sha256'][relative] == expected, 'SOURCE_ANCHOR_ARCHIVE_SEAL_CHANGED')
            mode = 'ALL_SOURCE' if fit_name == 'ALL' else 'LEAVE_SOURCE_DOMAIN'
            collected = load_rows(assembly, path, unit, mode, 'source_validation', expected)
            require(all(row['domain'] != unit['fold'] for row in collected), 'SOURCE_CONTEXT_CONTAINS_OUTER_TARGET')
            if fit_name != 'ALL':
                require(all(row['domain'] == fit['held_source_domain'] for row in collected),
                        'READOUT_LEAVE_SOURCE_DOMAIN_SUPPORT_CHANGED')
            rows.extend(collected)
    return rows, entry


def collect_target(assembly):
    assembly.source_gate()  # The target certificate and NPZ are untouched before this gate.
    source, source_entry = source_probe_gate(assembly)
    path = assembly.public / 'A_TARGET_PROBES_COMPLETE.json'
    entry = assembly.binding(path)
    certificate = read(path)
    require(certificate['status'] == 'ALL90_TARGET_ANCHOR_PROBES_COMPLETE'
            and certificate['contexts'] == 90 and certificate['analytic_fits_performed'] == 0
            and certificate['target_used_for_selection'] is False and certificate['new_optimizer_updates'] == 0
            and certificate['source_selection_seal_sha256'] == assembly.seal_entry['sha256'],
            'COMPLETE90_FIXED_TARGET_ANCHOR_PROBES_REQUIRED')
    assembly.artifact_map(certificate['artifact_sha256'])
    rows = []
    for unit in assembly.spec['encoder_units']:
        receipt_path = assembly.public / 'anchor_probe_target_receipts' / (unit['name'] + '.json')
        receipt_entry = assembly.binding(receipt_path)
        relative = receipt_path.relative_to(assembly.root).as_posix()
        require(certificate['artifact_sha256'][relative] == receipt_entry['sha256'], 'TARGET_PROBE_RECEIPT_SEAL_CHANGED')
        receipt = read(receipt_path)
        require(receipt['status'] == 'COMPLETE_TARGET_ANCHOR_PROBE' and receipt['unit'] == unit
                and receipt['source_fit_name'] == 'ALL' and receipt['source_readout_reselected'] is False
                and receipt['analytic_fits_performed'] == 0 and receipt['new_optimizer_updates'] == 0
                and receipt['target_used_for_selection'] is False
                and receipt['source_selection_seal_sha256'] == assembly.seal_entry['sha256']
                and receipt['a_source_probes_sha256'] == source_entry['sha256']
                and receipt['source_context_receipt_sha256'] == source['context_receipt_sha256'][unit['name']],
                'FIXED_ALL_SOURCE_ANCHOR_READOUT_TARGET_IDENTITY_CHANGED')
        source_context = read(assembly.public / 'anchor_probe_receipts' / (unit['name'] + '.json'))
        selected = source_context['fits'][0]
        require(selected['fit_name'] == 'ALL'
                and receipt['coefficient_sha256'] == selected['coefficient_sha256']
                and receipt['coefficient_fit_identity_sha256'] == selected['fit_identity_sha256'],
                'TARGET_ANCHOR_READOUT_COEFFICIENT_CHANGED')
        path = assembly.private / 'anchor_probes' / unit['name'] / 'target.npz'
        relative = path.relative_to(assembly.root).as_posix()
        expected = certificate['artifact_sha256'][relative]
        require(receipt['artifact_sha256'][relative] == expected, 'TARGET_ANCHOR_ARCHIVE_SEAL_CHANGED')
        collected = load_rows(assembly, path, unit, 'ALL_SOURCE', 'target', expected)
        require(len(collected) == COUNTS[unit['fold']] and all(row['domain'] == unit['fold'] for row in collected),
                'EXACT_TARGET_ANCHOR_COHORT_REQUIRED')
        rows.extend(collected)
    return rows, entry


def average_seeds(seed_rows):
    groups = defaultdict(list)
    for row in seed_rows:
        key = tuple(row[name] for name in ('encoder', 'context_fold', 'mode', 'role', 'domain', 'id'))
        groups[key].append(row)
    result = []
    error_keys = ('signed_error', 'absolute_error', 'squared_error', 'percentage_error',
                  'frozen_absolute_error', 'frozen_squared_error')
    for key, values in sorted(groups.items()):
        require(len(values) == len(SEEDS) and {row['seed'] for row in values} == set(SEEDS),
                'EXACT_THREE_FITTED_SEEDS_PER_ANCHOR_CELL_REQUIRED')
        require(len({(row['anchor_support'], row['MAPE_support'], row['label_native']) for row in values}) == 1,
                'ANCHOR_LABEL_OR_SUPPORT_CHANGED_ACROSS_SEEDS')
        row = {name: values[0][name] for name in ('encoder', 'context_fold', 'mode', 'role', 'domain', 'id',
                                               'anchor_support', 'MAPE_support', 'label_native')}
        row.update(seeds_averaged=3)
        for name in error_keys:
            row[name] = float(np.mean([value[name] for value in values])) if values[0][name] is not None else None
        result.append(row)
    return result


def metrics(rows):
    valid = [row for row in rows if row['anchor_support']]
    mape = [row for row in rows if row['MAPE_support']]
    mean = lambda field: float(np.mean([row[field] for row in valid])) if valid else None
    mse, frozen_mse = mean('squared_error'), mean('frozen_squared_error')
    return dict(cells=len(rows), anchor_support=len(valid), MAPE_support=len(mape),
        native_MAE=mean('absolute_error'), native_MSE=mse,
        native_RMSE=float(np.sqrt(mse)) if mse is not None else None,
        native_bias=mean('signed_error'), native_MAPE=float(np.mean([row['percentage_error'] for row in mape])) if mape else None,
        frozen_anchor_native_MAE=mean('frozen_absolute_error'),
        frozen_anchor_native_RMSE=float(np.sqrt(frozen_mse)) if frozen_mse is not None else None)


def grouped_metrics(rows, include_seed=False):
    fields = ('role', 'mode', 'encoder', 'context_fold', 'domain') + (('seed',) if include_seed else ())
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return [dict(zip(fields, key), **metrics(values)) for key, values in sorted(groups.items())]


def target_summary(cell_rows):
    output = []
    for encoder in ENCODERS:
        rows = [row for row in cell_rows if row['encoder'] == encoder]
        require(len(rows) == 576 and sum(row['anchor_support'] for row in rows) == 564,
                'EXACT576_TARGET_AND564_LEGAL_ANCHOR_SUPPORT_REQUIRED')
        domains = {domain: metrics([row for row in rows if row['domain'] == domain]) for domain in DOMAINS}
        available = [row for row in domains.values() if row['anchor_support']]
        equal_mse = float(np.mean([row['native_MSE'] for row in available]))
        output.append(dict(encoder=encoder, aggregation='ten_domain_equal_three_seed_cell_risks',
            expected_domains=10, domains_with_anchor_support=len(available), cells=576, anchor_support=564,
            native_MAE=float(np.mean([row['native_MAE'] for row in available])), native_MSE=equal_mse,
            native_RMSE=float(np.sqrt(equal_mse)),
            native_bias=float(np.mean([row['native_bias'] for row in available])),
            native_MAPE=float(np.mean([row['native_MAPE'] for row in available if row['native_MAPE'] is not None]))))
        output.append(dict(encoder=encoder, aggregation='all_target_batteries_equal_three_seed_cell_risks', **metrics(rows)))
    return output


def source_contrasts(cell_rows):
    groups = defaultdict(dict)
    for row in cell_rows:
        key = (row['context_fold'], row['mode'], row['domain'])
        groups[key][(row['encoder'], row['id'])] = row
    result = []
    for (context, mode, domain), lookup in sorted(groups.items()):
        identities = sorted(identity for encoder, identity in lookup if encoder == 'FLOW')
        require(all(sorted(identity for enc, identity in lookup if enc == encoder) == identities
                    for encoder in ENCODERS), 'SOURCE_ANCHOR_PROBE_COHORT_CHANGED_ACROSS_ENCODERS')
        for identity in identities:
            require(len({(lookup[(encoder, identity)]['anchor_support'],
                          lookup[(encoder, identity)]['label_native']) for encoder in ENCODERS}) == 1,
                    'SOURCE_ANCHOR_PROBE_SUPPORT_CHANGED_ACROSS_ENCODERS')
        supported = [identity for identity in identities if lookup[('FLOW', identity)]['anchor_support']]
        for other in ('DIRECT', 'QUERY'):
            differences = [lookup[(other, identity)]['absolute_error'] - lookup[('FLOW', identity)]['absolute_error']
                           for identity in supported]
            result.append(dict(context_fold=context, mode=mode, domain=domain,
                contrast='Flow_probe_gain_over_' + other.lower(), cells=len(identities),
                anchor_support=len(supported), metric='native_anchor_MAE',
                effect=float(np.mean(differences)) if differences else None,
                improved_fraction=float(np.mean(np.asarray(differences) > 0)) if differences else None,
                inference='context_retained_descriptive_no_pooled_independence_interval'))
    return result


def target_seed_summary(seed_rows):
    result = []
    for seed in SEEDS:
        rows = [row for row in seed_rows if row['seed'] == seed]
        for row in target_summary(rows):
            row['aggregation'] = row['aggregation'].replace('three_seed_cell_risks', 'single_fitted_seed_cell_risks')
            result.append(dict(row, seed=seed))
    return result


def target_contrasts(cell_rows):
    lookup = {(row['encoder'], row['domain'], row['id']): row for row in cell_rows}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    domain_rows, draws_by_domain, values_by_domain = [], {}, {}
    for domain in DOMAINS:
        all_ids = sorted(row['id'] for row in cell_rows if row['encoder'] == 'FLOW' and row['domain'] == domain)
        for identity in all_ids:
            support = [(lookup[(encoder, domain, identity)]['anchor_support'],
                        lookup[(encoder, domain, identity)]['label_native']) for encoder in ENCODERS]
            require(len(set(support)) == 1, 'MATCHED_ANCHOR_PROBE_SUPPORT_CHANGED_ACROSS_ENCODERS')
        identities = [identity for identity in all_ids if lookup[('FLOW', domain, identity)]['anchor_support']]
        require(bool(identities), 'TARGET_DOMAIN_REQUIRES_LEGAL_ANCHOR_SUPPORT')
        values = np.asarray([[lookup[(other, domain, identity)]['absolute_error']
                              - lookup[('FLOW', domain, identity)]['absolute_error']
                              for other in ('DIRECT', 'QUERY')] for identity in identities], dtype=np.float64)
        weights = rng.multinomial(len(identities), np.full(len(identities), 1 / len(identities)),
                                  size=BOOTSTRAPS).astype(np.float64) / len(identities)
        draws = weights @ values
        draws_by_domain[domain], values_by_domain[domain] = draws, values
        for column, other in enumerate(('DIRECT', 'QUERY')):
            low, high = np.quantile(draws[:, column], [0.025, 0.975])
            domain_rows.append(dict(contrast='Flow_probe_gain_over_' + other.lower(), domain=domain,
                metric='native_anchor_MAE', cells=len(identities), effect=float(values[:, column].mean()),
                lower95=float(low), upper95=float(high), improved_fraction=float((values[:, column] > 0).mean())))
    draws = np.mean(list(draws_by_domain.values()), axis=0)
    means = np.asarray([value.mean(axis=0) for value in values_by_domain.values()])
    global_rows, omissions = [], []
    for column, other in enumerate(('DIRECT', 'QUERY')):
        low95, high95 = np.quantile(draws[:, column], [0.025, 0.975])
        low975, high975 = np.quantile(draws[:, column], [0.0125, 0.9875])
        name = 'Flow_probe_gain_over_' + other.lower()
        global_rows.append(dict(contrast=name, metric='native_anchor_MAE', effect=float(means[:, column].mean()),
            lower95=float(low95), upper95=float(high95), lower97_5=float(low975), upper97_5=float(high975),
            cells=sum(len(value) for value in values_by_domain.values()), domains=10,
            improved_fraction_all_batteries=float(np.mean(np.concatenate(list(values_by_domain.values()))[:, column] > 0)),
            improved_fraction_domain_equal=float(np.mean([(value[:, column] > 0).mean()
                                                          for value in values_by_domain.values()])),
            corrected_family_size=2, bootstrap_replicates=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED,
            aggregation='mean_same_cell_three_seed_risks_then_domain_equal',
            conditional_on_fitted_seeds_and_historically_exposed_domains=True))
        for omit in DOMAINS:
            remaining = [value[:, column].mean() for domain, value in values_by_domain.items() if domain != omit]
            omissions.append(dict(contrast=name, omitted_domain=omit, effect=float(np.mean(remaining)),
                                  inference='descriptive_only'))
    return global_rows, domain_rows, omissions


def run(assembly, role, public_output, private_output):
    seed_rows, certificate = collect_source(assembly) if role == 'source' else collect_target(assembly)
    cell_rows = average_seeds(seed_rows)
    public_output, private_output = Path(public_output), Path(private_output)
    write_csv(private_output / ('A_' + role.upper() + '_PER_CELL_SEED.csv'), seed_rows)
    write_csv(private_output / ('A_' + role.upper() + '_THREE_SEED_CELL_RISKS.csv'), cell_rows)
    write_csv(public_output / ('A_' + role.upper() + '_DOMAIN_SEED_METRICS.csv'), grouped_metrics(seed_rows, True))
    write_csv(public_output / ('A_' + role.upper() + '_CONTEXT_DOMAIN_METRICS.csv'), grouped_metrics(cell_rows))
    if role == 'target':
        write_csv(public_output / 'A_TARGET_MODEL_SUMMARY.csv', target_summary(cell_rows))
        write_csv(public_output / 'A_TARGET_MODEL_SEED_SUMMARY.csv', target_seed_summary(seed_rows))
        contrasts, domains, omissions = target_contrasts(cell_rows)
        write_csv(public_output / 'A_TARGET_PRIMARY_CONTRASTS.csv', contrasts)
        write_csv(public_output / 'A_TARGET_DOMAIN_CONTRASTS.csv', domains)
        write_csv(public_output / 'A_TARGET_DESCRIPTIVE_LEAVE_ONE_DOMAIN.csv', omissions)
    else:
        write_csv(public_output / 'A_SOURCE_CONTEXT_CONTRASTS.csv', source_contrasts(cell_rows))
    receipt = dict(status='COMPLETE_FIXED_ANCHOR_PROBE_ARRAY_REPLAY', role=role,
        certificate_sha256=certificate['sha256'], execution_lock_sha256=assembly.expected_lock,
        tool_sha256=sha(__file__), source_contexts=90 if role == 'source' else None,
        source_analytic_fits=900 if role == 'source' else 0, seed_rows=len(seed_rows), cell_context_rows=len(cell_rows),
        unique_battery_id_strings=len({row['id'] for row in cell_rows}),
        unique_battery_domain_id_pairs=len({(row['domain'], row['id']) for row in cell_rows}),
        source_repeated_outer_encoder_contexts_retained=True, source_contexts_not_independent_batteries=True,
        source_leave_out_is_readout_only=True, frozen_encoder_source_exposure_retained=True,
        no_source_pooled_independence_interval=True, new_optimizer_updates=0, analytic_fits_performed=0,
        target_used_for_selection=False, RMSE='sqrt_aggregated_squared_error',
        inference_scope='conditional_on_fitted_three_seeds_historically_exposed_fixed_domains')
    write_json(public_output / ('A_' + role.upper() + '_ARRAY_REPLAY.json'), receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=('source', 'target'), required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--expected-lock-sha256', default=LOCK_SHA256)
    parser.add_argument('--public-output', type=Path, required=True)
    parser.add_argument('--private-output', type=Path, required=True)
    args = parser.parse_args()
    result = run(Assembly(args.root, args.expected_lock_sha256), args.role, args.public_output, args.private_output)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
