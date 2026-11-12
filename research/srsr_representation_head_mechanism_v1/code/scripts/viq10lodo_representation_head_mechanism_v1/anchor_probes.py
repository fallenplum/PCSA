"""Fixed source-only anchor probes on authenticated frozen summaries.

Each of 90 encoder contexts has one ALL-source readout and nine readout-layer
leave-source-domain fits. The frozen encoders previously saw those source
domains. Only the ALL-source coefficient is reused for target prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time

import numpy as np

from . import common as c
from . import probe


SOURCE_CONTEXT_STATUS = 'COMPLETE_SOURCE_ANCHOR_PROBE_CONTEXT'
SOURCE_SEAL_STATUS = 'ALL900_SOURCE_ANCHOR_PROBES_COMPLETE'
TARGET_STATUS = 'COMPLETE_TARGET_ANCHOR_PROBE'
COEFFICIENT_FIELDS = frozenset(('feature_mean', 'feature_std', 'feature_scale', 'active_columns',
    'coefficient', 'intercept', 'training_rows', 'ridge_lambda', 'constant_column_threshold',
    'input_features', 'active_features', 'training_MSE', 'ridge_penalty', 'objective',
    'fit_identity_sha256'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def array_sha(value):
    array = np.ascontiguousarray(value)
    hasher = hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode())
    hasher.update(array.tobytes())
    return hasher.hexdigest()


def resolved_path(path):
    value = Path(path).resolve()
    if os.name == 'nt' and not str(value).startswith('\\\\?\\'):
        text = str(value)
        value = Path('\\\\?\\UNC\\' + text[2:] if text.startswith('\\\\') else '\\\\?\\' + text)
    return value


def relative(path):
    value, root = resolved_path(path), resolved_path(c.ROOT)
    require(value.is_relative_to(root), 'PROBE_ARTIFACT_OUTSIDE_PROJECT')
    return value.relative_to(root).as_posix()


def artifact_path(name):
    parsed = PurePosixPath(name)
    require(not parsed.is_absolute() and '..' not in parsed.parts and '\\' not in name
            and ':' not in name, 'ROOT_RELATIVE_PROBE_ARTIFACT_REQUIRED')
    path = c.ROOT / Path(*parsed.parts)
    require(resolved_path(path).is_relative_to(resolved_path(c.ROOT)), 'PROBE_ARTIFACT_OUTSIDE_ROOT')
    return path


def verify_artifacts(identities):
    require(isinstance(identities, dict) and bool(identities), 'PROBE_ARTIFACT_SHA_IDENTITIES_REQUIRED')
    for name, expected in identities.items():
        require(c.sha(artifact_path(name)) == expected, 'IMMUTABLE_PROBE_ARTIFACT_SHA_CHANGED')


def save_immutable(path, arrays):
    require(resolved_path(path).is_relative_to(resolved_path(c.PRIVATE)), 'PRIVATE_ANCHOR_ARRAY_PATH_REQUIRED')
    if Path(path).exists():
        old = c.arrays(path)
        require(set(old) == set(arrays), 'IMMUTABLE_ANCHOR_ARCHIVE_SCHEMA_CHANGED')
        for name, value in arrays.items():
            actual, expected = np.asarray(old[name]), np.asarray(value)
            require(actual.shape == expected.shape and actual.dtype == expected.dtype
                    and np.ascontiguousarray(actual).tobytes() == np.ascontiguousarray(expected).tobytes(),
                    'IMMUTABLE_ANCHOR_ARCHIVE_ARRAY_CHANGED_' + name)
    else:
        c.save_npz(path, **arrays)
        saved = c.arrays(path)
        require(set(saved) == set(arrays), 'ANCHOR_ARCHIVE_WRITE_SCHEMA_CHANGED')
        for name, value in arrays.items():
            np.testing.assert_array_equal(saved[name], np.asarray(value))
    return c.sha(path)


def unit_from_name(name):
    matches = [unit for unit in c.encoder_units() if unit['name'] == name]
    require(len(matches) == 1, 'REGISTERED_ANCHOR_ENCODER_CONTEXT_REQUIRED')
    return matches[0]


def source_domains(unit):
    require(unit in c.encoder_units(), 'REGISTERED_ENCODER_CONTEXT_REQUIRED')
    domains = tuple(domain for domain in c.FOLDS if domain != unit['fold'])
    require(len(domains) == 9, 'EXACT_NINE_SOURCE_DOMAINS_REQUIRED')
    return domains


def native_decode(encoded):
    with np.errstate(over='raise', invalid='raise'):
        value = np.asarray(encoded, dtype=np.float32)
        result = (np.float32(0.8) + np.float32(0.2) * value).astype(np.float64)
    require(np.isfinite(result).all(), 'NONFINITE_NATIVE_ANCHOR_DECODE')
    return result


def metrics(prediction, label, support, domains, expected_domains):
    prediction, label = np.asarray(prediction), np.asarray(label)
    support, domains = np.asarray(support), np.asarray(domains)
    require(prediction.shape == label.shape == support.shape == domains.shape
            and support.dtype == np.bool_, 'ANCHOR_METRIC_GEOMETRY_CHANGED')
    require(np.isfinite(prediction).all() and np.isfinite(label[support]).all(),
            'FINITE_SCORED_ANCHOR_ARRAYS_REQUIRED')

    def score(rows):
        valid = support & rows
        mape_mask = valid & (label > 0.01)
        error = prediction[valid] - label[valid]
        return dict(cells=int(rows.sum()), support=int(valid.sum()), MAPE_support=int(mape_mask.sum()),
            MAE=float(np.mean(np.abs(error))) if len(error) else None,
            RMSE=float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
            MAPE=float(np.mean(np.abs(prediction[mape_mask] - label[mape_mask]) /
                               label[mape_mask]) * 100.0) if mape_mask.any() else None,
            bias=float(np.mean(error)) if len(error) else None)

    by_domain = {domain: score(domains == domain) for domain in expected_domains}
    equal = {key: float(np.mean([row[key] for row in by_domain.values() if row[key] is not None]))
             if any(row[key] is not None for row in by_domain.values()) else None
             for key in ('MAE', 'RMSE', 'MAPE', 'bias')}
    equal.update(domains_with_anchor_support=sum(row['support'] > 0 for row in by_domain.values()),
                 expected_domains=len(expected_domains))
    return dict(cell_equal=score(np.ones(len(prediction), dtype=np.bool_)),
                domains=by_domain, domain_equal=equal, primary_metric='native_anchor_MAE')


def load_context(unit, role):
    require(role in ('train', 'val', 'test'), 'REGISTERED_ANCHOR_CACHE_ROLE_REQUIRED')
    if role == 'test':
        c.verify_source_seal()
    path, receipt_path = c.cache_paths(unit['encoder'], unit['fold'], unit['seed'], role)
    receipt = c.read(receipt_path)
    require(receipt['status'] == 'COMPLETE_FROZEN_REPRESENTATION_CACHE'
            and receipt['unit'] == unit and receipt['role'] == role
            and receipt['archive_sha256'] == c.sha(path), 'AUTHENTICATED_ANCHOR_REPRESENTATION_REQUIRED')
    require(receipt['model_frozen_eval'] and receipt['optimizer_updates'] == 0
            and receipt['selected_state_before'] == receipt['selected_state_after'],
            'FROZEN_UNMODIFIED_ENCODER_CACHE_REQUIRED')
    cached = c.arrays(path)
    supervision = c.load_supervision(unit['fold'], role)
    for name in ('ids', 'domains', 'scaler_sha256'):
        np.testing.assert_array_equal(cached[name], supervision[name])
    count = len(supervision['ids'])
    require(cached['summary_by_cutoff'].shape == (count, 4, 128)
            and cached['anchor_by_cutoff'].shape == (count, 4)
            and cached['summary_by_cutoff'].dtype == cached['anchor_by_cutoff'].dtype == np.float32,
            'FP32_ANCHOR_SUMMARY_CACHE_GEOMETRY_REQUIRED')
    np.testing.assert_array_equal(cached['cutoff_values'], np.asarray(c.CUTOFFS))
    require(100 in cached['available_cutoffs'], 'K100_FROZEN_REPRESENTATION_REQUIRED')
    slot = tuple(c.CUTOFFS).index(100)
    summary, anchor = cached['summary_by_cutoff'][:, slot], cached['anchor_by_cutoff'][:, slot]
    require(np.isfinite(summary).all() and np.isfinite(anchor).all(), 'FINITE_K100_SUMMARY_ANCHOR_REQUIRED')
    checkpoint_sha = str(np.asarray(cached['selected_checkpoint_sha256']).item())
    require(checkpoint_sha == receipt['restoration']['selected_checkpoint_sha256'],
            'FROZEN_REPRESENTATION_CHECKPOINT_BINDING_CHANGED')
    selected_state_sha = str(np.asarray(cached['selected_model_state_sha256']).item())
    require(selected_state_sha == receipt['selected_state_before'] ==
            receipt['restoration']['selected_model_state_sha256'], 'FROZEN_SELECTED_STATE_IDENTITY_CHANGED')
    label = np.asarray(supervision['anchor_label_encoded'])
    capacity = np.asarray(supervision['anchor_capacity_state'])
    require(label.shape == capacity.shape == (count,), 'FROZEN_ANCHOR_SUPERVISION_GEOMETRY_REQUIRED')
    support = capacity == 1
    require(np.isfinite(label[support]).all(), 'FINITE_LEGAL_ANCHOR_LABEL_REQUIRED')
    allowed = (unit['fold'],) if role == 'test' else source_domains(unit)
    require(set(supervision['domains'].tolist()) <= set(allowed), 'SOURCE_TARGET_DOMAIN_BOUNDARY_CHANGED')
    supervision_path = c.supervision_path(unit['fold'], role)
    dependencies = {relative(path): c.sha(path), relative(receipt_path): c.sha(receipt_path),
                    relative(supervision_path): c.sha(supervision_path),
                    relative(supervision_path.with_suffix('.json')): c.sha(supervision_path.with_suffix('.json'))}
    return dict(summary=summary, frozen_anchor=anchor, label=label, capacity=capacity,
                support=support, ids=supervision['ids'], domains=supervision['domains'],
                scaler_sha256=supervision['scaler_sha256'], dependencies=dependencies,
                selected_checkpoint_sha256=checkpoint_sha, selected_model_state_sha256=selected_state_sha)


def prediction_arrays(model, pack, indices):
    selected = np.asarray(indices, dtype=np.int64)
    require(selected.ndim == 1 and np.all(selected >= 0) and np.all(selected < len(pack['ids'])),
            'SOURCE_ROLE_INDICES_REQUIRED')
    prediction = probe.predict(model, pack['summary'][selected]) if len(selected) else np.empty(0, dtype=np.float64)
    native = native_decode(prediction)
    label, support = pack['label'][selected], pack['support'][selected]
    label_native = np.full(len(selected), np.nan, dtype=np.float64)
    label_native[support] = native_decode(label[support])
    return dict(prediction_encoded=prediction, prediction_native=native,
        anchor_label_encoded=label, anchor_label_native=label_native,
        anchor_capacity_state=pack['capacity'][selected], anchor_mask=support,
        MAPE_mask=support & (label_native > 0.01), ids=pack['ids'][selected], domains=pack['domains'][selected],
        original_role_indices=selected, original_role_cells=np.asarray(len(pack['ids']), dtype=np.int64),
        frozen_anchor_encoded=pack['frozen_anchor'][selected],
        scaler_sha256=np.asarray(pack['scaler_sha256']))


def check_model(model, summary, label, mask, expected_identity):
    """Authenticate a restored fit and verify FP64 stationarity without refitting."""
    require(set(model) == COEFFICIENT_FIELDS, 'FIXED_RIDGE_COEFFICIENT_SCHEMA_REQUIRED')
    require(str(np.asarray(model['fit_identity_sha256']).item()) == expected_identity,
            'RIDGE_SOURCE_FIT_IDENTITY_CHANGED')
    x, y = np.asarray(summary, dtype=np.float64)[mask], np.asarray(label, dtype=np.float64)[mask]
    require(len(y) > 0 and int(model['training_rows']) == len(y), 'RIDGE_LEGAL_TRAINING_COUNT_CHANGED')
    mean = x.mean(0)
    deviation = np.sqrt(np.mean((x - mean) ** 2, axis=0))
    np.testing.assert_array_equal(model['feature_mean'], mean)
    np.testing.assert_array_equal(model['feature_std'], deviation)
    np.testing.assert_array_equal(model['active_columns'], deviation > probe.CONSTANT_COLUMN_THRESHOLD)
    np.testing.assert_array_equal(model['feature_scale'], np.where(model['active_columns'], deviation, 1.0))
    z = probe.standardized(x, model)
    residual = probe.predict(model, x) - y
    gradient = z.T @ residual / len(y) + probe.RIDGE_LAMBDA * model['coefficient']
    require(np.max(np.abs(gradient), initial=0) <= 1e-9 and abs(float(residual.mean())) <= 1e-9,
            'RIDGE_FIXED_OBJECTIVE_STATIONARITY_FAILED')
    np.testing.assert_allclose(model['training_MSE'], np.mean(residual ** 2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(model['ridge_penalty'],
                               probe.RIDGE_LAMBDA * np.sum(model['coefficient'] ** 2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(model['objective'], model['training_MSE'] + model['ridge_penalty'], rtol=0, atol=1e-12)
    return dict(status='PASS_FP64_FIXED_OBJECTIVE_STATIONARITY',
                maximum_normal_equation_residual=float(np.max(np.abs(gradient), initial=0)),
                intercept_equation_residual=abs(float(residual.mean())), analytic_refits=0)


def source_receipt_path(unit):
    return c.PUBLIC / 'anchor_probe_receipts' / (unit['name'] + '.json')


def source_receipt(unit):
    path = source_receipt_path(unit)
    result = c.read(path)
    require(result['status'] == SOURCE_CONTEXT_STATUS and result['unit'] == unit
            and result['probe_fits_completed'] == 10 and result['target_used_for_selection'] is False
            and result['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
            and result['code_sha256'] == c.sha(__file__) and result['probe_code_sha256'] == c.sha(probe.__file__),
            'COMPLETE_FIXED_SOURCE_ANCHOR_CONTEXT_REQUIRED')
    require([fit['fit_name'] for fit in result['fits']] ==
            ['ALL'] + ['LEAVE_' + domain for domain in source_domains(unit)], 'ALL_TEN_SOURCE_FITS_REQUIRED')
    verify_artifacts(result['dependencies'])
    verify_artifacts(result['artifact_sha256'])
    return result


def source(unit):
    c.verify_lock()
    domains = source_domains(unit)
    directory = c.PRIVATE / 'anchor_probes' / unit['name']
    directory.mkdir(parents=True, exist_ok=True)
    with c.process_lock(directory / 'source.lock'):
        if source_receipt_path(unit).exists():
            return source_receipt(unit)
        began = time.perf_counter()
        train, validation = load_context(unit, 'train'), load_context(unit, 'val')
        dependencies = dict(train['dependencies'], **validation['dependencies'])
        fitted, artifacts, new_fits, recovered_coefficients = [], {}, 0, 0
        lock_sha = c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
        for held_domain in (None, *domains):
            fit_name = 'ALL' if held_domain is None else 'LEAVE_' + held_domain
            train_indices = np.flatnonzero(np.ones(len(train['ids']), dtype=np.bool_) if held_domain is None
                                           else train['domains'] != held_domain)
            val_indices = np.flatnonzero(np.ones(len(validation['ids']), dtype=np.bool_) if held_domain is None
                                         else validation['domains'] == held_domain)
            target_domains = domains if held_domain is None else (held_domain,)
            x, y, mask = (train[field][train_indices] for field in ('summary', 'label', 'support'))
            require(mask.any(), 'SOURCE_PROBE_HAS_NO_LEGAL_TRAINING_ANCHOR')
            identity = dict(unit=unit, fit_name=fit_name, held_source_domain=held_domain,
                lock_sha256=lock_sha, dependencies=dependencies, code_sha256=c.sha(__file__),
                probe_code_sha256=c.sha(probe.__file__), training_indices_sha256=array_sha(train_indices),
                validation_indices_sha256=array_sha(val_indices),
                legal_training_support_sha256=array_sha(mask),
                ridge_lambda=probe.RIDGE_LAMBDA, constant_column_threshold=probe.CONSTANT_COLUMN_THRESHOLD)
            identity_sha = digest(identity)
            root = directory / 'source' / fit_name
            model_path, fit_path = root / 'coefficients.npz', root / 'fit_receipt.json'
            if model_path.exists():
                model = c.arrays(model_path)
                recovered_coefficients += int(not fit_path.exists())
            else:
                model = probe.fit(x, y, mask)
                model['fit_identity_sha256'] = np.asarray(identity_sha)
                save_immutable(model_path, model)
                new_fits += 1
            stationarity = check_model(model, x, y, mask, identity_sha)
            output_train = prediction_arrays(model, train, train_indices)
            output_val = prediction_arrays(model, validation, val_indices)
            train_path, val_path = root / 'train.npz', root / 'val.npz'
            for path, arrays in ((train_path, output_train), (val_path, output_val)):
                save_immutable(path, arrays)
            fit_artifacts = {relative(path): c.sha(path) for path in (model_path, train_path, val_path)}
            fit_summary = dict(status='COMPLETE_FIXED_SOURCE_ANCHOR_FIT', fit_name=fit_name,
                held_source_domain=held_domain, fit_identity_sha256=identity_sha,
                coefficient_path=relative(model_path), coefficient_sha256=c.sha(model_path),
                training_rows=int(model['training_rows']), active_features=int(model['active_features']),
                training_metrics=metrics(output_train['prediction_native'], output_train['anchor_label_native'],
                    output_train['anchor_mask'], output_train['domains'],
                    tuple(domain for domain in domains if domain != held_domain)),
                validation_metrics=metrics(output_val['prediction_native'], output_val['anchor_label_native'],
                    output_val['anchor_mask'], output_val['domains'], target_domains),
                stationarity=stationarity, artifact_sha256=fit_artifacts,
                target_used_for_selection=False, hyperparameter_search=False, optimizer_updates=0)
            if fit_path.exists():
                require(c.read(fit_path) == fit_summary, 'IMMUTABLE_SOURCE_PROBE_FIT_RECEIPT_CHANGED')
            else:
                c.write(fit_path, fit_summary)
            artifacts.update(fit_artifacts)
            artifacts[relative(fit_path)] = c.sha(fit_path)
            fitted.append(fit_summary)
        verify_artifacts(dependencies)
        result = dict(status=SOURCE_CONTEXT_STATUS, unit=unit, probe_fits_completed=len(fitted),
            fits=fitted, dependencies=dependencies, artifact_sha256=artifacts,
            lock_sha256=lock_sha, code_sha256=c.sha(__file__), probe_code_sha256=c.sha(probe.__file__),
            ridge_lambda=probe.RIDGE_LAMBDA, normalization='legal_anchor_rows_of_each_probe_train_subset_only',
            source_simulation='readout_only_leave_source_domain;frozen_encoder_has_seen_all_nine_source_domains',
            target_used_for_selection=False, source_validation_used_for_hyperparameter_selection=False,
            analytic_fits_performed_this_invocation=new_fits,
            resumed_unreceipted_coefficients=recovered_coefficients,
            native_conversion='FP32(0.8+0.2*encoded)_then_FP64', primary_metric='native_anchor_MAE',
            neural_forward_calls=0, new_optimizer_updates=0, target_arrays_decoded=0,
            wall_seconds=time.perf_counter() - began)
        c.write(source_receipt_path(unit), result)
        return result


def seal():
    c.verify_lock()
    with c.process_lock(c.PRIVATE / 'anchor_probes' / 'source_seal.lock'):
        contexts = c.encoder_units()
        require(len(contexts) == 90, 'EXACT_NINETY_SOURCE_ENCODER_CONTEXTS_REQUIRED')
        artifacts, context_receipts, count = {}, {}, 0
        for unit in contexts:
            result = source_receipt(unit)
            count += result['probe_fits_completed']
            artifacts.update(result['artifact_sha256'])
            path = source_receipt_path(unit)
            artifacts[relative(path)] = c.sha(path)
            context_receipts[unit['name']] = c.sha(path)
        require(count == 900, 'EXACT_NINE_HUNDRED_ANALYTIC_SOURCE_FITS_REQUIRED')
        result = dict(status=SOURCE_SEAL_STATUS, contexts=len(contexts), probe_fits_completed=count,
            artifact_sha256=artifacts, context_receipt_sha256=context_receipts,
            lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), code_sha256=c.sha(__file__),
            probe_code_sha256=c.sha(probe.__file__), target_used_for_selection=False,
            source_validation_used_for_hyperparameter_selection=False,
            ridge_lambda=probe.RIDGE_LAMBDA, new_optimizer_updates=0, target_scored=False,
            source_domain_simulation_is_readout_only=True, frozen_encoder_source_exposure_retained=True)
        path = c.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json'
        if path.exists():
            require(c.read(path) == result, 'SEALED_ALL900_SOURCE_PROBES_CHANGED')
        else:
            c.write(path, result)
        return result


def target(unit):
    # This gate precedes even loading a target representation or its labels.
    source_seal = c.verify_source_seal()
    require(unit in c.encoder_units(), 'REGISTERED_TARGET_ENCODER_CONTEXT_REQUIRED')
    all_source_path = c.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json'
    all_source = c.read(all_source_path)
    require(all_source['status'] == SOURCE_SEAL_STATUS and all_source['contexts'] == 90
            and all_source['probe_fits_completed'] == 900
            and all_source['target_used_for_selection'] is False
            and source_seal['a_source_probes_sha256'] == c.sha(all_source_path),
            'SEALED_ALL900_SOURCE_ANCHOR_FITS_REQUIRED')
    source_context = source_receipt(unit)
    context_path = source_receipt_path(unit)
    require(all_source['context_receipt_sha256'][unit['name']] == c.sha(context_path),
            'SOURCE_ANCHOR_CONTEXT_NOT_IN_GLOBAL_SEAL')
    selected = source_context['fits'][0]
    require(selected['fit_name'] == 'ALL', 'TARGET_USES_FIXED_ALL_SOURCE_READOUT')
    model_path = artifact_path(selected['coefficient_path'])
    require(c.sha(model_path) == selected['coefficient_sha256'] ==
            all_source['artifact_sha256'][relative(model_path)], 'SEALED_ALL_SOURCE_COEFFICIENT_CHANGED')
    directory = c.PRIVATE / 'anchor_probes' / unit['name']
    receipt_path = c.PUBLIC / 'anchor_probe_target_receipts' / (unit['name'] + '.json')
    with c.process_lock(directory / 'target.lock'):
        model = c.arrays(model_path)
        target_pack = load_context(unit, 'test')
        dependencies = target_pack['dependencies']
        destination = directory / 'target.npz'
        if receipt_path.exists():
            receipt = c.read(receipt_path)
            require(receipt['status'] == TARGET_STATUS and receipt['unit'] == unit
                    and receipt['source_selection_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
                    and receipt['source_context_receipt_sha256'] == c.sha(context_path)
                    and receipt['coefficient_sha256'] == c.sha(model_path)
                    and receipt['dependencies'] == dependencies and receipt['analytic_fits_performed'] == 0
                    and receipt['target_used_for_selection'] is False
                    and receipt['source_readout_reselected'] is False
                    and receipt['code_sha256'] == c.sha(__file__)
                    and receipt['probe_code_sha256'] == c.sha(probe.__file__),
                    'EXISTING_TARGET_ANCHOR_RECEIPT_BINDING_CHANGED')
            verify_artifacts(receipt['artifact_sha256'])
            return receipt
        output = prediction_arrays(model, target_pack, np.arange(len(target_pack['ids']), dtype=np.int64))
        save_immutable(destination, output)
        score = metrics(output['prediction_native'], output['anchor_label_native'],
                        output['anchor_mask'], output['domains'], (unit['fold'],))
        verify_artifacts(dependencies)
        receipt = dict(status=TARGET_STATUS, unit=unit, source_fit_name='ALL',
            source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
            a_source_probes_sha256=c.sha(all_source_path),
            source_context_receipt_sha256=c.sha(context_path), coefficient_sha256=c.sha(model_path),
            coefficient_fit_identity_sha256=selected['fit_identity_sha256'], dependencies=dependencies,
            artifact_sha256={relative(destination): c.sha(destination)}, target_metrics=score,
            target_used_for_selection=False, source_readout_reselected=False, analytic_fits_performed=0,
            new_optimizer_updates=0, neural_forward_calls=0,
            native_conversion='FP32(0.8+0.2*encoded)_then_FP64', primary_metric='native_anchor_MAE',
            code_sha256=c.sha(__file__), probe_code_sha256=c.sha(probe.__file__))
        c.write(receipt_path, receipt)
        return receipt


def target_seal():
    c.verify_source_seal()
    contexts = c.encoder_units()
    artifacts = {}
    for unit in contexts:
        result = target(unit)
        artifacts.update(result['artifact_sha256'])
        path = c.PUBLIC / 'anchor_probe_target_receipts' / (unit['name'] + '.json')
        artifacts[relative(path)] = c.sha(path)
    result = dict(status='ALL90_TARGET_ANCHOR_PROBES_COMPLETE', contexts=len(contexts),
        artifact_sha256=artifacts, analytic_fits_performed=0, target_used_for_selection=False,
        new_optimizer_updates=0, source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'))
    require(len(contexts) == 90, 'EXACT_NINETY_TARGET_ANCHOR_CONTEXTS_REQUIRED')
    path = c.PUBLIC / 'A_TARGET_PROBES_COMPLETE.json'
    if path.exists():
        require(c.read(path) == result, 'EXISTING_TARGET_ANCHOR_SEAL_CHANGED')
    else:
        c.write(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('source', 'source-all', 'seal', 'target', 'target-all'))
    parser.add_argument('--name')
    args = parser.parse_args()
    if args.phase in ('source', 'target'):
        require(bool(args.name), 'REGISTERED_CONTEXT_NAME_REQUIRED')
        result = source(unit_from_name(args.name)) if args.phase == 'source' else target(unit_from_name(args.name))
    else:
        require(args.name is None, 'ALL_CONTEXT_PHASE_DOES_NOT_ACCEPT_ONE_NAME')
        if args.phase == 'source-all':
            for unit in c.encoder_units():
                source(unit)
            result = seal()
        elif args.phase == 'target-all':
            result = target_seal()
        else:
            result = seal()
    print(json.dumps({key: value for key, value in result.items() if key in
        ('status', 'contexts', 'probe_fits_completed', 'unit', 'analytic_fits_performed', 'new_optimizer_updates')},
        ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
