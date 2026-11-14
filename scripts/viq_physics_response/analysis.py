"""Dynamic staged array replay and evidence-bounded response-model comparisons."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from scripts.srsr_physics_v1 import analysis as legacy
from scripts.srsr_physics_v1.independent_replay import replay_archive
from . import data, protocol


METRICS = ('MAE', 'RMSE', 'MAPE')
FINAL_ROLES = ('PHYSICAL_FEATURE_CONTROL', 'RESPONSIBILITY_ROUTE', 'ENCODER_DECODER_PIPELINE')
F0_HISTORY_MANIFEST_SHA = 'f9e5d41fd12e564ef8f4ed055e4cefa7f685088c4aa508944c0977d43cc66327'
F0_HISTORY_ARCHIVE_SHA = '7c89393d8dbbd1392ad61fbb33ce7cd368f9ec2ebd349775766911638a83d777'
EFFECTS = {
    'DELTA': {bits: (1. if bits[0]=='0' else -1.)/4 for bits in protocol.ROUTE_ORDER},
    'B': {bits: (1. if bits[1]=='0' else -1.)/4 for bits in protocol.ROUTE_ORDER},
    'C': {bits: (1. if bits[2]=='0' else -1.)/4 for bits in protocol.ROUTE_ORDER},
    'DELTA_B': {bits: (.5 if bits[0]!=bits[1] else -.5) for bits in protocol.ROUTE_ORDER},
    'DELTA_C': {bits: (.5 if bits[0]!=bits[2] else -.5) for bits in protocol.ROUTE_ORDER},
    'B_C': {bits: (.5 if bits[1]!=bits[2] else -.5) for bits in protocol.ROUTE_ORDER},
    'DELTA_B_C': {bits: (1. if sum(map(int,bits))%2==0 else -1.) for bits in protocol.ROUTE_ORDER},
}


def _append(path, receipt, descriptor, cache, replays):
    key = str(Path(path).resolve())
    if key not in cache:
        result = replay_archive(path, receipt, return_details=True)
        if result['status'] != 'PASS' or result['mismatch_count']:
            raise ValueError('INDEPENDENT_ARRAY_REFERENCE_REPLAY_FAILED')
        cache[key] = result
        replays.append(dict(**descriptor, archive_sha256=result['archive_sha256'],
                            status=result['status'], cells=result['cells'],
                            mismatch_count=result['mismatch_count']))
    return cache[key]


def _public_unit(unit):
    names = ('name','phase','stage','context','fold','arm','seed','candidate_id','config','config_sha256')
    return {key:unit[key] for key in names if key in unit}


def _entry_binding(entry):
    return data.read(entry['binding_path'])


def _manifest(spec, choices):
    if spec.get('confirmation_manifest'):
        return spec['confirmation_manifest']
    if spec.get('stage')=='CONFIRMATION' and spec.get('stage_manifest'):
        return spec['stage_manifest']
    return protocol.make_confirmation_manifest(choices,spec['folds'])


def _role_map(manifest):
    roles = {row['id']:row['id'] for row in manifest['candidates']}
    for row in manifest.get('aliases', []):
        roles[row['role']] = row['canonical_role']
    if set(roles) != set(FINAL_ROLES):
        raise ValueError('ALL_THREE_CONFIRMATION_ROLES_OR_CERTIFIED_ALIASES_REQUIRED')
    return roles


def _cost(entry, receipt, attempt_cache):
    binding = _entry_binding(entry)
    log = Path(binding['public_root'])/'PROCESS_ATTEMPTS.jsonl'
    key = str(log.resolve())
    if key not in attempt_cache:
        attempt_cache[key] = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines() if line] if log.exists() else None
    attempts = attempt_cache[key]
    matching = None if attempts is None else [row for row in attempts if row['mode']=='fit' and row['unit']['name']==entry['unit']['name']]
    attempt_coverage = bool(matching)
    unit = entry['unit']
    build = receipt['build']
    return dict(unit=unit['name'],stage=unit['stage'],phase=unit['phase'],fold=unit['fold'],
        candidate_id=unit['candidate_id'],arm=unit['arm'],seed=unit['seed'],
        successful_updates=int(receipt['successful_updates']),selected_update=int(receipt['selected_update']),
        logical_sample_presentations=int(receipt['sample_presentations']),
        logical_auxiliary_input_presentations=int(receipt['auxiliary_input_presentations']),
        parameters=int(build['parameters']),
        successful_last_invocation_wall_seconds=float(receipt['wall_seconds_this_invocation']),
        cumulative_fit_process_wall_seconds=sum(float(row['wall_seconds']) for row in matching) if attempt_coverage else None,
        fit_process_attempts=len(matching) if attempt_coverage else None,
        failed_fit_process_attempts=sum(row['returncode']!=0 for row in matching) if attempt_coverage else None,
        process_attempt_log_available=attempt_coverage,
        logical_training_forward_backward_seconds=receipt.get('training_seconds'),
        logical_source_validation_seconds=receipt.get('validation_seconds'),
        peak_gpu_allocated_bytes=receipt.get('peak_gpu_allocated_bytes'),
        recovered_logical_updates=receipt.get('recovered_logical_updates',0),
        cost_scope='one_unique_fit;logical_successful_samples;all_recorded_fit_process_attempts;excludes_evaluation_processes')


def _rows_for(result, unit, split, arm, stage=None):
    phase = 'confirmation' if split=='test' else 'development' if split=='inner' else unit['phase']
    stage = stage or unit['stage']
    context = unit['context'] if split=='val' else ''
    return [dict(row,phase=phase,stage=stage,split=split,arm=arm,seed=str(unit['seed']),
                 source_context=context,origin_context=unit['context'],origin_unit=unit['name'])
            for row in result['private_cell_metrics']]


def _summaries(rows, spec):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['phase'],row['stage'],row['split'],row['source_context'],row['arm'])].append(row)
    risks, means, original = [], {}, {}
    for key,members in sorted(grouped.items()):
        phase,stage,split,context,arm = key
        seeds = spec['seeds'] if phase=='confirmation' else [spec.get('development_seed',2024)]
        aggregate, averaged = legacy.summarize(members,phase,split,arm,seeds)
        domains = sorted({row['domain'] for row in members})
        for row in aggregate:
            row.update(stage=stage,source_context=context,status='SUPPORTED',
                       domains_contributing=len({v['domain'] for v in averaged if v['window']==row['window']}))
        # Keep windows having no legal support as missing, with exact zero counts.
        existing = {(row['domain'],row['seed'],row['window'],row['metric']) for row in aggregate}
        for window in spec['scoring']['windows']:
            for domain in domains:
                for seed in [*map(str,seeds),'seed_mean']:
                    for metric in METRICS:
                        if (domain,seed,window,metric) not in existing:
                            aggregate.append(dict(phase=phase,stage=stage,split=split,source_context=context,arm=arm,
                                domain=domain,seed=seed,window=window,metric=metric,value=None,n_cells=0,n_points=0,
                                status='NO_SUPPORTED_BATTERIES',aggregation='undefined_no_supported_batteries',domains_contributing=0))
            supported = [row for row in averaged if row['window']==window]
            for metric in METRICS:
                aggregate.append(dict(phase=phase,stage=stage,split=split,source_context=context,arm=arm,
                    domain='ALL_BATTERY_EQUAL',seed='seed_mean',window=window,metric=metric,
                    value=float(np.mean([row[metric] for row in supported])) if supported else None,
                    n_cells=len(supported),n_points=sum(row['points'] for row in supported),
                    status='SUPPORTED' if supported else 'NO_SUPPORTED_BATTERIES',
                    domains_contributing=len({row['domain'] for row in supported}),
                    aggregation='battery_equal_after_within_battery_seed_risk_mean'))
                for seed in [*map(str,seeds),'seed_mean']:
                    if not any(row['domain']=='DOMAIN_MACRO' and row['window']==window and row['metric']==metric and row['seed']==seed for row in aggregate):
                        aggregate.append(dict(phase=phase,stage=stage,split=split,source_context=context,arm=arm,
                            domain='DOMAIN_MACRO',seed=seed,window=window,metric=metric,value=None,n_cells=0,n_points=0,
                            status='NO_SUPPORTED_BATTERIES',aggregation='undefined_no_supported_domains',domains_contributing=0))
        risks.extend(aggregate)
        means[key],original[key] = averaged,members
    return risks,means,original


def _comparison(means, original, key_a, key_b, role, windows):
    phase,stage,split,context,control = key_a
    candidate = key_b[-1]
    aggregate,pairs = legacy.paired(means[key_a],means[key_b],phase,split,control,candidate,
                                   bootstrap=10000,primary_comparison=False)
    seeds = legacy.compare_seeds(original[key_a],original[key_b],phase,split,control,candidate)
    for row in aggregate:
        is_primary = role=='PRIMARY' and row['domain']=='DOMAIN_MACRO' and row['window']=='full' and row['metric']=='MAPE'
        row.update(stage=stage,source_context=context,role='PRIMARY' if is_primary else 'DESCRIPTIVE',
                   comparison_family=role,risk_difference=-row['gain'],
                   difference_ci_low=-row['ci_high'],difference_ci_high=-row['ci_low'],
                   signed_definition='R(candidate)-R(control)',beneficial_difference_direction='negative',
                   legacy_gain_definition='R(control)-R(candidate)',CI_is_execution_gate=False,status='SUPPORTED')
    domains=sorted({row['domain'] for row in means[key_a]})
    for window in windows:
        for domain in [*domains,'DOMAIN_MACRO']:
            for metric in METRICS:
                if not any(row['window']==window and row['domain']==domain and row['metric']==metric for row in aggregate):
                    aggregate.append(dict(phase=phase,stage=stage,split=split,source_context=context,
                        control=control,candidate=candidate,domain=domain,seed='seed_mean',window=window,metric=metric,
                        role='DESCRIPTIVE',comparison_family=role,gain=None,ci_low=None,ci_high=None,
                        risk_difference=None,difference_ci_low=None,difference_ci_high=None,n_pairs=0,
                        status='NO_SUPPORTED_BATTERIES',signed_definition='R(candidate)-R(control)',
                        beneficial_difference_direction='negative',legacy_gain_definition='R(control)-R(candidate)',CI_is_execution_gate=False))
    for row in seeds:
        row.update(stage=stage,source_context=context,risk_difference=-row['gain'],
                   signed_definition='R(candidate)-R(control)',role='DESCRIPTIVE')
    for row in pairs:
        row.update(phase=phase,stage=stage,split=split,source_context=context,risk_difference=-row['gain'])
    return aggregate,seeds,pairs


def _factorial(means,spec):
    keys = [('development','ROUTING','inner','', 'DBC_'+bits) for bits in protocol.ROUTE_ORDER]
    if not all(key in means for key in keys):
        raise ValueError('COMPLETE_EIGHT_ROUTING_INNER_CONFIGURATIONS_REQUIRED')
    indexed = {bits:legacy._cell_index(means[key]) for bits,key in zip(protocol.ROUTE_ORDER,keys)}
    support = set(indexed['000'])
    if any(set(value)!=support for value in indexed.values()):
        raise ValueError('FACTORIAL_INNER_SCORING_SUPPORT_DIFFERS')
    for cell_key in support:
        if len({value[cell_key]['points'] for value in indexed.values()})!=1:
            raise ValueError('FACTORIAL_INNER_POINT_SUPPORT_DIFFERS')
    domains = [row['inner'] for row in spec['source_inner_contexts']]
    output = []
    for window in spec['scoring']['windows']:
        for metric in METRICS:
            for effect,coefficients in EFFECTS.items():
                rng = np.random.default_rng(20261114)
                domain_draws,domain_means,total = [],[],0
                for domain in domains:
                    cell_keys=sorted(key for key in support if key[0]==domain and key[2]==window)
                    values=np.asarray([sum(coefficients[bits]*indexed[bits][key][metric] for bits in protocol.ROUTE_ORDER)
                                       for key in cell_keys],dtype=np.float64)
                    row=dict(stage='ROUTING',phase='development',split='inner',seed=str(spec.get('development_seed',2024)),
                        domain=domain,window=window,metric=metric,effect=effect,n_pairs=len(values),
                        role='PREREGISTERED_EXPLORATORY_MECHANISM',beneficial_gain_direction='positive',
                        linear_coefficients=json.dumps(coefficients,sort_keys=True),CI_is_execution_gate=False)
                    if len(values):
                        draws=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
                        low,high=np.quantile(draws,(.025,.975))
                        row.update(status='SUPPORTED',effect_gain=float(values.mean()),ci_low=float(low),ci_high=float(high))
                        domain_draws.append(draws);domain_means.append(float(values.mean()));total+=len(values)
                    else:
                        row.update(status='NO_SUPPORTED_BATTERIES',effect_gain=None,ci_low=None,ci_high=None)
                    output.append(row)
                draws=np.stack(domain_draws).mean(axis=0) if domain_draws else None
                low,high=np.quantile(draws,(.025,.975)) if draws is not None else (None,None)
                output.append(dict(stage='ROUTING',phase='development',split='inner',seed=str(spec.get('development_seed',2024)),
                    domain='DOMAIN_MACRO',window=window,metric=metric,effect=effect,n_pairs=total,
                    domains_contributing=len(domain_means),status='SUPPORTED' if domain_means else 'NO_SUPPORTED_BATTERIES',
                    effect_gain=float(np.mean(domain_means)) if domain_means else None,
                    ci_low=float(low) if low is not None else None,ci_high=float(high) if high is not None else None,
                    role='PREREGISTERED_EXPLORATORY_MECHANISM',beneficial_gain_direction='positive',
                    linear_coefficients=json.dumps(coefficients,sort_keys=True),CI_is_execution_gate=False))
    return output


def historical_f0_reference(binding, spec, feature_builds):
    """Export the certified previous V2 fused model as a historical reference.

    Only metadata and existing aggregate receipts are read. The previous four
    selected source and inner archives retain their original replay certificates.
    This reference never enters the F1--F4 selection or the new training counters.
    """
    if not binding.get('previous_v2_binding'):
        raise ValueError('HISTORICAL_F0_PREVIOUS_V2_BINDING_REQUIRED')
    previous = data.read(binding['previous_v2_binding'])
    old_public = Path(previous['public_root'])
    previous_root = Path(previous['runtime_root']).resolve().parent
    manifest_path = Path(previous['private_root'])/'COMPLETED_ARTIFACT_MANIFEST.json'
    archive_receipt_path = Path(previous['private_root'])/'COMPLETED_ARCHIVE_RECEIPT.json'
    if data.sha(manifest_path) != F0_HISTORY_MANIFEST_SHA:
        raise ValueError('HISTORICAL_F0_FROZEN_ARTIFACT_MANIFEST_SHA_DIFFERS')
    artifact_manifest = data.read(manifest_path)
    archive_receipt = data.read(archive_receipt_path)
    artifacts = {row['relative_path']: row for row in artifact_manifest['files']}
    if (artifact_manifest.get('status') != 'FROZEN_COMPLETED_ARTIFACT_MANIFEST'
            or len(artifacts) != len(artifact_manifest['files'])
            or artifact_manifest.get('payload_files') != len(artifacts)
            or archive_receipt.get('status') != 'COMPLETE_VERIFIED_PRIVATE_ARCHIVE'
            or archive_receipt.get('manifest_sha256') != F0_HISTORY_MANIFEST_SHA
            or archive_receipt.get('archive_sha256') != F0_HISTORY_ARCHIVE_SHA
            or archive_receipt.get('payload_files') != len(artifacts)):
        raise ValueError('HISTORICAL_F0_COMPLETED_ARCHIVE_IDENTITY_DIFFERS')

    def certify_archived_metadata(path):
        relative = Path(path).resolve().relative_to(previous_root).as_posix()
        registered = artifacts.get(relative)
        if (registered is None or registered['bytes'] != Path(path).stat().st_size
                or registered['sha256'] != data.sha(path)):
            raise ValueError('HISTORICAL_F0_ARCHIVED_METADATA_BYTES_DIFFER_' + relative)

    lock_path = Path(previous['execution_lock'])
    certify_archived_metadata(lock_path)
    lock = data.read(lock_path)
    lock_sha = data.sha(lock_path)
    if artifact_manifest.get('execution_lock_sha256') != lock_sha:
        raise ValueError('HISTORICAL_F0_ARCHIVE_EXECUTION_LOCK_DIFFERS')
    old_spec_path = Path(previous['runtime_root'])/'SPEC.json'
    certify_archived_metadata(old_spec_path)
    if data.sha(old_spec_path) != lock['spec_sha256']:
        raise ValueError('HISTORICAL_F0_OLD_SPEC_IDENTITY_DIFFERS')
    old_spec = data.read(old_spec_path)
    if old_spec['source_inner_contexts'] != spec['source_inner_contexts']:
        raise ValueError('HISTORICAL_F0_SOURCE_INNER_CONTEXTS_DIFFER')
    for field in ('query_count', 'dense_size', 'windows'):
        if old_spec['scoring'][field] != spec['scoring'][field]:
            raise ValueError('HISTORICAL_F0_NUMERIC_SCORING_CONTRACT_DIFFERS')
    # Descriptive scoring strings and bootstrap metadata need not be identical.
    # The unchanged bottom-level metric implementation authenticates the actual
    # encoded/native conversion, interpolation and legal-mask accumulation.
    metric_files = ('scripts/srsr_physics_v1/independent_replay.py',
                    'scripts/srsr_physics_v1/data.py')
    repository = Path(__file__).resolve().parents[2]
    metric_hashes = {}
    for relative in metric_files:
        actual = data.sha(repository/relative)
        if lock['code_sha256'].get(relative) != actual:
            raise ValueError('HISTORICAL_F0_METRIC_IMPLEMENTATION_DIFFERS')
        metric_hashes[relative] = actual
    replay_path = old_public/'INDEPENDENT_ARRAY_REPLAY.json'
    forward_path = old_public/'SELECTED_FORWARD_REPLAY.json'
    certify_archived_metadata(replay_path)
    certify_archived_metadata(forward_path)
    replay, forward = data.read(replay_path), data.read(forward_path)
    if (replay.get('status') != 'PASS' or replay.get('arrays') != 202
            or len(replay.get('rows', [])) != 202
            or any(row.get('status') != 'PASS' or row.get('mismatch_count') != 0
                   for row in replay['rows'])):
        raise ValueError('HISTORICAL_F0_PREVIOUS_202_ARRAY_CERTIFICATE_FAILED')
    if (forward.get('status') != 'DONE_WITH_EVIDENCE'
            or forward.get('accepted_units') != 84
            or forward.get('bitwise_array_equal_units') != 84
            or forward.get('failed_units') != 0
            or len(forward.get('records', [])) != 84
            or forward.get('source_only') is not True
            or forward.get('before_target_evaluation') is not True
            or forward.get('target_array_reads') != 0
            or forward.get('lock_sha256') != lock_sha):
        raise ValueError('HISTORICAL_F0_PREVIOUS_84_SOURCE_CERTIFICATE_FAILED')
    previous_parent = data.read(previous['parent_binding'])
    current_parent = data.parent_binding(binding)
    current_lock = data.read(binding['execution_lock'])
    previous_units = {unit['name']: unit for unit in old_spec['development_units']}
    forward_records = {row['unit']['name']: row for row in forward['records']}
    if len(forward_records) != 84:
        raise ValueError('HISTORICAL_F0_DUPLICATE_SOURCE_FORWARD_UNIT')
    rows, certificates, inner_rows = [], [], []
    for context in spec['source_inner_contexts']:
        name = f"DEV__{context['outer']}__V1__2024"
        fit_path = old_public/'fits'/(name+'.json')
        inner_path = old_public/'evaluations'/(name+'__inner.json')
        certify_archived_metadata(fit_path)
        certify_archived_metadata(inner_path)
        fit, inner = data.read(fit_path), data.read(inner_path)
        unit = fit['unit']
        expected = dict(name=name, phase='development', context=context['name'],
                        fold=context['outer'], arm='V1', seed=2024)
        if unit != expected or previous_units.get(name) != unit:
            raise ValueError('HISTORICAL_F0_REGISTERED_MODEL_IDENTITY_DIFFERS')
        if (fit.get('status') != 'DONE_WITH_EVIDENCE'
                or fit.get('target_used_for_selection') is not False
                or fit.get('lock_sha256') != lock_sha
                or fit['build'].get('feature_mode') != 'PHYSICS_V2_FUSED'
                or fit['build'].get('parameters') != 127089):
            raise ValueError('HISTORICAL_F0_SELECTED_FUSED_FIT_NOT_CERTIFIED')
        if (inner.get('status') != 'DONE_WITH_EVIDENCE'
                or inner.get('unit') != unit or inner.get('role') != 'inner'
                or inner.get('target_used_for_selection') is not False
                or inner.get('lock_sha256') != lock_sha
                or inner.get('selected_checkpoint_sha256') != fit['selected_checkpoint_sha256']):
            raise ValueError('HISTORICAL_F0_INNER_SELECTED_IDENTITY_DIFFERS')
        record = forward_records.get(name, {})
        if (record.get('status') != 'DONE_WITH_EVIDENCE'
                or record.get('bitwise_array_equal') is not True
                or record.get('registered_tolerance_passed') is not True
                or record.get('source_fit_receipt_sha256') != data.sha(fit_path)
                or record.get('selected_checkpoint_sha256') != fit['selected_checkpoint_sha256']
                or record.get('selected_source_archive_sha256') != fit['validation_archive_sha256']):
            raise ValueError('HISTORICAL_F0_SELECTED_SOURCE_REPLAY_IDENTITY_DIFFERS')
        old_manifest_path = Path(previous['private_root'])/'data'/context['name']/'MANIFEST.json'
        new_manifest_path = Path(binding['private_root'])/'data'/context['name']/'MANIFEST.json'
        certify_archived_metadata(old_manifest_path)
        old_manifest, new_manifest = data.read(old_manifest_path), data.read(new_manifest_path)
        old_manifest_sha = data.sha(old_manifest_path)
        if (lock['data_manifest_sha256'][context['name']] != old_manifest_sha
                or record.get('source_manifest_sha256') != old_manifest_sha):
            raise ValueError('HISTORICAL_F0_OLD_FEATURE_MANIFEST_IDENTITY_DIFFERS')
        if current_lock['data_manifest_sha256'][context['name']] != data.sha(new_manifest_path):
            raise ValueError('HISTORICAL_F0_CURRENT_FEATURE_MANIFEST_IDENTITY_DIFFERS')
        old_parent_manifest = Path(previous_parent['private_root'])/'data'/context['name']/'MANIFEST.json'
        new_parent_manifest = Path(current_parent['private_root'])/'data'/context['name']/'MANIFEST.json'
        parent_sha = data.sha(old_parent_manifest)
        if (data.sha(new_parent_manifest) != parent_sha
                or old_manifest['parent_data_manifest_sha256'] != parent_sha
                or new_manifest['parent_data_manifest_sha256'] != parent_sha
                or old_manifest['source_train_ID_order_sha256'] != new_manifest['source_train_ID_order_sha256']):
            raise ValueError('HISTORICAL_F0_PARENT_INPUT_LABEL_SCALER_SPLIT_SUPPORT_DIFFERS')
        if (old_manifest['source_train_cells'] != new_manifest['source_train_cells']
                or old_manifest['source_validation_cells'] != new_manifest['source_validation_cells']):
            raise ValueError('HISTORICAL_F0_SOURCE_ROLE_SUPPORT_DIFFERS')
        source_aggregate = fit['selected_source_validation']
        if not set(source_aggregate['full']['sources']) <= set(spec['folds'])-{context['outer'], context['inner']}:
            raise ValueError('HISTORICAL_F0_SOURCE_CONTAINS_EXCLUDED_DOMAIN')
        if set(inner['aggregate']['full']['sources']) != {context['inner']}:
            raise ValueError('HISTORICAL_F0_INNER_DOMAIN_DIFFERS')
        for split, aggregate, archive_sha in (
                ('val', source_aggregate, fit['validation_archive_sha256']),
                ('inner', inner['aggregate'], inner['prediction_archive_sha256'])):
            certified = [row for row in replay['rows'] if row.get('archive_sha256') == archive_sha
                         and row.get('split') == split and row.get('arm') == 'V1'
                         and row.get('seed') == 2024 and row.get('cells') == aggregate['full']['cells']]
            if len(certified) != 1:
                raise ValueError('HISTORICAL_F0_SOURCE_OR_INNER_ARRAY_CERTIFICATE_MISSING')
            for window in spec['scoring']['windows']:
                window_result = aggregate[window]
                source_context = context['name'] if split == 'val' else ''
                shared = dict(phase='development', stage='FEATURES', split=split,
                    source_context=source_context, origin_context=context['name'],
                    arm='F0', seed='2024', window=window, origin_unit=name,
                    role='HISTORICAL_REFERENCE_NOT_ELIGIBLE_FOR_SELECTION',
                    feature_values_and_availability_dimensions=48, parameters=127089,
                    eligible_for_stage_selection=False, contributes_new_fit_or_replay=False)
                domains = [context['inner']] if split == 'inner' else list(source_aggregate['full']['sources'])
                for domain in domains:
                    result = window_result['sources'].get(domain, {})
                    supported = bool(result.get('cells', 0))
                    for metric in METRICS:
                        row = dict(shared, domain=domain, metric=metric,
                            value=result.get(metric) if supported else None,
                            n_cells=int(result.get('cells', 0)), n_points=int(result.get('points', 0)),
                            status='SUPPORTED' if supported else 'NO_SUPPORTED_BATTERIES',
                            aggregation='battery_equal_within_single_seed_and_domain')
                        rows.append(row)
                        if split == 'inner':
                            inner_rows.append(row)
                if split == 'val':
                    for metric in METRICS:
                        rows.append(dict(shared, domain='DOMAIN_MACRO', metric=metric,
                            value=window_result[metric], n_cells=int(window_result['cells']),
                            n_points=int(window_result['points']), domains_contributing=len(window_result['sources']),
                            status='SUPPORTED' if window_result['cells'] else 'NO_SUPPORTED_BATTERIES',
                            aggregation='domain_equal_within_source_context_single_seed'))
                    rows.append(dict(shared, domain='POINT_WEIGHTED_SOURCE_POOL', metric='MAPE',
                        value=window_result['point_MAPE'], n_cells=int(window_result['cells']),
                        n_points=int(window_result['points']),
                        status='SUPPORTED' if window_result['cells'] else 'NO_SUPPORTED_BATTERIES',
                        aggregation='native_point_weighted_source_checkpoint_selection'))
        certificates.append(dict(unit=name, source_context=context['name'], inner_domain=context['inner'],
            fit_receipt_sha256=data.sha(fit_path), inner_receipt_sha256=data.sha(inner_path),
            selected_checkpoint_sha256=fit['selected_checkpoint_sha256'],
            selected_source_archive_sha256=fit['validation_archive_sha256'],
            inner_prediction_archive_sha256=inner['prediction_archive_sha256'],
            old_feature_manifest_sha256=old_manifest_sha, new_feature_manifest_sha256=data.sha(new_manifest_path),
            common_parent_data_manifest_sha256=parent_sha,
            common_source_train_ID_order_sha256=old_manifest['source_train_ID_order_sha256'],
            old_parameters=127089, old_feature_mode=fit['build']['feature_mode'],
            old_feature_version=fit['build'].get('feature_version'),
            selected_update=fit['selected_update'], historical_successful_updates=fit['successful_updates']))
    for window in spec['scoring']['windows']:
        for metric in METRICS:
            supported = [row for row in inner_rows if row['window'] == window
                         and row['metric'] == metric and row['value'] is not None]
            rows.append(dict(phase='development', stage='FEATURES', split='inner', source_context='',
                origin_context='four_fixed_historical_source_inner_contexts', arm='F0', seed='2024',
                domain='DOMAIN_MACRO', window=window, metric=metric,
                value=float(np.mean([row['value'] for row in supported])) if supported else None,
                n_cells=sum(row['n_cells'] for row in supported), n_points=sum(row['n_points'] for row in supported),
                domains_contributing=len(supported), status='SUPPORTED' if supported else 'NO_SUPPORTED_BATTERIES',
                role='HISTORICAL_REFERENCE_NOT_ELIGIBLE_FOR_SELECTION',
                aggregation='four_inner_domain_equal_single_seed',
                feature_values_and_availability_dimensions=48, parameters=127089,
                eligible_for_stage_selection=False, contributes_new_fit_or_replay=False))
    metadata_differences = {key: dict(previous=old_spec['scoring'].get(key), current=spec['scoring'].get(key))
        for key in set(old_spec['scoring']) | set(spec['scoring'])
        if old_spec['scoring'].get(key) != spec['scoring'].get(key)}
    certificate = dict(status='PASS_CERTIFIED_HISTORICAL_F0_AGGREGATE_REUSE',
        reference='previous_Physics_V2_V1_fused_48_dimensions',
        selected_by_current_stage=False, eligible_for_feature_selection=False,
        previous_execution_lock_sha256=lock_sha, previous_spec_sha256=data.sha(old_spec_path),
        frozen_previous_artifact_manifest_sha256=F0_HISTORY_MANIFEST_SHA,
        frozen_previous_archive_sha256=F0_HISTORY_ARCHIVE_SHA,
        previous_archive_receipt_sha256=data.sha(archive_receipt_path),
        frozen_archive_payload_files=len(artifacts),
        reused_inner_aggregate_bytes_authenticated_by_frozen_manifest=True,
        previous_202_array_replay_certificate_sha256=data.sha(replay_path),
        previous_84_selected_source_forward_certificate_sha256=data.sha(forward_path),
        unchanged_metric_implementation_sha256=metric_hashes,
        scoring_metadata_differences=metadata_differences,
        source_reference_units=len(certificates), inner_reference_units=len(certificates),
        newly_replayed_prediction_archives=0, newly_opened_source_or_inner_prediction_arrays=0,
        target_prediction_archives_opened=0, new_model_forwards=0, new_optimizer_updates=0,
        historical_parameters=127089, new_feature_family_builds=feature_builds,
        exact_effective_capacity_match=False,
        scientific_scope='Historical matched-data reference; feature definitions, adapters and parameter counts differ, so it does not isolate a pure feature causal effect.',
        units=certificates)
    return rows, certificate


def run(binding,spec,entries,source_seal_path,choices=None,logical_reuses=None):
    """Analyze supplied real fit entries only after the common source seal.

    Entries carry their original unit, stage binding/spec and saved source/inner
    or target archive and receipt paths. Logical aliases add reporting roles,
    never training costs or independent archive replays.
    """
    choices,logical_reuses = choices or {},logical_reuses or []
    seal=data.read(source_seal_path)
    if seal.get('status')!='DONE_WITH_EVIDENCE':
        raise ValueError('COMMON_ALL_SOURCE_SELECTION_SEAL_REQUIRED_BEFORE_ANALYSIS')
    if set(choices)!=set(protocol.STAGE_ORDER):
        raise ValueError('ALL_SIX_SOURCE_ONLY_STAGE_CHOICES_REQUIRED')
    if spec['scoring']['bootstrap']!=10000 or spec['scoring']['bootstrap_seed']!=20261114:
        raise ValueError('REGISTERED_BOOTSTRAP_CONFIGURATION_DIFFERS')
    for choice in choices.values():
        if choice.get('inner_labels_used') is not False or choice.get('target_labels_used') is not False:
            raise ValueError('STAGE_SELECTION_MUST_EXCLUDE_INNER_AND_TARGET_LABELS')
    public,private=Path(binding['public_root']),Path(binding['private_root'])
    if seal.get('lock_sha256')!=data.sha(binding['execution_lock']):
        raise ValueError('COMMON_SOURCE_SEAL_CONFIRMATION_LOCK_DIFFERS')
    analysis_root=private/'analysis'
    analysis_root.mkdir(parents=True,exist_ok=True)
    manifest=_manifest(spec,choices)
    expected_manifest=protocol.confirmation_candidates(choices)
    if manifest['candidates']!=expected_manifest['candidates'] or manifest.get('aliases',[])!=expected_manifest['aliases']:
        raise ValueError('CONFIRMATION_MANIFEST_DIFFERS_FROM_SOURCE_ONLY_CHOICES')
    role_map=_role_map(manifest)
    units={entry['unit']['name']:entry for entry in entries}
    if len(units)!=len(entries) or not entries:
        raise ValueError('ENTRIES_MUST_BE_UNIQUE_ACTUAL_FITS')
    if seal.get('expected_completed_fits')!=len(entries) or seal.get('choices_sha256')!=protocol.object_sha256(choices):
        raise ValueError('COMMON_SOURCE_SEAL_ENTRY_COUNT_OR_CHOICES_DIFFERS')
    if seal.get('confirmation_manifest_sha256')!=protocol.object_sha256(manifest):
        raise ValueError('COMMON_SOURCE_SEAL_CONFIRMATION_MANIFEST_DIFFERS')
    sealed_units={row['name']:row for row in seal['new_source_selections']}
    if len(sealed_units)!=len(entries) or set(sealed_units)!=set(units):
        raise ValueError('COMMON_SOURCE_SEAL_UNIT_MEMBERSHIP_DIFFERS')
    supplement_path=public/'DIAGNOSTICS_PROTOCOL_SUPPLEMENT.json'
    if data.sha(supplement_path)!=seal['diagnostic_protocol_supplement_sha256']:
        raise ValueError('PRE_HELDOUT_DIAGNOSTIC_SUPPLEMENT_SHA_DIFFERS')
    supplement=data.read(supplement_path)
    if supplement['implementation_sha256']['analysis.py']!=data.sha(__file__):
        raise ValueError('PRE_HELDOUT_ANALYSIS_IMPLEMENTATION_SHA_DIFFERS')
    diagnostics_path=public/'P2_SOURCE_SEALED.json'
    if data.sha(diagnostics_path)!=seal['P2_source_seal_sha256']:
        raise ValueError('SOURCE_DIAGNOSTIC_SEAL_SHA_DIFFERS')
    diagnostics=data.read(diagnostics_path)
    if diagnostics.get('status')!='DONE_WITH_EVIDENCE' or diagnostics.get('source_only') is not True or diagnostics.get('target_array_reads')!=0 or diagnostics.get('optimizer_updates')!=0:
        raise ValueError('SOURCE_ONLY_DIAGNOSTICS_NOT_SEALED')
    cache,replays,attempt_cache={},[],{}
    results,receipts,costs={}, {}, []
    for entry in entries:
        unit=entry['unit'];name=unit['name']
        receipt=data.read(entry['fit_receipt_path'])
        original_binding=_entry_binding(entry)
        original_spec=data.read(entry['spec_path'])
        if receipt['status']!='DONE_WITH_EVIDENCE' or receipt['unit']!=unit or receipt.get('target_used_for_selection') is not False:
            raise ValueError('ACTUAL_SOURCE_FIT_RECEIPT_NOT_AUTHENTICATED')
        if unit not in original_spec['development_units']+original_spec['fixed_confirmation_units']:
            raise ValueError('FIT_UNIT_NOT_REGISTERED_IN_ITS_ORIGINAL_STAGE_SPEC')
        if receipt['lock_sha256']!=data.sha(original_binding['execution_lock']):
            raise ValueError('FIT_ORIGINAL_STAGE_LOCK_SHA_DIFFERS')
        if data.read(original_binding['execution_lock'])['spec_sha256']!=data.sha(entry['spec_path']):
            raise ValueError('FIT_ORIGINAL_STAGE_SPEC_SHA_DIFFERS')
        sealed=sealed_units[name]
        if sealed['unit']!=unit or sealed['fit_receipt_sha256']!=data.sha(entry['fit_receipt_path']) or sealed['selected_checkpoint_sha256']!=receipt['selected_checkpoint_sha256'] or sealed['original_stage_lock_sha256']!=receipt['lock_sha256']:
            raise ValueError('COMMON_SOURCE_SEAL_ORIGINAL_FIT_IDENTITY_DIFFERS')
        if not 0<int(receipt['successful_updates'])<=4000:
            raise ValueError('FIT_SUCCESSFUL_UPDATE_BUDGET_EXCEEDED')
        receipts[name]=receipt
        costs.append(_cost(entry,receipt,attempt_cache))
        descriptor=dict(unit=name,stage=unit['stage'],phase=unit['phase'],arm=unit['arm'],seed=unit['seed'])
        source=_append(entry['source_archive_path'],entry['fit_receipt_path'],dict(descriptor,split='val'),cache,replays)
        excluded={unit['fold']}
        if unit['phase']=='development':
            context=next(row for row in spec['source_inner_contexts'] if row['name']==unit['context'])
            excluded.add(context['inner'])
            expected_heldout=context['inner']
        else:
            expected_heldout=unit['fold']
        if not set(source['aggregate']['full']['sources']) <= set(spec['folds'])-excluded:
            raise ValueError('SOURCE_VALIDATION_ARCHIVE_CONTAINS_EXCLUDED_DOMAIN')
        results[(name,'val')]=source
        role='inner' if unit['phase']=='development' else 'test'
        prefix='inner' if role=='inner' else 'target'
        archive_key,receipt_key=prefix+'_archive_path',prefix+'_receipt_path'
        if not entry.get(archive_key) or not entry.get(receipt_key):
            raise ValueError('ACTUAL_FIT_REQUIRED_SAVED_HELDOUT_EVALUATION_MISSING')
        evaluation=data.read(entry[receipt_key])
        if evaluation.get('target_used_for_selection') is not False or evaluation['selected_checkpoint_sha256']!=receipt['selected_checkpoint_sha256']:
            raise ValueError('HELDOUT_RECEIPT_SELECTED_MODEL_IDENTITY_DIFFERS')
        if evaluation.get('unit',unit)!=unit:
            raise ValueError('HELDOUT_RECEIPT_ORIGINAL_UNIT_DIFFERS')
        results[(name,role)]=_append(entry[archive_key],entry[receipt_key],dict(descriptor,split=role),cache,replays)
        if set(results[(name,role)]['aggregate']['full']['sources'])!={expected_heldout}:
            raise ValueError('HELDOUT_ARCHIVE_DOMAIN_DIFFERS_FROM_ORIGINAL_CONTEXT')
    budget=spec['budget']
    updates=sum(row['successful_updates'] for row in costs)
    if len(entries)>budget['maximum_total_new_fits'] or updates>budget['maximum_total_successful_updates']:
        raise ValueError('GLOBAL_ACTUAL_TRAINING_BUDGET_EXCEEDED')
    if sum(entry['unit']['phase']=='development' for entry in entries)>budget['maximum_new_development_fits'] or sum(entry['unit']['phase']=='confirmation' for entry in entries)>budget['maximum_new_confirmation_fits']:
        raise ValueError('STAGE_CLASS_ACTUAL_TRAINING_BUDGET_EXCEEDED')

    # Logical source models project certified reused fits onto each stage table.
    logical=[(entry['unit'],entry['unit']['name']) for entry in entries if entry['unit']['phase']=='development']
    for reuse in logical_reuses:
        target,origin=reuse['logical_unit'],reuse['source_unit']
        if origin['name'] not in units or origin!=units[origin['name']]['unit']:
            raise ValueError('LOGICAL_REUSE_SOURCE_IS_NOT_AN_ACTUAL_ORIGINAL_UNIT')
        receipt=receipts[origin['name']]
        if protocol.canonical_config(target['config'])!=protocol.canonical_config(origin['config']) or target['context']!=origin['context'] or target['seed']!=origin['seed']:
            raise ValueError('LOGICAL_REUSE_CONFIG_CONTEXT_OR_SEED_CHANGED')
        if reuse['selected_checkpoint_sha256']!=receipt['selected_checkpoint_sha256'] or reuse['source_fit_receipt_sha256']!=data.sha(units[origin['name']]['fit_receipt_path']):
            raise ValueError('LOGICAL_REUSE_CERTIFICATION_SHA_DIFFERS')
        logical.append((target,origin['name']))
    if len({unit['name'] for unit,origin in logical})!=len(logical):
        raise ValueError('DUPLICATE_LOGICAL_STAGE_UNITS')
    expected_logical={}
    for stage in protocol.STAGE_ORDER:
        for candidate in protocol.stage_candidates(stage,choices):
            for context in spec['source_inner_contexts']:
                expected_logical[(stage,candidate['id'],context['name'])]=candidate['config']
    observed_logical={(unit['stage'],unit['candidate_id'],unit['context']):unit for unit,origin in logical}
    if len(observed_logical)!=len(logical) or set(observed_logical)!=set(expected_logical):
        raise ValueError('COMPLETE_PROTOCOL_LOGICAL_DEVELOPMENT_MATRIX_REQUIRED')
    for key,unit in observed_logical.items():
        if protocol.canonical_config(unit['config'])!=expected_logical[key]:
            raise ValueError('LOGICAL_STAGE_CONFIG_DIFFERS_FROM_SOURCE_CHOICES')
    logical_lookup={(unit['stage'],unit['candidate_id'],unit['context']):origin for unit,origin in logical}
    for stage,choice in choices.items():
        source_records=choice['authenticated_source_records']
        recomputed=protocol.select_source_only(dict(stage=stage,candidates=protocol.stage_candidates(stage,choices)),
                                               source_records,spec['source_inner_contexts'])
        if recomputed['winner']!=choice['winner']:
            raise ValueError('SOURCE_ONLY_WINNER_CANNOT_BE_RECOVERED')
        for record in source_records:
            origin=logical_lookup[(stage,record['candidate_id'],record['context'])]
            reference=results[(origin,'val')]['aggregate']['full']
            if abs(record['value']-reference['point_MAPE'])>1e-10 or record['scored_points']!=reference['points']:
                raise ValueError('STAGE_SELECTION_SOURCE_RISK_REPLAY_DIFFERS')
            if record['source_fit_receipt_sha256']!=data.sha(units[origin]['fit_receipt_path']) or record['selected_checkpoint_sha256']!=receipts[origin]['selected_checkpoint_sha256']:
                raise ValueError('STAGE_SELECTION_SOURCE_MODEL_CERTIFICATION_DIFFERS')
    conf_entries=[entry for entry in entries if entry['unit']['phase']=='confirmation']
    expected_conf={(candidate['id'],fold,seed) for candidate in manifest['candidates'] for fold in spec['folds'] for seed in spec['seeds']}
    actual_conf={(entry['unit']['candidate_id'],entry['unit']['fold'],entry['unit']['seed']) for entry in conf_entries}
    if len(actual_conf)!=len(conf_entries) or actual_conf!=expected_conf:
        raise ValueError('COMPLETE_DISTINCT_CONFIRMATION_MODEL_MATRIX_REQUIRED')
    rows,point_source=[] ,[]
    for unit,origin in logical:
        arm=unit['candidate_id']
        for split in ('val','inner'):
            result=results[(origin,split)]
            rows.extend(_rows_for(result,unit,split,arm))
        point_source.append(dict(phase='development',stage=unit['stage'],split='val',source_context=unit['context'],
            arm=arm,seed=str(unit['seed']),domain='POINT_WEIGHTED_SOURCE_POOL',window='full',metric='MAPE',
            value=float(results[(origin,'val')]['aggregate']['full']['point_MAPE']),
            n_cells=results[(origin,'val')]['cells'],n_points=results[(origin,'val')]['aggregate']['full']['points'],
            status='SUPPORTED',aggregation='native_point_weighted_source_checkpoint_selection'))
    for entry in entries:
        unit=entry['unit']
        if unit['phase']!='confirmation':continue
        for role,canonical in role_map.items():
            if canonical!=unit['candidate_id']:continue
            for split in ('val','test'):
                rows.extend(_rows_for(results[(unit['name'],split)],unit,split,role))
            source=results[(unit['name'],'val')]
            point_source.append(dict(phase='confirmation',stage='CONFIRMATION',split='val',source_context=unit['context'],
                arm=role,seed=str(unit['seed']),domain='POINT_WEIGHTED_SOURCE_POOL',window='full',metric='MAPE',
                value=float(source['aggregate']['full']['point_MAPE']),n_cells=source['cells'],
                n_points=source['aggregate']['full']['points'],status='SUPPORTED',
                aggregation='native_point_weighted_source_checkpoint_selection'))
    parent=data.parent_binding(binding)
    historical=[]
    for fold in spec['folds']:
        for seed in spec['seeds']:
            name=f'FLOW__{fold}__seed{seed}'
            archive=Path(parent['private_root'])/'reused_R0'/name/'test.npz'
            receipt=Path(parent['public_root'])/'evaluations'/f'REUSE__{fold}__R0__{seed}__test.json'
            unit=dict(name=name,phase='confirmation',stage='CONFIRMATION',context=fold,fold=fold,seed=seed)
            result=_append(archive,receipt,dict(unit=name,phase='confirmation',stage='HISTORICAL_R0',arm='R0',seed=seed,split='test'),cache,replays)
            if set(result['aggregate']['full']['sources'])!={fold}:
                raise ValueError('HISTORICAL_R0_ARCHIVE_DOMAIN_DIFFERS')
            rows.extend(_rows_for(result,unit,'test','R0'))
            historical.append(dict(fold=fold,seed=seed,archive_sha256=result['archive_sha256'],receipt_sha256=data.sha(receipt)))
    data.write(analysis_root/'PER_CELL_NATIVE_RISKS.json',rows)
    risks,means,raw=_summaries(rows,spec)
    risks.extend(point_source)
    comparisons,seed_comparisons,private_pairs=[],[],[]
    comparison_specs=[]
    for stage in protocol.STAGE_ORDER:
        candidates=protocol.stage_candidates(stage,choices)
        labels=[row['id'] for row in candidates]
        pairs=[(labels[0],label) for label in labels[1:]]
        if stage=='VIEWS':pairs.append(('FUSION','ROUTE'))
        for control,candidate in pairs:
            comparison_specs.append(('development',stage,'inner','',control,candidate,'DEVELOPMENT_EXPLORATORY'))
    final_pairs=[('PHYSICAL_FEATURE_CONTROL','RESPONSIBILITY_ROUTE','PRIMARY'),
                 ('PHYSICAL_FEATURE_CONTROL','ENCODER_DECODER_PIPELINE','HIERARCHICAL_SECONDARY'),
                 ('RESPONSIBILITY_ROUTE','ENCODER_DECODER_PIPELINE','DESCRIPTIVE'),
                 *[('R0',role,'HISTORICAL_PRACTICAL_REFERENCE') for role in FINAL_ROLES]]
    for control,candidate,role in final_pairs:
        comparison_specs.append(('confirmation','CONFIRMATION','test','',control,candidate,role))
    for phase,stage,split,context,control,candidate,role in comparison_specs:
        key_a,key_b=(phase,stage,split,context,control),(phase,stage,split,context,candidate)
        if key_a not in means or key_b not in means:
            raise ValueError('REGISTERED_STAGE_COMPARISON_MISSING_' + stage)
        aggregate,per_seed,pairs=_comparison(means,raw,key_a,key_b,role,spec['scoring']['windows'])
        if phase=='confirmation':
            identical=control!='R0' and role_map[control]==role_map[candidate]
            for row in aggregate:row['identical_predictor_alias']=identical
        comparisons.extend(aggregate);seed_comparisons.extend(per_seed);private_pairs.extend(pairs)
    near_tail=[]
    for control,candidate,role in final_pairs:
        near_tail.extend(legacy.near_tail_comparison(private_pairs,spec['folds'],'confirmation',control,candidate))
    factorial=_factorial(means,spec)
    primary=[row for row in comparisons if row['role']=='PRIMARY']
    if len(primary)!=1:raise ValueError('EXACTLY_ONE_PRIMARY_CONFIRMATION_COMPARISON_REQUIRED')
    primary=primary[0]
    if primary.get('domains')!=len(spec['folds']):
        raise ValueError('PRIMARY_FULL_TEN_DOMAIN_SUPPORT_REQUIRED')
    history_check=dict(status='REFERENCE_TABLE_NOT_AVAILABLE',array_receipt_replays=len(historical))
    previous_path=Path(parent['public_root'])/'FINAL_SUMMARY.json'
    if previous_path.exists():
        previous=data.read(previous_path)
        for metric in METRICS:
            before=[row for row in previous['risks'] if row['arm']=='R0' and row['split']=='test' and row['domain']=='DOMAIN_MACRO'
                    and row['seed']=='seed_mean' and row['window']=='full' and row['metric']==metric]
            after=[row for row in risks if row['arm']=='R0' and row['split']=='test' and row['domain']=='DOMAIN_MACRO'
                   and row['seed']=='seed_mean' and row['window']=='full' and row['metric']==metric]
            if len(before)!=1 or len(after)!=1 or abs(before[0]['value']-after[0]['value'])>=1e-12:
                raise ValueError('HISTORICAL_R0_NATIVE_RISK_REPLAY_DIFFERS')
        history_check=dict(status='EXACT_MACRO_MAE_RMSE_MAPE_RECOVERED',reference_summary_sha256=data.sha(previous_path),array_receipt_replays=len(historical))
    feature_builds = [dict(source_context=entry['unit']['context'], candidate_id=entry['unit']['candidate_id'],
                          parameters=receipts[entry['unit']['name']]['build']['parameters'])
                      for entry in entries if entry['unit']['stage'] == 'FEATURES']
    f0_rows, f0_certificate = historical_f0_reference(binding, spec, feature_builds)
    risks.extend(f0_rows)
    outputs={'NATIVE_RISKS.csv':risks,'P1_SOURCE.csv':[r for r in risks if r['split']!='test'],
        'P1_TARGET.csv':[r for r in risks if r['split']=='test'],'PAIRED_COMPARISONS.csv':comparisons,
        'PAIRED_BY_SEED.csv':seed_comparisons,'SAME_CELL_NEAR_TAIL.csv':near_tail,
        'FACTORIAL_MAIN_INTERACTIONS.csv':factorial,'COMPUTE_COST.csv':costs,
        'HISTORICAL_F0_REFERENCE.csv':f0_rows}
    for filename,values in outputs.items():legacy.csv_write(public/filename,values)
    data.write(public/'HISTORICAL_F0_REUSE_CERTIFICATE.json', f0_certificate)
    f0_certificate_sha = data.sha(public/'HISTORICAL_F0_REUSE_CERTIFICATE.json')
    legacy.csv_write(analysis_root/'PAIRED_PER_CELL.csv',private_pairs)
    dev=sum(entry['unit']['phase']=='development' for entry in entries)
    conf=len(entries)-dev
    counts=dict(unique_new_fits=len(entries),unique_development_fits=dev,unique_confirmation_fits=conf,
        development_logical_units=len(logical),logical_development_reuses=len(logical_reuses),
        unique_new_source_array_replays=len(entries),unique_new_inner_array_replays=dev,
        unique_new_target_array_replays=conf,historical_R0_target_array_replays=len(historical),
        historical_F0_source_reference_units=f0_certificate['source_reference_units'],
        historical_F0_inner_reference_units=f0_certificate['inner_reference_units'],
        historical_F0_new_array_replays=0,
        independent_unique_array_replays=len(replays),logical_confirmation_role_units=3*len(spec['folds'])*len(spec['seeds']),
        distinct_confirmation_configurations=len(manifest['candidates']),
        confirmation_alias_roles=len(manifest.get('aliases',[])),
        logical_confirmation_alias_units=3*len(spec['folds'])*len(spec['seeds'])-conf,
        unique_main_target_evaluation_units=conf+len(historical),
        logical_main_role_evaluation_units=4*len(spec['folds'])*len(spec['seeds']),
        successful_updates=updates,maximum_successful_updates=budget['maximum_total_successful_updates'],
        debug_optimizer_updates=spec.get('budget',{}).get('debug_optimizer_updates',0),
        failed_fit_process_attempts=sum(row['failed_fit_process_attempts'] or 0 for row in costs),
        missing_fit_process_attempt_logs=sum(not row['process_attempt_log_available'] for row in costs))
    limits=['Ten target domains and three seeds were historically exposed; this is not an independent blind confirmation.',
        'The three seeds were historically selected and conditional bootstrap intervals do not cover full training randomness or search.',
        'Twenty historical extended-seed execution-lock byte files remain unavailable; selected-weight and prediction identities are retained.',
        'Record index and query offset are retained-record coordinates; physical cycle and true seconds are not certified.',
        'N_ONLY retains common descriptors with absolute scale, including charge span and energy; it is not an information-free amplitude removal control.',
        'Feature coverage and inherited static-capacity phase-mask dependence remain; no electrochemical state truth was identified.',
        'Encoder and decoder stages may change parameter counts and cost; their comparisons do not isolate equal-capacity effects.',
        'Aliases represent the same fitted predictor and add no independent training or evaluation evidence.',
        'Historical first-stage training was nonzero cost and is excluded from the newly incurred cost table.',
        'Source checkpoint selection is point-weighted MAPE; displayed battery/domain-weighted risks are a separate reporting aggregation.',
        'The feature/model/selection design was registered before the preceding V2 target readout; that preceding negative result is now exposed, and no new blindness is claimed.',
        'Historical F0 is previous V2 fused 48D at 127089 parameters; new feature adapters have different definitions and sizes, so it is excluded from F1-F4 selection and pure-feature causal attribution.']
    selected_bits=choices['ROUTING']['winner']['config']['route_bits']
    selected_components=[name for name,bit in zip(('DELTA','B','C'),selected_bits) if bit=='1']
    mechanism_scope=dict(registered_role='RESPONSIBILITY_ROUTE',actual_route_bits=selected_bits,
        actual_enabled_components=selected_components,
        route_000_selected=selected_bits=='000',
        interpretation='fixed_R_content_ordinary_selector_control' if selected_bits=='000' else 'source_selected_subset_of_responsibility_routes',
        route_000_gain_can_establish_nonzero_DBC_routing=False,
        views_source_winner=choices['VIEWS']['winner']['id'],
        confirmation_control='prespecified_VIEWS_FUSION_even_when_other_view_wins',
        full_three_component_route_claim_requires_actual_111_and_matched_evidence=True)
    summary=dict(status='DONE',counts=counts,primary_comparison=primary,
        primary_signed_result=dict(definition='R(RESPONSIBILITY_ROUTE)-R(PHYSICAL_FEATURE_CONTROL)',
            risk_difference=primary['risk_difference'],conditional_CI95=[primary['difference_ci_low'],primary['difference_ci_high']],
            beneficial_direction='negative',CI_is_execution_gate=False),
        risks=risks,comparisons=comparisons,factorial_effects=factorial,source_stage_choices=choices,
        confirmation_manifest=manifest,confirmation_role_aliases=role_map,historical_R0_recovery=history_check,
        historical_F0_reference=f0_certificate,
        historical_F0_reference_certificate_sha256=f0_certificate_sha,
        mechanism_interpretation_scope=mechanism_scope,
        source_seal_sha256=data.sha(source_seal_path),analysis_code_sha256=data.sha(__file__),
        statistical_scope=dict(bootstrap=10000,seed=20261114,unit='paired_battery_within_fixed_domain_after_seed_risk_mean',
            primary_family_size=1,CI_is_execution_gate=False),limitations=limits)
    audit=dict(status='PASS',actual_counts=counts,source_seal_sha256=data.sha(source_seal_path),
        original_stage_fit_receipts_authenticated=len(entries),original_stage_units_preserved=True,
        archive_replays=replays,logical_reuse_does_not_add_cost_or_array_replays=True,
        source_context_groups=sum(key[2]=='val' for key in means),source_context_isolation=True,
        confirmation_role_aliases=role_map,historical_R0_recovery=history_check,
        historical_F0_reference=f0_certificate,
        historical_F0_reference_certificate_sha256=f0_certificate_sha,
        unique_primary_rows=1,primary_signed_difference='route_minus_shape_fusion;negative_favors_route',
        factorial_effect_count=7,source_choices_exclude_inner_and_target=True,
        arrays_replayed_only_after_total_source_seal=True,models_loaded=0,new_model_forwards=0,new_optimizer_updates=0,
        public_individual_IDs_or_private_paths_included=False,limitations=limits,
        output_sha256={**{filename:data.sha(public/filename) for filename in outputs},
                       'HISTORICAL_F0_REUSE_CERTIFICATE.json':f0_certificate_sha})
    data.write(public/'FINAL_SUMMARY.json',summary)
    data.write(public/'FINAL_AUDIT.json',audit)
    return summary
