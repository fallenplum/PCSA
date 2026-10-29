"""Finite P0 -> sixteen deterministic grids -> evidence decision, no neural fits."""
from __future__ import annotations

from pathlib import Path
import time
import traceback

from . import common as c, provenance, publication, ridge


def _publish(message):
    try:
        return publication.publish(message)
    except Exception as error:
        c.write(c.PRIVATE / 'publication_failures' / (str(time.time_ns()) + '.json'),
                {'status': 'PUBLICATION_FAILED_RETAINED_LOCALLY', 'error_type': type(error).__name__,
                 'private_error': str(error), 'private_traceback': traceback.format_exc(),
                 'message': message, 'rerun_fits': False, 'alternative_push_path': False})
        print('PUBLICATION_FAILED_RETAINED_LOCALLY', type(error).__name__, flush=True)


def code_paths():
    inherited = c.read(c.ROOT / 'report/mamba_query_observability_20261029/EXPERIMENT_LOCK.json')['code_sha256']
    values = []
    for name, digest in inherited.items():
        p = c.ROOT / name
        c.require(c.sha(p) == digest, 'INHERITED_CODE_CHANGED_' + name)
        values.append(p)
    values += list((c.ROOT / 'scripts/source_transfer_failure_v1').glob('*.py'))
    values += list((c.ROOT / 'tests').glob('test_source_transfer*.py'))
    values.append(c.ROOT / 'scripts/run_source_transfer_failure_v1.py')
    return sorted(set(values))


def check_p0():
    done = c.read(c.PUBLIC / 'P0_COMPLETE.json')
    c.require(done['status'] == 'COMPLETE' and done['rules_sha256'] == c.sha(c.PREANALYSIS_LOCK),
              'PRELOCKED_P0_MUST_FINISH_BEFORE_P1')
    for name, digest in done['public_sha256'].items():
        c.require(c.sha(c.PUBLIC / name) == digest, 'P0_AGGREGATE_CHANGED')
    c.require(c.sha(c.PRIVATE / 'P0_DETAILS.json') == done['private_details_sha256'], 'PRIVATE_P0_CHANGED')
    c.require(done['new_Ridge_fits'] == done['new_optimizer_updates'] == done['neural_forward_calls'] == 0,
              'P0_MUST_NOT_TRAIN_OR_RUN_NEURAL_MODELS')
    return done


def prepare():
    if c.LOCK.exists():
        lock = c.read(c.LOCK)
        for name, digest in lock['code_sha256'].items():
            c.require(c.sha(c.ROOT / name) == digest, 'FROZEN_CODE_CHANGED_' + name)
        for name, digest in lock['document_sha256'].items():
            c.require(c.sha(c.ROOT / name) == digest, 'FROZEN_DOCUMENT_CHANGED_' + name)
        c.require(c.sha(c.PRIVATE / 'P1_SUBSET_PLAN.json') == lock['p1_plan_sha256'], 'SUBSET_PLAN_CHANGED')
        c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'EXPERIMENT_CONFIG_CHANGED')
        check_p0()
        return lock

    tests = c.read(c.PUBLIC / 'SYNTHETIC_TESTS.json')
    code = {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in code_paths()}
    c.require(tests.get('status') == 'PASS' and tests.get('tests_failed') == 0
              and tests.get('code_sha256') == code, 'LIVE_CODE_SYNTHETIC_ACCEPTANCE_REQUIRED')
    p0 = check_p0()
    source = provenance.collect()
    plan = ridge.prepare_subsets({s: c.load_role(s, 'train') for s in c.SPLITS})
    c.require(len(plan['subsets']) == 8 and len(plan['units']) == 16, 'FIXED_EIGHT_SUBSETS_SIXTEEN_GRIDS_REQUIRED')
    c.require(all(u['budget'] == 'A' and u['family'] in ('S', 'RAW') for u in plan['units']), 'ONLY_BUDGET_A_S_RAW_ALLOWED')
    config = {'base_commit': c.BASE, 'branch': c.BRANCH, 'stage': c.STAGE, 'units': plan['units'],
              'P1_rules': plan['rules'], 'max_new_Ridge_grids': 16, 'alphas_per_grid': 9,
              'new_neural_training': 0, 'physical_optimizer_updates': 0, 'new_kernel_grids': 0,
              'new_data_download': False, 'new_test_predictions_for_subsample_models': False,
              'source_validation_selection_only': True, 'outer_evaluations': 0,
              'P0_status': p0['status'], 'source_artifact_status': source['status'],
              'P2_scope': 'five_competing_explanations; at_most_one_evidence_justified_Mamba_hypothesis_else_NO_JUSTIFIED_ARCHITECTURE_NEXT',
              'source_test_exposure_retained': True, 'sample_count_not_cross_source_causal_proof': True,
              'automatic_new_network_training': False, 'stop_after_this_finite_task': True}
    c.write(c.CONFIG, config)
    documents = [c.PREANALYSIS_LOCK, c.REPORT / 'FROZEN_COEFFICIENT_REPLAY_PROTOCOL.json',
                 c.REPORT / 'PRIOR_ART_AND_INNOVATION_BOUNDARY.md', c.PUBLIC / 'PRIOR_ART_SOURCES.json',
                 c.PUBLIC / 'SOURCE_ARTIFACTS.json', c.PUBLIC / 'P0_COMPLETE.json',
                 c.PUBLIC / 'P1_SUBSET_PLAN.json', c.PUBLIC / 'SYNTHETIC_TESTS.json']
    lock = {**config, 'status': 'FROZEN_BEFORE_ANY_NEW_RIDGE_GRID',
            'frozen_time_unix': time.time(), 'code_sha256': code,
            'document_sha256': {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in documents},
            'p1_plan_sha256': c.sha(c.PRIVATE / 'P1_SUBSET_PLAN.json'),
            'config_sha256': c.sha(c.CONFIG),
            'original_data_manifest_sha256': c.sha(c.QSR_PRIVATE / 'DATA_MANIFEST.json'),
            'original_native_manifest_sha256': c.sha(c.BRIDGE_PRIVATE / 'P0_DATA_MANIFEST.json')}
    c.write(c.LOCK, lock, exclusive=True)
    return lock


def run_all():
    from . import exports, report
    lock = prepare()
    _publish('freeze source transfer failure diagnosis and metadata-only subsets')
    p0 = check_p0()
    exports.generate(p0)
    _publish('complete source support and frozen-model failure diagnosis')
    def on_unit(receipt):
        _publish('save source-transfer ' + receipt['unit_id'])
    p1 = ridge.run_all(lock, on_unit=on_unit)
    exports.generate(p0, p1)
    result = report.generate(lock, p0, p1)
    c.write(c.PUBLIC / 'COMPLETE.json', {
        'status': result.get('status', 'COMPLETE'), 'lock_sha256': c.sha(c.LOCK),
        'P0_sha256': c.sha(c.PUBLIC / 'P0_COMPLETE.json'), 'P1_ledger_sha256': c.sha(c.PUBLIC / 'P1_FIT_LEDGER.json'),
        'decision_sha256': c.sha(c.PUBLIC / 'DECISION.json'),
        'report_complete_sha256': c.sha(c.REPORT / 'REPORT_COMPLETE.json'),
        'new_Ridge_grids': p1['ledger']['new_Ridge_grids'], 'new_neural_training': 0,
        'physical_optimizer_updates': 0, 'outer_evaluations': 0, 'additional_experiments_started': False})
    _publish('complete source transfer failure diagnosis and finite research decision')
    print('STUDY_COMPLETE', p1['ledger']['complete'], '/16', c.read(c.PUBLIC / 'DECISION.json').get('decision'), flush=True)
    return result
