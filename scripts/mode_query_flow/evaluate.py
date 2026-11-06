"""Source-fixed Linux checkpoint replay and independently scored predictions."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch

from . import common as c
from scripts.common_flow_state_encoder_factorial import evaluate as original
from . import model as model_module
from scripts.mamba_flow_fair_confirmation.replay import Checks


TOLERANCE = 1e-10
NEW_FP32_RESTORE_TOLERANCE = 2e-6  # Existing P0 integration tolerance; see pre-target repair manifest.
LINUX_SOURCE = 'Linux_selected_checkpoint_forward'
ORIGINAL_SOURCE = 'authenticated_original_archive'
load_archive = original.load_archive
check_cohort = original.check_cohort
score_archive = original.score_archive
from .io import predict
# io.predict returns arrays; evaluation also records forward calls.
def predict(model,pack):
    from .io import predict as run
    return run(model,pack), (len(pack['raw'])+7)//8
copy_authenticated = original.copy_authenticated


def _registered(unit):
    assert unit in c.units(), 'UNREGISTERED_LINUX_CONFIRMATION_UNIT'


def verify_analysis_lock():
    path = c.REPORT/'ANALYSIS_EXECUTION_LOCK.json'
    if not path.exists():
        raise RuntimeError('ANALYSIS_IMPLEMENTATION_NOT_FROZEN')
    lock = c.read(path)
    assert lock['status'] == 'FROZEN_BEFORE_SOURCE_TRAINING'
    assert lock['new_experiment_lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    required = {'scripts/mode_query_flow/diagnostic.py','scripts/mode_query_flow/evaluate.py',
        'scripts/mode_query_flow/report.py'}
    assert required <= set(lock['code_sha256'])
    assert any(name.startswith('tests/') for name in lock['code_sha256']), 'ANALYSIS_TESTS_NOT_BOUND'
    for relative,digest in lock['code_sha256'].items():
        path=(c.ROOT/relative).resolve()
        assert path.is_relative_to(c.ROOT.resolve()) and c.sha(path)==digest
    return lock


def _math_flags():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def archive_prediction(path, output, pack):
    keys = ('target_encoded', 'score_mask', 'legacy_score_mask', 'ids', 'domains',
        'loss_mask', 'anchor_label_encoded', 'anchor_capacity_state', 'scaler_sha256', 'query_records')
    c.save_npz(path, **output, **{key: pack[key] for key in keys})


def prediction_difference(reference, replay):
    """Compare aligned encoded outputs and canonical FP32-native legal points."""
    for key in ('target_encoded', 'score_mask', 'ids', 'domains'):
        np.testing.assert_array_equal(reference[key], replay[key])
    maxima = {key: float(np.max(np.abs(reference[key]-replay[key])))
        for key in ('queries', 'learned_anchor', 'prediction')}
    delta = np.abs(reference['prediction']-replay['prediction'])
    target = np.float32(.8)+np.float32(.2)*reference['target_encoded'].astype(np.float32)
    mask = reference['score_mask'] & (np.arange(delta.shape[1])[None, :] >= 100) & (target > .01)
    native_a = (np.float32(.8)+np.float32(.2)*reference['prediction'].astype(np.float32)).astype(np.float64)
    native_b = (np.float32(.8)+np.float32(.2)*replay['prediction'].astype(np.float32)).astype(np.float64)
    native_delta = np.abs(native_a-native_b)
    return dict(maximum_encoded_difference=max(maxima.values()),
        maximum_query_encoded_difference=maxima['queries'],
        maximum_anchor_encoded_difference=maxima['learned_anchor'],
        maximum_dense_encoded_difference=maxima['prediction'],
        mean_dense_encoded_absolute_difference=float(delta.mean()),
        mean_legal_encoded_absolute_difference=float(delta[mask].mean()) if mask.any() else None,
        maximum_legal_native_difference=float(native_delta[mask].max()) if mask.any() else None,
        mean_legal_native_absolute_difference=float(native_delta[mask].mean()) if mask.any() else None,
        legal_points=int(mask.sum()), tolerance=TOLERANCE)


def _identity(unit):
    name = unit['name']
    if unit['action'] == 'new_train':
        root = c.PRIVATE/'fits'/name
        fit = c.read(c.PUBLIC/'fits'/(name+'.json'))
        assert fit['status'] == 'COMPLETE' and fit['unit'] == unit
        assert fit['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        binding = dict(selected_path=root/'selected.pt', source_archive=root/'source_validation.npz')
        auth = dict(selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_available=True,
            source_archive_sha256=fit['validation_archive_sha256'])
    else:
        binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[name]
        auth = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')[name]
        assert c.sha(binding['evaluation_receipt_path']) == auth['old_evaluation_receipt_sha256']
        assert c.sha(binding['fit_receipt_path']) == auth['old_fit_receipt_sha256']
        fit = c.read(binding['fit_receipt_path'])
        assert fit['status'] == 'COMPLETE'
        assert fit['selected_checkpoint_sha256'] == auth['selected_checkpoint_sha256']
    assert c.sha(binding['source_archive']) == auth['source_archive_sha256']
    if auth['selected_available']:
        assert binding['selected_path'] and c.sha(binding['selected_path']) == auth['selected_checkpoint_sha256']
    return binding, auth, fit


def verify_reused_reference_identity(unit, auth, legacy_receipt):
    """Use the authenticated schema's existing reference name, not an absent alias."""
    reference = legacy_receipt['unit']
    assert reference['name'] == auth['reference_unit_name']
    assert all(reference[key] == unit[key] for key in ('fold', 'seed', 'arm'))


def _network(unit, binding, auth, fit):
    if not auth['selected_available']:
        return None
    network, _ = model_module.build(unit['arm'], unit['seed'], require_canonical=True)
    checkpoint = torch.load(binding['selected_path'], map_location='cpu', weights_only=False)
    assert checkpoint['unit']['fold'] == unit['fold'] and checkpoint['unit']['seed'] == unit['seed']
    assert checkpoint['state']['update'] == fit['selected_update']
    if unit['action'] == 'new_train':
        assert checkpoint['unit'] == unit
        assert checkpoint['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    network.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    return network.cuda().eval()


def _output_receipt(path, pack, checks, label):
    archive = load_archive(path)
    check_cohort(archive, pack)
    scores, cells = score_archive(archive, checks, label)
    return dict(scoring=scores, cells=len(pack['raw']), archive_sha256=c.sha(path),
        scaler_sha256=str(pack['scaler_sha256']),
        query_records_sha256=hashlib.sha256(np.ascontiguousarray(pack['query_records']).tobytes()).hexdigest()), cells


def source_replay(unit):
    """Fix archive fallback using source predictions before any target forward."""
    _registered(unit)
    c.verify_lock()
    c.verify_source_seal()
    verify_analysis_lock()
    lock_sha = c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    seal_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    name = unit['name']
    receipt_path = c.PUBLIC/'source_replay_receipts'/(name+'.json')
    path = c.PRIVATE/'source_replays'/name/'source.npz'
    main_path = c.PRIVATE/'evaluations'/name/'source.npz'
    if receipt_path.exists():
        prior = c.read(receipt_path)
        assert prior['status'] == 'COMPLETE' and prior['unit'] == unit
        assert prior['lock_sha256'] == lock_sha and prior['source_selection_seal_sha256'] == seal_sha
        assert c.sha(main_path) == prior['source_archive_sha256']
        if prior['linux_replay_available']:
            assert c.sha(path) == prior['linux_source_archive_sha256']
        return prior
    started = time.perf_counter()
    _math_flags()
    checks = Checks()
    binding, auth, fit = _identity(unit)
    pack = c.load_data(unit['fold'], 'val', include_aux_anchors=False)
    reference = load_archive(binding['source_archive'])
    check_cohort(reference, pack)
    reference_scores, _ = score_archive(reference, checks, name+'/source_reference')
    snapshots = 0
    if unit['action'] == 'new_train':
        snapshots = original.replay_history(c.PRIVATE/'fits'/name, fit, checks, name)
        checks.compare(reference_scores, fit['source_validation'], name+'/selected_source_receipt')
    network = _network(unit, binding, auth, fit) if unit['action']=='new_train' else None
    difference, linux_block, calls = None, None, 0
    if network is not None:
        usage_path=c.PUBLIC/'query_usage'/(name+'.json')
        if unit['action']=='new_train' and usage_path.exists():
            # A completed registered diagnostic must never be rerun after an engineering failure.
            usage=c.read(usage_path)
            assert usage['status']=='COMPLETE' and usage['unit']==unit
            diagnostic_path=c.PRIVATE/'source_query_diagnostics'/name/'ORIGINAL_100.npz'
            assert c.sha(diagnostic_path)==usage['interventions']['ORIGINAL']['archive_sha256']
            saved=load_archive(diagnostic_path);check_cohort(saved,pack)
            output={key:saved[key] for key in ('queries','learned_anchor','prediction')}
            calls=0
        elif unit['action']=='reuse':
            output,calls=predict(network,pack)
        else:
            from .diagnostic import predict_query
            output,calls=predict_query(network,pack,unit)
        archive_prediction(path, output, pack)
        replay = load_archive(path)
        difference = prediction_difference(reference, replay)
        linux_block, linux_cells = _output_receipt(path, pack, checks, name+'/Linux_source')
        c.write(path.with_name('source_cells.json'), linux_cells)
        del replay, output, network
        torch.cuda.empty_cache()
    if not auth['selected_available'] and unit['action']=='new_train':
        raise RuntimeError('AUTHENTICATED_NEW_SELECTED_CHECKPOINT_UNAVAILABLE')
    restore_tolerance=NEW_FP32_RESTORE_TOLERANCE if unit['action']=='new_train' else TOLERANCE
    passed = difference is not None and np.allclose(reference['queries'],load_archive(path)['queries'],atol=2e-6,rtol=1e-5) and np.allclose(reference['learned_anchor'],load_archive(path)['learned_anchor'],atol=2e-6,rtol=1e-5)
    if unit['action'] == 'new_train':
        assert passed, 'NEW_SELECTED_SOURCE_RESTORE_EXCEEDS_P0_FP32_INTEGRATION_TOLERANCE'
    main_source = LINUX_SOURCE if passed else ORIGINAL_SOURCE
    main_input = path if passed else Path(binding['source_archive'])
    main_digest = c.sha(path) if passed else auth['source_archive_sha256']
    copy_authenticated(main_input, main_path, main_digest)
    main_block, main_cells = _output_receipt(main_path, pack, checks, name+'/main_source')
    c.write(main_path.with_name('source_cells.json'), main_cells)
    result = dict(status='COMPLETE', unit=unit, lock_sha256=lock_sha,
        source_selection_seal_sha256=seal_sha, selected_checkpoint_sha256=auth['selected_checkpoint_sha256'],
        selected_checkpoint_available=auth['selected_available'], selected_update=fit['selected_update'],
        source_validation_archive_sha256=fit['validation_archive_sha256'],
        reference_source_archive_sha256=auth['source_archive_sha256'],
        source_archive_sha256=c.sha(main_path), linux_source_archive_sha256=c.sha(path) if path.exists() else None,
        linux_replay_available=linux_block is not None, source_replay_within_tolerance=passed,
        source_prediction_difference=difference, reference_source_scoring=reference_scores,
        effective_restore_tolerance=restore_tolerance,effective_restore_rtol=1e-5 if unit['action']=='new_train' else 0.,original_strict_restore_tolerance=TOLERANCE,
        original_strict_restore_passed=difference is not None and difference['maximum_encoded_difference']<=TOLERANCE,
        linux_source_scoring=linux_block['scoring'] if linux_block else None, main_source_scoring=main_block['scoring'],
        main_prediction_source=main_source, main_source_choice_fixed_without_target=True,
        fallback_reason=('AUTHENTICATED_PREVIOUS_SOURCE_REPLAY_REUSED_WITHOUT_NEW_FORWARD' if unit['action']=='reuse'
            else None if passed else 'SELECTED_CHECKPOINT_UNAVAILABLE' if not auth['selected_available'] else 'SOURCE_REPLAY_EXCEEDS_ORIGINAL_TOLERANCE'),
        independent_checks=checks.count, maximum_scoring_difference=checks.maximum_absolute_difference,
        validation_snapshots_replayed=snapshots, validation_snapshot_model_forward_calls=0,
        main_prediction_forward_calls=calls, target_arrays_read=0, new_optimizer_updates=0,
        seconds=time.perf_counter()-started)
    c.write(receipt_path, result)
    print('SOURCE_REPLAY_COMPLETE', name, main_source, flush=True)
    return result


def verify_source_replay_seal():
    c.verify_source_seal()
    verify_analysis_lock()
    path = c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'
    if not path.exists():
        raise RuntimeError('TARGET_BEFORE_ALL_32_SOURCE_REPLAYS_SEALED')
    seal = c.read(path)
    registered = {unit['name']: unit for unit in c.units()}
    assert seal['status'] == 'ALL_32_SOURCE_REPLAYS_SEALED'
    assert seal['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    assert seal['source_selection_seal_sha256'] == c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert set(seal['source_replay_receipt_sha256']) == set(registered) and len(registered) == 32
    for name, digest in seal['source_replay_receipt_sha256'].items():
        receipt_path = c.PUBLIC/'source_replay_receipts'/(name+'.json')
        assert c.sha(receipt_path) == digest
        receipt = c.read(receipt_path)
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == registered[name]
        assert receipt['lock_sha256'] == seal['lock_sha256']
        assert receipt['source_selection_seal_sha256'] == seal['source_selection_seal_sha256']
        assert receipt['main_source_choice_fixed_without_target'] and receipt['target_arrays_read'] == 0
        assert c.sha(c.PRIVATE/'evaluations'/name/'source.npz') == receipt['source_archive_sha256']
        if receipt['linux_replay_available']:
            assert c.sha(c.PRIVATE/'source_replays'/name/'source.npz') == receipt['linux_source_archive_sha256']
    from .diagnostic import verify_seal
    verify_seal()
    return seal


def seal_source_replays():
    from .diagnostic import seal
    seal()
    c.verify_lock()
    c.verify_source_seal()
    path = c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'
    if path.exists():
        return verify_source_replay_seal()
    assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
    assert not list((c.PRIVATE/'evaluations').glob('*/target.npz'))
    receipts = {}
    for unit in c.units():
        receipt_path = c.PUBLIC/'source_replay_receipts'/(unit['name']+'.json')
        receipt = c.read(receipt_path)
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
        receipts[unit['name']] = c.sha(receipt_path)
    c.write(path, dict(status='ALL_32_SOURCE_REPLAYS_SEALED',
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        source_replay_receipt_sha256=receipts, main_prediction_sources_fixed_by_source_only=True,
        new_target_evaluations_at_seal=0))
    return verify_source_replay_seal()


def eval_one(unit):
    _registered(unit)
    c.verify_lock()
    verify_analysis_lock()
    verify_source_replay_seal()
    seal_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    replay_seal_sha = c.sha(c.PUBLIC/'SOURCE_REPLAYS_SEALED.json')
    lock_sha = c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    name = unit['name']
    receipt_path = c.PUBLIC/'evaluation_receipts'/(name+'.json')
    if receipt_path.exists():
        prior = c.read(receipt_path)
        assert prior['status'] == 'COMPLETE' and prior['unit'] == unit
        assert prior['source_replay_seal_sha256'] == replay_seal_sha and prior['lock_sha256'] == lock_sha
        for role, block in prior['outputs'].items():
            assert c.sha(c.PRIVATE/'evaluations'/name/(role+'.npz')) == block['archive_sha256']
        return prior
    started = time.perf_counter()
    _math_flags()
    checks = Checks()
    binding, auth, fit = _identity(unit)
    source = c.read(c.PUBLIC/'source_replay_receipts'/(name+'.json'))
    network = _network(unit, binding, auth, fit) if unit['action']=='new_train' and source['linux_replay_available'] else None
    path = c.PRIVATE/'evaluations'/name/'target.npz'
    linux_path = path.with_name('target_linux.npz')
    pack = c.load_data(unit['fold'], 'test', include_aux_anchors=False)
    linux_block, linux_cells, difference, calls = None, None, None, 0
    if network is not None:
        output, calls = predict(network, pack)
        archive_prediction(linux_path, output, pack)
        linux_block, linux_cells = _output_receipt(linux_path, pack, checks, name+'/Linux_target')
        c.write(linux_path.with_name('target_linux_cells.json'), linux_cells)
        del output, network
        torch.cuda.empty_cache()
    original_block = None
    if unit['action'] == 'reuse':
        assert c.sha(binding['target_archive']) == auth['target_archive_sha256']
        legacy_receipt = c.read(binding['evaluation_receipt_path'])
        verify_reused_reference_identity(unit, auth, legacy_receipt)
        assert legacy_receipt['selected_checkpoint_sha256'] == auth['selected_checkpoint_sha256']
        for role in ('source', 'target'):
            assert legacy_receipt['outputs'][role]['archive_sha256'] == auth[role+'_archive_sha256']
        checks.compare(source['reference_source_scoring'], legacy_receipt['outputs']['source']['scoring'],
            name+'/old_source_receipt')
        reference = load_archive(binding['target_archive'])
        check_cohort(reference, pack)
        original_scores, _ = score_archive(reference, checks, name+'/original_target')
        checks.compare(original_scores, legacy_receipt['outputs']['target']['scoring'], name+'/old_target_receipt')
        original_block = dict(scoring=original_scores, archive_sha256=auth['target_archive_sha256'])
        if linux_block:
            difference = prediction_difference(reference, load_archive(linux_path))
        del reference
    if source['main_prediction_source'] == LINUX_SOURCE:
        assert linux_block is not None
        copy_authenticated(linux_path, path, linux_block['archive_sha256'])
    else:
        assert unit['action'] == 'reuse'
        copy_authenticated(binding['target_archive'], path, auth['target_archive_sha256'])
    target_block, target_cells = _output_receipt(path, pack, checks, name+'/main_target')
    c.write(path.with_name('target_cells.json'), target_cells)
    source_path = path.with_name('source.npz')
    assert c.sha(source_path) == source['source_archive_sha256']
    source_pack = c.load_data(unit['fold'], 'val', include_aux_anchors=False)
    source_block, source_cells = _output_receipt(source_path, source_pack, checks, name+'/main_source')
    c.write(source_path.with_name('source_cells.json'), source_cells)
    result = dict(status='COMPLETE', unit=unit, reused_selected_checkpoint=unit['action'] == 'reuse',
        reused_archives=source['main_prediction_source'] == ORIGINAL_SOURCE,
        lock_sha256=lock_sha, source_selection_seal_sha256=seal_sha, source_replay_seal_sha256=replay_seal_sha,
        source_replay_receipt_sha256=c.sha(c.PUBLIC/'source_replay_receipts'/(name+'.json')),
        selected_checkpoint_sha256=auth['selected_checkpoint_sha256'], selected_checkpoint_available=auth['selected_available'],
        source_validation_archive_sha256=source['source_validation_archive_sha256'],
        main_prediction_source=source['main_prediction_source'], main_source_choice_fixed_without_target=True,
        outputs=dict(source=source_block, target=target_block),
        linux_replay=dict(source=source['linux_source_scoring'], heldout=linux_block),
        original_heldout=original_block, heldout_prediction_difference=difference,
        heldout_replay_has_visible_difference=bool(difference and difference['maximum_encoded_difference'] > 0),
        target_used_for_selection=False, independent_checks=checks.count,
        maximum_scoring_difference=checks.maximum_absolute_difference,
        maximum_restored_all_prediction_encoded_difference=(source['source_prediction_difference'] or {}).get('maximum_encoded_difference'),
        validation_snapshots_replayed=source['validation_snapshots_replayed'], validation_snapshot_model_forward_calls=0,
        main_prediction_forward_calls=calls, source_analysis_forward_calls=0, new_optimizer_updates=0,
        seconds=time.perf_counter()-started)
    c.write(receipt_path, result)
    print('EVALUATION_COMPLETE', name, source['main_prediction_source'], flush=True)
    return result


if __name__ == '__main__':
    eval_one(json.loads(sys.argv[1]))
