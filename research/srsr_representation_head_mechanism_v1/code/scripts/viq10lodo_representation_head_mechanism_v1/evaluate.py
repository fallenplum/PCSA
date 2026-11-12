"""Independent source replay, all-source sealing and gated target evaluation."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path, PurePosixPath
import time

import numpy as np
import torch

from . import common as c
from . import io
from scripts.mamba_flow_fair_confirmation.replay import Checks, independent_scores, interpolate
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import state_hash


load_archive = io.load_archive
predict = io.predict
archive_prediction = io.archive_prediction
ARCHIVE_FIELDS = io.ARCHIVE_FIELDS
SOURCE_SEAL_STATUS = 'ALL360_SOURCE_FITS_AND_A_PROBES_SEALED'
A_SOURCE_STATUS = 'ALL900_SOURCE_ANCHOR_PROBES_COMPLETE'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cohort_checks(archive, pack):
    for key in ARCHIVE_FIELDS:
        np.testing.assert_array_equal(archive[key], pack[key])
    for key in io.OPTIONAL_SUPERVISION_FIELDS:
        require((key in archive) == (key in pack), 'OPTIONAL_SUPERVISION_SCHEMA_CHANGED_' + key)
        if key in archive:
            np.testing.assert_array_equal(archive[key], pack[key])
    io.validate_output(archive, len(pack['ids']))
    np.testing.assert_array_equal(archive['prediction'], interpolate(archive['queries']))


def independent_score(archive, checks, label):
    scores, cells = independent_scores(archive, return_cells=True)
    actual, actual_cells = metrics.score(archive['prediction'], archive['target_encoded'],
        archive['score_mask'], archive['domains'], archive['ids'])
    checks.compare(actual, scores, label + '/independent_scores')
    checks.compare(actual_cells, cells, label + '/independent_cells')
    return scores, cells


def _fit(unit):
    require(unit in c.units(), 'REGISTERED_NEW_NEURAL_UNIT_REQUIRED')
    path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
    fit = c.read(path)
    require(fit['status'] == 'COMPLETE' and fit['unit'] == unit, 'COMPLETE_SOURCE_FIT_REQUIRED')
    require(fit['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), 'FIT_LOCK_IDENTITY_CHANGED')
    require(fit['selected_update'] > 0 and fit['selected_update'] <= fit['successful_updates'] <= 4000,
            'SOURCE_SELECTED_SUCCESSFUL_UPDATE_CONTRACT_CHANGED')
    checkpoint = c.PRIVATE / 'fits' / unit['name'] / 'selected.pt'
    require(c.sha(checkpoint) == fit['selected_checkpoint_sha256'], 'SELECTED_CHECKPOINT_SHA_CHANGED')
    return fit, path, checkpoint


def selected_model(unit, device='cuda'):
    c.verify_lock()
    io.math_flags()
    fit, _, path = _fit(unit)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    require(saved['unit'] == unit and saved['state']['update'] == fit['selected_update'],
            'SAVED_SELECTED_UNIT_OR_UPDATE_CHANGED')
    require(saved['initial_state_sha256'] == fit['build']['initial_state_sha256'],
            'SAVED_INITIALIZATION_BINDING_CHANGED')
    from .train import initialized_model
    network, metadata = initialized_model(unit)
    require(metadata['initial_state_sha256'] == fit['build']['initial_state_sha256'],
            'RESTORED_UNTRAINED_INITIALIZER_CHANGED')
    network.load_state_dict(saved['model'], strict=True)
    expected = state_hash(saved['model'])
    network = network.to(device).eval()
    require(state_hash(network.state_dict()) == expected, 'RESTORED_SELECTED_MODEL_STATE_CHANGED')
    return network, fit, expected


def _load_pack(unit, role):
    return c.load_data(unit['fold'], role, arm=unit['arm'], seed=unit['seed'],
                       encoder=unit.get('encoder'), include_aux_anchors=False)


def _source_receipt(unit, fit):
    path = c.PUBLIC / 'source_replay_receipts' / (unit['name'] + '.json')
    replay = c.read(path)
    require(replay['status'] == 'COMPLETE_SOURCE_ONLY' and replay['unit'] == unit
            and replay['target_scored'] is False and replay['target_used_for_selection'] is False
            and replay['new_optimizer_updates'] == 0, 'CERTIFIED_SOURCE_ONLY_REPLAY_REQUIRED')
    fit_path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
    require(replay['fit_receipt_sha256'] == c.sha(fit_path)
            and replay['lock_sha256'] == fit['lock_sha256']
            and replay['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
            and replay['selected_update'] == fit['selected_update']
            and replay['evaluator_sha256'] == c.sha(Path(__file__)),
            'SOURCE_REPLAY_BINDING_CHANGED')
    require(replay['validation_candidates_replayed'] == fit['validation_count']
            and replay['independent_checks'] > 0, 'SOURCE_REPLAY_CANDIDATES_INCOMPLETE')
    source_path = c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz'
    require(c.sha(source_path) == replay['outputs']['source']['archive_sha256'],
            'SOURCE_REPLAY_ARCHIVE_SHA_CHANGED')
    return replay, path


def replay_source(unit, device='cuda'):
    c.verify_lock()
    io.math_flags()
    directory = c.PRIVATE / 'evaluations' / unit['name']
    directory.mkdir(parents=True, exist_ok=True)
    with c.process_lock(directory / 'source_replay.lock'):
        fit, fit_path, _ = _fit(unit)
        receipt_path = c.PUBLIC / 'source_replay_receipts' / (unit['name'] + '.json')
        if receipt_path.exists():
            return _source_receipt(unit, fit)[0]
        network, restored_fit, selected_state_sha = selected_model(unit, device=device)
        require(fit == restored_fit, 'SOURCE_FIT_CHANGED_DURING_RESTORE')
        root = c.PRIVATE / 'fits' / unit['name']
        require(c.sha(root / 'history.json') == fit['history_sha256'], 'SOURCE_HISTORY_SHA_CHANGED')
        require(c.sha(root / 'source_validation.npz') == fit['validation_archive_sha256'],
                'SELECTED_SOURCE_ARRAY_SHA_CHANGED')
        pack = _load_pack(unit, 'val')
        history = c.read(root / 'history.json')
        require(len(history) == fit['validation_count'] and bool(history), 'SOURCE_HISTORY_INCOMPLETE')
        checks = Checks()
        best, best_update, stale = float('inf'), None, 0
        from scripts.mamba_flow_fair_confirmation.train import update_selection
        for index, row in enumerate(history):
            require(row['update'] == (index + 1) * 100, 'SOURCE_VALIDATION_CADENCE_CHANGED')
            path = root / row['validation_archive_path']
            require(path.resolve().is_relative_to((root / 'validations').resolve()),
                    'VALIDATION_CANDIDATE_OUTSIDE_OWN_UNIT')
            require(c.sha(path) == row['validation_archive_sha256'], 'SOURCE_CANDIDATE_SHA_CHANGED')
            archive = io.load_candidate(path, pack)
            cohort_checks(archive, pack)
            scores, _ = independent_score(archive, checks, unit['name'] + '/candidate')
            checks.compare(scores, row['source_validation'], 'candidate_native_metrics')
            best, best_update, stale, improved = update_selection(scores['full']['point_MAPE'],
                row['update'], best, best_update, stale, fit['configuration'])
            require(improved == row['selected'] and stale == row['stale'],
                    'SOURCE_SELECTION_OR_PATIENCE_REPLAY_CHANGED')
        require(best_update == fit['selected_update']
                and history[-1]['update'] == fit['successful_updates'], 'SOURCE_SELECTED_OR_FINAL_UPDATE_CHANGED')
        require(fit['cap_reached'] or fit['patience_reached'], 'REGISTERED_STOP_CONDITION_NOT_REACHED')
        require(len(list((root / 'steps').glob('*.json'))) == fit['attempts'], 'SOURCE_COMMIT_LEDGER_INCOMPLETE')
        output = predict(network, pack, device=device, microbatch=8)
        stored = load_archive(root / 'source_validation.npz')
        cohort_checks(stored, pack)
        for key in ('queries', 'learned_anchor', 'prediction'):
            np.testing.assert_array_equal(output[key], stored[key])
        require(state_hash(network.state_dict()) == selected_state_sha,
                'SELECTED_MODEL_WEIGHTS_OR_BUFFERS_CHANGED_IN_SOURCE_FORWARD')
        archive = dict(output, **{key: pack[key] for key in ARCHIVE_FIELDS})
        archive.update({key: pack[key] for key in io.OPTIONAL_SUPERVISION_FIELDS if key in pack})
        scores, _ = independent_score(archive, checks, unit['name'] + '/restored')
        checks.compare(scores, fit['source_validation'], 'selected_source_native_metrics')
        destination = directory / 'source.npz'
        archive_prediction(destination, output, pack)
        _, supervision_sha, _ = io.supervision_reference(pack)
        receipt = dict(status='COMPLETE_SOURCE_ONLY', unit=unit, lock_sha256=fit['lock_sha256'],
            fit_receipt_sha256=c.sha(fit_path), evaluator_sha256=c.sha(Path(__file__)),
            selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_update=fit['selected_update'],
            selected_model_state_sha256=selected_state_sha, validation_candidates_replayed=len(history),
            compact_validation_candidates=True, supervision_archive_sha256=supervision_sha,
            independent_checks=checks.count, maximum_scoring_difference=checks.maximum_absolute_difference,
            selected_source_restore_bitwise_equal=True, source_validation=scores,
            outputs=dict(source=dict(archive_sha256=c.sha(destination), metrics=scores)),
            target_scored=False, target_used_for_selection=False, new_optimizer_updates=0,
            numerical_backend=network.last_inference_cost['numerical_backend'], unix=time.time())
        c.write(receipt_path, receipt)
        del network, pack
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
        return receipt


def _a_source_certificate(verify_artifacts=True):
    path = c.PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json'
    certificate = c.read(path)
    require(certificate['status'] == A_SOURCE_STATUS
            and certificate['probe_fits_completed'] == 900 and certificate['contexts'] == 90
            and certificate['target_used_for_selection'] is False,
            'ALL900_SOURCE_PROBE_FITS_REQUIRED')
    artifacts = certificate['artifact_sha256']
    require(isinstance(artifacts, dict) and bool(artifacts), 'SOURCE_PROBE_ARTIFACT_IDENTITIES_REQUIRED')
    for relative, expected in artifacts.items():
        parsed = PurePosixPath(relative)
        require(not parsed.is_absolute() and '..' not in parsed.parts and '\\' not in relative
                and ':' not in relative, 'ROOT_RELATIVE_SOURCE_PROBE_ARTIFACT_REQUIRED')
        if verify_artifacts:
            artifact = c.ROOT / Path(*parsed.parts)
            require(artifact.resolve().is_relative_to(c.ROOT.resolve()) and c.sha(artifact) == expected,
                    'SOURCE_PROBE_ARTIFACT_SHA_CHANGED')
    return certificate, path


def seal_source():
    c.verify_lock()
    c.PRIVATE.mkdir(parents=True, exist_ok=True)
    with c.process_lock(c.PRIVATE / 'source_selection_seal.lock'):
        probes, probe_path = _a_source_certificate()
        fits, replays = {}, {}
        registered = c.units()
        require(len(registered) == 360, 'EXACT360_SOURCE_NEURAL_FITS_REQUIRED')
        for unit in registered:
            fit, fit_path, _ = _fit(unit)
            replay, replay_path = _source_receipt(unit, fit)
            fits[unit['name']], replays[unit['name']] = c.sha(fit_path), c.sha(replay_path)
        seal = dict(status=SOURCE_SEAL_STATUS, lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
            fit_receipt_sha256=fits, source_replay_sha256=replays,
            a_source_probes_sha256=c.sha(probe_path), analytic_probe_fits=900,
            analytic_probe_contexts=90, analytic_probe_artifacts=len(probes['artifact_sha256']),
            new_source_fits=360, target_scored=False, target_used_for_selection=False,
            new_optimizer_updates=0)
        path = c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'
        if path.exists():
            require(c.read(path) == seal, 'EXISTING_SOURCE_SELECTION_SEAL_CHANGED')
        else:
            c.write(path, seal)
        return c.sha(path)


def evaluate_target(unit, device='cuda'):
    seal = c.verify_source_seal()
    probes, probe_path = _a_source_certificate(verify_artifacts=False)
    require(seal['a_source_probes_sha256'] == c.sha(probe_path), 'SOURCE_PROBE_SEAL_BINDING_CHANGED')
    require(probes['probe_fits_completed'] == seal['analytic_probe_fits'], 'SEALED_PROBE_FIT_COUNT_CHANGED')
    seal_sha = c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    directory = c.PRIVATE / 'evaluations' / unit['name']
    directory.mkdir(parents=True, exist_ok=True)
    with c.process_lock(directory / 'target_evaluation.lock'):
        fit, _, _ = _fit(unit)
        source, source_path = _source_receipt(unit, fit)
        require(seal['fit_receipt_sha256'][unit['name']] ==
                c.sha(c.PUBLIC / 'fits' / (unit['name'] + '.json'))
                and seal['source_replay_sha256'][unit['name']] == c.sha(source_path),
                'SOURCE_SELECTED_UNIT_NOT_IN_COMPLETE_SEAL')
        receipt_path = c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
        if receipt_path.exists():
            receipt = c.read(receipt_path)
            require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
                    and receipt['source_selection_seal_sha256'] == seal_sha
                    and receipt['lock_sha256'] == fit['lock_sha256']
                    and receipt['evaluator_sha256'] == c.sha(Path(__file__))
                    and receipt['source_replay_receipt_sha256'] == c.sha(source_path)
                    and receipt['a_source_probes_sha256'] == seal['a_source_probes_sha256']
                    and receipt['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
                    and receipt['selected_update'] == fit['selected_update']
                    and receipt['selected_model_state_sha256'] == source['selected_model_state_sha256']
                    and receipt['new_optimizer_updates'] == 0
                    and receipt['target_used_for_selection'] is False,
                    'EXISTING_TARGET_EVALUATION_BINDING_CHANGED')
            require(c.sha(directory / 'target.npz') == receipt['outputs']['target']['archive_sha256'],
                    'EXISTING_TARGET_ARCHIVE_SHA_CHANGED')
            return receipt
        network, restored_fit, selected_state_sha = selected_model(unit, device=device)
        require(fit == restored_fit and selected_state_sha == source['selected_model_state_sha256'],
                'TARGET_SOURCE_SELECTED_WEIGHTS_DIFFER')
        pack = _load_pack(unit, 'test')
        output = predict(network, pack, device=device, microbatch=8)
        require(state_hash(network.state_dict()) == selected_state_sha,
                'SELECTED_WEIGHTS_OR_BUFFERS_CHANGED_IN_TARGET_FORWARD')
        destination = directory / 'target.npz'
        archive_prediction(destination, output, pack)
        archive = load_archive(destination)
        cohort_checks(archive, pack)
        checks = Checks()
        scores, _ = independent_score(archive, checks, unit['name'] + '/target')
        receipt = dict(status='COMPLETE', unit=unit, lock_sha256=fit['lock_sha256'],
            evaluator_sha256=c.sha(Path(__file__)), source_selection_seal_sha256=seal_sha,
            source_replay_receipt_sha256=c.sha(source_path), a_source_probes_sha256=c.sha(probe_path),
            selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_update=fit['selected_update'],
            selected_model_state_sha256=selected_state_sha, source_validation=fit['source_validation'],
            outputs=dict(target=dict(archive_sha256=c.sha(destination), metrics=scores)),
            independent_checks=checks.count, maximum_scoring_difference=checks.maximum_absolute_difference,
            new_optimizer_updates=0, target_used_for_selection=False,
            inference_cost=network.last_inference_cost, unix=time.time())
        c.write(receipt_path, receipt)
        del network, pack
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('source', 'seal', 'target', 'all'), required=True)
    parser.add_argument('--name')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.phase == 'seal':
        print(seal_source(), flush=True)
        return
    if args.phase == 'all':
        seal_source()
        for unit in c.units():
            evaluate_target(unit, device=args.device)
        return
    require(args.name is not None, 'REGISTERED_UNIT_NAME_REQUIRED')
    unit = next(row for row in c.units() if row['name'] == args.name)
    if args.phase == 'source':
        replay_source(unit, device=args.device)
    else:
        evaluate_target(unit, device=args.device)


if __name__ == '__main__':
    main()
