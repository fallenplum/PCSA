"""Restore the source-selected model and independently replay saved arrays."""
import argparse
import gc
import time
import numpy as np
import torch
from . import common as c
from .model import build
from .io import predict, archive_prediction, ARCHIVE_FIELDS
from scripts.signal_only_4lodo_epo.train import state_hash
from scripts.signal_only_4lodo_epo import metrics
from scripts.viq10lodo_baseline_repair.evaluate import independent_score, cohort_checks
from scripts.mamba_flow_fair_confirmation.replay import Checks


def load_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def selected_model(unit):
    c.verify_lock()
    receipt_path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
    fit = c.read(receipt_path)
    assert fit['status'] == 'COMPLETE' and fit['unit'] == unit
    assert fit['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    assert fit['selected_update'] > 0
    path = c.PRIVATE / 'fits' / unit['name'] / 'selected.pt'
    assert c.sha(path) == fit['selected_checkpoint_sha256']
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['unit'] == unit and saved['state']['update'] == fit['selected_update']
    assert saved['initial_state_sha256'] == fit['build']['initial_state_sha256']
    model, metadata = build(unit['arm'], unit['seed'])
    assert metadata['initial_state_sha256'] == fit['build']['initial_state_sha256']
    model.load_state_dict(saved['model'], strict=True)
    return model.cuda().eval(), fit, state_hash(saved['model'])


def replay_source(unit):
    path = c.PUBLIC / 'source_replay_receipts' / (unit['name'] + '.json')
    if path.exists():
        old = c.read(path)
        assert old['status'] == 'COMPLETE_SOURCE_ONLY' and old['unit'] == unit
        assert c.sha(c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz') == old['outputs']['source']['archive_sha256']
        return old
    model, fit, model_sha = selected_model(unit)
    root = c.PRIVATE / 'fits' / unit['name']
    pack = c.load_data(unit['fold'], 'val', include_aux_anchors=False)
    checks = Checks()
    history = c.read(root / 'history.json')
    assert len(history) == fit['validation_count']
    best, best_update, stale = float('inf'), None, 0
    from scripts.mamba_flow_fair_confirmation.train import update_selection
    for row in history:
        archive_path = root / row['validation_archive_path']
        assert c.sha(archive_path) == row['validation_archive_sha256']
        archive = load_archive(archive_path)
        cohort_checks(archive, pack)
        scores, _ = independent_score(archive, checks, unit['name'] + '/candidate')
        checks.compare(scores, row['source_validation'], 'source_candidate_metrics')
        best, best_update, stale, improved = update_selection(scores['full']['point_MAPE'], row['update'],
            best, best_update, stale, fit['configuration'])
        assert improved == row['selected'] and stale == row['stale']
    assert best_update == fit['selected_update'] and history[-1]['update'] == fit['successful_updates']
    assert fit['successful_updates'] <= 4000
    assert fit['cap_reached'] or fit['patience_reached']
    assert len(list((root / 'steps').glob('*.json'))) == fit['attempts']
    output = predict(model, pack, microbatch=8)
    stored = load_archive(root / 'source_validation.npz')
    for key in ('queries', 'learned_anchor', 'prediction'):
        np.testing.assert_allclose(output[key], stored[key], rtol=0, atol=1e-10)
    archive = dict(output, **{key: pack[key] for key in ARCHIVE_FIELDS})
    scores, _ = independent_score(archive, checks, unit['name'] + '/restored')
    checks.compare(scores, fit['source_validation'], 'source_selected_metrics')
    target = c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz'
    archive_prediction(target, output, pack)
    receipt = dict(status='COMPLETE_SOURCE_ONLY', unit=unit,
        lock_sha256=fit['lock_sha256'], fit_receipt_sha256=c.sha(c.PUBLIC / 'fits' / (unit['name'] + '.json')),
        selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_update=fit['selected_update'],
        selected_model_state_sha256=model_sha, validation_candidates_replayed=len(history),
        target_scored=False, target_used_for_selection=False, new_optimizer_updates=0,
        source_validation=scores, outputs=dict(source=dict(archive_sha256=c.sha(target), metrics=scores)), unix=time.time())
    c.write(path, receipt)
    del model, pack
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def seal_source():
    c.verify_lock()
    fits, replays = {}, {}
    for unit in c.units():
        fit_path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
        replay_path = c.PUBLIC / 'source_replay_receipts' / (unit['name'] + '.json')
        fit, replay = c.read(fit_path), c.read(replay_path)
        assert fit['status'] == 'COMPLETE' and replay['status'] == 'COMPLETE_SOURCE_ONLY'
        assert replay['fit_receipt_sha256'] == c.sha(fit_path)
        assert replay['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
        assert replay['selected_update'] == fit['selected_update']
        fits[unit['name']], replays[unit['name']] = c.sha(fit_path), c.sha(replay_path)
    seal = dict(status='ALL_30_SOURCE_SELECTIONS_AND_REPLAYS_SEALED',
        lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), fit_receipt_sha256=fits,
        source_replay_sha256=replays, target_scored=False, target_used_for_selection=False,
        new_optimizer_updates=0)
    path = c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'
    if path.exists():
        assert c.read(path) == seal
    else:
        c.write(path, seal)
    return c.sha(path)


def evaluate_target(unit):
    c.verify_source_seal()
    seal_sha = c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    path = c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
    if path.exists():
        receipt = c.read(path)
        assert receipt['status'] == 'COMPLETE' and receipt['source_selection_seal_sha256'] == seal_sha
        assert c.sha(c.PRIVATE / 'evaluations' / unit['name'] / 'target.npz') == receipt['outputs']['target']['archive_sha256']
        return receipt
    model, fit, model_sha = selected_model(unit)
    pack = c.load_data(unit['fold'], 'test', include_aux_anchors=False)
    output = predict(model, pack, microbatch=8)
    target = c.PRIVATE / 'evaluations' / unit['name'] / 'target.npz'
    archive_prediction(target, output, pack)
    archive = load_archive(target)
    checks = Checks()
    cohort_checks(archive, pack)
    scores, _ = independent_score(archive, checks, unit['name'] + '/target')
    old_scores, _ = metrics.score(output['prediction'], pack['target_encoded'], pack['score_mask'], pack['domains'], pack['ids'])
    checks.compare(scores, old_scores, 'independent_target_metrics')
    receipt = dict(status='COMPLETE', unit=unit, target_used_for_selection=False,
        source_selection_seal_sha256=seal_sha, lock_sha256=fit['lock_sha256'],
        selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_update=fit['selected_update'],
        selected_model_state_sha256=model_sha, source_validation=fit['source_validation'],
        outputs=dict(target=dict(archive_sha256=c.sha(target), metrics=scores)),
        new_optimizer_updates=0, inference_cost=model.last_inference_cost, unix=time.time())
    c.write(path, receipt)
    del model, pack
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('source', 'seal', 'target'), required=True)
    parser.add_argument('--name')
    args = parser.parse_args()
    if args.phase == 'seal':
        print(seal_source(), flush=True)
    else:
        unit = next(row for row in c.units() if row['name'] == args.name)
        replay_source(unit) if args.phase == 'source' else evaluate_target(unit)


if __name__ == '__main__':
    main()
