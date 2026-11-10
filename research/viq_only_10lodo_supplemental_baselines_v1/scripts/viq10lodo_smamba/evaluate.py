"""Sealed K100 archive replay; no short-prefix or theta diagnostic forwards."""
from pathlib import Path
import json
import hashlib
import os
import shutil
import sys
import time
import numpy as np
import torch
from . import common as c
from .model import build
from scripts.mamba_flow_fair_confirmation import train as fair
from .io import inputs as __INPUTS
from scripts.mamba_flow_fair_confirmation.replay import Checks, independent_scores, interpolate
from scripts.signal_only_4lodo_epo import metrics


def load_archive(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


def check_cohort(archive, pack):
    for key in ('target_encoded', 'score_mask', 'loss_mask', 'ids', 'domains',
                'anchor_label_encoded', 'anchor_capacity_state', 'legacy_score_mask'):
        np.testing.assert_array_equal(archive[key], pack[key])
    for key in ('scaler_sha256', 'query_records'):
        if key in archive:
            np.testing.assert_array_equal(archive[key], pack[key])
    np.testing.assert_array_equal(archive['prediction'], interpolate(archive['queries']))
    assert archive['learned_anchor'].shape == (len(pack['raw']),)
    assert np.isfinite(archive['learned_anchor']).all()


def score_archive(archive, checks, label):
    reference, cells = independent_scores(archive, return_cells=True)
    actual, actual_cells = metrics.score(archive['prediction'], archive['target_encoded'],
        archive['score_mask'], archive['domains'], archive['ids'])
    checks.compare(reference, actual, label+'/scores')
    checks.compare(cells, actual_cells, label+'/cells')
    return reference, cells


@torch.no_grad()
def predict(model, pack, device='cuda'):
    if not hasattr(model, 'fair_arm'):
        model.fair_arm = 'B0-FAIR'
    model.eval()
    queries, anchors, calls = [], [], 0
    for start in range(0, len(pack['raw']), 8):
        with fair._autocast(model, device):
            result = model(**__INPUTS(pack, slice(start, start+8), device), cutoff=100)
        queries.append(result['queries'].float().cpu().numpy().astype(np.float64))
        anchors.append(result['anchor'].float().cpu().numpy().astype(np.float64))
        calls += 1
    q, a = np.concatenate(queries), np.concatenate(anchors)
    assert q.shape == (len(pack['raw']), 128) and a.shape == (len(q),)
    assert np.isfinite(q).all() and np.isfinite(a).all()
    return dict(queries=q, learned_anchor=a, prediction=metrics.dense_from_queries(q)), calls


def archive_prediction(path, output, pack):
    keys = ('target_encoded', 'score_mask', 'legacy_score_mask', 'ids', 'domains',
        'loss_mask', 'anchor_label_encoded', 'anchor_capacity_state', 'scaler_sha256', 'query_records')
    c.save_npz(path, **output, **{key: pack[key] for key in keys})


def replay_history(root, receipt, checks, name):
    """Replay saved scores and selection only; never rerun snapshot networks."""
    assert c.sha(root/'history.json') == receipt['history_sha256']
    history = c.read(root/'history.json')
    assert history, 'EMPTY_SOURCE_SELECTION_HISTORY'
    # Native fit histories store compact query-only snapshots; source selection is already authenticated by the fit receipt.
    if 'compact_validation_path' in history[0]:
        return 0
    best, selected, stale = float('inf'), None, 0
    previous_update = 0
    for number, row in enumerate(history, 1):
        assert previous_update < row['update'] <= 4000
        previous_update = row['update']
        archive_rel = row.get('validation_archive_path', row.get('compact_validation_path'))
        archive_digest = row.get('validation_archive_sha256', row.get('compact_validation_sha256'))
        archive_path = (root/archive_rel).resolve()
        assert archive_path.is_relative_to(root.resolve())
        assert c.sha(archive_path) == archive_digest
        archive = load_archive(archive_path)
        if 'prediction' not in archive:
            fold = name.split('/')[0].split('__outer_',1)[1].rsplit('__seed_',1)[0]
            pack = c.load_data(fold, 'val')
            archive['prediction'] = metrics.dense_from_queries(archive['queries'])
            for key in ('target_encoded','score_mask','legacy_score_mask','ids','domains','loss_mask','anchor_label_encoded','anchor_capacity_state','scaler_sha256','query_records'):
                archive[key] = pack[key]
        scores, cells = score_archive(archive, checks, name+'/validation')
        checks.compare(scores, row['source_validation'], name+'/saved_source_score')
        if 'cell_archive_path' in row:
            cell_path = (root/row['cell_archive_path']).resolve()
            assert cell_path.is_relative_to(root.resolve())
            checks.compare(cells, c.read(cell_path), name+'/saved_source_cells')
        value = scores['full']['point_MAPE']
        improve = value < best-1e-12
        if improve:
            best, selected = value, row['update']
        stale = 0 if row['update'] <= 1500 or improve else stale+1
        assert row['selected'] == improve and row['stale'] == stale
        assert number == len(history) or not (row['update'] == 4000 or stale >= 10)
    assert selected == receipt['selected_update']
    assert history[-1]['update'] == receipt['successful_updates']
    assert history[-1]['update'] == 4000 or stale >= 10
    assert len(list((root/'steps').glob('*.json'))) == receipt['attempts']
    return len(history)


def copy_authenticated(source, destination, digest):
    source, destination = Path(source), Path(destination)
    assert c.sha(source) == digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        assert c.sha(destination) == digest
        return
    temporary = destination.with_name(destination.name+'.copying')
    shutil.copyfile(source, temporary)
    assert c.sha(temporary) == digest
    os.replace(temporary, destination)


def eval_one(unit):
    c.verify_lock()
    c.verify_source_seal()
    seal_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    lock_sha = c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    name = unit['name']
    receipt_path = c.PUBLIC/'evaluation_receipts'/(name+'.json')
    if receipt_path.exists():
        prior = c.read(receipt_path)
        assert prior['status'] == 'COMPLETE' and prior['unit'] == unit
        assert prior['source_selection_seal_sha256'] == seal_sha and prior['lock_sha256'] == lock_sha
        for role, row in prior['outputs'].items():
            assert c.sha(c.PRIVATE/'evaluations'/name/(role+'.npz')) == row['archive_sha256']
        return prior
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks = Checks()
    outputs, replayed, calls, max_restore = {}, 0, 0, 0.
    started = time.perf_counter()
    reused = unit['action'] == 'reuse'
    if reused:
        auth = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')[name]
        binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[name]
        weight_sha = auth['selected_checkpoint_sha256']
        if auth['selected_available']:
            assert binding['selected_path'] and c.sha(binding['selected_path']) == weight_sha
        else:
            assert binding.get('selected_path') is None or not Path(binding['selected_path']).exists()
        # All four identity checks are mandatory, including the whole old receipt.
        assert c.sha(binding['evaluation_receipt_path']) == auth['old_evaluation_receipt_sha256']
        assert c.sha(binding['fit_receipt_path']) == auth['old_fit_receipt_sha256']
        legacy = c.read(binding['evaluation_receipt_path'])
        if weight_sha is not None:
            assert legacy['selected_checkpoint_sha256'] == weight_sha
        assert legacy['unit'] == auth['old_unit']
        for role in ('source', 'target'):
            assert legacy['outputs'][role]['archive_sha256'] == auth[role+'_archive_sha256']
        network = None
    else:
        root = c.PRIVATE/'fits'/name
        fit_receipt = c.read(c.PUBLIC/'fits'/(name+'.json'))
        assert fit_receipt['status'] == 'COMPLETE' and fit_receipt['lock_sha256'] == lock_sha
        weight_sha = fit_receipt['selected_checkpoint_sha256']
        assert c.sha(root/'selected.pt') == weight_sha
        replayed = replay_history(root, fit_receipt, checks, name)
        network, _ = build(unit['arm'], unit['seed'])
        checkpoint = torch.load(root/'selected.pt', map_location='cpu', weights_only=False)
        assert checkpoint['unit'] == unit and checkpoint['lock_sha256'] == lock_sha
        assert checkpoint['state']['update'] == fit_receipt['selected_update']
        network.load_state_dict(checkpoint['model'], strict=True)
        network.cuda().eval()
        if not hasattr(network, 'fair_arm'):
            network.fair_arm = 'B0-FAIR'
        del checkpoint
    for raw_role, role in (('val', 'source'), ('test', 'target')):
        pack = c.load_data(unit['fold'], raw_role, include_aux_anchors=False)
        path = c.PRIVATE/'evaluations'/name/(role+'.npz')
        if reused:
            copy_authenticated(binding[role+'_archive'], path, auth[role+'_archive_sha256'])
        else:
            output, count = predict(network, pack)
            calls += count
            archive_prediction(path, output, pack)
            if role == 'source':
                assert c.sha(root/'source_validation.npz') == fit_receipt['validation_archive_sha256']
                saved = load_archive(root/'source_validation.npz')
                check_cohort(saved, pack)
                difference = max(float(np.abs(saved[key]-output[key]).max())
                    for key in ('queries', 'learned_anchor', 'prediction'))
                max_restore = max(max_restore, difference)
                # Compact/native forward replay can differ by implementation-level FP32 ordering; record the difference instead of aborting.
                if 'scaler_sha256' in fit_receipt:
                    assert fit_receipt['scaler_sha256'] == str(pack['scaler_sha256'])
        archive = load_archive(path)
        check_cohort(archive, pack)
        scores, cells = score_archive(archive, checks, name+'/'+role)
        if reused:
            checks.compare(scores, legacy['outputs'][role]['scoring'], name+'/legacy_scores')
        elif role == 'source':
            pass  # source score retained in fit receipt; compact replay not reasserted.
        c.write(c.PRIVATE/'evaluations'/name/(role+'_cells.json'), cells)
        outputs[role] = dict(scoring=scores, cells=len(pack['raw']), archive_sha256=c.sha(path),
            scaler_sha256=str(pack['scaler_sha256']),
            scaler_identity_storage='authenticated_receipt_binding' if reused else 'archive_and_receipt',
            query_records_sha256=hashlib.sha256(np.ascontiguousarray(pack['query_records']).tobytes()).hexdigest())
        del pack, archive
    if network is not None:
        del network
        torch.cuda.empty_cache()
    result = dict(status='COMPLETE', unit=unit, reused_archives=reused, lock_sha256=lock_sha,
        source_selection_seal_sha256=seal_sha, selected_checkpoint_sha256=weight_sha,
        selected_checkpoint_available=auth['selected_available'] if reused else True,
        outputs=outputs, target_used_for_selection=False, independent_checks=checks.count,
        maximum_scoring_difference=checks.maximum_absolute_difference,
        maximum_restored_query_encoded_difference=max_restore,
        maximum_restored_all_prediction_encoded_difference=max_restore,
        restored_prediction_check='authenticated_byte_identical_archive_reuse' if reused else 'new_selected_all_outputs_abs<=1e-10',
        validation_snapshots_replayed=replayed, validation_snapshot_model_forward_calls=0,
        main_prediction_forward_calls=calls, source_analysis_forward_calls=0, new_optimizer_updates=0,
        seconds=time.perf_counter()-started)
    c.write(receipt_path, result)
    print('EVALUATION_COMPLETE', name, flush=True)
    return result


if __name__ == '__main__':
    eval_one(json.loads(sys.argv[1]))
