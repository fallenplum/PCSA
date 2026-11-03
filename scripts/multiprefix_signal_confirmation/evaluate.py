"""Sealed K100 evaluation and the finite source-only cutoff analysis."""
from pathlib import Path
import json, os, shutil, sys, time
import numpy as np
import torch
from . import common as c
from .model import build
from .train import archive_prediction
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.mamba_flow_fair_confirmation.replay import Checks, independent_scores, interpolate
from scripts.signal_only_4lodo_epo import metrics


def load_archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def check_cohort(archive, pack):
    for key in ('target_encoded', 'score_mask', 'loss_mask', 'ids', 'domains',
                'anchor_label_encoded', 'anchor_capacity_state', 'legacy_score_mask'):
        a, b = archive[key], pack[key]
        if a.dtype.kind in 'fc':
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(archive['prediction'], interpolate(archive['queries']))


def score_archive(archive, checks, label):
    reference, cells = independent_scores(archive, return_cells=True)
    production, production_cells = metrics.score(archive['prediction'], archive['target_encoded'],
        archive['score_mask'], archive['domains'], archive['ids'])
    checks.compare(reference, production, label+'/score')
    checks.compare(cells, production_cells, label+'/cells')
    return reference, cells


@torch.no_grad()
def predict(model, pack, cutoff=100, capture_theta=False, device='cuda'):
    model.eval()
    queries, anchors, history, future = [], [], [], []
    calls = 0
    for start in range(0, len(pack['raw']), 8):
        ix = slice(start, start+8)
        kwargs = dict(cutoff=cutoff)
        if capture_theta:
            kwargs['return_context'] = True
        with fair._autocast(model, device):
            result = model(**fair.inputs(pack, ix, device), **kwargs)
        queries.append(result['queries'].float().cpu().numpy().astype(np.float64))
        anchors.append(result['anchor'].float().cpu().numpy().astype(np.float64))
        if capture_theta:
            ctx = result['context']
            history.append(np.stack([v.float().cpu().numpy() for v in ctx['theta_h']], axis=1))
            future.append(np.stack([v.float().cpu().numpy() for v in ctx['theta_f']], axis=1))
        calls += 1
    q, a = np.concatenate(queries), np.concatenate(anchors)
    assert q.shape == (len(pack['raw']), 128) and a.shape == (len(q),)
    assert np.isfinite(q).all() and np.isfinite(a).all()
    output = dict(queries=q, learned_anchor=a, prediction=metrics.dense_from_queries(q))
    theta = dict(theta_h=np.concatenate(history), theta_f=np.concatenate(future)) if capture_theta else {}
    return output, theta, calls


def source_analysis(model, pack, unit, baseline, theta100):
    """Only three registered short prefixes; no new mask/permutation search."""
    rows, theta_rows, calls = [], [], 0
    private = c.PRIVATE/'cutoff_analysis'/unit['name']
    for cutoff in (40, 60, 80):
        out, theta, n = predict(model, pack, cutoff, unit['arm'] == 'O-MULTI')
        calls += n
        # These queries retain actual 101..5000 labels; the model alone shifts time.
        c.save_npz(private/f'K{cutoff}.npz', **out, **theta, ids=pack['ids'], domains=pack['domains'])
        for domain in sorted(set(pack['domains'].astype(str))):
            ix = pack['domains'].astype(str) == domain
            native = lambda value: (np.float32(.8)+np.float32(.2)*np.asarray(value,np.float32)).astype(np.float64)
            diff = np.abs(native(out['queries'][ix])-native(baseline['queries'][ix]))
            anchor = np.abs(native(out['learned_anchor'][ix])-native(baseline['learned_anchor'][ix]))
            rows.append(dict(cutoff=cutoff, domain=domain, cells=int(ix.sum()),
                mean_query_native_absolute_change=float(diff.mean()),
                maximum_query_native_absolute_change=float(diff.max()),
                mean_anchor_native_absolute_change=float(anchor.mean()),
                actual_query_records_unchanged=True))
        if theta:
            theta_rows += theta_summaries(theta, pack['domains'], cutoff)
    if theta100:
        c.save_npz(private/'K100_theta.npz', **theta100, ids=pack['ids'], domains=pack['domains'])
        theta_rows += theta_summaries(theta100, pack['domains'], 100)
    return dict(unit=unit['name'], scope='source_validation_only', cutoff_changes=rows,
        theta_within_source=theta_rows, forward_calls=calls, optimizer_updates=0,
        extra_query_or_supervision_labels_used=False, model_or_threshold_selected=False,
        theta_coordinates_not_physical_states=True)


def theta_summaries(theta, domains, cutoff):
    rows = []
    for domain in sorted(set(domains.astype(str))):
        ix = domains.astype(str) == domain
        for path in ('theta_h', 'theta_f'):
            for position, component in enumerate(('lambda', 'mu')):
                values = np.asarray(theta[path][ix, position], np.float64)
                assert np.isfinite(values).all()
                rows.append(dict(domain=domain, cutoff=cutoff, path=path, component=component,
                    cells=int(ix.sum()), dimensions=values.shape[1],
                    mean_across_cells_coordinates=float(values.mean()),
                    mean_within_source_cell_std_per_coordinate=float(values.std(axis=0).mean()),
                    minimum=float(values.min()), maximum=float(values.max()),
                    sample_unit='provided_battery;coordinates_not_independent_samples'))
    return rows


def replay_history(root, receipt, checks, name):
    assert c.sha(root/'history.json') == receipt['history_sha256']
    history = c.read(root/'history.json')
    best, selected, stale = float('inf'), None, 0
    for number, row in enumerate(history, 1):
        assert row['update'] == number*100 and row['update'] <= 4000
        p = (root/row['validation_archive_path']).resolve()
        assert p.is_relative_to(root.resolve()) and c.sha(p) == row['validation_archive_sha256']
        archive = load_archive(p)
        scores, cells = score_archive(archive, checks, name+'/validation')
        checks.compare(scores, row['source_validation'], name+'/saved_source_score')
        cp = (root/row['cell_archive_path']).resolve()
        assert cp.is_relative_to(root.resolve()) and c.sha(cp) == row['cell_archive_sha256']
        checks.compare(cells, c.read(cp), name+'/saved_source_cells')
        value = scores['full']['point_MAPE']
        improve = value < best-1e-12
        if improve:
            best, selected = value, row['update']
        stale = 0 if row['update'] <= 1500 or improve else stale+1
        assert row['selected'] == improve and row['stale'] == stale
        assert number == len(history) or not(row['update'] == 4000 or stale >= 10)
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
    assert (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists(), 'TARGET_BEFORE_NEW_SOURCE_SEAL'
    c.verify_lock()
    seal_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    name = unit['name']
    receipt_path = c.PUBLIC/'evaluation_receipts'/(name+'.json')
    if receipt_path.exists():
        prior = c.read(receipt_path)
        assert prior['source_selection_seal_sha256'] == seal_sha
        for role, row in prior['outputs'].items():
            assert c.sha(c.PRIVATE/'evaluations'/name/(role+'.npz')) == row['archive_sha256']
        return prior
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks = Checks()
    outputs, replayed, main_calls, analysis_calls, max_restore = {}, 0, 0, 0, 0.
    started = time.perf_counter()
    reused = unit['action'] == 'reuse'
    if reused:
        auth = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')[name]
        binding = c.read(c.PRIVATE/'REUSE_BINDINGS.json')[name]
        assert c.sha(binding['selected_path']) == auth['selected_checkpoint_sha256']
        weight_sha = auth['selected_checkpoint_sha256']
        # Read any historical target scores only after the new source seal.
        legacy_path = Path(binding['evaluation_receipt_path'])
        digest = auth.get('evaluation_receipt_sha256', auth.get('legacy_evaluation_receipt_sha256'))
        if digest is not None:
            assert c.sha(legacy_path) == digest
        legacy_evaluation = c.read(legacy_path)
        assert legacy_evaluation['selected_checkpoint_sha256'] == weight_sha
        for role in ('source', 'target'):
            assert legacy_evaluation['outputs'][role]['archive_sha256'] == auth[role+'_archive_sha256']
        network = None
    else:
        root = c.PRIVATE/'fits'/name
        fit_receipt = c.read(c.PUBLIC/'fits'/(name+'.json'))
        assert fit_receipt['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        weight_sha = fit_receipt['selected_checkpoint_sha256']
        assert c.sha(root/'selected.pt') == weight_sha
        replayed = replay_history(root, fit_receipt, checks, name)
        network, _ = build(unit['arm'], unit['seed'])
        checkpoint = torch.load(root/'selected.pt', map_location='cpu', weights_only=False)
        assert checkpoint['unit'] == unit and checkpoint['lock_sha256'] == fit_receipt['lock_sha256']
        assert checkpoint['state']['update'] == fit_receipt['selected_update']
        network.load_state_dict(checkpoint['model'], strict=True)
        network.cuda().eval()
        del checkpoint
    for raw_role, role in [('val', 'source'), ('test', 'target')]:
        pack = c.load_data(unit['fold'], raw_role)
        path = c.PRIVATE/'evaluations'/name/(role+'.npz')
        if reused:
            copy_authenticated(binding[role+'_archive'], path, auth[role+'_archive_sha256'])
        else:
            output, theta, calls = predict(network, pack, capture_theta=(role == 'source' and unit['arm'] == 'O-MULTI'))
            main_calls += calls
            archive_prediction(path, output, pack)
            if role == 'source':
                assert c.sha(root/'source_validation.npz') == fit_receipt['validation_archive_sha256']
                with np.load(root/'source_validation.npz', allow_pickle=False) as z:
                    query_difference = float(np.abs(z['queries']-output['queries']).max())
                    diff = max(float(np.abs(z[key]-output[key]).max())
                        for key in ('queries','learned_anchor','prediction'))
                max_restore = max(max_restore, query_difference)
                assert diff <= 1e-10, 'NEW_SELECTED_CHECKPOINT_RESTORE_DIFFERENCE'
                analysis = source_analysis(network, pack, unit, output, theta)
                analysis_calls += analysis['forward_calls']
                c.write(c.PUBLIC/'cutoff_analysis'/(name+'.json'), analysis)
        archive = load_archive(path)
        check_cohort(archive, pack)
        scores, cells = score_archive(archive, checks, name+'/'+role)
        if reused:
            checks.compare(scores, legacy_evaluation['outputs'][role]['scoring'], name+'/legacy_score')
        c.write(c.PRIVATE/'evaluations'/name/(role+'_cells.json'), cells)
        outputs[role] = dict(scoring=scores, cells=len(pack['raw']), archive_sha256=c.sha(path))
        del pack, archive
    if network is not None:
        del network
        torch.cuda.empty_cache()
    result = dict(status='COMPLETE', unit=unit, reused_archives=reused,
        source_selection_seal_sha256=seal_sha, selected_checkpoint_sha256=weight_sha,
        outputs=outputs, target_used_for_selection=False, independent_checks=checks.count,
        maximum_scoring_difference=checks.maximum_absolute_difference,
        maximum_restored_query_encoded_difference=max_restore,
        restored_prediction_check='not_repeated;authenticated_archive_reuse' if reused else 'new_selected_same_environment_abs<=1e-10',
        validation_snapshots_replayed=replayed, main_prediction_forward_calls=main_calls,
        source_analysis_forward_calls=analysis_calls, new_optimizer_updates=0,
        seconds=time.perf_counter()-started)
    c.write(receipt_path, result)
    print('EVALUATION_COMPLETE', name, flush=True)
    return result


if __name__ == '__main__':
    eval_one(json.loads(sys.argv[1]))
