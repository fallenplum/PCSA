"""Zero-update selected-checkpoint kernel evidence on fixed source validation."""
import argparse
import hashlib
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from runtime import FOLDS, SEEDS, arguments, flow_model, physical_cells, read, scalers, sha, source_pack, write
from audit_kernel.collector import RECORDS, _kernel_reconstruction, cell_features


@torch.inference_mode()
def capture(network, raw, reference, mask, device):
    module = sys.modules[network.__class__.__module__]
    module.c.RECORDS = RECORDS
    args = arguments(raw, mask, reference, network, device)
    network.capture_selection = False
    ordinary = network(**args)
    network.capture_selection = True
    original_ssd = module.dense_ssd
    outputs = []

    def capture_ssd(content, delta, rate, write_branch, read_branch, skip):
        actual = original_ssd(content, delta, rate, write_branch, read_branch, skip)
        outputs.append((actual[network._capture_indices].cpu().numpy(), skip.cpu().numpy()))
        return actual

    with patch.object(module, 'dense_ssd', capture_ssd):
        result = network(**args)
    assert len(outputs) == 1
    assert torch.equal(ordinary['queries'], result['queries'])
    details = {name: value.cpu().numpy().copy() for name, value in network.selection_details.items()}
    reconstruction = _kernel_reconstruction(details, *outputs[0])
    assert reconstruction['kernel_numpy_max_absolute_difference'] < 1e-8
    # The actual core is FP32, while the independent reconstruction is FP64.
    bound = 2e-5 * (1 + reconstruction['core_max_absolute_value'])
    assert reconstruction['ssd_core_reconstruction_max_absolute_difference'] <= bound, reconstruction
    details['queries'] = result['queries'].cpu().numpy()
    details['learned_anchor'] = result['anchor'].cpu().numpy()
    network.capture_selection = False
    return details, reconstruction


def split_cell(details, index):
    result = {}
    for name, value in details.items():
        if name == 'A':
            result[name] = value
        elif name in ('queries', 'learned_anchor'):
            result[name] = value[index:index + 1]
        else:
            result[name] = value[index * 16:(index + 1) * 16]
    return result


def metrics_one(query, target, mask):
    from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
    predicted = .8 + .2 * dense_from_queries(query[None])[0]
    truth = .8 + .2 * target
    error = predicted[mask] - truth[mask]
    return dict(MAPE=float(np.mean(np.abs(error) / np.maximum(np.abs(truth[mask]), 1e-8)) * 100),
                MAE=float(np.mean(np.abs(error))), supported_points=int(mask.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--folds', nargs='+', default=list(FOLDS))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root))
    from scripts.self_reference_selection.views import construct_views
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='RUNNING', source_role='source_validation', optimizer_updates=0,
                    records=list(RECORDS), scales=[.5, 1., 2.], max_cells_per_fold=32,
                    seeds=list(SEEDS), missing_contexts=[], completed_contexts=[], elapsed_seconds=0.)
    start = time.time()
    for fold in args.folds:
        destination = args.output / (fold + '.json')
        if destination.exists():
            continue
        pack = source_pack(args.root, fold)
        order = sorted(range(len(pack['ids'])), key=lambda i: hashlib.sha256(
            ('srsr_evidence_v1/' + fold + '/' + str(pack['ids'][i])).encode()).hexdigest())[:32]
        names = pack['ids'][order]
        physical, mask = physical_cells(args.root, names)
        old_scaler, ref_scaler = scalers(args.root, fold)
        views = {}
        for scale in (.5, 1., 2.):
            changed = physical.copy()
            changed[..., 1:3] = np.where(mask[..., None], changed[..., 1:3] * np.float32(scale), 0.)
            views[scale] = construct_views(changed, mask, old_scaler, ref_scaler)
        np.testing.assert_array_equal(mask, pack['point_mask'][order])
        np.testing.assert_allclose(views[1.][0], pack['raw'][order], rtol=0, atol=1e-6)
        np.testing.assert_allclose(views[1.][1], pack['reference'][order], rtol=0, atol=1e-6)
        payload = dict(fold=fold, rows=[], contexts=[], missing=[], atlas=[])
        per_seed = {}
        for seed in SEEDS:
            for arm in ('Vanilla-Mamba2-Flow', 'SR-111'):
                try:
                    network, identity = flow_model(args.root, arm, fold, seed)
                except FileNotFoundError as error:
                    missing = dict(fold=fold, seed=seed, arm=arm, reason=str(error))
                    manifest['missing_contexts'].append(missing)
                    payload['missing'].append(missing)
                    continue
                network = network.to(args.device)
                context_rows, checks = [], []
                atlas_sums = {}
                for first in range(0, len(order), 4):
                    last = min(first + 4, len(order))
                    captured = {}
                    for scale in (1., .5, 2.):
                        raw, ref, info = views[scale]
                        details, acceptance = capture(network, raw[first:last], ref[first:last], mask[first:last], args.device)
                        captured[scale] = details
                        checks.append(acceptance)
                    for local in range(last - first):
                        index = first + local
                        original = split_cell(captured[1.], local)
                        interventions = {scale: split_cell(captured[scale], local) for scale in (.5, 1., 2.)}
                        features = cell_features(original, interventions)
                        risk = metrics_one(original['queries'][0], pack['target_encoded'][order[index]], pack['score_mask'][order[index]])
                        cell = dict(battery_hash=hashlib.sha256(str(names[index]).encode()).hexdigest(),
                            fold=fold, domain=str(pack['domains'][order[index]]), seed=seed,
                            role='source', arm=arm, reference_valid=bool(views[1.][2][index]['valid']),
                            reference_scale=float(views[1.][2][index]['scale']), **features, **risk)
                        context_rows.append(cell)
                        # No labels or model performance enter atlas aggregation.
                        for scale in (1., .5, 2.):
                            d = interventions[scale]
                            valid = d['valid'].astype(bool)
                            for phase in (0, 1):
                                take = np.arange(phase, 16, 2)
                                valid_tokens = valid[take]
                                domain = cell['domain']
                                key = (domain, phase, scale)
                                if key not in atlas_sums:
                                    atlas_sums[key] = dict(count=0, delta=np.zeros((15, 4)), B=np.zeros((15, 4)),
                                        C=np.zeros((15, 4)), kernel=np.zeros((4, 15, 15)),
                                        token_count=np.zeros((15, 1)), pair_count=np.zeros((1, 15, 15)))
                                summary = atlas_sums[key]
                                summary['count'] += 1
                                summary['token_count'] += valid_tokens.sum(0)[:, None]
                                pair = valid_tokens[:, :, None] & valid_tokens[:, None, :]
                                summary['pair_count'] += pair.sum(0)[None]
                                for field in ('delta', 'B', 'C'):
                                    summary[field] += np.where(valid_tokens[..., None], d[field][take], 0.).sum(0)
                                summary['kernel'] += np.where(pair[:, None], d['kernel'][take], 0.).sum(0)
                payload['rows'].extend(context_rows)
                payload['contexts'].append(dict(identity=identity, reconstruction_checks=checks))
                for (domain, phase, scale), entry in atlas_sums.items():
                    payload['atlas'].append(dict(domain=domain, fold=fold, phase=phase, scale=scale, seed=seed, arm=arm,
                        cell_record_phase_count=entry['count'],
                        **{field: (entry[field] / np.maximum(entry['token_count'], 1)).tolist() for field in ('delta', 'B', 'C')},
                        kernel=(entry['kernel'] / np.maximum(entry['pair_count'], 1)).tolist(),
                        token_support=entry['token_count'].tolist(), pair_support=entry['pair_count'].tolist()))
                per_seed[(seed, arm)] = context_rows
                manifest['completed_contexts'].append(dict(fold=fold, seed=seed, arm=arm, cells=len(context_rows), checkpoint_sha256=identity['checkpoint_sha256']))
                del network
                if args.device.startswith('cuda'):
                    torch.cuda.empty_cache()
                print('KERNEL_CONTEXT_COMPLETE', fold, seed, arm, len(context_rows), flush=True)
        payload['pairs'] = []
        for seed in SEEDS:
            baseline = {r['battery_hash']: r for r in per_seed.get((seed, 'Vanilla-Mamba2-Flow'), [])}
            for row in per_seed.get((seed, 'SR-111'), []):
                control = baseline.get(row['battery_hash'])
                if control:
                    payload['pairs'].append(dict(battery_hash=row['battery_hash'], fold=fold, domain=row['domain'],
                        seed=seed, role='source', reference_valid=row['reference_valid'],
                        baseline_kernel_sensitivity=control['kernel_common_scale_sensitivity'],
                        baseline_MAPE=control['MAPE'], sr111_MAPE=row['MAPE']))
        write(destination, payload)
        manifest['elapsed_seconds'] = time.time() - start
        write(args.output / 'MANIFEST.json', manifest)
    manifest['status'] = 'COMPLETE_WITH_DECLARED_MISSING_CONTEXTS' if manifest['missing_contexts'] else 'COMPLETE'
    write(args.output / 'MANIFEST.json', manifest)


if __name__ == '__main__':
    main()
