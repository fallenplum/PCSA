"""Fixed source subsets and physical-scale interventions without accuracy labels."""
import time
import numpy as np
import torch
from . import common as c
from .views import physical_cell, scalers, construct_views, reference_scale
from .io import inputs
from .evaluate import load_selected, source_prediction


def summarize(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(count=0, minimum=None, median=None, mean=None, maximum=None)
    return dict(count=int(len(values)), minimum=float(values.min()),
                median=float(np.median(values)), mean=float(values.mean()), maximum=float(values.max()))


def differences(before, after, valid):
    a, b = np.asarray(before, np.float64), np.asarray(after, np.float64)
    valid = np.broadcast_to(valid, a.shape)
    a, b = np.where(valid, a, 0.), np.where(valid, b, 0.)
    # First dimension enumerates a cell/record/phase, including all head entries.
    axes = tuple(range(1, a.ndim))
    norm = np.sqrt(np.square(a).sum(axis=axes))
    change = np.sqrt(np.square(b-a).sum(axis=axes))
    supported = valid.any(axis=axes)
    return dict(absolute_Frobenius=summarize(change[supported]),
                relative_Frobenius=summarize((change/(norm+1e-12))[supported]),
                original_Frobenius=summarize(norm[supported]),
                near_zero_original_count=int(((norm <= 1e-12) & supported).sum()),
                maximum_absolute_entry=float(np.abs(b-a)[valid].max()) if valid.any() else None,
                supported_record_phases=int(supported.sum()), epsilon=1e-12)


@torch.no_grad()
def scaled_details(network, physical, mask, original_scaler, reference_scaler, scale, current_only=False):
    transformed = physical.copy()
    transformed[..., 1] = np.where(mask, transformed[..., 1]*np.float32(scale), 0.)
    if not current_only:
        transformed[..., 2] = np.where(mask, transformed[..., 2]*np.float32(scale), 0.)
    R, N, information = construct_views(transformed, mask, original_scaler, reference_scaler)
    device = next(network.parameters()).device
    network.capture_selection = True
    output = network(torch.as_tensor(R, device=device), torch.as_tensor(mask, device=device),
                     reference=torch.as_tensor(N, device=device))
    details = {key: value.cpu().numpy() for key, value in network.selection_details.items()}
    details['queries'] = output['queries'].float().cpu().numpy()
    details['learned_anchor'] = output['anchor'].float().cpu().numpy()
    network.capture_selection = False
    return details, information


def comparable_reference(physical, mask, transformed_scale):
    compatible, valid_before, valid_after = [], [], []
    for x, m in zip(physical, mask):
        before = reference_scale(x, m)
        after_x = x.copy()
        after_x[..., 1:] *= np.float32(transformed_scale)
        after = reference_scale(after_x, m)
        valid_before.append(before['valid'])
        valid_after.append(after['valid'])
        compatible.append(before['valid'] and after['valid'] and
                          before['phase'] == after['phase'] and before['support'] == after['support'])
    return np.asarray(compatible), np.asarray(valid_before), np.asarray(valid_after)


def compare_details(original, changed, cell_selection):
    selected = np.repeat(np.asarray(cell_selection, bool), len(c.RECORDS)*2)
    patch = original['valid'] & changed['valid'] & selected[:, None]
    result = {}
    for key in ('delta', 'B', 'C', 'content', 'gate'):
        result[key] = differences(original[key], changed[key], patch[..., None])
    pair = patch[:, None, :, None] & patch[:, None, None, :]
    result['kernel'] = differences(original['kernel'], changed['kernel'], pair)
    if np.any(cell_selection):
        result['query_encoded_change'] = summarize(np.abs(changed['queries'][cell_selection]-original['queries'][cell_selection]))
    else:
        result['query_encoded_change'] = summarize([])
    return result


def run(unit):
    c.verify_lock()
    c.verify_source_seal()
    receipt_path = c.PUBLIC / 'source_diagnostic_receipts' / (unit['name'] + '.json')
    root = c.PRIVATE / 'source_selection_diagnostics' / unit['name']
    if receipt_path.exists():
        row = c.read(receipt_path)
        assert row['status'] == 'COMPLETE' and row['unit'] == unit
        assert c.sha(root/'details.npz') == row['detail_archive_sha256']
        return row
    started = time.perf_counter()
    network, fit, metadata = load_selected(unit)
    source_block, replay, inference_cost = source_prediction(unit, network, fit)
    pack = c.load_data(unit['fold'], 'val', include_aux_anchors=False)
    selected = c.subset_indices(pack['ids'], 32)
    physical, mask = zip(*(physical_cell(pack['ids'][i]) for i in selected))
    physical, mask = np.stack(physical), np.stack(mask)
    original_scaler, reference_scaler = scalers(unit['fold'])
    # One cell per call bounds diagnostic memory and fixes treatment batching.
    archives, info = {}, {}
    for scale in c.SCALES:
        parts, info[scale] = [], []
        for index in range(len(physical)):
            detail, conditions = scaled_details(network, physical[index:index+1], mask[index:index+1],
                original_scaler, reference_scaler, scale)
            parts.append(detail)
            info[scale].extend(conditions)
        archives[scale] = {key: (parts[0][key] if key == 'A' else np.concatenate([d[key] for d in parts])) for key in parts[0]}
    # Capturing a local kernel follows the same arithmetic used by normal inference.
    baseline = archives[1.]
    full = c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz'
    with np.load(full, allow_pickle=False) as main:
        np.testing.assert_allclose(baseline['queries'], main['queries'][selected], atol=2e-6, rtol=1e-5)
    records, stored = [], dict(ids=pack['ids'][selected], record_positions=np.asarray(c.RECORDS))
    for scale, details in archives.items():
        for key, value in details.items():
            stored['scale_' + str(scale).replace('.', 'p') + '_' + key] = value
        compatible, original_valid, transformed_valid = comparable_reference(physical, mask, scale)
        stored['scale_' + str(scale).replace('.', 'p') + '_compatible'] = compatible
        for stratum, keep in (('valid_reference_compatible', compatible),
                              ('original_fallback', ~original_valid),
                              ('reference_boundary_changed', original_valid & ~compatible)):
            summary = compare_details(baseline, details, keep)
            records.append(dict(scale=scale, stratum=stratum, cell_appearances=int(keep.sum()),
                                **summary))
        # Structural invariance checked only in the registered theorem's domain.
        if unit['arm'].startswith('SR-'):
            bits = unit['arm'][-3:]
            item = next(row for row in records if row['scale'] == scale and row['stratum'] == 'valid_reference_compatible')
            for key, route in zip(('delta', 'B', 'C'), bits):
                value = item[key]['maximum_absolute_entry']
                if route == '1' and value is not None:
                    assert value <= 2e-5, ('ROUTED_BRANCH_SCALE_INVARIANCE', unit, key, value)
            if bits == '111' and item['kernel']['maximum_absolute_entry'] is not None:
                assert item['kernel']['maximum_absolute_entry'] <= 2e-5
    c.save_npz(root/'details.npz', **stored)
    c.write(root/'selection.json', dict(indices=selected.tolist(), source_ids=pack['ids'][selected].tolist(),
        information={str(k):v for k,v in info.items()}))
    gradient_rows = fit.get('selection_gradient_diagnostics', [])
    result = dict(status='COMPLETE', unit=unit,
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_update=fit['selected_update'],
        source_archive_sha256=source_block['archive_sha256'], source_scoring=source_block['scoring'],
        source_replay=replay, source_inference_cost=inference_cost,
        source_subset_cells=len(selected), source_subset_selection='fixed_battery_ID_hash_maximum_32',
        record_positions=list(c.RECORDS), scale_rows=records,
        scale_diagnostic_forwards=len(selected)*3, full_source_forward_microbatches=inference_cost['forward_microbatches'],
        diagnostic_optimizer_updates=0, optimizer_updates=0, target_arrays_read=0,
        transformed_inputs_treated_as_labeled_examples=False,
        gradient_diagnostic_observations=len(gradient_rows),
        gradient_projection_activation={key:summarize([r['projection_gradient_norms'][key] for r in gradient_rows])
                                       for key in ('z','x','B','C','delta')},
        detail_archive_sha256=c.sha(root/'details.npz'), seconds=time.perf_counter()-started)
    c.write(receipt_path, result)
    return result


def seal():
    c.verify_lock()
    c.verify_source_seal()
    path = c.PUBLIC/'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json'
    if path.exists():
        return c.verify_diagnostic_seal()
    assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
    receipts, rows = {}, []
    for unit in c.units():
        p = c.PUBLIC/'source_diagnostic_receipts'/(unit['name']+'.json')
        row = c.read(p)
        assert row['status'] == 'COMPLETE' and row['unit'] == unit
        assert row['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        assert row['target_arrays_read'] == row['optimizer_updates'] == 0
        receipts[unit['name']] = c.sha(p)
        rows.append(row)
    assert len(receipts) == 80
    c.write(c.PUBLIC/'SELECTION_MECHANISM_DIAGNOSTICS.json', dict(
        status='ALL_80_SOURCE_DIAGNOSTICS_COMPLETE', rows=rows,
        scale_diagnostics_are_unlabeled=True, target_interventions=0))
    c.write(path, dict(status='ALL_80_SOURCE_DIAGNOSTICS_SEALED',
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        receipt_sha256=receipts, new_target_evaluations_at_seal=0))
    return c.verify_diagnostic_seal()
