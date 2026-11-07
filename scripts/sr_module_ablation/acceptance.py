"""Finite source-train checks with forward/backward passes and zero updates."""
import argparse
import hashlib
import io
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import common as c
from .model import build
from .views import fit_global_scale, prepare_role
from scripts.mamba_flow_fair_confirmation.train import batch_losses
from scripts.signal_only_4lodo_epo.model import parameter_hash


def project_modules():
    result = {}
    root = c.ROOT.resolve()
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == '.py' and path.is_file() and path.is_relative_to(root):
                result[path.relative_to(root).as_posix()] = c.sha(path)
    return result


def _array_sha256(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _source_sample():
    """Only the first two rows of the frozen HUST source-train archive are used."""
    fold = c.FOLDS[0]
    assert fold == 'HUST'
    source = c.original_data_path(fold, 'train')
    fields = ('raw', 'point_mask', 'ids', 'domains', 'target_encoded', 'loss_mask',
              'score_mask', 'anchor_label_encoded', 'anchor_capacity_state')
    with np.load(source, allow_pickle=False) as archive:
        pack = {key: archive[key][:2].copy() for key in fields}
        pack['query_records'] = archive['query_records'].copy()
    assert len(pack['ids']) == 2
    np.testing.assert_array_equal(pack['query_records'], c.QUERY)
    receipt = prepare_role(fold, 'train')
    references = {'SR-GlobalRef': c.PRIVATE / 'views' / fold / 'train.npz'}
    old = c.read(c.PRIVATE / 'INPUT_BINDINGS.json')['roles'][fold + '/train']
    references['SR-NoCross'] = c.resolve(old['reference_path'])
    assert c.sha(references['SR-GlobalRef']) == receipt['archive_sha256']
    assert c.sha(references['SR-NoCross']) == old['reference_sha256']
    views = {}
    for arm, path in references.items():
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['ids'][:2], pack['ids'])
            views[arm] = archive['reference'][:2].copy()
    raw_physical, physical_mask = zip(*(c.physical_cell(name) for name in pack['ids']))
    physical, mask = np.stack(raw_physical), np.stack(physical_mask)
    np.testing.assert_array_equal(mask, pack['point_mask'])
    identity = dict(fold=fold, role='train', cells=2,
        selection='first2_frozen_archive_order_no_outcome_selection',
        original_archive_sha256=c.sha(source),
        subset_ids_sha256=_array_sha256(pack['ids']),
        shared_source_tensor_sha256={key + '_sha256': _array_sha256(pack[key]) for key in fields
                                    if key not in ('ids', 'domains')},
        same_original_archive_for_both_arms=True,
        NPZ_members_decode_full_source_arrays_before_first2_slice=True)
    return pack, views, physical, identity


def _assert_initial_state(model, seed, arm):
    path, _ = c.initializer(seed)
    original = torch.load(path, map_location='cpu', weights_only=True)['model']
    actual = model.state_dict()
    missing = set(original).difference(actual)
    assert not set(actual).difference(original)
    if arm == 'SR-NoCross':
        expected = {name for name in original if name.startswith('condition_blocks.')}
        assert missing == expected and len(model.condition_blocks) == 0
    else:
        assert not missing and len(model.condition_blocks) == 2
    for name, value in actual.items():
        assert torch.equal(value.cpu(), original[name]), 'COMMON_INITIAL_STATE_CHANGED'
    assert hasattr(model, 'record_position') and hasattr(model, 'condition_norm')
    return dict(common_parameter_and_buffer_initial_values_exact=True,
        removed_state_entries=len(missing),
        position_and_condition_norm_retained=True)


def _finite_outputs(output):
    values = (output['queries'], output['anchor'])
    assert all(torch.isfinite(value).all() for value in values)
    maximum = max(float(value.detach().abs().max()) for value in values)
    assert maximum < 1e6, 'UNTRAINED_OUTPUT_ENGINEERING_RANGE_EXCEEDED'
    return maximum


def run(device='cuda:0'):
    began = time.perf_counter()
    device = torch.device(device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == 'cuda':
        assert torch.cuda.is_available()
    pack, references, physical, sample = _source_sample()
    original_scaler, reference_scaler = c.scalers(sample['fold'])
    qg = fit_global_scale(sample['fold'])['global_scale']
    raw = torch.tensor(pack['raw'], device=device)
    point_mask = torch.tensor(pack['point_mask'], device=device)
    target = torch.tensor(pack['target_encoded'][:, c.QUERY - 1], device=device)
    loss_mask = torch.tensor(pack['loss_mask'][:, c.QUERY - 1], device=device)
    anchor_target = torch.tensor(pack['anchor_label_encoded'], device=device)
    anchor_mask = torch.tensor(pack['anchor_capacity_state'] == 1, device=device)
    assert int(loss_mask.sum()) > 0 and int(anchor_mask.sum()) > 0
    initializations, rows = {}, []
    for arm in c.NEW_ARMS:
        reference = torch.tensor(references[arm], device=device)
        for seed in c.SEEDS:
            model, metadata = build(arm, seed, require_canonical=True)
            initial = _assert_initial_state(model, seed, arm)
            expected_count = 100525 if arm == 'SR-GlobalRef' else 44093
            assert sum(parameter.numel() for parameter in model.parameters()) == expected_count
            assert all(parameter.requires_grad for parameter in model.parameters())
            initializations[arm + '/' + str(seed)] = metadata
            model = model.to(device).eval()
            before_hash = parameter_hash(model)
            arguments = dict(raw=raw, point_mask=point_mask, reference=reference)
            with torch.no_grad():
                baseline = model(**arguments)
                maximum = _finite_outputs(baseline)
                zero_raw = model(**dict(arguments, raw=torch.zeros_like(raw)))
                zero_reference = model(**dict(arguments, reference=torch.zeros_like(reference)))
                raw_effect = float((zero_raw['queries'] - baseline['queries']).abs().max())
                reference_effect = float((zero_reference['queries'] - baseline['queries']).abs().max())
                assert raw_effect > 0 and reference_effect > 0
                _finite_outputs(zero_raw)
                _finite_outputs(zero_reference)
                short = model(**arguments, cutoff=40)
                future_raw, future_reference = raw.clone(), reference.clone()
                future_raw[:, 40:] = torch.nan
                future_reference[:, 40:] = torch.nan
                altered_mask = point_mask.clone()
                altered_mask[:, 40:] = ~altered_mask[:, 40:]
                isolated = model(raw=future_raw, point_mask=altered_mask,
                                 reference=future_reference, cutoff=40)
                torch.testing.assert_close(short['queries'], isolated['queries'], rtol=0, atol=0)
                short_physical = physical.copy()
                short_physical[:, 40:] = np.nan
                wrapped = model.forward_physical(short_physical, pack['point_mask'],
                    original_scaler, reference_scaler, global_scale=qg, cutoff=40)
                torch.testing.assert_close(short['queries'], wrapped['queries'], rtol=0, atol=0)
                origin = model(**arguments, query_records=[100, 101, 200])
                torch.testing.assert_close(origin['queries'][:, 0], origin['anchor'], rtol=0, atol=0)
                absent = torch.zeros_like(point_mask)
                missing = model(raw=torch.full_like(raw, torch.nan), point_mask=absent,
                                reference=torch.full_like(reference, torch.nan))
                empty = model(raw=torch.zeros_like(raw), point_mask=absent,
                              reference=torch.zeros_like(reference))
                _finite_outputs(missing)
                torch.testing.assert_close(missing['queries'], empty['queries'], rtol=0, atol=0)
            model.zero_grad(set_to_none=True)
            supervised = model(**arguments)
            loss, _, _ = batch_losses(supervised, target, loss_mask, anchor_target,
                anchor_mask, int(loss_mask.sum()), int(anchor_mask.sum()))
            loss.backward()
            gradients = dict(model.named_parameters())
            assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                       for parameter in gradients.values())
            gradient_norm = float(torch.stack([
                parameter.grad.detach().square().sum() for parameter in gradients.values()]).sum().sqrt())
            assert gradient_norm > 0
            projection_gradient = model.local.mixer.in_proj.weight.grad
            slices = {'z': (0, 64), 'x': (64, 128), 'B': (128, 132),
                      'C': (132, 136), 'delta': (136, 140)}
            projection_norms = {name: float(projection_gradient[first:last].norm())
                                for name, (first, last) in slices.items()}
            assert all(value > 0 for value in projection_norms.values())
            assert parameter_hash(model) == before_hash
            archive = io.BytesIO()
            torch.save(dict(model={name: value.detach().cpu() for name, value in model.state_dict().items()}), archive)
            archive.seek(0)
            payload = torch.load(archive, map_location='cpu', weights_only=True)
            restored, _ = build(arm, seed, require_canonical=True)
            restored.load_state_dict(payload['model'], strict=True)
            restored = restored.to(device).eval()
            with torch.no_grad():
                replay = restored(**arguments)
            torch.testing.assert_close(replay['queries'], baseline['queries'], rtol=0, atol=0)
            assert parameter_hash(restored) == before_hash
            rows.append(dict(arm=arm, seed=seed, parameters=expected_count,
                all_trainable_parameters_have_finite_gradient=True,
                gradient_norm=gradient_norm, local_projection_gradient_norms=projection_norms,
                RAW_zero_intervention_maximum_encoded_effect=raw_effect,
                reference_zero_intervention_maximum_encoded_effect=reference_effect,
                maximum_initial_absolute_encoded_output=maximum,
                prefix40_future_value_and_mask_isolation_exact=True,
                physical_wrapper_prefix40_restore_exact=True,
                anchor_added_once_at_query100=True, all_missing_finite=True,
                checkpoint_memory_roundtrip_exact=True, parameters_and_buffers_unchanged=True,
                **initial))
            del restored, model, supervised, payload
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    result = dict(status='PASS', optimizer_updates=0, optimizer_created=False,
        target_arrays_read=0, source_validation_arrays_read=0, source_sample=sample,
        R_masks_targets_shared_exact=True, distinct_arms_outputs_not_required_equal=True,
        NoCross_claimed_capacity_matched=False, initializations=initializations,
        checks=rows, device=str(device), torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        arithmetic='FP32_TF32_disabled', engineering_absolute_output_limit=1e6,
        loaded_project_modules_sha256=project_modules(), seconds=time.perf_counter() - began)
    destination = 'P0_ACCEPTANCE.json' if device.type == 'cuda' else 'P0_ACCEPTANCE_CPU.json'
    c.write(c.PUBLIC / destination, result)
    print('SR_MODULE_ABLATION_ACCEPTANCE_PASS',str(device),len(initializations),flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args().device)
