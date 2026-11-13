"""Authenticated selected weights and uniform, source-sealed dense scoring."""
import time
import numpy as np
import torch
from . import common as c
from .model import build
from .io import predict
from .train import archive_prediction
from scripts.common_flow_state_encoder_factorial.evaluate import (
    load_archive, check_cohort, score_archive, copy_authenticated, replay_history,
)
from scripts.mamba_flow_fair_confirmation.replay import Checks


def math_flags():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_selected(unit):
    assert unit in c.units()
    math_flags()
    if unit['action'] == 'new_train':
        fit = c.read(c.PUBLIC / 'fits' / (unit['name'] + '.json'))
        path = c.PRIVATE / 'fits' / unit['name'] / 'selected.pt'
        assert fit['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    else:
        binding = c.base_binding(unit)
        path = binding['selected_path']
        fit = c.read(binding['fit_receipt_path'])
    assert fit['status'] == 'COMPLETE'
    assert c.sha(path) == fit['selected_checkpoint_sha256']
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    assert checkpoint['unit']['fold'] == unit['fold'] and checkpoint['unit']['seed'] == unit['seed']
    assert checkpoint['state']['update'] == fit['selected_update'] >= 100
    network, metadata = build(unit['arm'], unit['seed'], require_canonical=True)
    network.load_state_dict(checkpoint['model'], strict=True)
    return network.cuda().eval(), fit, metadata


def output_receipt(path, pack, label):
    archive = load_archive(path)
    check_cohort(archive, pack)
    checks = Checks()
    scores, cells = score_archive(archive, checks, label)
    c.write(path.with_name(path.stem + '_cells.json'), cells)
    return dict(scoring=scores, cells=len(pack['ids']), archive_sha256=c.sha(path),
                independent_checks=checks.count,
                maximum_scoring_difference=checks.maximum_absolute_difference)


def source_prediction(unit, network, fit):
    pack = c.load_data(unit['fold'], 'val', include_aux_anchors=False)
    path = c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz'
    original = (c.PRIVATE / 'fits' / unit['name'] / 'source_validation.npz'
                if unit['action'] == 'new_train' else c.base_binding(unit)['source_archive'])
    expected = fit['validation_archive_sha256'] if unit['action'] == 'new_train' else c.base_binding(unit)['source_archive_sha256']
    assert c.sha(original) == expected
    output = predict(network, pack)
    reference = load_archive(original)
    check_cohort(reference, pack)
    differences = {}
    for field in ('queries', 'learned_anchor', 'prediction'):
        np.testing.assert_allclose(output[field], reference[field], atol=2e-6, rtol=1e-5)
        differences[field + '_maximum_encoded_difference'] = float(np.max(np.abs(output[field] - reference[field])))
    # Preserve selected validation arrays as the canonical main source result.
    copy_authenticated(original, path, expected)
    block = output_receipt(path, pack, unit['name'] + '/source')
    return block, differences, dict(network.last_inference_cost)


def eval_one(unit):
    c.verify_lock()
    c.verify_diagnostic_seal()
    path = c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
    if path.exists():
        receipt = c.read(path)
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
        for role in ('source', 'target'):
            assert c.sha(c.PRIVATE / 'evaluations' / unit['name'] / (role + '.npz')) == receipt['outputs'][role]['archive_sha256']
        return receipt
    began = time.perf_counter()
    network, fit, metadata = load_selected(unit)
    diagnostic = c.read(c.PUBLIC / 'source_diagnostic_receipts' / (unit['name'] + '.json'))
    source_path = c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz'
    assert c.sha(source_path) == diagnostic['source_archive_sha256']
    pack = c.load_data(unit['fold'], 'test', include_aux_anchors=False)
    target_path = source_path.with_name('target.npz')
    output = predict(network, pack)
    cost = dict(network.last_inference_cost)
    replay = None
    if unit['action'] == 'reuse':
        binding = c.base_binding(unit)
        assert c.sha(binding['target_archive']) == binding['target_archive_sha256']
        reference = load_archive(binding['target_archive'])
        check_cohort(reference, pack)
        replay = {}
        for field in ('queries', 'learned_anchor', 'prediction'):
            np.testing.assert_allclose(output[field], reference[field], atol=2e-6, rtol=1e-5)
            replay[field + '_maximum_encoded_difference'] = float(np.max(np.abs(output[field] - reference[field])))
        copy_authenticated(binding['target_archive'], target_path, binding['target_archive_sha256'])
    else:
        archive_prediction(target_path, output, pack)
    target_block = output_receipt(target_path, pack, unit['name'] + '/target')
    source_block = output_receipt(source_path, c.load_data(unit['fold'], 'val', include_aux_anchors=False), unit['name'] + '/source')
    receipt = dict(status='COMPLETE', unit=unit,
        lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
        source_diagnostic_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json'),
        selected_checkpoint_sha256=fit['selected_checkpoint_sha256'], selected_update=fit['selected_update'],
        reused_selected_checkpoint=unit['action'] == 'reuse',
        target_used_for_selection=False, new_optimizer_updates=0,
        outputs=dict(source=source_block, target=target_block),
        target_inference_cost=cost, original_PM16_replay=replay,
        parameters=metadata['parameters'], seconds=time.perf_counter() - began)
    c.write(path, receipt)
    return receipt
