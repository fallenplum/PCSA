"""Replay selected source predictions before uniform sealed target evaluation."""
import time
import numpy as np
import torch
from scripts.viq10lodo_factorial_extension import common as c
from scripts.viq10lodo_factorial_extension.model import build
from scripts.viq10lodo_factorial_extension.io import predict
from scripts.viq10lodo_factorial_extension.train import archive_prediction
from scripts.common_flow_state_encoder_factorial.evaluate import (
    load_archive, check_cohort, score_archive, copy_authenticated,
)
from scripts.mamba_flow_fair_confirmation.replay import Checks


def output_receipt(path, pack, label):
    archive = load_archive(path)
    check_cohort(archive, pack)
    checks = Checks()
    scores, cells = score_archive(archive, checks, label)
    c.write(path.with_name(path.stem + '_cells.json'), cells)
    return dict(scoring=scores, cells=len(pack['ids']), archive_sha256=c.sha(path),
                independent_checks=checks.count,
                maximum_scoring_difference=checks.maximum_absolute_difference)


def eval_one(unit):
    from .native_evaluate import math_flags
    math_flags()
    c.verify_lock()
    c.verify_source_seal()
    receipt_path = c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
    if receipt_path.exists():
        receipt = c.read(receipt_path)
        for role in ('source', 'target'):
            assert c.sha(c.PRIVATE / 'evaluations' / unit['name'] / (role + '.npz')) == receipt['outputs'][role]['archive_sha256']
        return receipt
    began = time.perf_counter()
    fit = c.read(c.PUBLIC / 'fits' / (unit['name'] + '.json'))
    path = c.PRIVATE / 'fits' / unit['name'] / 'selected.pt'
    assert c.sha(path) == fit['selected_checkpoint_sha256']
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    assert checkpoint['state']['update'] == fit['selected_update']
    network, metadata = build(unit['arm'], unit['seed'])
    network.load_state_dict(checkpoint['model'], strict=True)
    network = network.cuda().eval()
    blocks, costs, replay = {}, {}, {}
    for role, data_role in (('source', 'val'), ('target', 'test')):
        pack = c.load_data(unit['fold'], data_role, arm=unit['arm'], include_aux_anchors=False)
        output = predict(network, pack)
        costs[role] = dict(network.last_inference_cost)
        destination = c.PRIVATE / 'evaluations' / unit['name'] / (role + '.npz')
        if role == 'source':
            original = c.PRIVATE / 'fits' / unit['name'] / 'source_validation.npz'
            assert c.sha(original) == fit['validation_archive_sha256']
            reference = load_archive(original)
            check_cohort(reference, pack)
            for field in ('queries', 'learned_anchor', 'prediction'):
                np.testing.assert_allclose(output[field], reference[field], atol=2e-6, rtol=1e-5)
                replay[field] = float(np.max(np.abs(output[field] - reference[field])))
            copy_authenticated(original, destination, fit['validation_archive_sha256'])
        else:
            archive_prediction(destination, output, pack)
        blocks[role] = output_receipt(destination, pack, unit['name'] + '/' + role)
    receipt = dict(status='COMPLETE', unit=unit,
        lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
        selected_checkpoint_sha256=fit['selected_checkpoint_sha256'],
        selected_update=fit['selected_update'],target_used_for_selection=False,
        new_optimizer_updates=0,outputs=blocks,parameters=metadata['parameters'],
        source_selected_replay_maximum_encoded_differences=replay,
        inference_cost=costs,seconds=time.perf_counter()-began)
    c.write(receipt_path, receipt)
    return receipt
