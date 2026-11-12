"""Reuse the validated FAIR optimizer transactions with new cached readouts."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn

from scripts.viq10lodo_srsr_head_anchor_v1 import train as engine
from scripts.signal_only_4lodo_epo.model import parameter_hash
from . import common as c
from . import io
from . import heads
from . import rlinear_decomp


class CachedFuture(nn.Module):
    def __init__(self, head, arm):
        super().__init__()
        self.head = head
        self.arm = arm
        self.fair_arm = 'B0-FAIR'
        self.native_output = False

    def forward(self, summary_by_cutoff, anchor_by_cutoff, cutoff=100, query_records=None):
        if cutoff not in c.CUTOFFS:
            raise ValueError('REGISTERED_PREFIX_REQUIRED')
        index = c.CUTOFFS.index(cutoff)
        return self.head(summary_by_cutoff[:, index], anchor_by_cutoff[:, index],
                         cutoff=cutoff, query_records=query_records)


def build(unit, *, authenticate=True):
    if unit['experiment'] == 'B':
        head, metadata = heads.build(unit['head'], unit['seed'], require_canonical=authenticate)
        model = CachedFuture(head, unit['arm'])
        metadata = dict(metadata, arm=unit['arm'], encoder=unit['encoder'],
                        frozen_representation=True, original_anchor_frozen=True,
                        trained_encoder_parameters=0, deployed_frozen_core_parameters=97773)
    else:
        initial = c.read(c.PUBLIC / 'PREVIOUS_INITIALIZER_AUTHENTICATION.json')
        expected = initial['RLinear-VIQ/' + str(unit['seed'])]
        model, metadata = rlinear_decomp.build(unit['arm'], unit['seed'],
            expected_base_initial_state_sha256=expected if authenticate else None)
    metadata.update(parameters=sum(p.numel() for p in model.parameters()),
                    active_parameters=sum(p.numel() for p in model.parameters()),
                    initial_state_sha256=parameter_hash(model),
                    loss_arm=unit['arm'], builder_arm=unit['arm'], native_output=False,
                    output_space='encoded')
    if unit['experiment'] == 'B':
        metadata['direct_head_parameters'] = 16512 if unit['head'] == 'DIRECT' else 0
        metadata['decoder_parameters'] = 1152 if unit['head'] == 'FLOW' else 1144 if unit['head'] == 'QUERY' else 0
        metadata['frozen_deployment_core_parameters'] = 97773
        metadata['deployment_total_parameters'] = 97773 + metadata['parameters']
    return model, metadata


def initialized_model(unit):
    model, metadata = build(unit)
    initial = c.read(c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json')['initializations']
    key = unit['arm'] + '/' + str(unit['seed'])
    assert metadata['initial_state_sha256'] == initial[key]['initial_state_sha256']
    return model, metadata


def training_mechanism(model, update):
    groups = {}
    named = model.named_parameters()
    parameters = list(named)
    gradients = [p.grad for _, p in parameters if p.grad is not None]
    for name, module in (model.head.named_children() if isinstance(model, CachedFuture)
                         else model.named_children()):
        values = [p.grad.detach().double().square().sum() for p in module.parameters()
                  if p.grad is not None]
        groups[name] = float(torch.stack(values).sum().sqrt()) if values else 0.0
    result = dict(optimizer_update=update, norms=groups,
        parameter_tensors_with_gradient=len(gradients),
        parameter_tensors_with_nonzero_gradient=sum(bool(x.any()) for x in gradients),
        all_recorded_gradients_finite=all(bool(torch.isfinite(x).all()) for x in gradients),
        source_encoder_updated=False if isinstance(model, CachedFuture) else None)
    if not isinstance(model, CachedFuture):
        result['RLinear_components'] = rlinear_decomp.gradient_diagnostics(model)
    return result


def _configured_load(fold, role, *, arm=None, **kwargs):
    unit = _CURRENT_UNIT
    return _ORIGINAL_LOAD(fold, role, arm=arm, seed=unit['seed'],
                          encoder=unit.get('encoder'), **kwargs)


_CURRENT_UNIT = None
_ORIGINAL_LOAD = c.load_data


def fit(unit):
    """Bind the old transaction engine in one isolated worker process."""
    global _CURRENT_UNIT
    _CURRENT_UNIT = unit
    c.math_flags()
    c.load_data = _configured_load
    engine.c = c
    engine.initialized_model = initialized_model
    engine.training_mechanism = training_mechanism
    engine.archive_prediction = io.archive_prediction
    # The original engine imports its sibling io during validation.
    from scripts.viq10lodo_srsr_head_anchor_v1 import io as old_io
    old_io.predict = io.predict
    try:
        return engine.fit(unit)
    finally:
        c.load_data = _ORIGINAL_LOAD
        _CURRENT_UNIT = None
