"""Reuse SRSR and Flow, removing only the registered cross-record blocks."""
import torch
from torch import nn
from . import common as c
from scripts.self_reference_selection.model import SelfReferenceFlow, training_mechanism
from scripts.common_flow_state_encoder_factorial import model as original
from scripts.signal_only_4lodo_epo.model import parameter_hash


class ModuleAblationFlow(SelfReferenceFlow):
    def forward_physical(self, physical_viq, point_mask, original_scaler,
                         reference_scaler, *, global_scale=None, **kwargs):
        import numpy as np
        from scripts.self_reference_selection.views import construct_views
        from .views import construct_global_views
        raw = np.asarray(physical_viq, np.float32)
        mask = np.asarray(point_mask, bool)
        if raw.ndim == 4:
            raw, mask = raw[None], mask[None]
        cutoff = kwargs.get('cutoff', 100)
        mask = mask & (np.arange(100)[None, :, None, None] < cutoff)
        raw = np.where(mask[..., None], raw, 0.)
        if self.module_arm == 'SR-GlobalRef':
            if global_scale is None:
                raise ValueError('FROZEN_SOURCE_TRAIN_GLOBAL_REFERENCE_REQUIRED')
            R, N, _ = construct_global_views(raw, mask, original_scaler,
                                             reference_scaler, global_scale)
        else:
            R, N, _ = construct_views(raw, mask, original_scaler, reference_scaler)
        device = next(self.parameters()).device
        return self(torch.as_tensor(R, device=device), torch.as_tensor(mask, device=device),
                    reference=torch.as_tensor(N, device=device), **kwargs)


def build(arm, seed=3407, *, require_canonical=True):
    assert arm in c.NEW_ARMS
    network, metadata = original.build('PM16', seed, require_canonical=False)
    path, identity = c.initializer(seed)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['untrained'] is True and saved['arm'] == 'PM16' and saved['seed'] == seed
    network.load_state_dict(saved['model'], strict=True)
    assert parameter_hash(network) == identity['initial_state_sha256']
    base_hash = parameter_hash(network)
    network.__class__ = ModuleAblationFlow
    network._forward_pre_hooks.clear()
    network._forward_pre_hooks_with_kwargs.clear()
    network.sr_arm = 'SR-111'
    network.module_arm = arm
    network.capture_selection = False
    if arm == 'SR-NoCross':
        assert len(network.condition_blocks) == 2
        network.condition_blocks = nn.ModuleList()
        metadata['state_estimator_parameter_difference_from_observer'] -= 56432
    count = sum(parameter.numel() for parameter in network.parameters())
    assert count == (44093 if arm == 'SR-NoCross' else 100525)
    metadata.update(arm=arm, parameters=count, active_parameters=count,
                    original_PM16_initial_state_sha256=base_hash,
                    initial_state_sha256=parameter_hash(network),
                    canonical_archive_sha256=identity['sha256'],
                    all_parameters_trainable=True, reused_trained_weights=False,
                    SRSR_selection_routes='delta_B_C_from_reference;content_gate_residual_from_R',
                    cross_record_blocks=len(network.condition_blocks),
                    retained_position_and_token_norm=True, pooled_width=128, state_dim=16)
    return network, metadata
