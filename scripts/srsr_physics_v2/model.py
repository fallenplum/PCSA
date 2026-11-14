"""Physical feature conditioning with the original authenticated PM16 Flow."""
from __future__ import annotations

import torch

from scripts.multiprefix_signal_confirmation.model import prefix_support
from scripts.srsr_physics_v1 import model as old_physics
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

from .dual_view import PhysicalDualViewAdapter
from .features import VERSION


ARMS = ('V1', 'V2', 'V3', 'V4', 'V5', 'V6')
CANONICAL_ARMS = ('PHYSICS_V2_FUSED', 'PHYSICS_V2_ROUTED')


class SRSRPhysicalV2(old_physics.PhysicsFlow):
    def local_encode_views(self, raw, reference, point_mask, cutoff, features=None):
        if features is None or features.shape != (len(raw), 100, 48):
            raise ValueError('NEW_PHYSICAL_DESCRIPTORS_48_REQUIRED')
        mask = prefix_support(raw, point_mask, cutoff)
        prefix_support(reference, point_mask, cutoff)
        raw = torch.where(mask[..., None], raw, 0.)
        reference = torch.where(mask[..., None], reference, 0.)
        tokens, valid = self.frontend(raw, mask, None, None)
        reference_tokens = self.frontend(reference, mask, None, None)[0]

        record_support = mask.any(dim=-1).any(dim=-1)
        features = torch.where(record_support[..., None], features, 0.)
        additions = self.physical_v2_adapter(features, cutoff=cutoff)

        def positioned(name):
            return additions[name][:, :, None, None, :]

        if self.feature_mode == 'PHYSICS_V2_FUSED':
            joint = (positioned('content') + positioned('delta')
                     + positioned('B') + positioned('C')) * .25
            content = tokens + reference_tokens + joint
            selectors = (content, content, content)
        else:
            content = tokens + positioned('content')
            selectors = (reference_tokens + positioned('delta'),
                         reference_tokens + positioned('B'),
                         reference_tokens + positioned('C'))

        shape = content.shape
        if self.capture_selection:
            positions = torch.as_tensor([index - 1 for index in old_physics.CAPTURE_RECORDS], device=raw.device)
            batch = torch.arange(len(raw), device=raw.device)[:, None, None]
            phases = torch.arange(2, device=raw.device)[None, None, :]
            self._capture_indices = ((batch * 100 + positions[None, :, None]) * 2 + phases).flatten()

        flat_content = content.reshape(-1, 15, 64)
        flattened = {id(content): flat_content}
        flat_selectors = []
        for value in selectors:
            if id(value) not in flattened:
                flattened[id(value)] = value.reshape(-1, 15, 64)
            flat_selectors.append(flattened[id(value)])
        mixed = self._local_mix(flat_content, tuple(flat_selectors), valid.reshape(-1, 15)).reshape(shape)
        pooled = (mixed * valid[..., None]).sum(dim=-2) / valid.sum(dim=-1).clamp_min(1)[..., None]
        phase_valid = mask.any(dim=-1)
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(edges, (raw[..., 1:, :] - raw[..., :-1, :]).abs().sum(dim=-1), 0.).sum(dim=-1)
        cycle_inputs = torch.cat((pooled.flatten(2), phase_valid.to(raw.dtype), lengths), dim=-1)
        encoded_cycles = self.cycle_projection(cycle_inputs)
        record_valid = phase_valid.any(dim=-1)
        encoded_cycles = torch.where(record_valid[..., None], encoded_cycles, 0.)
        return encoded_cycles[:, :cutoff], record_valid[:, :cutoff]


def build(seed, initializer_path, *, arm='PHYSICS_V2_ROUTED'):
    """Preserve the package API and load the original authenticated PM16 archive."""
    if arm not in CANONICAL_ARMS:
        raise ValueError('ONLY_PHYSICS_V2_ROUTED_AND_FUSED_REGISTERED')
    base, original_metadata = old_physics.build('R2', seed, initializer_path)
    del base.physics_groups
    del base.physics_feature_projection
    del base.physics_fusion
    base.__class__ = SRSRPhysicalV2
    with isolated_cpu_seed(_seed(seed, 'srsr_physics_v2_physical_descriptors_adapter')):
        base.physical_v2_adapter = PhysicalDualViewAdapter(hidden=64)

    base.feature_mode = arm
    base.dynamics_arm = 'F0'
    base.sr_arm = 'SR-111' if arm == 'PHYSICS_V2_ROUTED' else 'PM16'
    base.arm = arm
    base.native_output = False
    parameters = sum(parameter.numel() for parameter in base.parameters())
    trainable = sum(parameter.numel() for parameter in base.parameters() if parameter.requires_grad)
    if parameters != 127089 or trainable != parameters:
        raise ValueError('PHYSICAL_V2_EXPECTED_127089_TRAINABLE_PARAMETERS')
    initial_hash = parameter_hash(base)
    metadata = dict(
        arm=arm, seed=int(seed), feature_version=VERSION, feature_mode=arm,
        features_shape='B_100_4x(6value_6mask)',
        feature_group_layout='observed_curve_ICA_DVA_voltage_response_each6values6availability',
        physical_calibration_claim=False, physical_state_identification_claim=False,
        new_feature_gated_by_source_only_eligibility=True,
        backprop_through_delta_B_C=True, physical_dynamics='unchanged_original_analytical_flow',
        parameters=parameters, trainable_parameters=trainable,
        nominal_trainable_parameters=trainable,
        effective_gradient_activity_requires_observed_data_measurement=True,
        adapter_parameters=parameters - 100525,
        original_PM16_parameters=100525,
        original_PM16_initial_state_sha256=original_metadata['original_PM16_initial_state_sha256'],
        initializer_archive_sha256=original_metadata['initializer_archive_sha256'],
        initial_state_sha256=initial_hash, initial_state_hash=initial_hash, init_state_hash=initial_hash,
        output_space='encoded', native_output=False, dynamics_mode='F0', state_dimension=16,
        native_delta_to_encoded_divisor=.2, provided_record_time_divisor=1000.,
        no_SOH_or_metadata_deployment_input=True,
        all_missing_physical_branch='zero_additions;fused_keeps_raw_plus_reference;routed_keeps_original_SR111_routing',
    )
    return base, metadata


def build_for_runtime(arm, seed, initializer_path):
    """Use frozen V labels while data prepares the registered ablation inputs."""
    if arm not in ARMS:
        raise ValueError('REGISTERED_PHYSICAL_V2_ARM_REQUIRED')
    feature_mode = 'PHYSICS_V2_FUSED' if arm == 'V1' else 'PHYSICS_V2_ROUTED'
    network, metadata = build(seed, initializer_path, arm=feature_mode)
    network.arm = arm
    metadata.update(arm=arm, ablation_input_prepared_by_data=arm in ('V3', 'V4', 'V5', 'V6'))
    return network, metadata
