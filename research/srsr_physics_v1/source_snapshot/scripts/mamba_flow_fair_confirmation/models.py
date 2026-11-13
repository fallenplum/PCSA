"""Reuse the three registered models without replacing any trainable layer.

All three existing forward paths return encoded queries and an encoded anchor.
The FAIR names identify a new training protocol, not a changed architecture.
"""
from __future__ import annotations

from scripts.signal_only_4lodo_epo import model as original_mamba
from scripts.viq4lodo_baselines_attribution import adapters as original_baselines


ARMS = ('B0-FAIR', 'CPTransformer-VIQ-FAIR', 'BatteryMFormer-VIQ-FAIR')


def original_arm(arm):
    if arm not in ARMS:
        raise ValueError('ONLY_THREE_REGISTERED_FAIR_METHODS')
    return 'B0' if arm == 'B0-FAIR' else arm.removesuffix('-FAIR')


def build(arm, seed=42, device='cpu'):
    """Return the original module itself; state-dict names/values are preserved."""
    source = original_arm(arm)
    if source == 'B0':
        network, old = original_mamba.build(source, seed=seed, device=device)
    else:
        network, old = original_baselines.build(source, seed=seed, device=device)
    # A Python string is not a Parameter or buffer and cannot change the state
    # dict, initial values, prediction graph, or original auxiliary dispatch.
    network.fair_arm = arm
    metadata = dict(old)
    architecture_config = metadata.pop('config', None)
    if architecture_config is not None:
        metadata['inherited_adapter_configuration_reference'] = architecture_config
        metadata['inherited_configuration_is_new_training_protocol'] = False
    metadata.update(
        arm=arm, original_arm=source, original_seed=int(seed),
        original_initial_state_sha256=old['initial_state_sha256'],
        output_scale='encoded=(native-0.8)/0.2',
        future_query_loss_scale='encoded', public_anchor_loss_scale='encoded',
        public_anchor_weight=1., trainable_architecture_modified=False,
        state_dictionary_names_modified=False, original_heads_preserved=True,
        model_is_wrapper=False,
        deployable_forward_inputs='normalized_record_local_VIQ_and_point_mask_only',
        anchor_semantics=('learned_intercept_added_to_future_Flow'
            if source == 'B0' else 'independent_original_Direct_Head_row99'),
        raw_dense_available=source != 'B0',
        original_prediction_precision=('FP32' if source == 'B0'
            else 'FP16_autocast_with_FP32_loss_and_GradScaler'),
        common_public_objective='masked_query_MSE_encoded+masked_anchor_MSE_encoded',
        inherited_adapter_loss_descriptor_applied=False,
        source_training_auxiliary=(
            '100*dense_point_weighted_recovery_encoded+10*sample_mean_alignment'
            if source == 'BatteryMFormer-VIQ' else 'none'),
    )
    return network, metadata
