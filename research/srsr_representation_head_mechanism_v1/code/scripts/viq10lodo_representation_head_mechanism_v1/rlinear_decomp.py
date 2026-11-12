"""Matched coordinate and temporal-function controls for RLinear-VIQ.

The original-author RevIN and old VIQ-to-SOH interface remain dependencies.
Only the declared feature-coordinate path or temporal operator is replaced.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from scripts.viq10lodo_srsr_head_anchor_v1 import rlinear_model as original
from scripts.viq10lodo_srsr_head_anchor_v1.rlinear_official import verify_sources


ARMS = ('D-RAW-LINEAR', 'D-NORM-LINEAR', 'D-FULL-MLP')
SEEDS = (31415, 2024, 1234)
COORDINATES = {
    'D-RAW-LINEAR': 'raw',
    'D-NORM-LINEAR': 'normalized',
    'D-FULL-MLP': 'full',
}
PARAMETERS = {
    'D-RAW-LINEAR': 16630,
    'D-NORM-LINEAR': 16630,
    'D-FULL-MLP': 16610,
}
TEMPORAL_MLP_INITIALIZATION_KEY = 'pcsa_rlinear_temporal_mlp100_56_129_v1'


def parameter_hash(model, excluded_prefixes=()):
    """Use the same tensor-byte representation as the old parameter_hash."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith(tuple(excluded_prefixes)):
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def temporal_initialization_seed(seed):
    payload = (TEMPORAL_MLP_INITIALIZATION_KEY + '/' + str(int(seed))).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little') % (2**31)


def make_temporal_mlp(seed):
    """Initialize on the CPU without advancing caller CPU or CUDA streams."""
    derived = temporal_initialization_seed(seed)
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device='cpu').manual_seed(derived)
        torch.random.set_rng_state(generator.get_state())
        with torch.device('cpu'):
            return nn.Sequential(nn.Linear(100, 56), nn.GELU(), nn.Linear(56, 129))


def feature_prediction(model, features, coordinates):
    """Project features in one of the three registered coordinate systems.

    The RAW path retains a common learned channel-affine wrapper. The NORM
    path removes that wrapper after the time map and omits instance-statistic
    restoration. FULL invokes the original official denormalization.
    """
    rev = model.core.rev
    if coordinates == 'raw':
        normalized = features * rev.affine_weight + rev.affine_bias
    elif coordinates in ('normalized', 'full'):
        normalized = rev(features, 'norm')
    else:
        raise ValueError('REGISTERED_RLINEAR_COORDINATES_REQUIRED')
    normalized = model.core.dropout(normalized)
    predicted = model.core.Linear(normalized.transpose(1, 2)).transpose(1, 2)
    if coordinates == 'full':
        return rev(predicted, 'denorm')
    predicted = predicted - rev.affine_bias
    return predicted / (rev.affine_weight + rev.eps * rev.eps)


class DecomposedRLinearVIQ(original.RLinearVIQ):
    """Retain the original input cleaning, slots, anchor and query interface."""

    def feature_prediction(self, features):
        return feature_prediction(self, features, self.decomposition_coordinates)


def build(arm, seed, source_root=None, *, expected_base_initial_state_sha256=None):
    """Build from the old untrained initializer before applying one change.

    The formal caller supplies the authenticated old initializer hash. A
    missing expected hash is recorded explicitly for source-free acceptance.
    """
    if arm not in ARMS:
        raise ValueError('REGISTERED_RLINEAR_DECOMPOSITION_ARM_REQUIRED')
    if seed not in SEEDS:
        raise ValueError('REGISTERED_RLINEAR_DECOMPOSITION_SEED_REQUIRED')
    network = original.build(int(seed), source_root=source_root)
    if (not network.core.rev.affine or network.core.rev.num_features != 1200
            or network.core.rev.eps != 1e-5 or network.core.individual
            or network.core.dropout.p != 0.1):
        raise ValueError('ORIGINAL_RLINEAR_OPERATOR_CONTRACT_REQUIRED')
    if not all(parameter.dtype == torch.float32 and parameter.requires_grad
               for parameter in network.parameters()):
        raise ValueError('UNTRAINED_JOINT_FP32_RLINEAR_REQUIRED')
    original_hash = parameter_hash(network)
    if (expected_base_initial_state_sha256 is not None
            and original_hash != expected_base_initial_state_sha256):
        raise ValueError('CERTIFIED_RLINEAR_UNTRAINED_INITIALIZER_HASH_MISMATCH')
    common_hash = parameter_hash(network, ('core.Linear.',))
    if arm == 'D-FULL-MLP':
        network.core.Linear = make_temporal_mlp(int(seed))
    network.__class__ = DecomposedRLinearVIQ
    network.decomposition_coordinates = COORDINATES[arm]
    network.arm = arm
    network.experiment_arm = arm
    network.native_output = False
    network.fair_arm = 'B0-FAIR'
    network.output_space = 'encoded_soh'
    if parameter_hash(network, ('core.Linear.',)) != common_hash:
        raise ValueError('RLINEAR_COMMON_UNTRAINED_PARAMETERS_CHANGED')
    if arm != 'D-FULL-MLP' and parameter_hash(network) != original_hash:
        raise ValueError('RLINEAR_LINEAR_CONTROL_INITIAL_STATE_CHANGED')
    parameters = sum(parameter.numel() for parameter in network.parameters())
    active = sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)
    temporal_parameters = sum(parameter.numel() for parameter in network.core.Linear.parameters())
    if parameters != PARAMETERS[arm] or active != parameters:
        raise ValueError('RLINEAR_DECOMPOSITION_PARAMETER_COUNT_MISMATCH')
    configuration = dict(network.config)
    configuration.update(
        coordinates=COORDINATES[arm], shared_channel_affine_and_undo=True,
        instance_normalization=arm != 'D-RAW-LINEAR',
        instance_statistics_restoration=arm == 'D-FULL-MLP',
        temporal_operator='MLP_100_56_129_GELU' if arm == 'D-FULL-MLP' else 'Linear_100_129',
        original_cleanup_and_mask_interface=True,
    )
    network.config = configuration
    metadata = dict(
        arm=arm, seed=int(seed), builder_arm=arm, loss_arm=arm,
        underlying_builder='scripts.viq10lodo_srsr_head_anchor_v1.rlinear_model.build',
        original_initialization_key=original.INITIALIZATION_KEY,
        original_initialization_seed=network.initialization_seed,
        authenticated_untrained_base_hash=original_hash,
        canonical_initializer_hash_compared=expected_base_initial_state_sha256 is not None,
        common_untrained_state_sha256=common_hash,
        initial_state_sha256=parameter_hash(network),
        temporal_initialization_key=TEMPORAL_MLP_INITIALIZATION_KEY if arm == 'D-FULL-MLP' else original.INITIALIZATION_KEY,
        temporal_initialization_seed=temporal_initialization_seed(seed) if arm == 'D-FULL-MLP' else network.initialization_seed,
        temporal_parameters=temporal_parameters, RevIN_affine_parameters=2400,
        SOH_readout_parameters=1201, parameters=parameters, active_parameters=active,
        official_source_identity=verify_sources(source_root), configuration=configuration,
        output_space='encoded', native_output=False, fair_arm=network.fair_arm,
        original_input_and_query_forward_inherited=True,
        no_observed_SOH_or_metadata_input=True, pretrained_selected_weights_loaded=False,
        raw_control_retains_learned_affine_wrapper=arm == 'D-RAW-LINEAR',
        ordinary_RevIN_statistics_include_cleaned_padding=True,
        inverse_affine_epsilon='official_eps_squared', optimizer_updates=0,
    )
    return network, metadata


def gradient_diagnostics(model):
    """Record each actual trainable tensor without retaining gradient arrays."""
    tensors = {}
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        tensors[name] = dict(
            has_gradient=gradient is not None,
            finite=bool(torch.isfinite(gradient).all()) if gradient is not None else None,
            norm=float(gradient.detach().double().norm()) if gradient is not None else 0.0,
            nonzero_elements=int(torch.count_nonzero(gradient)) if gradient is not None else 0,
            elements=parameter.numel(),
        )
    return dict(arm=model.arm, scope='caller_current_accumulated_gradient', tensors=tensors,
                all_present=all(row['has_gradient'] for row in tensors.values()),
                all_finite=all(row['finite'] is True for row in tensors.values()),
                all_tensors_nonzero=all(row['nonzero_elements'] > 0 for row in tensors.values()))
