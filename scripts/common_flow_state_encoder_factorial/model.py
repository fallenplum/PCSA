"""Registered state estimator by condition-backbone factorial with one Flow head."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import hashlib
import json

import torch
from torch import nn

from scripts.multiprefix_signal_confirmation.model import (
    build as original_build,
    observer_input_guard,
)
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.state_dynamics_shared_flow.model import StateDynamicsFlow, flow
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


ARMS = ('OM16', 'PM16', 'OA16', 'PA16')
POOLED_INITIALIZATION_KEY = 'common_flow_state_encoder_pooled_r16_width40_v1'
ROOT = Path(__file__).resolve().parents[2]
CANONICAL_DIRECTORY = ROOT/'.cache/common_flow_state_encoder_factorial_v1/initializations'
CANONICAL_FORMAT = 'pcsa_common_flow_untrained_initializers_v1'
REQUIRED_SOURCE_FILES = {
    'scripts/state_dynamics_shared_flow/model.py',
    'scripts/signal_only_4lodo_epo/model.py',
    'src/models/battery_mamba_prefix_future/model.py',
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def restore_canonical_initializer(network, backbone, seed, *, required=False):
    """Authenticate and restore an original untrained CPU observer initializer.

    Pooled constructors call this before removing observer modules or creating
    their registered local state projection. Literal reference models can use
    the same function before numerical interface comparisons.
    """
    constructor_hash = parameter_hash(network)
    manifest_path = CANONICAL_DIRECTORY/'manifest.json'
    metadata = dict(
        initialization_mode='local_constructor', canonical_initializer_restored=False,
        original_constructor_state_sha256=constructor_hash,
        original_constructor_matches_canonical=None,
        canonical_observer_initial_state_sha256=None, canonical_manifest_sha256=None,
        canonical_archive_filename=None, canonical_archive_sha256=None,
        canonical_source_environment=None, canonical_source_code_sha256=None)
    if not manifest_path.exists():
        if required:
            raise RuntimeError('AUTHENTICATED_CANONICAL_UNTRAINED_INITIALIZER_REQUIRED')
        return metadata
    manifest_hash = _sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if (manifest['format'] != CANONICAL_FORMAT
            or manifest['status'] != 'AUTHENTICATED_UNTRAINED_CPU_INITIALIZERS'):
        raise ValueError('CANONICAL_UNTRAINED_MANIFEST_FORMAT')
    if set(manifest['entries']) != {f'{kind}/{value}' for kind in ('M', 'A') for value in (3407, 2024)}:
        raise ValueError('CANONICAL_REGISTERED_BACKBONE_SEED_ENTRIES_REQUIRED')
    entry = manifest['entries'][f'{backbone}/{int(seed)}']
    filename = entry['file']
    if (not isinstance(filename, str) or '\\' in filename
            or PurePosixPath(filename).name != filename or not filename.endswith('.pt')):
        raise ValueError('CANONICAL_RELATIVE_ARCHIVE_FILENAME_REQUIRED')
    path = (CANONICAL_DIRECTORY/filename).resolve()
    if not path.is_relative_to(CANONICAL_DIRECTORY.resolve()):
        raise ValueError('CANONICAL_ARCHIVE_PATH_ESCAPES_PRIVATE_INITIALIZATIONS')
    sources = entry['source_code_sha256']
    if not isinstance(sources, dict) or not REQUIRED_SOURCE_FILES <= set(sources):
        raise ValueError('CANONICAL_ORIGINAL_SOURCE_CODE_IDENTITIES_REQUIRED')
    for relative, expected in sources.items():
        source = PurePosixPath(relative)
        if source.is_absolute() or '..' in source.parts or '\\' in relative:
            raise ValueError('CANONICAL_SOURCE_IDENTITY_REQUIRES_REPOSITORY_RELATIVE_PATH')
        local = (ROOT/relative).resolve()
        if not local.is_relative_to(ROOT.resolve()) or _sha256(local) != expected:
            raise ValueError('CANONICAL_ORIGINAL_SOURCE_CODE_SHA_MISMATCH')
    environment = entry['source_environment']
    if (not isinstance(environment, dict) or environment.get('device') != 'cpu'
            or not isinstance(environment.get('torch'), str)
            or not isinstance(environment.get('platform'), str)
            or not all(isinstance(key, str) and isinstance(value, str)
                       for key, value in environment.items())):
        raise ValueError('CANONICAL_SOURCE_CPU_ENVIRONMENT_REQUIRED')
    archive_hash = _sha256(path)
    if archive_hash != entry['archive_sha256']:
        raise ValueError('CANONICAL_UNTRAINED_ARCHIVE_SHA_MISMATCH')
    archive = torch.load(path, map_location='cpu', weights_only=True)
    if (archive['format'] != 'pcsa_untrained_state_dynamics_v1'
            or archive['backbone'] != backbone or archive['seed'] != int(seed)
            or archive['shared'] is not False or archive['r'] != 16
            or archive['untrained'] is not True):
        raise ValueError('CANONICAL_ARCHIVE_UNTRAINED_MODEL_IDENTITY')
    state = archive['model']
    original = network.state_dict()
    if list(state) != list(original):
        raise ValueError('CANONICAL_STATE_PARAMETER_BUFFER_NAMES_MISMATCH')
    for name, tensor in state.items():
        expected = original[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.shape != expected.shape or tensor.dtype != expected.dtype
                or not bool(torch.isfinite(tensor).all())):
            raise ValueError('CANONICAL_STATE_SHAPE_DTYPE_OR_FINITE_MISMATCH')
    for name, tensor in network.generator_h.state_dict().items():
        if not torch.equal(state['generator_h.'+name], state['generator_f.'+name]):
            raise ValueError('CANONICAL_UNTRAINED_INDEPENDENT_GENERATORS_MUST_MATCH_INITIALLY')
    if _sha256(path) != archive_hash or _sha256(manifest_path) != manifest_hash:
        raise ValueError('CANONICAL_INITIALIZER_CHANGED_DURING_AUTHENTICATION')
    network.load_state_dict(state, strict=True)
    restored_hash = parameter_hash(network)
    if restored_hash != entry['parameter_hash']:
        raise ValueError('CANONICAL_UNTRAINED_MODEL_PARAMETER_HASH_MISMATCH')
    metadata.update(
        initialization_mode='authenticated_untrained_initializer_restore',
        canonical_initializer_restored=True,
        original_constructor_matches_canonical=constructor_hash == restored_hash,
        canonical_observer_initial_state_sha256=restored_hash,
        canonical_manifest_sha256=manifest_hash, canonical_archive_filename=filename,
        canonical_archive_sha256=archive_hash, canonical_source_environment=environment,
        canonical_source_code_sha256=sources)
    return metadata


class PooledStateDynamicsFlow(StateDynamicsFlow):
    """Map the original conditioned history summary to the shared r16 state."""

    def __init__(self, backbone='M', seed=3407, *, require_canonical=False):
        super().__init__(backbone=backbone, shared=False, r=16, seed=seed)
        self.initialization_metadata = restore_canonical_initializer(
            self, backbone, seed, required=require_canonical)
        # The parent constructs generator_f as the original independent deep
        # copy. Remove the observer-only modules before exposing parameters.
        del self.generator_h
        del self.measurement
        del self.gain
        with isolated_cpu_seed(_seed(seed, POOLED_INITIALIZATION_KEY)):
            self.state_projection = nn.Sequential(
                nn.Linear(128, 40), nn.GELU(), nn.Linear(40, 16))

    def infer(self, raw, point_mask, cutoff=100, history_identity=False, theta_override=None):
        e, valid, _ = self.local_encode(raw, point_mask, cutoff)
        x = torch.where(valid[..., None], e+self.record_position[None, :cutoff], 0.)
        for block in self.condition_blocks:
            x = block(x, valid)
        x = torch.where(valid[..., None], self.condition_norm(x), 0.)
        mean = x.sum(1)/valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(valid, torch.arange(cutoff, device=x.device)[None], -1).max(-1).values
        last = x[torch.arange(len(x), device=x.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        future_theta = self.generator_f(condition)
        if theta_override is not None:
            _, future_theta = theta_override
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)
        return state, anchor, future_theta, dict(c=condition, theta_f=future_theta, valid=valid)


def build(arm, seed=3407, *, require_canonical=False):
    if arm not in ARMS:
        raise ValueError('REGISTERED_OM16_PM16_OA16_PA16_ARM_REQUIRED')
    backbone = arm[1]
    observer = arm[0] == 'O'
    if arm == 'OM16':
        network, _ = original_build('O-MULTI', seed)
        initialization = restore_canonical_initializer(network, backbone, seed, required=require_canonical)
    elif observer:
        network = StateDynamicsFlow(backbone='A', shared=False, r=16, seed=seed)
        initialization = restore_canonical_initializer(network, backbone, seed, required=require_canonical)
        network.register_forward_pre_hook(observer_input_guard, with_kwargs=True)
    else:
        network = PooledStateDynamicsFlow(backbone=backbone, seed=seed, require_canonical=require_canonical)
        initialization = network.initialization_metadata
        network.register_forward_pre_hook(observer_input_guard, with_kwargs=True)
    state_parameters = (sum(parameter.numel() for module in
                            (network.generator_h, network.measurement, network.gain)
                            for parameter in module.parameters()) if observer else
                        sum(parameter.numel() for parameter in network.state_projection.parameters()))
    metadata = dict(
        arm=arm, seed=int(seed), backbone=backbone, shared=False, state_dim=16,
        state_estimator='observer' if observer else 'pooled_projection',
        parameters=sum(parameter.numel() for parameter in network.parameters()),
        active_parameters=sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad),
        state_estimator_parameters=state_parameters,
        state_estimator_parameter_difference_from_observer=0 if observer else -8,
        initial_state_sha256=parameter_hash(network),
        pooled_initialization_key=None if observer else POOLED_INITIALIZATION_KEY,
        original_common_initialization_keys_preserved=True,
        future_forward_implementation='StateDynamicsFlow.forward',
        output_scale='encoded', observed_soh_input=False, metadata_input=False)
    metadata.update(initialization)
    return network, metadata
