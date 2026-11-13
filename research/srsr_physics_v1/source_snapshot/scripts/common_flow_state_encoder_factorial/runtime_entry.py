"""Restore authenticated untrained pooled parameters before frozen entry points.

This supplemental controller preserves the frozen network and training code.
Only the four CPU tensors in a pooled state projection are restored, followed
by exact authentication against the original full-model initialization hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import runpy
import sys

import torch

from . import common as c
from . import model as registered_model
from scripts.signal_only_4lodo_epo.model import parameter_hash


MANIFEST = c.PRIVATE/'initializations/pooled_projection_manifest.json'
MANIFEST_FORMAT = 'pcsa_common_flow_untrained_pooled_projection_initializers_v1'
ARCHIVE_FORMAT = 'pcsa_untrained_pooled_state_projection_v1'
WRAPPER_MARKER = '_pcsa_authenticated_pooled_projection_wrapper'
MODULE_PREFIX = 'scripts.common_flow_state_encoder_factorial.'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def authenticated_manifest(lock_sha256):
    manifest_hash = c.sha(MANIFEST)
    manifest = c.read(MANIFEST)
    require(manifest.get('format') == MANIFEST_FORMAT
            and manifest.get('status') == 'AUTHENTICATED_UNTRAINED_LOCAL_CPU_PROJECTIONS'
            and manifest.get('untrained') is True
            and manifest.get('lock_sha256') == lock_sha256
            and manifest.get('initialization_key') == registered_model.POOLED_INITIALIZATION_KEY,
            'POOLED_UNTRAINED_MANIFEST_IDENTITY')
    require(set(manifest['entries']) == {'3407', '2024'}, 'POOLED_REGISTERED_SEEDS_REQUIRED')
    for entry in manifest['entries'].values():
        name = entry['file']
        require(isinstance(name, str) and '\\' not in name
                and PurePosixPath(name).name == name and name.endswith('.pt')
                and '..' not in PurePosixPath(name).parts,
                'POOLED_ARCHIVE_BASENAME_REQUIRED')
        archive = (MANIFEST.parent/name).resolve()
        require(archive.is_relative_to(MANIFEST.parent.resolve()), 'POOLED_ARCHIVE_PATH_ESCAPE')
        require(entry['parameters'] == 5816 and c.sha(archive) == entry['archive_sha256'],
                'POOLED_UNTRAINED_ARCHIVE_SHA_OR_PARAMETER_COUNT')
    require(c.sha(MANIFEST) == manifest_hash, 'POOLED_MANIFEST_CHANGED_DURING_AUTHENTICATION')
    return manifest, manifest_hash


def restore_projection(network, seed, entry):
    path = MANIFEST.parent/entry['file']
    require(c.sha(path) == entry['archive_sha256'], 'POOLED_UNTRAINED_ARCHIVE_SHA')
    archive = torch.load(path, map_location='cpu', weights_only=True)
    require(archive.get('format') == ARCHIVE_FORMAT and archive.get('untrained') is True
            and type(archive.get('seed')) is int and archive['seed'] == int(seed)
            and archive.get('initialization_key') == registered_model.POOLED_INITIALIZATION_KEY
            and archive.get('r') == 16 and archive.get('width') == 40
            and archive.get('input_features') == 128,
            'POOLED_TYPED_UNTRAINED_PROJECTION_IDENTITY')
    state = archive['state_projection']
    reference = network.state_projection.state_dict()
    require(list(state) == list(reference) and len(state) == 4,
            'POOLED_PROJECTION_FOUR_PARAMETER_NAMES_REQUIRED')
    require(sum(value.numel() for value in state.values()) == entry['parameters'] == 5816,
            'POOLED_PROJECTION_PARAMETER_COUNT')
    for name, value in state.items():
        expected = reference[name]
        require(isinstance(value, torch.Tensor) and value.layout == torch.strided
                and value.device.type == 'cpu' and value.shape == expected.shape
                and value.dtype == expected.dtype and bool(torch.isfinite(value).all()),
                'POOLED_PROJECTION_SHAPE_DTYPE_OR_FINITE')
    require(state_hash(state) == entry['state_projection_sha256'], 'POOLED_PROJECTION_STATE_HASH')
    require(c.sha(path) == entry['archive_sha256'], 'POOLED_ARCHIVE_CHANGED_DURING_AUTHENTICATION')
    network.state_projection.load_state_dict(state, strict=True)
    require(state_hash(network.state_projection.state_dict()) == entry['state_projection_sha256'],
            'POOLED_PROJECTION_RESTORED_STATE_HASH')


def install():
    """Install an idempotent constructor wrapper bound to the original lock."""
    original_build = registered_model.build
    if getattr(original_build, WRAPPER_MARKER, False):
        return original_build
    lock = c.verify_lock()
    lock_path = c.REPORT/'EXPERIMENT_LOCK.json'
    lock_hash = c.sha(lock_path)
    manifest, manifest_hash = authenticated_manifest(lock_hash)
    controller_hash = c.sha(Path(__file__))

    def wrapped_build(arm, seed=3407, *, require_canonical=False):
        require(arm in registered_model.ARMS and type(seed) is int and seed in (3407, 2024),
                'RUNTIME_REGISTERED_ARM_SEED_REQUIRED')
        require(c.sha(lock_path) == lock_hash and c.sha(MANIFEST) == manifest_hash,
                'RUNTIME_LOCK_OR_PROJECTION_MANIFEST_CHANGED')
        network, metadata = original_build(arm, seed, require_canonical=True)
        constructor_hash = parameter_hash(network)
        restored = arm.startswith('P')
        entry = manifest['entries'][str(seed)] if restored else None
        if restored:
            restore_projection(network, seed, entry)
        initial_hash = parameter_hash(network)
        expected = lock['initializations'][arm+'/'+str(seed)]
        require(initial_hash == expected['initial_state_sha256'],
                'RUNTIME_FULL_FROZEN_INITIALIZATION_HASH_MISMATCH')
        require(metadata['parameters'] == expected['parameters']
                and metadata['active_parameters'] == expected['active_parameters'],
                'RUNTIME_FROZEN_PARAMETER_COUNT_MISMATCH')
        require(c.sha(lock_path) == lock_hash and c.sha(MANIFEST) == manifest_hash,
                'RUNTIME_IDENTITY_CHANGED_DURING_BUILD')
        metadata = dict(metadata, initial_state_sha256=initial_hash,
            authenticated_pooled_projection_runtime=True,
            pooled_projection_initializer_restored=restored,
            platform_constructor_initial_state_sha256=constructor_hash,
            platform_constructor_matches_frozen_initialization=constructor_hash == initial_hash,
            pooled_projection_manifest_sha256=manifest_hash,
            pooled_projection_archive_filename=entry['file'] if restored else None,
            pooled_projection_archive_sha256=entry['archive_sha256'] if restored else None,
            pooled_projection_state_sha256=entry['state_projection_sha256'] if restored else None,
            runtime_initializer_lock_sha256=lock_hash,
            runtime_initializer_controller_sha256=controller_hash)
        return network, metadata

    setattr(wrapped_build, WRAPPER_MARKER, True)
    registered_model.build = wrapped_build
    # Keep explicit install() useful if an entry module was already imported.
    for suffix in ('train', 'evaluate', 'platform_acceptance'):
        module = sys.modules.get(MODULE_PREFIX+suffix)
        if module is not None and getattr(module, 'build', None) is original_build:
            module.build = wrapped_build
    return wrapped_build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('train', 'evaluate', 'platform_acceptance'), required=True)
    parser.add_argument('--unit-json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume-unit-name', default='RWTH_OA16_seed3407')
    arguments = parser.parse_args()
    if arguments.mode == 'platform_acceptance':
        require(arguments.unit_json is None, 'PLATFORM_ACCEPTANCE_HAS_NO_TRAINING_UNIT')
        forwarded = ['--device', arguments.device, '--resume-unit-name', arguments.resume_unit_name]
    else:
        require(arguments.unit_json is not None, 'REGISTERED_UNIT_JSON_REQUIRED')
        unit = json.loads(arguments.unit_json)
        require(unit in c.units(), 'RUNTIME_UNIT_MUST_EQUAL_REGISTERED_UNIT')
        require(arguments.mode != 'train' or unit['action'] == 'new_train',
                'RUNTIME_TRAIN_ONLY_REGISTERED_NEW_UNITS')
        forwarded = [json.dumps(unit, separators=(',', ':'))]
    install()
    module_name = MODULE_PREFIX+arguments.mode
    sys.argv = [module_name]+forwarded
    runpy.run_module(module_name, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
