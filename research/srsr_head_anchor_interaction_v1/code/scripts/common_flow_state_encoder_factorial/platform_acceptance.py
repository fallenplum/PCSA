"""Supplemental platform acceptance for the frozen factorial experiment.

The controller authenticates eight initializers, runs the frozen synthetic
tests and four CUDA backward probes, and inspects one optional resume boundary.
It writes a separate platform receipt and private logs. Original experiment
locks, initialization authentication and P0 receipts retain their identities.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from . import common as c
from .model import ARMS, build
from .prepare import _state_hash
from .train import microbatch_objective
from scripts.signal_only_4lodo_epo.train import seed_training


OUTPUT = c.PUBLIC/'SERVER_PLATFORM_ACCEPTANCE.json'
PRIVATE = c.PRIVATE/'platform_acceptance'
TEST_FILE = 'tests/test_common_flow_state_encoder_factorial.py'
DEFAULT_RESUME_UNIT = 'RWTH_OA16_seed3407'


def require(condition, name):
    if not condition:
        raise AssertionError(name)


def environment():
    return dict(python=platform.python_version(), platform=platform.system(),
                architecture=platform.machine(), numpy=np.__version__,
                torch=str(torch.__version__), cuda_build=torch.version.cuda,
                cudnn_version=torch.backends.cudnn.version())


def run_tests():
    command = [sys.executable, '-B', '-m', 'pytest', '-q', '--color=no', TEST_FILE]
    completed = subprocess.run(command, cwd=c.ROOT, capture_output=True,
                               text=True, encoding='utf-8', errors='replace', timeout=600)
    log = PRIVATE/'pytest.txt'
    log.write_text(completed.stdout+'\n'+completed.stderr, encoding='utf-8', newline='\n')
    summaries = re.findall(r'(?m)^(37 passed(?:, \d+ warnings?)? in [^\r\n]+)$', completed.stdout)
    passed = completed.returncode == 0 and len(summaries) == 1
    return dict(status='PASS' if passed else 'FAIL', returncode=completed.returncode,
                expected_passed_tests=37, passed_tests=37 if passed else None,
                builder_scope='frozen_native_constructor_and_graph_including_synthetic_manifest_failure_cases',
                authenticated_projection_runtime_installed=False,
                full_output_private=True, output_sha256=c.sha(log))


def initializers(lock):
    models, rows = {}, []
    for arm in ARMS:
        for seed in (3407, 2024):
            key = arm+'/'+str(seed)
            expected = lock['initializations'][key]
            row = dict(arm=arm, seed=seed,
                       expected_initial_state_sha256=expected['initial_state_sha256'])
            try:
                model, metadata = build(arm, seed, require_canonical=True)
                state = model.state_dict()
                actual = _state_hash(state)
                schema = [(name, str(value.dtype), list(value.shape)) for name, value in state.items()]
                schema_hash = hashlib.sha256(json.dumps(schema, separators=(',', ':')).encode()).hexdigest()
                common = {name: value for name, value in state.items()
                          if not name.startswith(('generator_h.', 'measurement.', 'gain.', 'state_projection.'))}
                common_hash = _state_hash(common)
                matches = (actual == metadata['initial_state_sha256'] == expected['initial_state_sha256']
                           and metadata['parameters'] == expected['parameters']
                           and metadata['active_parameters'] == expected['active_parameters']
                           and schema_hash == expected['parameter_buffer_schema_sha256']
                           and common_hash == expected['common_state_dictionary_sha256']
                           and metadata['canonical_initializer_restored'] is True)
                row.update(status='PASS' if matches else 'FAIL_FROZEN_INITIALIZER_MISMATCH',
                    actual_initial_state_sha256=actual, parameters=metadata['parameters'],
                    active_parameters=metadata['active_parameters'], parameter_buffer_schema_sha256=schema_hash,
                    expected_parameter_buffer_schema_sha256=expected['parameter_buffer_schema_sha256'],
                    common_state_dictionary_sha256=common_hash,
                    expected_common_state_dictionary_sha256=expected['common_state_dictionary_sha256'],
                    canonical_initializer_restored=metadata['canonical_initializer_restored'],
                    canonical_observer_initial_state_sha256=metadata['canonical_observer_initial_state_sha256'],
                    original_constructor_state_sha256=metadata['original_constructor_state_sha256'])
                for field in ('authenticated_pooled_projection_runtime',
                              'pooled_projection_initializer_restored',
                              'platform_constructor_initial_state_sha256',
                              'platform_constructor_matches_frozen_initialization',
                              'pooled_projection_manifest_sha256',
                              'pooled_projection_archive_filename',
                              'pooled_projection_archive_sha256',
                              'pooled_projection_state_sha256',
                              'runtime_initializer_lock_sha256',
                              'runtime_initializer_controller_sha256'):
                    if field in metadata:
                        row[field] = metadata[field]
                models[key] = model
            except Exception as error:
                row.update(status='ERROR', exception_type=type(error).__name__)
                (PRIVATE/('initializer_'+arm+'_'+str(seed)+'.txt')).write_text(
                    traceback.format_exc(), encoding='utf-8', newline='\n')
            rows.append(row)
    return models, rows


def finite_tensors(value):
    if torch.is_tensor(value):
        require(bool(torch.isfinite(value).all()), 'NONFINITE_RESUME_TENSOR')
    elif isinstance(value, dict):
        for item in value.values():
            finite_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite_tensors(item)


def rng_format(value):
    require(set(value) == {'python', 'numpy', 'torch', 'cuda'}, 'RESUME_RNG_KEYS')
    require(value['torch'].dtype == torch.uint8 and value['torch'].ndim == 1,
            'RESUME_CPU_RNG_FORMAT')
    require(isinstance(value['cuda'], list) and len(value['cuda']) == 1
            and all(item.dtype == torch.uint8 and item.ndim == 1 for item in value['cuda']),
            'RESUME_SINGLE_VISIBLE_GPU_RNG_FORMAT')
    require(isinstance(value['python'], tuple) and len(value['python']) == 3
            and value['numpy'][0] == 'MT19937' and len(value['numpy'][1]) == 624,
            'RESUME_PYTHON_NUMPY_RNG_FORMAT')


def resume_boundary(name, models, lock_sha, lock):
    unit = next((item for item in c.units() if item['name'] == name), None)
    require(unit is not None and unit['action'] == 'new_train', 'REGISTERED_RESUME_UNIT_REQUIRED')
    root = c.PRIVATE/'fits'/name
    checkpoint_path, intent_path = root/'last.pt', root/'journal'/'0000101.pt'
    if not checkpoint_path.is_file() or not intent_path.is_file():
        return dict(status='NA_FILES_UNAVAILABLE', unit=name,
                    last_checkpoint_available=checkpoint_path.is_file(),
                    intent_101_available=intent_path.is_file(),
                    model_forwards=0, optimizer_calls=0, optimizer_materializations=0)
    key = unit['arm']+'/'+str(unit['seed'])
    require(key in models, 'RESUME_REFERENCE_CONSTRUCTOR_UNAVAILABLE')
    network = models[key]
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    intent = torch.load(intent_path, map_location='cpu', weights_only=False)
    require(checkpoint['unit'] == unit and checkpoint['lock_sha256'] == lock_sha
            and checkpoint['initial_state_sha256'] == lock['initializations'][key]['initial_state_sha256'],
            'RESUME_CHECKPOINT_IDENTITY')
    state = checkpoint['state']
    require(state['update'] == state['attempt'] == state['last_validated'] == 100
            and state['skips'] == 0 and checkpoint['scaler'] == {}, 'RESUME_EXACT_UPDATE100_BOUNDARY')
    rng_format(checkpoint['rng'])
    rng_format(intent['rng_after_forward'])
    require(intent['previous_attempt'] == 100
            and intent['next_state']['attempt'] == intent['next_state']['update'] == 101
            and intent['record']['attempt'] == intent['record']['update'] == 101
            and intent['finite'] is True and intent['scaler_after'] == {}, 'RESUME_INTENT100_TO101')
    reference = network.state_dict()
    require(list(checkpoint['model']) == list(reference), 'RESUME_MODEL_STATE_NAMES')
    for field, value in checkpoint['model'].items():
        require(value.shape == reference[field].shape and value.dtype == reference[field].dtype,
                'RESUME_MODEL_STATE_GEOMETRY')
    finite_tensors(checkpoint['model'])
    finite_tensors(checkpoint['optimizer']['state'])
    optimizer_steps = [float(value['step']) for value in checkpoint['optimizer']['state'].values() if 'step' in value]
    require(optimizer_steps and max(optimizer_steps) == 100, 'RESUME_OPTIMIZER_STEP100_COUNTER')
    names = [parameter_name for parameter_name, _ in network.named_parameters()]
    require([parameter_name for parameter_name, _ in intent['gradients']] == names,
            'RESUME_GRADIENT_PARAMETER_NAME_ORDER')
    parameters = dict(network.named_parameters())
    for parameter_name, packed in intent['gradients']:
        if packed is None:
            continue
        parameter = parameters[parameter_name]
        if isinstance(packed, dict):
            require(packed['shape'] == list(parameter.shape) and packed['dtype'] == str(parameter.dtype)
                    and packed['kind'] in ('dense', 'sparse_flat_bits_preserving'), 'RESUME_PACKED_GRADIENT_GEOMETRY')
        else:
            require(packed.shape == parameter.shape and packed.dtype == parameter.dtype,
                    'RESUME_DENSE_GRADIENT_GEOMETRY')
        finite_tensors(packed)
    commit = root/'steps'/'0000101.json'
    result = dict(status='PASS', unit=name, checkpoint_update=100, previous_attempt=100,
        intent_next_attempt=101, gradient_parameter_names_verified=len(names),
        resume_checkpoint_sha256=c.sha(checkpoint_path), intent_101_sha256=c.sha(intent_path),
        original_commit101_present=commit.is_file(),
        original_commit101_sha256=c.sha(commit) if commit.is_file() else None,
        RNG_restored=False, gradients_restored=False, model_forwards=0,
        optimizer_calls=0, optimizer_materializations=0)
    del checkpoint, intent
    return result


def synthetic_inputs(device):
    generator = torch.Generator().manual_seed(20261104)
    raw = .03*torch.randn(8, 100, 2, 150, 3, generator=generator)
    mask = torch.rand(8, 100, 2, 150, generator=generator) > .1
    mask[:, 15:18] = False
    raw[~mask] = float('nan')
    target = torch.randn(8, 128, generator=generator)
    support = torch.rand(8, 128, generator=generator) > .2
    target[~support] = float('nan')
    main_mask = torch.tensor([True, False, True, False, True, False, True, False])
    auxiliary_mask = torch.tensor([False, True, True, False, False, True, True, False])
    main_anchor = torch.linspace(.2, .9, 8)
    auxiliary_anchor = torch.linspace(.3, .8, 8)
    main_anchor[~main_mask] = float('nan')
    auxiliary_anchor[~auxiliary_mask] = float('nan')
    return tuple(value.to(device) for value in (
        raw, mask, target, support, main_anchor, main_mask, auxiliary_anchor, auxiliary_mask))


def cuda_probe(arm, network, expected_hash, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    network.to(device).train()
    network.zero_grad(set_to_none=True)
    raw, mask, target, support, anchor, anchor_mask, auxiliary_anchor, auxiliary_mask = synthetic_inputs(device)
    calls = []
    def input_guard(module, args, kwargs):
        require(not args and set(kwargs) <= {'raw', 'point_mask', 'cutoff'},
                'SYNTHETIC_FORWARD_INPUT_WHITELIST')
        calls.append(kwargs.get('cutoff', 100))
    handle = network.register_forward_pre_hook(input_guard, with_kwargs=True)
    started = time.perf_counter()
    try:
        seed_training(3407)
        loss, _ = microbatch_objective(network, arm, dict(raw=raw, point_mask=mask),
            target, support, anchor, anchor_mask, int(support.sum()), int(anchor_mask.sum()),
            40, auxiliary_anchor, auxiliary_mask, int(auxiliary_mask.sum()))
        require(bool(torch.isfinite(loss)), 'NONFINITE_SYNTHETIC_CUDA_LOSS')
        loss.backward()
        torch.cuda.synchronize(device)
        require(calls == [100, 40], 'SYNTHETIC_MAIN_AUXILIARY_FORWARD_ORDER')
        gradients = [parameter.grad for parameter in network.parameters() if parameter.requires_grad]
        require(gradients and all(value is not None and bool(torch.isfinite(value).all()) for value in gradients),
                'SYNTHETIC_ACTIVE_GRADIENT_PATHS')
        require(any(bool((value != 0).any()) for value in gradients), 'SYNTHETIC_NONZERO_GRADIENT_PATH')
        result = dict(status='PASS', arm=arm, seed=3407, batch_size=8, query_count=128,
            forward_calls=2, main_forward_calls=1, auxiliary_forward_calls=1,
            cutoff_sequence=calls, backward_calls=1, optimizer_calls=0, optimizer_updates=0,
            gradient_parameter_tensors=len(gradients),
            gradient_parameter_elements=sum(value.numel() for value in gradients),
            synthetic_encoded_loss=float(loss.detach().cpu()), seconds=time.perf_counter()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    finally:
        handle.remove()
        network.zero_grad(set_to_none=True)
        network.cpu()
    require(_state_hash(network.state_dict()) == expected_hash, 'SYNTHETIC_BACKWARD_CHANGED_INITIAL_WEIGHTS_OR_BUFFERS')
    result['parameters_and_buffers_unchanged'] = True
    return result


def write_result(value):
    if OUTPUT.exists():
        previous = OUTPUT.read_bytes()
        folder = PRIVATE/'previous_results'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/(hashlib.sha256(previous).hexdigest()+'.json')
        if path.exists():
            require(path.read_bytes() == previous, 'PREVIOUS_PLATFORM_RECEIPT_IDENTITY')
        else:
            path.write_bytes(previous)
    c.write(OUTPUT, value)


def main(device_name, resume_unit_name):
    PRIVATE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = dict(status='RUNNING', environment=environment(), controller_sha256=c.sha(Path(__file__)),
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started)),
        new_source_arrays_read=0, new_target_arrays_read=0, real_data_optimizer_updates=0,
        synthetic_optimizer_updates=0, original_P0_overwritten=False,
        original_initialization_authentication_overwritten=False)
    runtime_wrapped = bool(getattr(build, '_pcsa_authenticated_pooled_projection_wrapper', False))
    result['authenticated_projection_runtime_installed'] = runtime_wrapped
    result['initialization_and_CUDA_builder_scope'] = (
        'authenticated_runtime_projection_restore_exact_original_full_model_hash' if runtime_wrapped
        else 'frozen_native_constructor_exact_original_full_model_hash')
    try:
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        lock = c.verify_lock()
        lock_sha = c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        result.update(lock_sha256=lock_sha, frozen_code_files_verified=len(lock['code_sha256']))
        result['synthetic_tests'] = run_tests()
        models, rows = initializers(lock)
        result['initializations'] = rows
        result['untrained_constructor_calls_outside_pytest'] = 8
        result['all_frozen_initial_states_match'] = all(row['status'] == 'PASS' for row in rows)
        try:
            result['resume_boundary'] = resume_boundary(resume_unit_name, models, lock_sha, lock)
        except Exception as error:
            (PRIVATE/'resume_boundary_error.txt').write_text(traceback.format_exc(), encoding='utf-8', newline='\n')
            result['resume_boundary'] = dict(status='FAIL', unit=resume_unit_name,
                exception_type=type(error).__name__, model_forwards=0, optimizer_calls=0, optimizer_materializations=0)
        result['synthetic_CUDA_profiles'] = []
        base_pass = result['synthetic_tests']['status'] == 'PASS' and result['all_frozen_initial_states_match']
        if base_pass:
            device = torch.device(device_name)
            require(device.type == 'cuda' and torch.cuda.is_available(), 'CUDA_PLATFORM_REQUIRED')
            require(torch.cuda.device_count() == 1, 'EXPLICIT_SINGLE_VISIBLE_DEVICE_REQUIRED')
            torch.cuda.set_device(device)
            result['environment'].update(gpu=torch.cuda.get_device_name(device),
                gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory,
                visible_cuda_devices=torch.cuda.device_count())
            for arm in ARMS:
                key = arm+'/3407'
                try:
                    row = cuda_probe(arm, models[key], lock['initializations'][key]['initial_state_sha256'], device)
                except Exception as error:
                    (PRIVATE/('CUDA_'+arm+'.txt')).write_text(traceback.format_exc(), encoding='utf-8', newline='\n')
                    row = dict(status='FAIL', arm=arm, exception_type=type(error).__name__, optimizer_calls=0,
                               forward_calls=None, backward_calls=None,
                               forward_call_upper_bound=2, backward_call_upper_bound=1)
                result['synthetic_CUDA_profiles'].append(row)
                gc.collect()
                torch.cuda.empty_cache()
        cuda_pass = (len(result['synthetic_CUDA_profiles']) == 4
                     and all(row['status'] == 'PASS' for row in result['synthetic_CUDA_profiles']))
        result['synthetic_CUDA_status'] = ('PASS' if cuda_pass else 'FAIL' if base_pass
                                           else 'NOT_RUN_PRIOR_ACCEPTANCE_FAILED')
        result['platform_tests_passed'] = base_pass and cuda_pass
        resume_status = result['resume_boundary']['status']
        result['migration_ready'] = result['platform_tests_passed'] and resume_status == 'PASS'
        if result['migration_ready']:
            result['status'] = 'PASS'
        elif result['platform_tests_passed'] and resume_status == 'NA_FILES_UNAVAILABLE':
            result['status'] = 'PASS_PLATFORM_ONLY_RESUME_CHECK_NA'
        else:
            result['status'] = 'FAIL'
        result['seconds'] = time.time()-started
        write_result(result)
        print('SERVER_PLATFORM_ACCEPTANCE', result['status'], 'MIGRATION_READY', result['migration_ready'], flush=True)
        return 0 if result['platform_tests_passed'] and resume_status != 'FAIL' else 1
    except Exception as error:
        (PRIVATE/'controller_error.txt').write_text(traceback.format_exc(), encoding='utf-8', newline='\n')
        result.update(status='FAIL', exception_type=type(error).__name__, migration_ready=False,
                      seconds=time.time()-started)
        write_result(result)
        print('SERVER_PLATFORM_ACCEPTANCE FAIL', type(error).__name__, flush=True)
        return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume-unit-name', default=DEFAULT_RESUME_UNIT)
    args = parser.parse_args()
    sys.exit(main(args.device, args.resume_unit_name))
