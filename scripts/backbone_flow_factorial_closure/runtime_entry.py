"""Bind authenticated frozen implementations to the isolated Linux stage."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import time

import numpy as np
import torch

from . import common as c


BOUND_MARKER = '_pcsa_pm16_balanced_risk_stage_bound'
MODES = ('train', 'source_replay', 'evaluate', 'acceptance')


def install(*, require_lock=True):
    """Authenticate old initializers before rebinding the old common namespace."""
    from scripts.common_flow_state_encoder_factorial import common as old
    from scripts.common_flow_state_encoder_factorial import model
    from scripts.common_flow_state_encoder_factorial import runtime_entry as initializer
    if not getattr(old, BOUND_MARKER, False):
        initializer.install()
        assert model.CANONICAL_DIRECTORY == c.INITIAL_PRIVATE/'initializations'
        assert initializer.MANIFEST == c.INITIAL_PRIVATE/'initializations/pooled_projection_manifest.json'
        assert c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json') == c.sha(
            c.OLD_PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
        c.units()
        for field in ('ROOT', 'STAGE', 'PRIVATE', 'PUBLIC', 'REPORT', 'CONFIG', 'SPEC', 'TASK',
                      'FOLDS', 'QUERY', 'units', 'verify_lock', 'verify_source_seal', 'load_data',
                      'anchor_root', 'loss_root', 'previous_root', 'legacy_root'):
            setattr(old, field, getattr(c, field))
        setattr(old, BOUND_MARKER, True)
    if require_lock:
        c.verify_lock()
    return model.build


def set_math_flags():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def runtime_environment():
    """Return public scalars and separate private process/device identity."""
    dependencies = {}
    for module_name in ('numpy', 'torch', 'torch.nn.init', 'torch.optim.adamw'):
        module = importlib.import_module(module_name)
        path = getattr(module, '__file__', None)
        dependencies[module_name] = dict(version=str(getattr(module, '__version__', 'NA')),
            module_sha256=c.sha(path) if path and Path(path).is_file() else None)
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    public = dict(python=platform.python_version(), platform=platform.system(),
        numpy=np.__version__, torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(device),
        visible_cuda_devices=torch.cuda.device_count(), gpu_total_bytes=properties.total_memory,
        CPU_threads=torch.get_num_threads(), cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        deterministic_algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
        deterministic_algorithms_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        SDPA=dict(flash_enabled=torch.backends.cuda.flash_sdp_enabled(),
            memory_efficient_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math_enabled=torch.backends.cuda.math_sdp_enabled(),
            cudnn_enabled=torch.backends.cuda.cudnn_sdp_enabled()), dependencies=dependencies)
    public['flags'] = {key: public[key] for key in (
        'cudnn_benchmark', 'cudnn_deterministic', 'cuda_matmul_allow_tf32',
        'cudnn_allow_tf32', 'deterministic_algorithms_enabled',
        'deterministic_algorithms_warn_only', 'SDPA')}
    private = dict(pid=os.getpid(), visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        GPU_uuid=str(getattr(properties, 'uuid', 'NA')))
    try:
        lines = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version',
            '--format=csv,noheader'], text=True, timeout=20).splitlines()
        devices = [line.split(',') for line in lines]
        private['driver_by_uuid'] = {row[0].strip(): row[1].strip() for row in devices}
        versions = sorted({row[1].strip() for row in devices})
        public['driver_versions_observed'] = versions
    except (OSError, subprocess.SubprocessError):
        public['driver_versions_observed'] = None
    return public, private


def require_linux_environment(environment):
    assert environment['platform'] == 'Linux', 'FORMAL_RUN_REQUIRES_LINUX'
    assert environment['python'] == '3.11.9', 'FORMAL_RUN_REQUIRES_PYTHON_3_11_9'
    assert environment['torch'] == '2.9.1+cu128', 'FORMAL_RUN_REQUIRES_TORCH_2_9_1_CU128'
    assert environment['cuda_runtime'] == '12.8', 'FORMAL_RUN_REQUIRES_CUDA_RUNTIME_12_8'
    assert ('RTX A6000' in environment['gpu'] and environment['visible_cuda_devices'] == 1), \
        'FORMAL_RUN_REQUIRES_ONE_VISIBLE_RTX_A6000'
    assert not environment['cudnn_benchmark'] and environment['cudnn_deterministic']
    assert not environment['cuda_matmul_allow_tf32'] and not environment['cudnn_allow_tf32']


def runtime_receipt(unit, mode, status, environment, private, **extra):
    name = unit['name'] if unit is not None else 'ACCEPTANCE'
    lock_path = c.REPORT/'EXPERIMENT_LOCK.json'
    value = dict(status=status, unit=unit, mode=mode, environment=environment,
        lock_sha256=c.sha(lock_path) if lock_path.exists() else None,
        runtime_entry_sha256=c.sha(Path(__file__)),
        inherited_historical_missing_fields_not_filled=True, unix=time.time(), **extra)
    public_path = c.PUBLIC/'runtime_actual'/(name+'_'+mode+'.json')
    private_path = c.PRIVATE/'runtime_actual'/(name+'_'+mode+'.json')
    c.write(private_path, dict(value, private_process_identity=private))
    c.write(public_path, dict(value, private_runtime_receipt_sha256=c.sha(private_path)))
    return public_path


def run_mode(mode, unit=None, *, device='cuda:0'):
    assert mode in MODES
    if mode != 'acceptance':
        assert unit in c.units(), 'EXACT_REGISTERED_UNIT_REQUIRED'
        assert mode != 'train' or unit['action'] == 'new_train', 'ONLY_11_REGISTERED_NEW_FITS'
    install(require_lock=mode != 'acceptance')
    set_math_flags()
    environment, private = runtime_environment()
    require_linux_environment(environment)
    runtime_receipt(unit, mode, 'STARTED', environment, private)
    try:
        if mode == 'train':
            old_name = 'scripts.backbone_flow_factorial_closure.train'
            sys.argv = [old_name, json.dumps(unit, separators=(',', ':'))]
            result = runpy.run_module(old_name, run_name='__main__', alter_sys=True)
        elif mode == 'acceptance':
            from .acceptance import run
            result = run(device=device)
        else:
            from . import evaluate
            operation = evaluate.source_replay if mode == 'source_replay' else evaluate.eval_one
            result = operation(unit)
        after, private_after = runtime_environment()
        require_linux_environment(after)
        runtime_receipt(unit, mode, 'COMPLETE', after, private_after,
                        environment_unchanged=environment == after)
    except BaseException as error:
        after, private_after = environment, private
        try:
            after, private_after = runtime_environment()
        except Exception:
            pass
        runtime_receipt(unit, mode, 'FAILED_RETAINED', after, private_after,
                        exception_type=type(error).__name__)
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--unit-json')
    parser.add_argument('--device', default='cuda:0')
    arguments = parser.parse_args()
    unit = json.loads(arguments.unit_json) if arguments.unit_json else None
    assert (unit is None) == (arguments.mode == 'acceptance'), 'REGISTERED_UNIT_ARGUMENT_BOUNDARY'
    run_mode(arguments.mode, unit, device=arguments.device)


if __name__ == '__main__':
    main()
