"""Same historical constructors for valid arms and authenticated author cores."""
import importlib

import torch

from . import common as c
from scripts.signal_only_4lodo_epo.model import _seed
from scripts.signal_only_4lodo_epo.train import state_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


def initialized_model(unit):
    lock = c.verify_lock(unit['arm'])
    configuration = lock['configuration']
    arm = unit['arm']
    if arm in ('PatchTST-VIQ', 'iTransformer-VIQ', 'CPMLP-VIQ', 'TimeMixerPP-VIQ'):
        from scripts.viq10lodo_extension.model import _native_constructor
        network, metadata = _native_constructor(unit, configuration)
    else:
        seed_key = 'pcsa_baseline_validity_repair_v1/' + arm + '/' + unit['fold']
        initialization_seed = _seed(unit['seed'], seed_key)
        with isolated_cpu_seed(initialization_seed):
            if arm == 'RUL-Mamba-VIQ':
                module = importlib.import_module('scripts.viq10lodo_baseline_repair.official_models.rul_mamba')
                network = module.build(seed=initialization_seed)
            else:
                module = importlib.import_module('scripts.viq10lodo_baseline_repair.official_models')
                network = module.build(arm, backend=configuration['operator_backend'])
        metadata = dict(initialization_key=seed_key, initialization_seed=initialization_seed,
                        native_output=True)
    network.arm = arm
    network.native_output = True
    initial_hash = state_hash(network.state_dict())
    path = c.PRIVATE / 'initializations' / (unit['name'] + '.json')
    record = dict(unit=unit, initial_state_sha256=initial_hash,
                  parameters=sum(parameter.numel() for parameter in network.parameters()),
                  lock_sha256=c.sha(c.arm_lock_path(arm)), optimizer_updates=0,
                  environment=dict(torch=str(torch.__version__), device='cpu_constructor'))
    if path.exists() and c.read(path) != record:
        raise ValueError('INITIALIZATION_CHANGED_ON_RESUME')
    c.write(path, record)
    metadata.update(record)
    return network, metadata
