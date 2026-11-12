"""Task adapters executing pinned author model classes and operators."""
import ast
import hashlib
import importlib
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat

from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.common_flow_state_encoder_factorial import model as original
from . import common as c


def verify_sources():
    manifest = c.read(c.CONFIG / 'OFFICIAL_SOURCES.json')
    folder = c.ROOT / '.cache/official_mamba_sources_v1'
    for relative, digest in manifest['files'].items():
        assert c.sha(folder / relative) == digest, relative
    return folder, manifest


def official_mamba_package():
    folder, _ = verify_sources()
    path = folder / 'mamba/mamba_ssm'
    if 'mamba_ssm' in sys.modules:
        assert list(sys.modules['mamba_ssm'].__path__) == [str(path)]
    else:
        # Keep the original modules and operators while avoiding unrelated LM imports.
        package = types.ModuleType('mamba_ssm')
        package.__path__ = [str(path)]
        sys.modules['mamba_ssm'] = package
    return importlib.import_module('mamba_ssm.modules.mamba3').Mamba3


def execute_classes(namespace, path, names):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=path.name)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    assert set(names) <= classes.keys()
    selected = ast.Module(body=[classes[name] for name in names], type_ignores=[])
    exec(compile(selected, path.name, 'exec'), namespace)


def official_mambasl_class():
    folder, _ = verify_sources()
    official_mamba_package()
    selective = importlib.import_module('mamba_ssm.ops.selective_scan_interface')
    namespace = dict(torch=torch, nn=nn, F=F, math=math, rearrange=rearrange,
                     repeat=repeat, causal_conv1d_fn=None,
                     selective_scan_fn=selective.selective_scan_ref,
                     selective_state_update=None, __name__='_pcsa_official_mambasl')
    execute_classes(namespace, folder / 'MambaSL/layers/Embed.py', ['PositionalEmbedding'])
    execute_classes(namespace, folder / 'MambaSL/layers/RevIN.py', ['RevIN'])
    execute_classes(namespace, folder / 'MambaSL/layers/MambaBlock.py', ['Mamba_TimeVariant'])
    execute_classes(namespace, folder / 'MambaSL/models/MambaSingleLayer.py',
                    ['TokenEmbedding_cls', 'DataEmbedding_cls', 'Model'])
    return namespace['Model']


class MambaSLTrajectory(nn.Module):
    native_output = True

    def __init__(self):
        super().__init__()
        configuration = c.configurations()['MambaSL-VIQ']['official_model_config']
        self.config = dict(configuration)
        self.network = official_mambasl_class()(SimpleNamespace(**configuration))
        self.arm = 'MambaSL-VIQ'

    def forward(self, raw, point_mask):
        assert raw.shape[1:] == (100, 2, 150, 3)
        safe = torch.where(point_mask[..., None], raw, 0.0)
        record_values = safe.reshape(len(raw), 100, 900)
        record_mask = point_mask.reshape(len(raw), 100, 300)
        values = torch.cat((record_values, record_mask.to(raw.dtype)), dim=-1)
        valid_records = record_mask.any(dim=-1).to(raw.dtype)
        prediction = self.network(values, valid_records)
        assert prediction.shape == (len(raw), 129)
        return dict(anchor=prediction[:, 0], queries=prediction[:, 1:])

    def training_auxiliary(self, output, supervision):
        return {}


class MaskedOfficialMamba3(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.core = official_mamba_package()(
            d_model=width, d_state=128, expand=2, headdim=64,
            ngroups=1, rope_fraction=0.5, is_mimo=False, chunk_size=64,
            is_outproj_norm=False,
        )

    def forward(self, tokens, valid):
        safe = torch.where(valid[..., None], tokens, 0.0)
        lengths = valid.sum(-1)
        present = lengths > 0
        output = torch.zeros_like(safe)
        if not bool(present.any()):
            return output
        selected = safe[present]
        selected_valid = valid[present]
        if bool(selected_valid.all()):
            result = self.core(selected)
        else:
            flat_values = selected[selected_valid].unsqueeze(0)
            selected_lengths = lengths[present].to(torch.int32)
            offsets = torch.cat((torch.zeros(1, device=tokens.device, dtype=torch.int32),
                                 selected_lengths.cumsum(0).to(torch.int32)))
            packed = self.core(flat_values, cu_seqlens=offsets)
            result = torch.zeros_like(selected)
            result[selected_valid] = packed.squeeze(0)
        output[present] = result.to(tokens.dtype)
        return output


class OfficialMamba3Flow(original.PooledStateDynamicsFlow):
    native_output = False

    def forward(self, raw, point_mask, reference=None, **kwargs):
        return super().forward(raw=raw, point_mask=point_mask, **kwargs)


def build(arm, seed=3407, *, require_canonical=True):
    assert arm == 'Mamba3-Flow'
    network, metadata = original.build('PM16', seed, require_canonical=False)
    archive_path, identity = c.base_initializer(seed)
    archive = torch.load(archive_path, map_location='cpu', weights_only=True)
    assert archive['untrained'] is True and archive['seed'] == seed
    network.load_state_dict(archive['model'], strict=True)
    assert parameter_hash(network) == identity['initial_state_sha256']
    network.__class__ = OfficialMamba3Flow
    network._forward_pre_hooks.clear()
    network._forward_pre_hooks_with_kwargs.clear()
    blocks = [('local', network.local)]
    blocks.extend(('history_' + str(index), block) for index, block in enumerate(network.condition_blocks))
    for name, block in blocks:
        with isolated_cpu_seed(_seed(seed, 'pcsa_official_mamba3_flow_v1/' + name)):
            block.mixer = MaskedOfficialMamba3(block.norm.normalized_shape[0])
    network.arm = arm
    count = sum(parameter.numel() for parameter in network.parameters())
    metadata.update(arm=arm, parameters=count, active_parameters=count,
                    initial_state_sha256=parameter_hash(network),
                    original_PM16_archive_sha256=identity['sha256'],
                    implementation='official_Mamba3_SISO_local_and_history_blocks_with_original_Flow',
                    weights_precision='FP32', kernel_internal_precision='official_BF16_with_FP32_state',
                    observed_soh_input=False, metadata_input=False)
    return network, metadata


def initialized_model(unit):
    assert unit in c.units() and unit['arm'] == 'MambaSL-VIQ'
    path = c.PRIVATE / 'initializations' / (unit['name'] + '.pt')
    receipt_path = c.PUBLIC / 'initialization_receipts' / (unit['name'] + '.json')
    receipt = c.read(receipt_path)
    assert c.sha(path) == receipt['archive_sha256']
    with isolated_cpu_seed(_seed(unit['seed'], 'pcsa_official_mambasl_v1/' + unit['fold'])):
        model = MambaSLTrajectory()
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['unit'] == unit and saved['untrained'] is True and saved['optimizer_updates'] == 0
    model.load_state_dict(saved['model'], strict=True)
    assert parameter_hash(model) == saved['initial_state_sha256'] == receipt['initial_state_sha256']
    count = sum(parameter.numel() for parameter in model.parameters())
    metadata = dict(arm=unit['arm'], parameters=count, trainable_parameters=count,
                    initial_state_sha256=receipt['initial_state_sha256'],
                    initialization_archive_sha256=receipt['archive_sha256'],
                    native_output=True, output_space='native_soh',
                    implementation='author_model_and_reference_selective_scan;129_regression_rows')
    return model, metadata


def training_mechanism(model, update):
    norms = {}
    for name, module in [('frontend', model.frontend), ('local', model.local),
                         ('history', model.condition_blocks), ('decoder', model.decoder)]:
        gradients = [parameter.grad.square().sum() for parameter in module.parameters()
                     if parameter.grad is not None]
        norms[name] = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.0
    return dict(optimizer_update=update, gradient_scope='effective_batch_before_clip', norms=norms)
