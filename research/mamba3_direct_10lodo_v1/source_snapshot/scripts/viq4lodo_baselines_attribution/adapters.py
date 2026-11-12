"""Explicit signal-only adapters for the two existing, direct-output baselines.

Deployment forward accepts only normalized, record-local VIQ and its support.
Source future labels are accepted by a separate training-only auxiliary function.
No label, metadata, dataset identity or future length is a prediction argument.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'baselines' / 'BatteryMFormer'
ARMS = ('CPTransformer-VIQ', 'BatteryMFormer-VIQ')
QUERY_RECORDS = tuple(int(x) for x in torch.linspace(101., 5000., 128, dtype=torch.float64).round())


def resolved_config(arm):
    if arm not in ARMS:
        raise ValueError('UNKNOWN_VIQ_BASELINE')
    original = json.loads((ROOT / 'configs' / 'baselines.json').read_text(encoding='utf-8-sig'))
    name = arm.removesuffix('-VIQ')
    # These defaults come from run_paper_cell.baseline_command and run_main's
    # argparse defaults; no candidate or target result influences them.
    config = {
        'task_name': 'soh_forecast', 'input_mode': 'current_voltage',
        'seq_len': 1, 'activation': 'gelu', 'factor': 1, 'dropout': .1,
        'd_llm': 1024, 'enc_in': 3, 'lradj': 'constant', 'warmup_epochs': 5,
        **original['common'], **original[name],
    }
    if name == 'BatteryMFormer':
        config['stride'] = config['kernel_size']
    config.update({'model': name, 'arm': arm, 'phase4_trajectory_only': True,
                   'grad_clip_called': False, 'optimizer': 'AdamW',
                   'prediction_records': [1, 5000], 'query_records': list(QUERY_RECORDS),
                   'public_anchor_loss_scale': 'native', 'public_anchor_weight': 1.,
                   'future_query_loss_scale': 'old_encoded',
                   'input_metadata': False, 'observed_soh_input': False})
    return config


def _vendor_module(name):
    vendor_string = str(VENDOR)
    if vendor_string not in sys.path:
        sys.path.insert(0, vendor_string)
    # The vendored files use unqualified layers/utils imports. Fail closed if
    # another checkout has already supplied those modules in this process.
    for key in ('layers', 'utils'):
        module = sys.modules.get(key)
        if module is not None:
            path = getattr(module, '__file__', None)
            if path and VENDOR.resolve() not in Path(path).resolve().parents:
                raise RuntimeError('VENDOR_NAMESPACE_FROM_DIFFERENT_CHECKOUT_' + key)
    key = '_pcsa_viq4lodo_vendor_' + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, VENDOR / 'models' / (name + '.py'))
        if spec is None or spec.loader is None:
            raise RuntimeError('VENDOR_MODEL_UNAVAILABLE')
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def curve_interface(raw, point_mask):
    """Flatten charge then discharge storage coordinates; no resampling."""
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError('RAW_B_100_2_150_3_REQUIRED')
    if point_mask.shape != raw.shape[:-1] or point_mask.dtype != torch.bool:
        raise ValueError('BOOLEAN_POINT_SUPPORT_REQUIRED')
    if not bool(torch.isfinite(raw[point_mask]).all()):
        raise ValueError('FINITE_SUPPORTED_INPUT_REQUIRED')
    clean = torch.where(point_mask[..., None], raw, 0.)
    curves = clean.permute(0, 1, 4, 2, 3).reshape(len(raw), 100, 3, 300).contiguous()
    points = point_mask.reshape(len(raw), 100, 300)
    records = points.any(-1)
    return curves, points, records


def safe_key_mask(valid, query_count):
    """Preserve the key mask and use one constant fallback for an empty row."""
    safe = valid.clone()
    empty = ~safe.any(-1)
    safe[empty, 0] = True
    return (~safe)[:, None, None, :].expand(-1, 1, query_count, -1)


def select_outputs(prediction):
    if prediction.ndim != 2 or prediction.shape[1] != 5000:
        raise ValueError('DIRECT_HEAD_REQUIRES_5000_RECORDS')
    query_index = torch.as_tensor(QUERY_RECORDS, dtype=torch.long, device=prediction.device) - 1
    return {'prediction': prediction, 'queries': prediction[:, query_index],
            'anchor': prediction[:, 99]}


class SignalOnlyBaseline(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.config = resolved_config(arm)
        module = _vendor_module(self.config['model'])
        self.base = module.Model(SimpleNamespace(**self.config))
        if arm == 'CPTransformer-VIQ':
            # Unused historical-SOH forecasting branches are absent, rather
            # than counted as capacity of the signal-only deployment model.
            del self.base.soh_embed
            del self.base.soh_output_projection
            del self.base.decomposition
        else:
            # lambda_life_loss=0 in the original frozen configuration. This
            # unused source-target head is not part of this adapter's graph.
            del self.base.life_predictor

    def _cp_forward(self, curves, record_mask):
        base = self.base
        x = base.intra_flatten(curves)
        x = base.intra_embed(x)
        for block in base.intra_MLP:
            x = block(x)
        x = base.pe(x) + x
        mask = safe_key_mask(record_mask, 100)
        x, _ = base.encoder(x, attn_mask=mask)
        return select_outputs(base.output_projection(x.reshape(len(x), -1)))

    def _bmf_forward(self, curves, point_mask, record_mask):
        base = self.base
        n = len(curves)
        # Fixed constants, created from shape alone: no old SOH/feature/cache
        # field is loaded to manufacture a placeholder or missingness signal.
        condition = curves.new_zeros(n, 1, self.config['d_llm'])
        condition_embed = base.aging_condition_embed(condition)
        fourth_channel = curves.new_zeros(n, 100, 1, 300)
        four_curves = torch.cat((curves, fourth_channel), dim=2)
        patches = base.soc_patch_encoder(four_curves, record_mask.to(curves.dtype))
        x = base.intra_flatten(four_curves)
        x = base.intra_embed(x)
        for block in base.intra_MLP:
            x = block(x)
        empty_manual = curves.new_zeros(n, 100, self.config['enc_in'])
        x = base.feature_embed(empty_manual) + x
        source = torch.cat((x, patches), dim=1)
        source = base.source_norm(base.pe(source) + source)
        # Each patch is a storage interval. Its support is derived exclusively
        # from observed VIQ points, not real SOC, chemistry or future labels.
        patch_valid = point_mask.unfold(-1, self.config['kernel_size'],
                                        self.config['stride']).any(-1).any(1)
        source_valid = torch.cat((record_mask, patch_valid), dim=1)
        cross_mask = safe_key_mask(source_valid, self.config['num_query'])
        queries = base.learnable_queries[None].expand(n, -1, -1)
        decoder_input = queries + base.aging_condition_query_linear(condition_embed)
        decoded = base.decoder(decoder_input, source, condition_embed=condition_embed,
                               cross_mask=cross_mask)
        memory_query = base._unit_norm_keep_dir(base.query_generator(decoded))
        memory = base._unit_norm_keep_dir(base.M_val)
        weights = base.compute_sparse_attention(memory_query, memory, k=base.top_k)
        readout = weights @ memory
        out = base.output_projection(decoded.reshape(n, -1))
        gate = base.gating_network(torch.cat((out, readout), dim=-1))
        prediction = base.output_extrapolation(out + gate * readout)
        result = select_outputs(prediction)
        result['memory_readout'] = readout
        return result

    def forward(self, raw, point_mask):
        curves, points, records = curve_interface(raw, point_mask)
        if self.arm == 'CPTransformer-VIQ':
            return self._cp_forward(curves, records)
        return self._bmf_forward(curves, points, records)

    def training_auxiliary(self, result, target_encoded, loss_mask):
        """Source-train-only original recovery/alignment, as additive sums.

        The runner divides recovery_sum by the effective batch's total valid
        dense target points, and alignment_sum by the effective batch's total
        samples with any valid future. It then applies original weights100/10.
        Thus microbatching does not change these two loss denominators.
        """
        if not self.training:
            raise RuntimeError('SOURCE_TARGET_AUXILIARY_FORBIDDEN_IN_EVAL')
        if target_encoded.ndim != 2 or target_encoded.shape[1] != 5000:
            raise ValueError('FULL_SOURCE_TRAIN_TARGET_REQUIRED')
        if loss_mask.shape != target_encoded.shape or loss_mask.dtype != torch.bool:
            raise ValueError('BOOLEAN_SOURCE_TARGET_SUPPORT_REQUIRED')
        # FP16 summation of a full 8x5000 output may overflow even when every
        # individual prediction is finite. Construct a differentiable zero in
        # FP32; an auxiliary-disabled model must not produce inf*0 -> NaN.
        zero = result['prediction'].float().sum() * 0.
        if self.arm == 'CPTransformer-VIQ':
            return {'recovery_sum': zero, 'recovery_count': 0,
                    'alignment_sum': zero, 'alignment_count': 0}
        if not bool(torch.isfinite(target_encoded[loss_mask]).all()):
            raise ValueError('FINITE_SUPPORTED_SOURCE_TARGET_REQUIRED')
        clean = torch.where(loss_mask, target_encoded, 0.)
        # This branch cannot affect the prediction computed above. It is a
        # source-training target encoder, never a deployable input encoder.
        embedding = self.base._unit_norm_keep_dir(self.base.trajectory_encoder(clean))
        recovered = self.base.trajectory_decoder(embedding)
        squared = torch.where(loss_mask, (recovered - clean).square(), 0.)
        valid_samples = loss_mask.any(-1)
        v = F.normalize(result['memory_readout'].float(), dim=-1, eps=1e-8)
        t = F.normalize(embedding.float(), dim=-1, eps=1e-8)
        alignment = 1. - (v * t).sum(-1)
        return {'recovery_sum': squared.sum(), 'recovery_count': int(loss_mask.sum()),
                'alignment_sum': torch.where(valid_samples, alignment, 0.).sum(),
                'alignment_count': int(valid_samples.sum())}


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def build(arm, seed=42, device='cpu'):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = SignalOnlyBaseline(arm)
    meta = {
        'arm': arm, 'seed': int(seed), 'config': model.config,
        'parameters': sum(p.numel() for p in model.parameters()),
        'initial_state_sha256': state_hash(model.state_dict()),
        'prediction_shape': ['N', 5000], 'prediction_coordinate': 'provided_record_n_maps_to_column_n_minus_1',
        'anchor_head': 'existing_direct_output_column_99',
        'new_anchor_parameters': 0, 'future_output_head_preserved': True,
        'source_future_auxiliary': arm == 'BatteryMFormer-VIQ',
        'auxiliary_recovery_weight': model.config.get('lambda_recovery', 0.),
        'auxiliary_alignment_weight': model.config.get('lambda_mem', 0.),
        'life_auxiliary_weight': 0.,
        'unavailable_fourth_channel': 'constant_zero' if arm == 'BatteryMFormer-VIQ' else 'not_a_model_input',
        'unavailable_manual_features': 'constant_zero_3' if arm == 'BatteryMFormer-VIQ' else 'not_a_model_input',
        'unavailable_condition': 'constant_zero_1024' if arm == 'BatteryMFormer-VIQ' else 'not_a_model_input',
        'missing_support': 'point_zero_fill_and_observed_record_patch_key_mask',
        'fully_missing_attention': 'constant_dummy_key_for_finite_output',
        'target_future_input_to_prediction': False,
        'ordinary_full_direct_head_rows_without_main_loss': 4871,
        'direct_head_rows_with_potential_primary_supervision': 129,
        'direct_head_parameters_without_primary_loss_gradient': 4871 * (12801 if arm == 'CPTransformer-VIQ' else 513),
        'parameter_matched_to_mamba': False,
        'primary_scoring': 'same_128_query_linear_interpolation_as_EPO',
        'raw_direct_outputs_saved_separately': True,
    }
    return model.to(device), meta
