"""Pinned official architectures adapted to the frozen VIQ-only trajectory task.

Deployment inputs are only the first100 provided-record VIQ and point support.
Source labels enter training_auxiliary(), never forward(). Original sources are
downloaded privately and executed after byte-hash authentication. No original
data loader or its metadata, smoothing, resampling or split is imported.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = ROOT / ".cache" / "viq10lodo" / "source_authentication" / "bmf_ic2ml"
SOURCE_IDENTITIES = {
    "BatteryMFormer": {
        "repository": "Ruifeng-Tan/BatteryMFormer",
        "commit": "febe174032ad4861fa057b9af23f5bcee8a8fb77",
        "files": {
            "models/BatteryMFormer.py": "bd4744f72a71231aaf7467627fd2abeb439910ecf26ee379f0ee4ecd46a4bf52",
            "layers/Embed.py": "93f4ffc9c3cc610a9e27ec994f593aa3282da9afae261a74ade8e531764ffc48",
            "layers/SelfAttention_Family.py": "93e88a4a936be609617bc5a8d71ca788d04e53599bf126c8daadd74fe34389a9",
            "layers/Transformer_EncDec.py": "bd1a721265088b5cd415d4074e55a3092a70f8f05ed6a5a65c646cde49f0d975",
        },
    },
    "IC2ML": {
        "repository": "terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning",
        "commit": "f4175d842c90df61a5e007e0cdf7340e66a157fc",
        "files": {
            "models/IC2ML.py": "57c0b17c22adf747208c9a49c0ad4f2794fe399146405084641d23ddecbfd3c6",
        },
    },
}


def bootstrap_official_sources(source_root=DEFAULT_SOURCE_ROOT):
    """Fetch exact pinned public source bytes into the ignored private cache."""
    source_root = Path(source_root)
    for name, identity in SOURCE_IDENTITIES.items():
        for relative, expected_hash in identity["files"].items():
            path = source_root / name / relative
            if path.exists():
                payload = path.read_bytes()
            else:
                url = ("https://raw.githubusercontent.com/" + identity["repository"]
                       + "/" + identity["commit"] + "/" + relative)
                with urlopen(url, timeout=90) as response:
                    payload = response.read()
                if hashlib.sha256(payload).hexdigest() != expected_hash:
                    raise RuntimeError("OFFICIAL_SOURCE_DOWNLOAD_HASH_MISMATCH_" + relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            if hashlib.sha256(payload).hexdigest() != expected_hash:
                raise RuntimeError("OFFICIAL_SOURCE_HASH_MISMATCH_" + relative)
    return source_root


def _official_classes(name, source_root):
    """Execute unchanged selected class ASTs without unrelated optional imports."""
    identity = SOURCE_IDENTITIES[name]
    namespace = {
        "torch": torch, "nn": nn, "F": F, "math": math,
        "np": np, "sqrt": math.sqrt, "__name__": "_pcsa_pinned_" + name,
    }
    selections = [
        ("layers/Embed.py", ("PositionalEmbedding",)),
        ("layers/SelfAttention_Family.py", ("ACFullAttention", "ACAttentionLayer")),
        ("layers/Transformer_EncDec.py", ("BattMDecoderLayer", "BattMDecoder")),
        ("models/BatteryMFormer.py", ("SOCPatchEncoder", "TrajectoryEncoder", "MLPBlock", "Model")),
    ] if name == "BatteryMFormer" else [
        ("models/IC2ML.py", ("InceptionBlock", "CrossAttention", "PositionalEncoding", "Model"))
    ]
    for relative, class_names in selections:
        path = Path(source_root) / name / relative
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != identity["files"][relative]:
            raise RuntimeError("OFFICIAL_SOURCE_HASH_MISMATCH_" + relative)
        tree = ast.parse(payload.decode("utf-8-sig"), filename=str(path))
        nodes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        if not all(item in nodes for item in class_names):
            raise RuntimeError("PINNED_CLASS_MISSING_" + relative)
        selected = ast.Module(body=[nodes[item] for item in class_names], type_ignores=[])
        exec(compile(selected, str(path), "exec"), namespace)
    return namespace


def official_config(name):
    """One prespecified original-author configuration shared by every new fold."""
    if name == "BatteryMFormer":
        return {
            "seq_len": 1, "top_k": 2, "early_cycle_threshold": 100,
            "pred_len": 128, "d_model": 128, "d_ff": 128, "d_ffs": 128,
            "d_llm": 1024, "n_heads": 8, "e_layers": 2, "e_layers2": 2,
            "d_layers": 4, "dropout": 0.2, "kernel_size": 10,
            "activation": "gelu", "factor": 1, "charge_discharge_length": 300,
            "k_dim": 512, "enc_in": 2, "num_query": 8, "cnn_channels": 16,
            "stride": 10, "num_slots": 64, "temperature": 1.0, "num_segments": 50,
            "optimizer": "AdamW", "learning_rate": 1.5e-4, "weight_decay": 0.0,
            "train_epochs": 300, "patience": 30, "global_batch_size": 256,
            "scheduler": "constant", "warmup_epochs": 5,
            "recovery_weight": 100.0, "alignment_weight": 10.0,
            "life_weight": 0.0,
        }
    if name == "IC2ML":
        return {
            "context": 100, "horizon": 128, "hidden_dim": 256,
            "optimizer": "Adam", "learning_rate": 1e-4,
            "train_epochs": 2000, "patience": 100, "global_batch_size": 128,
            "history_weight": 1.0, "rul_weight": 0.5,
            "rul_target_unit_record_offsets": 100.0,
            "scheduler": "none_as_executed_by_official_training_loop",
        }
    raise ValueError("UNKNOWN_OFFICIAL_MODEL")


def curve_interface(raw, point_mask):
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError("RAW_B_100_2_150_3_REQUIRED")
    if point_mask.dtype != torch.bool or point_mask.shape != raw.shape[:-1]:
        raise ValueError("BOOLEAN_POINT_MASK_REQUIRED")
    if not bool(torch.isfinite(raw[point_mask]).all()):
        raise ValueError("FINITE_SUPPORTED_INPUT_REQUIRED")
    clean = torch.where(point_mask[..., None], raw, 0.0)
    curves = clean.permute(0, 1, 4, 2, 3).reshape(len(raw), 100, 3, 300).contiguous()
    points = point_mask.reshape(len(raw), 100, 300)
    return curves, points, points.any(-1)


def _safe_valid(valid):
    safe = valid.clone()
    safe[~safe.any(-1), 0] = True
    return safe


def _clean_supervision(target, mask, expected_shape):
    if tuple(target.shape) != tuple(expected_shape) or mask.shape != target.shape:
        raise ValueError("SOURCE_SUPERVISION_SHAPE_MISMATCH")
    if mask.dtype != torch.bool:
        raise ValueError("BOOLEAN_SOURCE_SUPERVISION_MASK_REQUIRED")
    if not bool(torch.isfinite(target[mask]).all()):
        raise ValueError("FINITE_SUPPORTED_SOURCE_LABEL_REQUIRED")
    return torch.where(mask, target, 0.0)


def _masked_square_terms(prediction, target, mask):
    clean = _clean_supervision(target, mask, prediction.shape)
    difference = torch.where(mask, prediction.float() - clean.float(), 0.0)
    return difference.square().sum(), int(mask.sum())


class BatteryMFormerVIQ(nn.Module):
    """Official multi-level memory architecture with a VIQ-only input contract."""

    def __init__(self, scaler_mean, scaler_std, source_root=DEFAULT_SOURCE_ROOT):
        super().__init__()
        self.config = official_config("BatteryMFormer")
        self.base = _official_classes("BatteryMFormer", source_root)["Model"](
            SimpleNamespace(**self.config))
        # A shared learned context replaces unavailable chemistry/protocol text.
        # It is identical across batteries, rather than an observed domain feature.
        initial_context = self.base.aging_condition_embed.bias.detach().clone()
        del self.base.aging_condition_embed
        self.unconditional_context = nn.Parameter(initial_context[None, None])
        # The official fixed coefficient of this target head is zero.
        del self.base.life_predictor
        self.anchor_projection = nn.Linear(self.config["k_dim"], 1)
        mean = torch.as_tensor(scaler_mean, dtype=torch.float32).reshape(3)
        std = torch.as_tensor(scaler_std, dtype=torch.float32).reshape(3)
        if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise ValueError("VALID_FROZEN_PHYSICAL_SCALER_REQUIRED")
        self.register_buffer("physical_mean", mean)
        self.register_buffer("physical_std", std)
        coordinate = torch.linspace(0.0, 1.0, 150).repeat(2)
        self.register_buffer("storage_coordinate", coordinate[None, None, None])

    def record_descriptors(self, raw, point_mask):
        """Phase1/phase0 capacity and energy ratios from current-record physical VIQ.

        The energy proxy uses absolute V*dQ on adjacent supported storage points.
        Without original timestamps this is not the official V*abs(I)*dt integral.
        Phase names are deliberately avoided until upstream mapping is certified.
        """
        physical = raw * self.physical_std + self.physical_mean
        physical = torch.where(point_mask[..., None], physical, 0.0)
        voltage = physical[..., 0]
        charge = physical[..., 2]
        maximum = torch.where(point_mask, charge, -torch.inf).amax(-1)
        maximum = torch.where(point_mask.any(-1), maximum, 0.0)
        adjacent = point_mask[..., :-1] & point_mask[..., 1:]
        voltage_average = 0.5 * (voltage[..., :-1] + voltage[..., 1:])
        energy = torch.where(adjacent, (voltage_average * torch.diff(charge, dim=-1)).abs(), 0.0).sum(-1)
        valid_capacity = (maximum[..., 0] > 1e-8) & point_mask.any(-1).all(-1)
        valid_energy = (energy[..., 0] > 1e-8) & point_mask.any(-1).all(-1)
        capacity_ratio = torch.where(valid_capacity, maximum[..., 1] / maximum[..., 0].clamp_min(1e-8), 0.0)
        energy_ratio = torch.where(valid_energy, energy[..., 1] / energy[..., 0].clamp_min(1e-8), 0.0)
        return torch.stack((capacity_ratio, energy_ratio), dim=-1)

    def forward(self, raw, point_mask):
        curves, points, records = curve_interface(raw, point_mask)
        base = self.base
        batch = len(curves)
        coordinate = self.storage_coordinate.expand(batch, 100, -1, -1)
        coordinate = torch.where(points[:, :, None], coordinate, 0.0)
        four_curves = torch.cat((curves, coordinate), dim=2)
        patches = base.soc_patch_encoder(four_curves, records.to(curves.dtype))
        tokens = base.intra_embed(base.intra_flatten(four_curves))
        for block in base.intra_MLP:
            tokens = block(tokens)
        tokens = tokens + base.feature_embed(self.record_descriptors(raw, point_mask))
        source = torch.cat((tokens, patches), dim=1)
        source = base.source_norm(source + base.pe(source))
        patch_valid = points.unfold(-1, self.config["kernel_size"], self.config["stride"]).any(-1).any(1)
        valid = _safe_valid(torch.cat((records, patch_valid), dim=1))
        cross_mask = (~valid)[:, None, None, :].expand(-1, 1, self.config["num_query"], -1)
        context = self.unconditional_context.expand(batch, -1, -1)
        queries = base.learnable_queries[None].expand(batch, -1, -1)
        decoded = base.decoder(
            queries + base.aging_condition_query_linear(context), source,
            condition_embed=context, cross_mask=cross_mask)
        query = base._unit_norm_keep_dir(base.query_generator(decoded))
        memory = base._unit_norm_keep_dir(base.M_val)
        alpha = base.compute_sparse_attention(query, memory, k=base.top_k)
        readout = alpha @ memory
        embedding = base.output_projection(decoded.reshape(batch, -1))
        gate = base.gating_network(torch.cat((embedding, readout), dim=-1))
        embedding = embedding + gate * readout
        return {
            "queries": base.output_extrapolation(embedding),
            "anchor": self.anchor_projection(embedding).squeeze(-1),
            "memory_readout": readout,
            "reference_embedding": embedding,
        }

    def training_auxiliary(self, result, supervision):
        if not self.training:
            raise RuntimeError("SOURCE_AUXILIARY_FORBIDDEN_IN_EVAL")
        target = supervision["query_target"]
        mask = supervision["query_mask"]
        clean = _clean_supervision(target, mask, result["queries"].shape)
        teacher = self.base._unit_norm_keep_dir(self.base.trajectory_encoder(clean))
        recovered = self.base.trajectory_decoder(teacher)
        recovery_sum, recovery_count = _masked_square_terms(recovered, clean, mask)
        observed = mask.any(-1)
        predicted_embedding = F.normalize(result["memory_readout"].float(), dim=-1, eps=1e-8)
        teacher_embedding = F.normalize(teacher.float(), dim=-1, eps=1e-8)
        alignment = 1.0 - (predicted_embedding * teacher_embedding).sum(-1)
        return {
            "recovery_sum": recovery_sum, "recovery_count": recovery_count,
            "recovery_weight": self.config["recovery_weight"],
            "alignment_sum": torch.where(observed, alignment, 0.0).sum(),
            "alignment_count": int(observed.sum()),
            "alignment_weight": self.config["alignment_weight"],
        }


class IC2MLVIQ(nn.Module):
    """Original-author three-branch IC2ML with common early-VIQ task dimensions."""

    def __init__(self, source_root=DEFAULT_SOURCE_ROOT):
        super().__init__()
        self.config = official_config("IC2ML")
        classes = _official_classes("IC2ML", source_root)
        self.base = classes["Model"](SimpleNamespace(**self.config))
        self.base.intra_embedding[0] = nn.Linear(900, self.config["hidden_dim"] // 2)
        self.base.intraintercycle_embedding[0] = classes["InceptionBlock"](3, 64)
        # This layer is registered in the original code but never used.
        del self.base.norm2
        self.anchor_projection = nn.Linear(self.config["hidden_dim"], 1)

    def forward(self, raw, point_mask):
        curves, _, records = curve_interface(raw, point_mask)
        base = self.base
        batch = len(curves)
        tokens = base.intra_embedding(curves.flatten(2))
        history = base.soh_predictor(tokens).squeeze(-1)
        tokens = base.pos_embedding(tokens)
        tokens = torch.where(records[..., None], tokens, 0.0)
        attended, _ = base.intercycle_attention(
            tokens, tokens, tokens, key_padding_mask=~_safe_valid(records),
            need_weights=False)
        tokens = base.norm1(tokens + attended)
        tokens = torch.where(records[..., None], tokens, 0.0)
        context = base.flatten_processor(tokens.reshape(batch, -1))
        cnn_input = curves.permute(0, 2, 1, 3).contiguous()
        cnn_features = base.intraintercycle_embedding(cnn_input).flatten(1)
        cnn_features = base.cnn_projection(cnn_features)
        fused = base.cross_attention(context, cnn_features)
        return {
            "queries": base.trajectory_predictor(context),
            "anchor": self.anchor_projection(context).squeeze(-1),
            "history_soh": history,
            "history_input_mask": records,
            "rul": base.RUL_predictor(fused).squeeze(-1),
        }

    def training_auxiliary(self, result, supervision):
        if not self.training:
            raise RuntimeError("SOURCE_AUXILIARY_FORBIDDEN_IN_EVAL")
        history_mask = supervision["history_mask"] & result["history_input_mask"]
        history_sum, history_count = _masked_square_terms(
            result["history_soh"], supervision["history_soh"], history_mask)
        rul_sum, rul_count = _masked_square_terms(
            result["rul"], supervision["rul"], supervision["rul_mask"])
        return {
            "history_sum": history_sum, "history_count": history_count,
            "history_weight": self.config["history_weight"],
            "rul_sum": rul_sum, "rul_count": rul_count,
            "rul_weight": self.config["rul_weight"],
        }


def build(name, *, source_root=DEFAULT_SOURCE_ROOT, scaler_mean=None, scaler_std=None):
    if name == "BatteryMFormer":
        if scaler_mean is None or scaler_std is None:
            raise ValueError("BATTERYMFORMER_REQUIRES_FROZEN_SCALER")
        return BatteryMFormerVIQ(scaler_mean, scaler_std, source_root)
    if name == "IC2ML":
        return IC2MLVIQ(source_root)
    raise ValueError("UNKNOWN_OFFICIAL_MODEL")
