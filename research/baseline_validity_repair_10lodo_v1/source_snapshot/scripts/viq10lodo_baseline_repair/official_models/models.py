"""Official S-Mamba and SambaMixer cores with fixed VIQ-to-SOH interfaces.

Only deployment VIQ and its point mask enter forward. Neither adapter accepts
SOH history, future supervision, cycle lifetime, source ID or metadata inputs.
"""
from __future__ import annotations

import copy
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch import nn

from .backend import backend_namespace
from .source_loader import execute_definitions


SMAMBA_CONFIG = {
    "seq_len": 100, "pred_len": 129, "output_attention": False,
    "use_norm": True, "d_model": 512, "d_state": 32, "d_ff": 2048,
    "e_layers": 2, "dropout": 0.1, "activation": "gelu",
    "embed": "timeF", "freq": "h", "class_strategy": "projection",
}
SAMBAMIXER_CONFIG = {
    "d_model": 256, "num_tokens": 100, "n_layer": 8, "d_state": 16,
    "d_conv": 4, "expand": 2, "rms_norm": False, "drop_path": 0.2,
    "head_layers": 1, "outputs": 129, "cls_token": "none", "final_sigmoid": True,
}
TRAIN_CONFIGS = {
    "S-Mamba-VIQ": {
        "optimizer": "Adam", "learning_rate": 1e-4, "weight_decay": 0.0,
        "betas": [0.9, 0.999], "epsilon": 1e-8, "train_epochs": 10,
        "global_batch_size": 32, "patience": 3, "loss": "MSE",
        "scheduler": "official_type1_end_of_epoch",
        "scheduler_definition": "after epoch e>=1 set lr=base_lr*0.5**(e-1)",
        "original_precision": "FP32_default_use_amp_false",
    },
    "SambaMixer-VIQ": {
        "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 0.05,
        "betas": [0.9, 0.999], "epsilon": 1e-8, "train_epochs": 60,
        "global_batch_size": 32, "patience": None, "loss": "MSE",
        "scheduler": "StepLR", "scheduler_parameters": {"step_size": 20, "gamma": 0.5},
        "original_precision": "16",
    },
}


@lru_cache(maxsize=2)
def smamba_classes(backend):
    namespace = dict(backend_namespace("mamba-v1.2.0", backend))
    execute_definitions(namespace, "S-D-Mamba", "layers/SelfAttention_Family.py",
                        ("FullAttention", "AttentionLayer"))
    execute_definitions(namespace, "S-D-Mamba", "layers/Mamba_EncDec.py",
                        ("EncoderLayer", "Encoder"))
    execute_definitions(namespace, "S-D-Mamba", "layers/Embed.py",
                        ("DataEmbedding_inverted",))
    execute_definitions(namespace, "S-D-Mamba", "model/S_Mamba.py", ("Model",))
    return namespace


@lru_cache(maxsize=2)
def sambamixer_classes(backend):
    namespace = dict(backend_namespace("samba-mixer", backend))
    for relative, names in (
        ("samba_mixer/layer/bi_samba.py", ("BiSamba",)),
        ("samba_mixer/layer/weighted_average.py", ("WeightedAverageFromPreviousMixers",)),
        ("samba_mixer/layer/samba_mixer.py", ("SambaMixerBlock", "TokenMixer", "ChannelMixer")),
        ("samba_mixer/model/backbones/samba_backbone.py", ("SambaBackbone",)),
        ("samba_mixer/model/backbones/samba_mixer.py", ("SambaMixerBackbone",)),
        ("samba_mixer/model/heads/samba_head.py", ("SambaHead",)),
        ("samba_mixer/model/heads/linear_head.py", ("LinearHead",)),
    ):
        execute_definitions(namespace, "samba-mixer", relative, names)
    return namespace


def prefix_features(raw, point_mask, cutoff):
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError("RAW_B_100_2_150_3_REQUIRED")
    if point_mask.dtype != torch.bool or point_mask.shape != raw.shape[:-1]:
        raise ValueError("BOOLEAN_POINT_MASK_REQUIRED")
    if int(cutoff) not in (40, 60, 80, 100):
        raise ValueError("REGISTERED_CUTOFF_40_60_80_100_REQUIRED")
    allowed = torch.arange(100, device=raw.device) < int(cutoff)
    mask = point_mask & allowed[None, :, None, None]
    clean = torch.where(mask[..., None], raw, 0.0)
    if not bool(torch.isfinite(clean).all()):
        raise ValueError("FINITE_SUPPORTED_PREFIX_VIQ_REQUIRED")
    batch = len(raw)
    return torch.cat((clean.reshape(batch, 100, 900),
                      mask.reshape(batch, 100, 300).to(raw.dtype)), dim=-1)


def select_queries(outputs, query_records, cutoff, query_grid):
    anchor = outputs[:, 0]
    query = outputs[:, 1:]
    if query_records is None:
        return {"queries": query, "anchor": anchor}
    coordinates = torch.as_tensor(query_records, device=query_grid.device, dtype=torch.int64)
    if coordinates.ndim != 1:
        raise ValueError("ONE_DIMENSIONAL_QUERY_COORDINATES_REQUIRED")
    index = torch.searchsorted(query_grid, coordinates).clamp(max=len(query_grid) - 1)
    is_anchor = coordinates == int(cutoff)
    if not bool((is_anchor | (query_grid[index] == coordinates)).all()):
        raise ValueError("ONLY_REGISTERED_128_QUERY_COORDINATES_OR_CURRENT_ANCHOR_SUPPORTED")
    query = torch.where(is_anchor[None], anchor[:, None], query[:, index])
    return {"queries": query, "anchor": anchor}


class SMambaVIQ(nn.Module):
    """Official inverted-variable bidirectional Mamba-1 encoder and projection.

    The target is SOH instead of the input VIQ variables. The shared original
    linear projector therefore emits anchor+128 native-SOH values, averaged
    over variable tokens. VIQ output de-normalization does not apply to SOH.
    """

    native_output = True

    def __init__(self, backend="official_ref"):
        super().__init__()
        self.backend = backend
        self.config = copy.deepcopy(SMAMBA_CONFIG)
        self.core = smamba_classes(backend)["Model"](SimpleNamespace(**self.config))
        self.register_buffer("query_records", torch.linspace(101, 5000, 128).round().long())

    def forward(self, raw, point_mask, query_records=None, cutoff=100, **unused):
        values = prefix_features(raw, point_mask, cutoff)
        if self.core.use_norm:
            # This is the official S-Mamba input normalization, including its
            # detached mean and population variance. Only the task output's
            # incompatible VIQ de-normalization is omitted.
            means = values.mean(1, keepdim=True).detach()
            values = values - means
            stdev = torch.sqrt(torch.var(values, dim=1, keepdim=True, unbiased=False) + 1e-5)
            values = values / stdev
        tokens = self.core.enc_embedding(values, None)
        tokens, _ = self.core.encoder(tokens, attn_mask=None)
        outputs = self.core.projector(tokens).mean(dim=1)
        return select_queries(outputs, query_records, cutoff, self.query_records)

    def training_auxiliary(self, output, supervision):
        return {}


class SambaMixerVIQ(nn.Module):
    """Official Samba_S dual-axis Mamba-1/BiSamba and cross-layer aggregation.

    Each provided record becomes a token through a linear projection of all
    VIQ and mask values. The official one-hidden-layer SiLU mean-pooled head
    keeps its structure and changes its last output dimension from 1 to 129.
    """

    native_output = True

    def __init__(self, backend="official_ref"):
        super().__init__()
        self.backend = backend
        self.config = copy.deepcopy(SAMBAMIXER_CONFIG)
        classes = sambamixer_classes(backend)
        self.input_projection = nn.Linear(1200, self.config["d_model"])
        backbone_config = {name: self.config[name] for name in
                           ("d_model", "num_tokens", "n_layer", "d_state", "d_conv",
                            "expand", "rms_norm", "drop_path")}
        self.backbone = classes["SambaMixerBackbone"](**backbone_config)
        self.head = classes["LinearHead"](self.config["d_model"],
                                            self.config["head_layers"],
                                            final_sigmoid=self.config["final_sigmoid"])
        self.head.head[-2] = nn.Linear(self.config["d_model"], self.config["outputs"])
        self.register_buffer("query_records", torch.linspace(101, 5000, 128).round().long())

    def forward(self, raw, point_mask, query_records=None, cutoff=100, **unused):
        values = prefix_features(raw, point_mask, cutoff)
        tokens = self.input_projection(values)
        tokens = self.backbone(tokens)
        outputs = self.head(tokens, position_cls_token=None)
        return select_queries(outputs, query_records, cutoff, self.query_records)

    def training_auxiliary(self, output, supervision):
        return {}


def build(arm, backend="official_ref"):
    constructors = {"S-Mamba-VIQ": SMambaVIQ, "SambaMixer-VIQ": SambaMixerVIQ}
    return constructors[arm](backend=backend)


def official_config(arm):
    architecture = {"S-Mamba-VIQ": SMAMBA_CONFIG, "SambaMixer-VIQ": SAMBAMIXER_CONFIG}[arm]
    return {"architecture": copy.deepcopy(architecture),
            "training": copy.deepcopy(TRAIN_CONFIGS[arm])}
