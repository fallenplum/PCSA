"""Pinned 2025 author TimeMixer++ backbone with a VIQ-only SOH readout.

The author release supplies no classification/SOH interface. This task adapter
uses its channel-dependent embedding and unmodified MixerBlock classes, followed
by one learned 129-row readout at each scale and their mean. Storage points are ordered input channels and
records are the temporal axis. The original future-VIQ projection and its RevIN
inverse are replaced because the supervised output is native SOH.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_NAME = "TimeMixer++"
OFFICIAL_COMMIT = "14f66708448f8425531df3ed190cd0f285167684"
SOURCE_SHA256 = "df2ea714aec256c6547e6c33581e49b34aa20de14b4b0dfdd5af92078963e098"
DIRECTORY = Path(__file__).resolve().parent


def official_config():
    """Fixed author architecture with explicit task-level interface changes.

    The encoder dimensions, depth, scales, resolutions and dropout are the
    pinned author configuration defaults. Channel dependence is an official
    supported branch. Its input dimension changes to 900 VIQ values plus 300
    support indicators per record. The SOH readout is task specific.
    """
    return {
        "d_model": 64, "d_ff": 256, "n_heads": 8, "e_layers": 3,
        "down_sampling_window": 2, "down_sampling_layers": 2,
        "down_sampling_method": "conv", "top_k": 3, "num_kernels": 6,
        "dropout": 0.1, "embed": "timeF", "freq": "h",
        "seq_len": 100, "enc_in": 1200, "c_out": 1,
        "channel_independence": False, "channel_mixing": False,
        "output_attention": False, "output_num": 129,
        "output_space": "native_soh", "auxiliary_prefixes": [],
        "curve_frontend": "none_all_900_ordered_viq_and_300_mask_input_channels",
        "readout": "paper_eq3_per_scale_flatten_linear_129_mean",
        "fft_numerical_adaptation": "exclude_dc_before_topk_including_constant_inputs",
        "optimizer": "Adam", "learning_rate": 1e-3, "weight_decay": 0.0,
        "train_epochs": 100, "patience": 5, "least_epochs": 5,
        "global_batch_size": 512, "scheduler": "constant", "precision": "fp32",
        "budget_origin": "preregistered_scratch_soh_task_adaptation_not_unique_official_budget",
        "micro_batch_size": 1, "period_selection": "official_batch_mean_on_each_single_cell",
    }


def verify_vendored_core():
    """Authenticate exact Apache-licensed author files before class loading."""
    manifest = json.loads((DIRECTORY / "timemixerpp_official_sources.json").read_text(encoding="utf-8"))
    if manifest["commit"] != OFFICIAL_COMMIT or manifest["model"] != MODEL_NAME:
        raise RuntimeError("TIMEMIXERPP_OFFICIAL_IDENTITY_MISMATCH")
    for filename, identity in manifest["files"].items():
        if hashlib.sha256((DIRECTORY / filename).read_bytes()).hexdigest() != identity["sha256"]:
            raise RuntimeError("TIMEMIXERPP_OFFICIAL_FILE_HASH_MISMATCH_" + filename)
    if manifest["files"]["_timemixerpp_official.py"]["sha256"] != SOURCE_SHA256:
        raise RuntimeError("TIMEMIXERPP_UNPINNED_SOURCE")
    return manifest


def _fft_nonzero_periods(x, k=2):
    """Preserve author FFT routing while excluding DC for constant inputs.

    The original sets the DC amplitude to zero and can still select index zero
    when every amplitude is zero. Selecting from [1:] changes only that corner
    case and prevents an integer division by zero. Resolution weights preserve
    their differentiable path to the original FFT magnitudes.
    """
    spectrum = torch.fft.rfft(x, dim=1)
    amplitudes = spectrum.abs()
    frequency_score = amplitudes.mean(0).mean(-1)
    count = min(int(k), len(frequency_score) - 1)
    if count < 1:
        raise ValueError("TIMEMIXERPP_REQUIRES_TWO_TEMPORAL_POINTS")
    indices = torch.topk(frequency_score[1:], count).indices + 1
    top_list = indices.detach().cpu().numpy()
    periods = x.shape[1] // top_list
    return periods, amplitudes.mean(-1)[:, indices], top_list


def _official_classes():
    """Compile unchanged pure-PyTorch definitions from authenticated source.

    This avoids importing the author's unrelated Hugging Face forecast/trainer
    classes. Each selected AST node is compiled without modification.
    """
    verify_vendored_core()
    source = DIRECTORY / "_timemixerpp_official.py"
    names = {
        "RowAttention", "ColAttention", "Inception_Block_V1",
        "Inception_Trans_Block_V1", "PositionalEmbedding", "TokenEmbedding",
        "FixedEmbedding", "TemporalEmbedding", "TimeFeatureEmbedding",
        "DataEmbedding_wo_pos", "Normalize", "FFT_for_Period",
        "MultiScaleSeasonCross", "MultiScaleTrendCross", "MixerBlock",
    }
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             and node.name in names]
    if {node.name for node in nodes} != names:
        raise RuntimeError("TIMEMIXERPP_REQUIRED_OFFICIAL_CLASS_MISSING")
    namespace = {"__name__": __name__ + "._authenticated_author_core", "torch": torch,
                 "nn": nn, "F": F, "np": np, "math": math, "Softmax": nn.Softmax}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    namespace["FFT_for_Period"] = _fft_nonzero_periods
    return namespace


def _record_features(raw, point_mask):
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError("RAW_B_100_2_150_3_REQUIRED")
    if raw.dtype != torch.float32:
        raise ValueError("FP32_RAW_REQUIRED")
    if point_mask.dtype != torch.bool or point_mask.shape != raw.shape[:-1]:
        raise ValueError("BOOLEAN_POINT_MASK_REQUIRED")
    if point_mask.device != raw.device:
        raise ValueError("INPUT_MASK_DEVICE_MISMATCH")
    if not bool(torch.isfinite(raw[point_mask]).all()):
        raise ValueError("FINITE_SUPPORTED_INPUT_REQUIRED")
    clean = torch.where(point_mask[..., None], raw, 0.0)
    viq = clean.reshape(len(raw), 100, 900)
    support = point_mask.reshape(len(raw), 100, 300).to(raw.dtype)
    return torch.cat((viq, support), dim=-1)


class TimeMixerPPVIQ(nn.Module):
    """Official ++ representation and one fixed-coordinate learned SOH head."""

    def __init__(self):
        super().__init__()
        self.config = official_config()
        settings = SimpleNamespace(**self.config)
        classes = _official_classes()
        self.down_pool = nn.Conv1d(settings.enc_in, settings.enc_in, kernel_size=3,
                                   padding=1, stride=2, padding_mode="circular", bias=False)
        self.revin_layers = nn.ModuleList([
            classes["Normalize"](settings.enc_in, affine=False, subtract_last=False)
            for _ in range(settings.down_sampling_layers + 1)
        ])
        self.enc_embedding = classes["DataEmbedding_wo_pos"](
            settings.enc_in, settings.d_model, settings.embed, settings.freq, settings.dropout)
        # x_mark is always None. These author forecast/calendar-only objects
        # never enter this task graph and have no role in its capacity count.
        del self.enc_embedding.temporal_embedding
        del self.enc_embedding.position_embedding
        self.encoder_model = nn.ModuleList([
            classes["MixerBlock"](settings) for _ in range(settings.e_layers)
        ])
        # This is the only task readout. Every SOH coordinate has an independent
        # learned row, including the anchor. No observed SOH enters forward.
        # Paper Eq(3) permits per-scale linear heads and mean ensemble. Using
        # every scale also gives the final block's bottom-up seasonal branch a
        # direct SOH loss path. The 2025 foundation forecast uses only scale0.
        self.soh_projection = nn.ModuleList([
            nn.Linear((settings.seq_len // settings.down_sampling_window ** scale)
                      * settings.d_model, settings.output_num)
            for scale in range(settings.down_sampling_layers + 1)
        ])
        query = torch.linspace(101, 5000, 128, dtype=torch.float64).round().long()
        self.register_buffer("query_records", query)

    def representations(self, raw, point_mask):
        features = _record_features(raw, point_mask)
        # Author FFT chooses periods using mean over batch. A complete backbone
        # call for each cell retains that formula with B=1 in training and eval.
        # Thus another cell cannot determine the periods used for this cell.
        cells = [self._single_cell_representations(cell) for cell in features.split(1)]
        return [torch.cat([cell[scale] for cell in cells], dim=0)
                for scale in range(self.config["down_sampling_layers"] + 1)]

    def _single_cell_representations(self, features):
        scale_features = [features]
        downsampled = features.transpose(1, 2)
        for _ in range(self.config["down_sampling_layers"]):
            downsampled = self.down_pool(downsampled)
            scale_features.append(downsampled.transpose(1, 2))
        embedded = [self.enc_embedding(normalizer(values, "norm"), None)
                    for normalizer, values in zip(self.revin_layers, scale_features)]
        for block in self.encoder_model:
            embedded = block(embedded)
        return embedded

    def forward(self, raw, point_mask):
        encoded = self.representations(raw, point_mask)
        predictions = [torch.cat([projection(cell.flatten(1)) for cell in scale.split(1)], dim=0)
                       for projection, scale in zip(self.soh_projection, encoded)]
        output = torch.stack(predictions, dim=0).mean(0)
        return {"anchor": output[:, 0].float(), "queries": output[:, 1:].float()}

    def training_auxiliary(self, result, supervision):
        if not self.training:
            raise RuntimeError("SOURCE_AUXILIARY_FORBIDDEN_IN_EVAL")
        return {}


def build(*, seed=None):
    if seed is None:
        return TimeMixerPPVIQ()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return TimeMixerPPVIQ()
