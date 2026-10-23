"""A conventional masked convolutional probe above a frozen strong H model.

This is an information-representation baseline, not a proposed novel method.
It has no file/data reader, scaler fit, loss, optimizer, or training entrypoint.
Z/C/F differ only in the numeric slots supplied by ``numeric_slots``; the full
observed point mask is common. Storage bins are not physical SOC intervals.
"""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from src.models.c_raw_information_baselines.model import build_model as build_history


MODES = ("Z", "C", "F")


def _validated_curve(raw: torch.Tensor, point_valid: torch.Tensor):
    if not isinstance(raw, torch.Tensor) or not isinstance(point_valid, torch.Tensor):
        raise ValueError("raw and point_valid must be tensors")
    if raw.ndim != 5 or raw.shape[0] == 0 or raw.shape[1:] != (100, 2, 3, 150):
        raise ValueError("raw must have exact nonempty shape [B,100,2,3,150]")
    if point_valid.shape != (raw.shape[0], 100, 2, 150) or point_valid.dtype != torch.bool:
        raise ValueError("point_valid must have exact boolean shape [B,100,2,150]")
    if raw.dtype != torch.float32 or point_valid.device != raw.device:
        raise ValueError("raw must be float32 and share the point_valid device")
    support = point_valid.unsqueeze(-2)
    if not bool(torch.isfinite(raw.masked_select(support.expand_as(raw))).all()):
        raise ValueError("supported numeric values must be finite")
    return raw.masked_fill(~support, 0), support


def numeric_slots(raw: torch.Tensor, point_valid: torch.Tensor, mode: str):
    """Choose zero / per-record bin means / native 150-point numeric inputs.

    ``raw`` must already have the unchanged fold-local RAW standardization.
    Invalid values are removed before arithmetic; no new scale is fitted here.
    C has 15 bins of 10 stored positions per record/phase/channel, with masked
    means repeated into valid positions. No future length or target is accepted.
    Z still carries the common mask through the model, and is not H-only.
    """
    if mode not in MODES:
        raise ValueError("mode must be Z, C or F")
    clean, support = _validated_curve(raw, point_valid)
    if mode == "Z":
        return torch.zeros_like(clean)
    if mode == "F":
        return clean
    with torch.autocast(device_type=raw.device.type, enabled=False):
        values = clean.reshape(*clean.shape[:-1], 15, 10)
        weights = support.reshape(*support.shape[:-1], 15, 10)
        count = weights.sum(-1).clamp_min(1)
        means = values.sum(-1) / count
        expanded = means.repeat_interleave(10, dim=-1)
        return expanded.masked_fill(~support, 0)


def _masked_pool(values, support, bins):
    numerator = F.adaptive_avg_pool1d(values * support, bins)
    denominator = F.adaptive_avg_pool1d(support, bins)
    return numerator / denominator.clamp_min(torch.finfo(values.dtype).tiny)


class NativeCurveInformationProbe(nn.Module):
    """Full native-prefix tensor -> ordinary CNN -> additive 128-query readout.

    A caller must bind/load the intended existing H_STRONG selected checkpoint
    before real use. Constructing this class only creates an initial H model;
    it does not claim to have reused or verified a real checkpoint. Its base is
    frozen and always in eval mode. The correction's final projection is zero.
    """

    def __init__(self, seed: int):
        super().__init__()
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("seed must be an integer")
        self.base = build_history(100, int(seed))
        self.base.requires_grad_(False)
        self.base.eval()
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(int(seed) + 23117)
            # Shared across the two phases, but phase order is kept at concat.
            self.curve1 = nn.Conv1d(4, 16, 5, stride=2, padding=2, dtype=torch.float32)
            self.curve2 = nn.Conv1d(16, 16, 5, stride=2, padding=2, dtype=torch.float32)
            self.record = nn.Linear(2 * (16 * 5 + 1), 32, dtype=torch.float32)
            self.temporal = nn.Conv1d(32, 32, 5, padding=2, dtype=torch.float32)
            self.fusion = nn.Linear(128 + 32 * 10, 64, dtype=torch.float32)
            self.out = nn.Linear(64, 128, dtype=torch.float32)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen_history": total - trainable}

    def curve_features(self, raw, point_valid):
        clean, _ = _validated_curve(raw, point_valid)
        weight = self.curve1.weight
        if raw.device != weight.device or weight.dtype != torch.float32:
            raise ValueError("curve input and float32 model must share a device")
        batch = raw.shape[0]
        with torch.autocast(device_type=raw.device.type, enabled=False):
            support = point_valid.reshape(batch * 100 * 2, 1, 150).to(torch.float32)
            values = clean.reshape(batch * 100 * 2, 3, 150)
            first_support = (F.max_pool1d(support, 5, stride=2, padding=2) > 0).to(torch.float32)
            first = F.gelu(self.curve1(torch.cat((values, support), dim=1))) * first_support
            second_support = (F.max_pool1d(first_support, 5, stride=2, padding=2) > 0).to(torch.float32)
            second = F.gelu(self.curve2(first)) * second_support
            pooled = _masked_pool(second, second_support, 5).flatten(1)
            # Real point support fraction, not the expanded receptive-field mask.
            pooled = torch.cat((pooled, support.mean(-1)), dim=-1)
            per_record = pooled.reshape(batch, 100, 2 * (16 * 5 + 1))
            record_support = point_valid.any(-1).any(-1).unsqueeze(1).to(torch.float32)
            tokens = F.gelu(self.record(per_record)).transpose(1, 2) * record_support
            temporal_support = (F.max_pool1d(record_support, 5, stride=1, padding=2) > 0).to(torch.float32)
            tokens = F.gelu(self.temporal(tokens)) * temporal_support
            return _masked_pool(tokens, temporal_support, 10).flatten(1)

    def forward(self, history, raw, point_valid, anchor):
        if not isinstance(history, torch.Tensor) or not isinstance(anchor, torch.Tensor):
            raise ValueError("history and anchor must be tensors")
        if history.ndim != 2 or history.shape[0] == 0 or history.shape[1] != 100:
            raise ValueError("history must have exact nonempty shape [B,100]")
        if anchor.shape != (history.shape[0],):
            raise ValueError("anchor must have exact shape [B]")
        device = self.fusion.weight.device
        if any(t.device != device or t.dtype != torch.float32 for t in (history, anchor, raw)):
            raise ValueError("history, anchor, raw and float32 model must share a device")
        if not bool(torch.isfinite(history).all()) or not bool(torch.isfinite(anchor).all()):
            raise ValueError("history and anchor must be finite")
        if raw.shape[0] != history.shape[0] or any(p.requires_grad for p in self.base.parameters()):
            raise ValueError("batch sizes must agree and history must remain frozen")
        with torch.autocast(device_type=device.type, enabled=False):
            with torch.no_grad():
                hidden = self.base.extractor(history)
                base = self.base.common_head(hidden) + anchor[:, None]
            curves = self.curve_features(raw, point_valid)
            residual = self.out(F.gelu(self.fusion(torch.cat((hidden, curves), dim=-1))))
            outputs = {"base": base, "residual": residual, "fused": base + residual}
        if not all(bool(torch.isfinite(value).all()) for value in outputs.values()):
            raise ValueError("outputs must be finite")
        return outputs
