"""HCR v1: matched static/dynamic health-coordinate query updates.

The only deployment inputs are observed VIQ, native SOH, an observation mask,
and K.  The scalar q is a network-depth estimate, not an identified physical
state.  History classes come from this checkout's fixed CPTransformer vendor.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


_ROOT = Path(__file__).resolve().parents[3]
_VENDOR = _ROOT / "baselines" / "BatteryMFormer"


def _vendor_classes():
    """Use local effective vendor classes; reject another checkout's aliases.

    Vendor modules use absolute ``layers``/``utils`` imports.  A previously
    imported package with either name must not silently substitute its code.
    No dependency is installed or replaced here.
    """
    for package in ("layers", "utils"):
        existing = sys.modules.get(package)
        if existing is not None:
            locations = list(getattr(existing, "__path__", ()))
            origin = getattr(existing, "__file__", None)
            if origin:
                locations.append(str(Path(origin).parent))
            expected = (_VENDOR / package).resolve()
            if not locations or any(Path(value).resolve() != expected for value in locations):
                raise ImportError(f"HCR requires local vendor package {package!r}")
    vendor_string = str(_VENDOR)
    sys.path.insert(0, vendor_string)
    try:
        source = _VENDOR / "models" / "CPTransformer.py"
        spec = importlib.util.spec_from_file_location("_pcsa_hcr_v1_cptransformer", source)
        if spec is None or spec.loader is None:
            raise ImportError("Cannot locate local CPTransformer vendor source")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        transformer = importlib.import_module("layers.Transformer_EncDec")
        attention = importlib.import_module("layers.SelfAttention_Family")
        embedding = importlib.import_module("layers.Embed")
        for loaded, relative in (
            (transformer, "layers/Transformer_EncDec.py"),
            (attention, "layers/SelfAttention_Family.py"),
            (embedding, "layers/Embed.py"),
        ):
            if Path(loaded.__file__).resolve() != (_VENDOR / relative).resolve():
                raise ImportError(f"Unexpected HCR vendor source: {relative}")
        masking = sys.modules.get("utils.masking")
        if masking is None or Path(masking.__file__).resolve() != (_VENDOR / "utils/masking.py").resolve():
            raise ImportError("Unexpected HCR vendor masking source")
        return (module.MLPBlock, transformer.Encoder, transformer.EncoderLayer,
                attention.FullAttention, attention.AttentionLayer, embedding.PositionalEmbedding)
    finally:
        sys.path.remove(vendor_string)


MLPBlock, Encoder, EncoderLayer, FullAttention, AttentionLayer, PositionalEmbedding = _vendor_classes()


@dataclass(frozen=True)
class HCRConfig:
    """Formal defaults; smaller dimensions are only for synthetic P1 tests."""

    horizon: int = 5000
    history_length: int = 100
    curve_length: int = 300
    d_model: int = 128
    d_ff: int = 256
    n_heads: int = 4
    intra_layers: int = 6
    history_layers: int = 1
    depth: int = 3
    dropout: float = 0.2
    update_init_std: float = 1e-3

    def __post_init__(self):
        counts = (self.horizon, self.history_length, self.curve_length, self.d_model,
                  self.d_ff, self.n_heads, self.intra_layers, self.history_layers, self.depth)
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in counts):
            raise ValueError("HCR dimensions/layer counts must be positive integers")
        if self.history_length > 100 or self.horizon < self.history_length:
            raise ValueError("HCR requires history<=100 and horizon>=history")
        if self.d_model % self.n_heads or self.d_model % 2:
            raise ValueError("d_model must be even and divisible by n_heads")
        if not 0 <= self.dropout < 1 or not math.isfinite(self.update_init_std) or self.update_init_std < 0:
            raise ValueError("Invalid dropout or update initialization")


def query_features(positions: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """The preregistered 12 coordinates, with fixed 5000/100 scales."""
    if positions.ndim != 1 or K.ndim != 1:
        raise ValueError("positions and K must be vectors")
    with torch.autocast(device_type=positions.device.type, enabled=False):
        j = positions.to(dtype=torch.float32)[None, :].expand(K.shape[0], -1)
        prefix = K.to(dtype=torch.float32)[:, None].expand_as(j)
        tau = (j - (prefix - 1.0)).clamp_min(0.0)
        features = [j / 5000.0, tau / 5000.0,
                    torch.log1p(tau) / math.log(5001.0), prefix / 100.0]
        for period in (32.0, 128.0, 512.0, 2048.0):
            angle = (2.0 * math.pi / period) * tau
            features.extend((torch.sin(angle), torch.cos(angle)))
        return torch.stack(features, dim=-1)


class HCRBlock(nn.Module):
    def __init__(self, config: HCRConfig, mode: Literal["static", "dynamic"]):
        super().__init__()
        if mode not in ("static", "dynamic"):
            raise ValueError("mode must be static or dynamic")
        self.mode = mode  # Deliberately not a tensor/parameter/state_dict entry.
        self.depth = config.depth
        self.hidden_norm = nn.LayerNorm(config.d_model)
        self.state_projection = nn.Linear(3, config.d_model)
        self.context_projection = nn.Linear(config.d_model, config.d_model)
        self.ffn = nn.Sequential(nn.Linear(config.d_model, config.d_ff), nn.GELU(),
                                 nn.Linear(config.d_ff, config.d_model))
        self.dropout = nn.Dropout(config.dropout)
        self.output_norm = nn.LayerNorm(config.d_model)
        self.update_head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.update_head.weight, mean=0.0, std=config.update_init_std)
        nn.init.zeros_(self.update_head.bias)

    def update_hidden(self, hidden: torch.Tensor, q: torch.Tensor,
                      anchor: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if q.ndim != 3 or q.shape[-1] != 1 or anchor.shape != (q.shape[0], 1, 1):
            raise ValueError("q must be [B,Q,1] and anchor [B,1,1]")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            anchor_f32 = anchor.float().expand_as(q)
            q_in = q.float() if self.mode == "dynamic" else anchor_f32
            state = torch.cat((anchor_f32 / 0.2, q_in / 0.2,
                               (q_in - anchor_f32) / 0.2), dim=-1)
        z = (self.hidden_norm(hidden) + self.state_projection(state)
             + self.context_projection(context)[:, None, :])
        return hidden + self.dropout(self.ffn(z))

    def forward(self, hidden: torch.Tensor, q: torch.Tensor, anchor: torch.Tensor,
                context: torch.Tensor, boundary: torch.Tensor):
        if boundary.shape != q.shape:
            raise ValueError("boundary and q must have identical [B,Q,1] shapes")
        next_hidden = self.update_hidden(hidden, q, anchor, context)
        # Explicit FP32 head, delta and addition even under AMP.  Casting weights
        # preserves gradients and also supports an explicitly lower-dtype model.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            normalized = F.layer_norm(
                next_hidden.float(), self.output_norm.normalized_shape,
                self.output_norm.weight.float(), self.output_norm.bias.float(),
                self.output_norm.eps)
            head = F.linear(normalized, self.update_head.weight.float(),
                            self.update_head.bias.float())
            delta = (0.2 / self.depth) * head
            next_q = q.float() + boundary.float() * delta
        return next_hidden, next_q, delta


class HCRModel(nn.Module):
    """Native-SOH output and explicit intermediate estimates.

    ``bridge=True`` uses .2 times the original encoded active flatten head as a
    native residual plus the same SOH fusion. Its single intermediate is final;
    it has no HCR mid-supervision.  Core intermediates include every q1..qL.
    Train-mode query chunks consume dropout RNG differently from an unchunked
    call; all matched arms must freeze one common chunk schedule.  Non-reentrant
    checkpointing preserves each chunk's RNG on recomputation.
    """

    def __init__(self, config: HCRConfig | None = None,
                 mode: Literal["static", "dynamic"] = "static", *, bridge: bool = False):
        super().__init__()
        self.config = config or HCRConfig()
        if mode not in ("static", "dynamic"):
            raise ValueError("mode must be static or dynamic")
        self.mode = mode
        self.bridge = bool(bridge)
        cfg = self.config
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(cfg.curve_length * 3, cfg.d_model)
        self.intra_MLP = nn.ModuleList(
            MLPBlock(cfg.d_model, cfg.d_ff, cfg.d_model, cfg.dropout)
            for _ in range(cfg.intra_layers))
        self.pe = PositionalEmbedding(cfg.d_model)
        self.encoder = Encoder([
            EncoderLayer(AttentionLayer(FullAttention(True, 1,
                attention_dropout=cfg.dropout, output_attention=False),
                cfg.d_model, cfg.n_heads), cfg.d_model, cfg.d_ff,
                dropout=cfg.dropout, activation="gelu")
            for _ in range(cfg.history_layers)], norm_layer=nn.LayerNorm(cfg.d_model))
        self.soh_fusion = nn.Linear(2, cfg.d_model)
        if self.bridge:
            self.output_projection = nn.Linear(cfg.d_model * cfg.history_length, cfg.horizon)
        else:
            self.initial_context = nn.Linear(cfg.d_model, cfg.d_model)
            self.initial_position = nn.Linear(12, cfg.d_model)
            self.blocks = nn.ModuleList(HCRBlock(cfg, mode) for _ in range(cfg.depth))

    def _prepare_inputs(self, X: torch.Tensor, S: torch.Tensor,
                        M: torch.Tensor, K: torch.Tensor):
        cfg = self.config
        if X.ndim != 4 or X.shape[1:] != (cfg.history_length, 3, cfg.curve_length):
            raise ValueError("X must be [B,history_length,3,curve_length]")
        batch = X.shape[0]
        if S.shape != (batch, cfg.history_length, 1) or M.shape != (batch, cfg.history_length):
            raise ValueError("S/M shapes do not match X history")
        if M.dtype != torch.bool or K.shape != (batch,) or K.dtype not in (torch.int32, torch.int64):
            raise ValueError("M must be bool and K an integer [B] vector")
        if any(value.device != X.device for value in (S, M, K)):
            raise ValueError("All HCR inputs must use one device")
        if not X.is_floating_point() or not S.is_floating_point():
            raise ValueError("VIQ and native SOH must be floating tensors")
        if bool(((K < 1) | (K > cfg.history_length)).any()):
            raise ValueError("K is outside the observed history range")
        positions = torch.arange(cfg.history_length, device=X.device)[None, :]
        valid = M & (positions < K[:, None])
        if bool((~valid.any(dim=1)).any()):
            raise ValueError("No visible valid SOH anchor")
        safe_X = torch.where(valid[:, :, None, None], X, torch.zeros_like(X))
        safe_S = torch.where(valid[:, :, None], S.float(), torch.zeros_like(S, dtype=torch.float32))
        if not bool(torch.isfinite(safe_X).all()) or not bool(torch.isfinite(safe_S).all()):
            raise ValueError("Nonfinite observed VIQ/SOH")
        anchor_index = torch.where(valid, positions, -1).max(dim=1).values
        anchor = safe_S.gather(1, anchor_index[:, None, None]).float()
        return safe_X, safe_S, valid, anchor

    def encode_history(self, X: torch.Tensor, S: torch.Tensor,
                       M: torch.Tensor, K: torch.Tensor):
        safe_X, safe_S, valid, anchor = self._prepare_inputs(X, S, M, K)
        embedded = self.intra_embed(self.intra_flatten(safe_X))
        for block in self.intra_MLP:
            embedded = block(embedded)
        with torch.autocast(device_type=X.device.type, enabled=False):
            physical = torch.cat((safe_S / 0.2, (safe_S - anchor) / 0.2), dim=-1)
            physical = torch.where(valid[:, :, None], physical, torch.zeros_like(physical))
        embedded = embedded + self.soh_fusion(physical) + self.pe(embedded)
        embedded = torch.where(valid[:, :, None], embedded, torch.zeros_like(embedded))
        # Same vendor key-padding mask; no new triangular/history mask.
        attention_mask = (~valid)[:, None, None, :].expand(-1, 1, valid.shape[1], -1)
        encoded, _ = self.encoder(embedded, attn_mask=attention_mask)
        context = torch.where(valid[:, :, None], encoded, torch.zeros_like(encoded)).sum(dim=1)
        context = context / valid.sum(dim=1, keepdim=True).to(encoded.dtype)
        return encoded, context, anchor, valid

    def forward(self, X: torch.Tensor, S: torch.Tensor, M: torch.Tensor,
                K: torch.Tensor, *, query_chunk_size: int | None = None,
                use_checkpoint: bool = False):
        encoded, context, anchor, _ = self.encode_history(X, S, M, K)
        if self.bridge:
            residual = self.output_projection(encoded.reshape(X.shape[0], -1))
            with torch.autocast(device_type=X.device.type, enabled=False):
                prediction = anchor[:, 0, :] + 0.2 * residual.float()
            return {"prediction": prediction, "intermediates": (prediction,),
                    "anchor": anchor[:, 0, 0], "history": context}
        horizon = self.config.horizon
        if query_chunk_size is None:
            query_chunk_size = horizon
        if not isinstance(query_chunk_size, int) or isinstance(query_chunk_size, bool) or query_chunk_size <= 0:
            raise ValueError("query_chunk_size must be a positive integer")
        chunks = [[] for _ in self.blocks]
        initial_context = self.initial_context(context)[:, None, :]
        for start in range(0, horizon, query_chunk_size):
            positions = torch.arange(start, min(horizon, start + query_chunk_size), device=X.device)
            hidden = initial_context + self.initial_position(query_features(positions, K))
            q = anchor.expand(-1, len(positions), -1)
            boundary = (positions[None, :] > (K[:, None] - 1)).unsqueeze(-1)
            for layer, block in enumerate(self.blocks):
                if use_checkpoint and self.training and torch.is_grad_enabled():
                    hidden, q, _ = checkpoint(block, hidden, q, anchor, context, boundary,
                                               use_reentrant=False, preserve_rng_state=True)
                else:
                    hidden, q, _ = block(hidden, q, anchor, context, boundary)
                chunks[layer].append(q.squeeze(-1))
        intermediates = tuple(torch.cat(layer_chunks, dim=1) for layer_chunks in chunks)
        return {"prediction": intermediates[-1], "intermediates": intermediates,
                "anchor": anchor[:, 0, 0], "history": context}
