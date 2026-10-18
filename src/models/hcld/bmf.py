"""Complete BatteryMFormer architecture under the HCLD observation budget.

The vendored official dual-view encoder, condition-aware decoder, pattern memory,
gate and trajectory autoencoder are retained.  Only observable inputs enter
``forward``.  Future trajectory supervision belongs to ``auxiliary_loss_terms``.
This is a task/information adaptation, not the original metadata-rich experiment.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


OFFICIAL_COMMIT = "febe174032ad4861fa057b9af23f5bcee8a8fb77"
ROOT = Path(__file__).resolve().parents[3]
VENDOR = ROOT / "baselines" / "BatteryMFormer"


@lru_cache(maxsize=1)
def _native_class():
    """Load the existing vendor, failing closed on conflicting global packages."""
    for package in ("layers", "utils"):
        existing = sys.modules.get(package)
        if existing is not None:
            locations = [Path(p).resolve() for p in getattr(existing, "__path__", [])]
            if not locations or not all(p.is_relative_to(VENDOR.resolve()) for p in locations):
                raise RuntimeError(f"BMF_VENDOR_IMPORT_CONFLICT: {package}")
    specification = importlib.util.spec_from_file_location(
        "_hcld_bmf_official", VENDOR / "models" / "BatteryMFormer.py"
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("BMF_VENDOR_SOURCE_MISSING")
    module = importlib.util.module_from_spec(specification)
    sys.path.insert(0, str(VENDOR))
    try:
        specification.loader.exec_module(module)
    finally:
        sys.path.remove(str(VENDOR))
    return module.Model


def native_config(**overrides):
    """Full-sized architecture; overrides are for explicit synthetic tests only."""
    values = dict(
        seq_len=1, early_cycle_threshold=100, pred_len=128,
        d_model=128, d_ff=128, d_ffs=128, k_dim=512, mem_dim=128,
        e_layers=2, e_layers2=3, d_layers=4, n_heads=8, dropout=.2,
        kernel_size=10, stride=10, charge_discharge_length=300,
        d_llm=1024, enc_in=3, num_query=8, num_slots=64,
        top_k=2, temperature=1., cnn_channels=16, num_segments=50,
        activation="gelu", factor=1, phase4_trajectory_only=False,
    )
    values.update(overrides)
    if values["pred_len"] != 128 or values["early_cycle_threshold"] != 100:
        raise ValueError("HCLD fixes 100 observed records and 128 output nodes")
    if values["kernel_size"] != 10 or values["stride"] != 10:
        raise ValueError("The 150/150 phase boundary must coincide with patch boundaries")
    return SimpleNamespace(**values)


class HCLDBatteryMFormer(nn.Module):
    """Same-information B_BMF: S + observed VIQ + fixed coordinates + SOH100.

    S is source-standardized encoded SOH; z100 is its unstandardized encoded
    anchor. raw/valid have shape [B,100,2,3,150], with raw already standardized
    using source-train-only VIQ statistics. The fourth official curve channel is
    a fixed within-phase index, not measured SOC. Metadata is a fixed zero vector.
    """

    auxiliary_weights = {"recovery": 100., "alignment": 10., "life": 0.}
    recommended_optimizer = {"name": "AdamW", "lr": 1.5e-4, "weight_decay": 0.}

    def __init__(self, config=None):
        super().__init__()
        self.native = _native_class()(config or native_config())
        # No legitimate EOL target exists in this protocol. Retain the original
        # module for source identity, but never pretend it is an active head.
        self.native.life_predictor.requires_grad_(False)
        # A constant zero condition cannot update this weight; its bias remains
        # trainable as a population constant. No extra condition information.
        self.native.aging_condition_embed.weight.requires_grad_(False)
        index = torch.linspace(0., 1., 150).repeat(2)
        self.register_buffer("phase_position", index)
        self.register_buffer("record_position", torch.arange(100).float() / 99.)
        self.register_buffer("query_positions", torch.linspace(100., 4999., 128))

    def _inputs(self, S, z100, raw, valid):
        if S.ndim != 2 or S.shape[1] != 100:
            raise ValueError("S must be [B,100]")
        if z100.shape != S.shape[:1]:
            raise ValueError("z100 must be [B]")
        if raw.shape != (S.shape[0], 100, 2, 3, 150) or valid.shape != raw.shape:
            raise ValueError("raw and valid must be [B,100,2,3,150]")
        if valid.dtype != torch.bool:
            raise TypeError("raw validity must be Boolean")
        if not (S.device == z100.device == raw.device == valid.device):
            raise ValueError("all inputs must share a device")
        if not torch.isfinite(S).all() or not torch.isfinite(z100).all():
            raise ValueError("SOH inputs must be finite")
        if not torch.isfinite(raw[valid]).all():
            raise ValueError("observed VIQ must be finite")
        # Sanitize before multiplication, projection, normalization or attention.
        clean = torch.where(valid, raw, torch.zeros_like(raw))
        curves = clean.permute(0, 1, 3, 2, 4).reshape(S.shape[0], 100, 3, 300)
        point_valid = valid.any(dim=3).reshape(S.shape[0], 100, 300)
        pos = self.phase_position.to(raw.dtype)[None, None].expand(S.shape[0], 100, -1)
        pos = torch.where(point_valid, pos, torch.zeros_like(pos))
        curves = torch.cat((curves, pos.unsqueeze(2)), dim=2)
        patch_valid = point_valid.reshape(S.shape[0], 100, 30, 10).any(-1)
        delta = torch.cat((torch.zeros_like(S[:, :1]), S[:, 1:] - S[:, :-1]), dim=1)
        physical = torch.stack((S, delta, self.record_position[None].expand_as(S)), dim=-1)
        return curves, patch_valid, physical

    def _soc_tokens(self, curves, patch_valid):
        """Official SOC-patch computation, with point-derived legal hard masks.

        Complete inputs reproduce the official encoder. A patch-specific mask
        replaces its coarser cycle mask so missing observations cannot produce
        usable bias-only content tokens.
        """
        encoder = self.native.soc_patch_encoder
        b, k, c, length = curves.shape
        p, d = encoder.num_patches, encoder.d_model
        x = encoder.patch_embedding(curves.reshape(b * k, c, length))
        x = x.reshape(b, k, d, p).permute(0, 3, 1, 2)
        x = encoder.patch_norm(x)
        keep = patch_valid.permute(0, 2, 1).unsqueeze(-1)
        x = torch.where(keep, x, torch.zeros_like(x))
        x = x.permute(0, 1, 3, 2).reshape(b * p, d, k)
        tokens = encoder.temporal_encoder(x).reshape(b, p, d)
        token_valid = patch_valid.any(dim=1)
        tokens = torch.where(token_valid[..., None], tokens, torch.zeros_like(tokens))
        return tokens, token_valid

    def forward_branches(self, S, z100, RAW, observed):
        curves, patch_valid, physical = self._inputs(S, z100, RAW, observed)
        n = self.native
        b = S.shape[0]
        condition = n.aging_condition_embed(S.new_zeros(b, 1, n.d_llm))
        soc, soc_valid = self._soc_tokens(curves, patch_valid)
        x = n.intra_embed(n.intra_flatten(curves))
        for layer in n.intra_MLP:
            x = layer(x)
        x = x + n.feature_embed(physical)
        source = torch.cat((x, soc), dim=1)
        source = n.source_norm(source + n.pe(source))
        # Every record retains its observed SOH feature even with absent RAW.
        source_valid = torch.cat((torch.ones_like(S, dtype=torch.bool), soc_valid), dim=1)
        cross_mask = n._get_cross_attention_mask(source_valid, n.num_query)
        queries = n.learnable_queries[None].expand(b, -1, -1)
        queries = queries + n.aging_condition_query_linear(condition)
        decoded = n.decoder(queries, source, condition_embed=condition, cross_mask=cross_mask)
        keys = n._unit_norm_keep_dir(n.query_generator(decoded))
        memory = n._unit_norm_keep_dir(n.M_val)
        weights = n.compute_sparse_attention(keys, memory, k=n.top_k)
        retrieved = weights @ memory
        direct = n.output_projection(decoded.reshape(b, -1))
        gate = n.gating_network(torch.cat((direct, retrieved), dim=-1))
        joint = n.output_extrapolation(direct + gate * retrieved) + z100[:, None]
        return dict(joint=joint, retrieved_memory=retrieved, memory_weights=weights,
                    gate=gate, source_valid=source_valid, raw_available=observed.flatten(1).any(1))

    def forward(self, S, z100, RAW, observed):
        return self.forward_branches(S, z100, RAW, observed)["joint"]

    def auxiliary_loss_terms(self, branches, target, target_mask):
        """Training-only supervision, outside the inference forward signature.

        Return sums/counts rather than means for exact effective-batch reduction.
        Padded/invalid targets are zero-imputed BEFORE the original future target
        encoder. Alignment includes only cells with at least one observed target.
        No target-derived embedding or mask enters the predictive path.
        """
        if target.shape != branches["joint"].shape or target_mask.shape != target.shape:
            raise ValueError("auxiliary targets/masks must match [B,128] outputs")
        if target_mask.dtype != torch.bool:
            raise TypeError("target mask must be Boolean")
        if not torch.isfinite(target[target_mask]).all():
            raise ValueError("valid auxiliary targets must be finite")
        clean = torch.where(target_mask, target, torch.zeros_like(target))
        encoded = self.native._unit_norm_keep_dir(self.native.trajectory_encoder(clean))
        reconstructed = self.native.trajectory_decoder(encoded)
        error = torch.where(target_mask, reconstructed - clean, torch.zeros_like(clean))
        valid_cells = target_mask.any(-1)
        similarity = (F.normalize(branches["retrieved_memory"].float(), dim=-1, eps=1e-8)
                      * F.normalize(encoded.float(), dim=-1, eps=1e-8)).sum(-1)
        alignment = torch.where(valid_cells, 1. - similarity, torch.zeros_like(similarity))
        return dict(recovery_sum=error.square().sum(), recovery_count=target_mask.sum(),
                    alignment_sum=alignment.sum(), alignment_count=valid_cells.sum(),
                    recovery_weight=100., alignment_weight=10.)

    def auxiliary_loss(self, branches, target, target_mask):
        """Convenience for an unaccumulated batch; accumulation must use sums."""
        terms = self.auxiliary_loss_terms(branches, target, target_mask)
        return (100. * terms["recovery_sum"] / terms["recovery_count"].clamp_min(1)
                + 10. * terms["alignment_sum"] / terms["alignment_count"].clamp_min(1))

    def parameter_audit(self):
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "inactive": {name: p.numel() for name, p in self.named_parameters()
                             if not p.requires_grad}}
