"""A1-Anchored baseline: frozen Phase 2B A1 encoder + 131-dim DirectHead anchored at cutoff S.

Patch 1 semantics note:
- Inspected scripts/phaseband_mamba_phase2b/models.py (UnifiedDirectTrajectoryHead, L47-70):
  original Phase 2B A1 DirectHead ALREADY predicts relative degradation increment Delta SOH
  (`hat_a_S[:, None] + torch.where(c_grid > cutoff_s[:, None], shifted_delta, 0.0)`),
  NOT absolute SOH.
- Therefore, AnchoredDirectTrajectoryHead inherits ALL original head.mlp weights verbatim
  and zero-initializes ONLY the newly added 131st input weight column for `hat_a_S`.
- Unifies time origin at true cutoff S (`h = c - S`) with strict `Delta SOH(0) == 0.0`,
  so `pred[:, S - 1] == hat_a_S` identically on all samples (exact, fallback, missing).
"""
from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from torch import nn

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phaseband_mamba_phase2a.models import _CleanBandBackboneBase
from scripts.signal_only_4lodo_epo.model import _seed
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

ENCODER_PREFIXES: Tuple[str, ...] = (
    "band_embed",
    "local_enc.",
    "band_agg.",
    "history_blocks.",
    "history_norm.",
    "pool_proj.",
    "meta_enc.",
)


class AnchoredDirectTrajectoryHead(nn.Module):
    """131-dim DirectHead predicting Delta SOH(h) from true cutoff origin S (h = c - S)."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(131, 128),
            nn.GELU(),
            nn.Linear(128, MAX_TARGET_LEN),
        )
        with torch.no_grad():
            nn.init.normal_(self.mlp[-1].weight, std=1e-3)
            self.mlp[-1].bias.zero_()

    def forward(
        self,
        z_prefix: torch.Tensor,
        meta_emb: torch.Tensor,
        hat_a_S: torch.Tensor,
        anchor_age: torch.Tensor,
        cutoff_s: torch.Tensor,
    ) -> torch.Tensor:
        dev = z_prefix.device
        feat = torch.cat([
            z_prefix,
            meta_emb,
            (anchor_age.float() / 100.0)[:, None],
            (cutoff_s.float() / 100.0)[:, None],
            hat_a_S[:, None],
        ], dim=-1)
        rel_delta = self.mlp(feat)                                     # [B, 5000], slot 0 == h=1
        c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=dev)[None, :]
        h = c_grid - cutoff_s[:, None]                                 # unified origin S: h = c - S
        h_idx = (h - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
        delta_h = torch.where(h > 0, rel_delta.gather(1, h_idx), 0.0)  # Delta SOH(h <= 0) == 0.0
        return hat_a_S[:, None] + delta_h


class A1AnchoredModel(_CleanBandBackboneBase):
    """Phase 3-0 A1-Anchored: strictly frozen A1 trunk + trainable anchor_cal & 131-dim DirectHead."""

    INIT_STRATEGY = (
        "inherit_relative_delta_head_and_zero_init_col131 "
        "(verified Phase2B A1 DirectHead predicts relative Delta_SOH)"
    )

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed, use_phase_band_ssm=False)
        with isolated_cpu_seed(_seed(seed, "phase2a_direct_head")):
            self.head = AnchoredDirectTrajectoryHead()
        self._encoder_frozen: bool = False
        self._anchor_frozen: bool = False

    def _encoder_modules(self) -> Tuple[nn.Module, ...]:
        return (
            self.local_enc,
            self.band_agg,
            self.history_blocks,
            self.history_norm,
            self.pool_proj,
            self.meta_enc,
        )

    def load_from_phase2b_a1(self, ckpt_path: Path) -> None:
        """Load Phase 2B A1 weights into trunk, anchor_cal, and head[:130] with 0-init on col 130."""
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        own = self.state_dict()
        # Copy all matching keys strictly except expanded head.mlp.0.weight (130 -> 131)
        for k, v in own.items():
            if k == "head.mlp.0.weight":
                old_w = raw[k]
                assert old_w.shape == (128, 130) and v.shape == (128, 131)
                with torch.no_grad():
                    v[:, :130].copy_(old_w)
                    v[:, 130].zero_()
            else:
                assert k in raw and raw[k].shape == v.shape, f"Key/shape mismatch for {k}"
                with torch.no_grad():
                    v.copy_(raw[k])

    def freeze_encoder(self) -> None:
        """Freeze encoder parameters permanently and lock encoder submodules in eval() mode."""
        self._encoder_frozen = True
        self.band_embed.requires_grad_(False)
        for m in self._encoder_modules():
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

    def freeze_encoder_and_anchor(self) -> None:
        """Freeze both encoder trunk and anchor_cal (post Phase 3-0 reusable bundle)."""
        self.freeze_encoder()
        self._anchor_frozen = True
        self.anchor_cal.eval()
        for p in self.anchor_cal.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "A1AnchoredModel":
        super().train(mode)
        if self._encoder_frozen:
            for m in self._encoder_modules():
                m.eval()
        if self._anchor_frozen:
            self.anchor_cal.eval()
        return self

    @staticmethod
    def _hash_named_tensors(pairs: Tuple[Tuple[str, torch.Tensor], ...]) -> str:
        h = hashlib.sha256()
        for name, t in pairs:
            h.update(name.encode("utf-8"))
            arr = t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
            h.update(arr)
        return h.hexdigest()

    def encoder_state_sha256(self) -> str:
        pairs = tuple(
            (n, p)
            for n, p in sorted(self.named_parameters(), key=lambda x: x[0])
            if n.startswith(ENCODER_PREFIXES)
        )
        return self._hash_named_tensors(pairs)

    def anchor_state_sha256(self) -> str:
        pairs = tuple(
            (n, p)
            for n, p in sorted(self.named_parameters(), key=lambda x: x[0])
            if n.startswith("anchor_cal.")
        )
        return self._hash_named_tensors(pairs)

    def encode_frozen_trunk(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.no_grad() if self._encoder_frozen else contextlib.nullcontext()
        with ctx:
            h_band, band_valid = self.local_enc(
                batch["R"], batch["R_mask"], batch["d"], batch["d_mask"], batch["cycle_valid_mask"]
            )
            hb = torch.where(band_valid[..., None], h_band + self.band_embed[None, None, :, :], 0.0)
            cyc_valid = band_valid.any(-1) & batch["cycle_valid_mask"]
            u_hist = self.band_agg(torch.cat([hb.flatten(2), band_valid.float()], dim=-1)) + self.cycle_pos[None]
            h = torch.where(cyc_valid[..., None], u_hist, 0.0)
            for blk in self.history_blocks:
                h = blk(h, cyc_valid)
            h = torch.where(cyc_valid[..., None], self.history_norm(h), 0.0)
            z_prefix = self.pool_proj(self._masked_mean_and_last(h, cyc_valid))
            meta_emb = self.meta_enc(batch["qwen3_emb"], batch["static_meta"])
        return z_prefix, meta_emb

    def forward(self, batch: Dict[str, Any], return_aux: bool = False):
        z_prefix, meta_emb = self.encode_frozen_trunk(batch)
        anc_ctx = torch.no_grad() if self._anchor_frozen else contextlib.nullcontext()
        with anc_ctx:
            hat_a_S, calib_obs = self.anchor_cal(
                z_prefix,
                meta_emb,
                batch["physics_anchor"],
                batch["anchor_valid"],
                batch["anchor_age"],
                batch["cutoff_s"],
            )
        pred = self.head(z_prefix, meta_emb, hat_a_S, batch["anchor_age"], batch["cutoff_s"])
        if return_aux:
            return pred, hat_a_S, calib_obs
        return pred

    def export_frozen_bundle(self, path: Path, metadata: Dict[str, Any]) -> None:
        """Save strictly frozen encoder + calibrated anchor state for downstream Phase 3 arms."""
        self.freeze_encoder_and_anchor()
        path.parent.mkdir(parents=True, exist_ok=True)
        trunk_and_anchor = {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k.startswith(ENCODER_PREFIXES) or k.startswith("anchor_cal.") or k in ("cycle_pos",)
        }
        torch.save(
            {
                "state_dict": trunk_and_anchor,
                "encoder_sha256": self.encoder_state_sha256(),
                "anchor_sha256": self.anchor_state_sha256(),
                "metadata": metadata,
            },
            path,
        )
