"""HCLD Transformer I01: targets, future masks, IDs and EOL never enter forward."""
from __future__ import annotations
import torch
from torch import nn
from .soh import SOHBranch, validate_soh
from .patch import VIQPatchEncoder
from .regions import ContentRegionReader, FixedRegionReader, attention_diagnostics
from .temporal import LocalTemporalEncoder
from .fusion import HealthHorizonFusion, RAWAnchorHead, ConcatenationHead


class HCLD(nn.Module):
    VARIANTS = ("B_S", "B_R", "B_CAT", "H_FIXED", "H_ALIGN", "H_FULL")

    def __init__(self, variant="H_FULL", dropout=.1):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown HCLD variant {variant}")
        self.variant = variant
        if variant != "B_R":
            self.soh_branch = SOHBranch(dropout)
        if variant != "B_S":
            self.patch_encoder = VIQPatchEncoder()
            self.region_reader = FixedRegionReader() if variant == "H_FIXED" else ContentRegionReader(variant == "H_FULL")
            self.temporal_encoder = LocalTemporalEncoder(dropout)
            self.raw_head = RAWAnchorHead(dropout)
        if variant == "B_CAT":
            self.concat_head = ConcatenationHead(dropout)
        elif variant in ("H_FIXED", "H_ALIGN", "H_FULL"):
            self.fusion = HealthHorizonFusion(variant == "H_FULL", dropout)

    def parameter_groups(self):
        """Parameter names by functional group; no detached/idle compensation."""
        return {name: list(module.named_parameters(prefix=name)) for name, module in self.named_children()}

    def fusion_parameters(self):
        """Runner excludes these from optimizer updates during branch warmup."""
        if hasattr(self, "fusion"):
            return self.fusion.parameters()
        if hasattr(self, "concat_head"):
            return self.concat_head.parameters()
        return iter(())

    def _raw_encoding(self, RAW, observed):
        patches = self.patch_encoder(RAW, observed)
        regions = self.region_reader(patches.tokens, patches.coverage, patches.valid)
        temporal = self.temporal_encoder(regions.tokens, regions.valid, regions.coverage)
        return patches, regions, temporal

    def _predict(self, S, z100, RAW, observed, diagnostics):
        anchor = validate_soh(S, z100)
        if self.variant == "B_R":
            hS = qS = None
        else:
            hS, qS = self.soh_branch(S, anchor)
        if self.variant == "B_S":
            return {"joint": qS, "soh": qS, "raw": None, "diagnostics": {}}
        if RAW is None or observed is None:
            raise ValueError("RAW variants require observed VIQ and a bool validity tensor")
        if RAW.shape[0] != S.shape[0] or RAW.device != S.device or RAW.dtype != S.dtype:
            raise ValueError("SOH and RAW must share batch, device and dtype")
        patches, regions, temporal = self._raw_encoding(RAW, observed)
        # The auxiliary head is needed for branch training, not joint deployment.
        qR = self.raw_head(temporal.tokens, temporal.valid, anchor) if diagnostics or self.variant == "B_R" else None
        attention = None
        if self.variant == "B_R":
            joint = qR
        elif self.variant == "B_CAT":
            joint = self.concat_head(hS, temporal.tokens, temporal.valid, anchor)
            joint = torch.where(temporal.valid.any(-1)[:, None], joint, qS)
        else:
            correction, attention = self.fusion(hS, temporal.tokens, temporal.valid, temporal.coverage)
            joint = torch.where(temporal.valid.any(-1)[:, None], qS + correction, qS)
        report = {}
        if diagnostics:
            report = attention_diagnostics(regions.attention, regions.tokens, regions.valid)
            report.update({"patch_coverage_mean": patches.coverage.detach().mean(),
                           "patch_coverage_std": patches.coverage.detach().std(unbiased=False),
                           "raw_observed_fraction": observed.float().mean().detach(),
                           "region_quality_beta": torch.as_tensor(self.region_reader.beta, device=S.device).detach()
                               if hasattr(self.region_reader, "beta") else S.new_zeros(()),
                           "region_attention": regions.attention.detach(),
                           "region_valid": regions.valid.detach(),
                           "delta_valid_fraction": temporal.delta_valid.float().mean().detach(),
                           "delta_rms": temporal.delta.detach().square().mean().sqrt()})
            if attention is not None:
                rows = attention.sum(-1) > 0
                entropy = -(attention.detach() * attention.detach().clamp_min(1e-12).log()).sum(-1)
                report["fusion_attention_entropy"] = entropy[rows].mean() if rows.any() else S.new_zeros(())
                report["fusion_quality_beta"] = torch.as_tensor(self.fusion.beta, device=S.device).detach()
                report["fusion_attention"] = attention.detach()
        return {"joint": joint, "soh": qS, "raw": qR, "diagnostics": report}

    def forward(self, S: torch.Tensor, z100: torch.Tensor, RAW: torch.Tensor | None = None,
                observed: torch.Tensor | None = None) -> torch.Tensor:
        return self._predict(S, z100, RAW, observed, False)["joint"]

    def forward_branches(self, S: torch.Tensor, z100: torch.Tensor, RAW: torch.Tensor | None = None,
                         observed: torch.Tensor | None = None):
        return self._predict(S, z100, RAW, observed, True)
