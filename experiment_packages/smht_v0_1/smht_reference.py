"""SMHT v0.1 research reference: supervised, SOH-only trajectory prediction.

No BatteryLife loader, trainer, experiment results or third-party source code.
The mask-derived prior is fitted on SOURCE-TRAIN masks only, outside forward.
The hierarchy is an invertible reparameterization, not an expanded function class.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
from typing import Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SMHTConfig:
    context: int = 100
    total_cycles: int = 5000
    queries: int = 128
    coarse_stride: int = 16
    hidden: int = 128
    dropout: float = 0.1
    block_widths: tuple[int, ...] = (16, 64, 256, 512)
    delta_weight: float = 0.1
    support_weight: float = 0.001
    support_domain_cap: float = 20.0
    support_pseudocount: float = 20.0
    support_ratio_cap: float = 10.0

    def validate(self) -> None:
        if (self.context, self.total_cycles, self.queries, self.coarse_stride,
            self.hidden) != (100, 5000, 128, 16, 128):
            raise ValueError("v0.1 fixes K100, 5000 positions, Q128, coarse stride16, hidden128")
        if self.block_widths != (16, 64, 256, 512):
            raise ValueError("Different scales require a versioned protocol")
        if self.support_domain_cap <= 0 or self.support_pseudocount <= 0:
            raise ValueError("Support constants must be positive")
        if self.support_ratio_cap < 1 or min(self.delta_weight, self.support_weight) < 0:
            raise ValueError("Invalid regularization setting")


class HierarchicalBasis(nn.Module):
    """Eight coarse nodal values + 8/16/32/64 midpoint surplus coefficients.

    The 128 predicted knot positions exactly use the legacy FP32 torch grid.
    A fixed zero-residual anchor is inserted at relative horizon zero.
    All interpolation weights use physical cycle distances, not array indices.
    """
    def __init__(self, cfg: SMHTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SMHTConfig()
        self.cfg.validate()
        grid = torch.linspace(100., 4999., 128, dtype=torch.float32)
        nodes = torch.cat((torch.zeros(1, dtype=torch.float64),
                           grid.double() - 99.))
        self.register_buffer('query_indices_float', grid)
        self.register_buffer('nodes', nodes)
        self.register_buffer('train_query_indices',
            torch.linspace(100., 4999., 128, dtype=torch.float64).round().long())
        self.coarse_count = 8
        descriptions: list[tuple[int, int, int, int]] = []
        for j in range(16, 129, 16):
            descriptions.append((0, j - 16, j, min(j + 16, 128)))
        for level, step in enumerate((8, 4, 2, 1), start=1):
            for j in range(step, 128, 2 * step):
                descriptions.append((level, j - step, j, j + step))
        self.descriptions = tuple(descriptions)
        self.register_buffer('levels', torch.tensor([r[0] for r in descriptions]))
        transfer = self.evaluate(nodes[1:])
        dense = self.evaluate(torch.arange(1, 4901, dtype=torch.float64))
        self.register_buffer('transfer', transfer)
        self.register_buffer('dense_basis', dense.float())
        self.register_buffer('detail_energy', dense[:, 8:].square().mean(0).float())

    def evaluate(self, horizons: Tensor) -> Tensor:
        """B(h) with 128 columns. No extrapolation beyond the fixed horizon."""
        if horizons.ndim != 1 or not torch.isfinite(horizons).all():
            raise ValueError("horizons must be a finite vector")
        x = horizons.to(device=self.nodes.device, dtype=torch.float64)
        if x.numel() and ((x < 0).any() or (x > self.nodes[-1]).any()):
            raise ValueError("Outside fixed physical prediction interval")
        columns = []
        for _, left, apex, right in self.descriptions:
            xl, xa, xr = self.nodes[left], self.nodes[apex], self.nodes[right]
            rise = (x - xl) / (xa - xl)
            if apex == right:  # final coarse endpoint, one-sided hat
                y = rise.clamp(0., 1.)
            else:
                fall = (xr - x) / (xr - xa)
                y = torch.minimum(rise, fall).clamp(0., 1.)
            columns.append(y)
        return torch.stack(columns, dim=-1)

    def residual_queries(self, coefficients: Tensor) -> Tensor:
        if coefficients.ndim != 2 or coefficients.shape[-1] != 128:
            raise ValueError("Expected coefficients [B,128]")
        return coefficients @ self.transfer.to(coefficients).T

    def residual_dense(self, coefficients: Tensor) -> Tensor:
        return coefficients @ self.dense_basis.to(coefficients).T


def interpolate_legacy_queries(queries: Tensor, grid: Tensor) -> Tensor:
    """Predict indices [100,4999]; agrees with legacy searchsorted interpolation."""
    if queries.ndim != 2 or queries.shape[1] != 128 or grid.shape != (128,):
        raise ValueError("Expected [B,128] queries and 128 grid positions")
    p = torch.arange(100, 5000, device=queries.device, dtype=grid.dtype)
    right = torch.searchsorted(grid, p).clamp(1, 127)
    left = right - 1
    a = (p - grid[left]) / (grid[right] - grid[left])
    return queries[:, left] + a[None] * (queries[:, right] - queries[:, left])


class FlatSOHMLP(nn.Module):
    """Same layers and construction order as N46 SOHMLP (29,440 parameters)."""
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(100, 128), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(128, 128))
        self.register_buffer('query_grid', torch.linspace(100., 4999., 128))

    @staticmethod
    def check_inputs(standardized_soh: Tensor, encoded_prefix: Tensor,
                     observed: Tensor | None) -> None:
        if standardized_soh.ndim != 2 or standardized_soh.shape[1] != 100:
            raise ValueError("Expected source-standardized SOH [B,100]")
        if encoded_prefix.shape != standardized_soh.shape:
            raise ValueError("Expected unstandardized encoded SOH [B,100]")
        if not torch.isfinite(standardized_soh).all() or not torch.isfinite(encoded_prefix).all():
            raise ValueError("v0.1 does not impute missing prefix values")
        if observed is not None:
            if observed.shape != standardized_soh.shape or observed.dtype != torch.bool:
                raise ValueError("Invalid observed mask")
            if not observed.all():
                raise ValueError("Incomplete prefix requires a separate registered protocol")

    def forward(self, standardized_soh: Tensor, encoded_prefix: Tensor,
                observed: Tensor | None = None) -> dict[str, Tensor]:
        self.check_inputs(standardized_soh, encoded_prefix, observed)
        residual = self.net(standardized_soh)
        queries = encoded_prefix[:, 99, None] + residual
        return {'queries': queries,
                'dense': interpolate_legacy_queries(queries, self.query_grid),
                'residual_queries': residual}


class SMHT(nn.Module):
    """The same predictor, with its 128 outputs parameterized hierarchically.

    No support mask, target, EOL or dataset ID enters forward.
    No ensemble, test-time optimization, extra cutoff, or learned gate.
    """
    def __init__(self, basis: HierarchicalBasis | None = None) -> None:
        super().__init__()
        self.basis = basis or HierarchicalBasis()
        self.net = nn.Sequential(nn.Linear(100, 128), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(128, 128))

    @classmethod
    def from_flat(cls, parent: FlatSOHMLP) -> 'SMHT':
        """Match initial functions, not just parameter count or random seed.

        Constant FP64 linear solve is performed only for initialization.
        The predictor does NOT solve for individual coefficients at inference.
        Weight-space AdamW is not invariant to this coordinate change.
        """
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            model = cls()
        device = parent.net[0].weight.device
        dtype = parent.net[0].weight.dtype
        model.to(device=device)
        model.net.to(dtype=dtype)
        model.net[0].load_state_dict(copy.deepcopy(parent.net[0].state_dict()))
        t = model.basis.transfer.double()
        with torch.no_grad():
            model.net[3].weight.copy_(torch.linalg.solve(t, parent.net[3].weight.double()).to(dtype))
            model.net[3].bias.copy_(torch.linalg.solve(t, parent.net[3].bias.double()).to(dtype))
        model.train(parent.training)
        return model

    def forward(self, standardized_soh: Tensor, encoded_prefix: Tensor,
                observed: Tensor | None = None) -> dict[str, Tensor]:
        FlatSOHMLP.check_inputs(standardized_soh, encoded_prefix, observed)
        coefficients = self.net(standardized_soh)
        queries = encoded_prefix[:, 99, None] + self.basis.residual_queries(coefficients)
        dense = interpolate_legacy_queries(queries, self.basis.query_indices_float)
        return {'coefficients': coefficients, 'queries': queries, 'dense': dense}


@torch.no_grad()
def source_support_prior(source_train_future_mask: Tensor,
                         source_train_domains: Sequence[str],
                         basis: HierarchicalBasis,
                         cfg: SMHTConfig | None = None) -> dict[str, Tensor | list[str]]:
    """Fit immutable regularization weights from SOURCE-TRAIN masks ONLY.

    Cannot validate provenance from tensors: caller must audit battery roles and
    save source IDs, mask hashes, domain labels, and output hashes.
    'support' is a capped coverage proxy, not an independent effective sample size.
    """
    cfg = cfg or basis.cfg
    cfg.validate()
    m = source_train_future_mask
    if m.ndim != 2 or m.shape[1] != 4900 or m.dtype != torch.bool:
        raise ValueError("Expected source-train future mask bool [N,4900]")
    if m.shape[0] == 0 or len(source_train_domains) != m.shape[0]:
        raise ValueError("Empty/mismatched source metadata")
    b2 = basis.dense_basis[:, 8:].double().square().to(m.device)
    # Each cell's fractional coverage of the local basis' squared support.
    coverage = m.double() @ b2 / b2.sum(0).clamp_min(1e-12)
    names = sorted(set(str(x) for x in source_train_domains))
    domain_counts = []
    for name in names:
        selected = torch.tensor([str(d) == name for d in source_train_domains], device=m.device)
        domain_counts.append(coverage[selected].sum(0))
    counts = torch.stack(domain_counts)
    support = counts.clamp(max=cfg.support_domain_cap).sum(0)
    raw = ((support.max() + cfg.support_pseudocount) /
           (support + cfg.support_pseudocount)).clamp(1., cfg.support_ratio_cap)
    # Energy-weighted mean weight=1: uniform and weighted priors share scale.
    energy = basis.detail_energy.double().to(m.device)
    normalizer = (raw * energy).sum() / energy.sum()
    weights = raw / normalizer
    return {'weights': weights.float(), 'raw_weights': raw.float(),
            'coverage': coverage.float(), 'domain_coverage': counts.float(),
            'support_proxy': support.float(), 'domains': names,
            'energy': energy.float()}


def permuted_support_weights(weights: Tensor, basis: HierarchicalBasis,
                             seed: int = 47017) -> Tensor:
    """Negative control: fixed within-level permutation, no target values.

    Re-normalizes global diagonal penalty energy after the permutation because
    physical hats at the first boundary have slightly different widths.
    """
    if weights.shape != (120,) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Expected 120 finite positive weights")
    gen = torch.Generator(device='cpu').manual_seed(seed)
    result = weights.clone()
    level_ids = basis.levels[8:].cpu()
    for level in (1, 2, 3, 4):
        idx = torch.nonzero(level_ids == level).flatten()
        perm = torch.randperm(len(idx), generator=gen)
        result[idx.to(result.device)] = weights[idx[perm].to(weights.device)]
    energy = basis.detail_energy.to(result)
    before = (weights * energy).sum()
    after = (result * energy).sum()
    return result * (before / after)


def _clean_masked(pred: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    if pred.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("Mismatched prediction/label/mask")
    if not torch.isfinite(pred[mask]).all() or not torch.isfinite(target[mask]).all():
        raise ValueError("Nonfinite VALID prediction or label")
    # NaN*0 is not a valid masking method.
    return torch.where(mask, pred, 0.), torch.where(mask, target, 0.)


def masked_mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    p, y = _clean_masked(pred, target, mask)
    return (p - y).square().sum() / mask.sum().clamp_min(1)


def multiscale_increment_loss(pred: Tensor, target: Tensor, mask: Tensor,
                              widths: tuple[int, ...] = (16, 64, 256, 512)
                              ) -> tuple[Tensor, dict[int, int]]:
    """Fixed-origin adjacent block means, only FULLY observed pairs.

    No FFT, zero-filled missing labels, lifetime rescaling or one-sided padding.
    Incomplete trailing blocks are omitted from this auxiliary loss ONLY.
    An unsupported scale contributes zero to optimization but is reported as NA.
    """
    if pred.ndim != 2:
        raise ValueError("Expected [B,T]")
    p, y = _clean_masked(pred, target, mask)
    losses: list[Tensor] = []
    counts: dict[int, int] = {}
    for w in widths:
        if w <= 0:
            raise ValueError("Block width must be positive")
        n = p.shape[1] // (2*w)
        if n == 0:
            losses.append(p.sum() * 0.)
            counts[w] = 0
            continue
        pp = p[:, :n*2*w].reshape(p.shape[0], n, 2, w)
        yy = y[:, :n*2*w].reshape(y.shape[0], n, 2, w)
        mm = mask[:, :n*2*w].reshape(mask.shape[0], n, 2, w).all(-1).all(-1)
        delta_p = pp[:, :, 1].mean(-1) - pp[:, :, 0].mean(-1)
        delta_y = yy[:, :, 1].mean(-1) - yy[:, :, 0].mean(-1)
        losses.append(masked_mse(delta_p, delta_y, mm))
        counts[w] = int(mm.sum().detach().cpu())
    return torch.stack(losses).mean(), counts


def detail_penalty(coefficients: Tensor, basis: HierarchicalBasis,
                   weights: Tensor) -> Tensor:
    if coefficients.ndim != 2 or coefficients.shape[-1] != 128:
        raise ValueError("Expected [B,128]")
    if weights.shape != (120,) or (weights <= 0).any() or not torch.isfinite(weights).all():
        raise ValueError("Invalid detail weights")
    # Diagonal coefficient energy penalty. Hats overlap; this is NOT the
    # energy of their summed reconstruction, nor a probability variance.
    e = basis.detail_energy.to(coefficients)
    w = weights.to(coefficients)
    return (coefficients[:, 8:].square() * e * w).sum(-1).mean()


def full_loss(output: dict[str, Tensor], target: Tensor, mask: Tensor,
              basis: HierarchicalBasis, weights: Tensor,
              alpha: float = .1, lam: float = .001) -> dict[str, Tensor | dict[int, int]]:
    if target.shape[-1] != 4900:
        raise ValueError("Provide integer-index future targets [:,100:5000]")
    main = masked_mse(output['dense'], target, mask)
    delta, counts = multiscale_increment_loss(output['dense'], target, mask)
    prior = detail_penalty(output['coefficients'], basis, weights)
    return {'loss': main + alpha*delta + lam*prior, 'main': main,
            'delta': delta, 'prior': prior, 'scale_pair_counts': counts}


def local_fredf_control(pred: Tensor, target: Tensor, mask: Tensor,
                        block: int = 128) -> tuple[Tensor, int]:
    """Optional adapted FreDF control: ortho FFT complex-L1 on valid blocks.

    Not the authors' complete global-frequency protocol; no copied trainer.
    Keep temporal MSE separately and pre-register this control's own weight.
    """
    p, y = _clean_masked(pred, target, mask)
    if block <= 1:
        raise ValueError("Invalid block size")
    n = p.shape[1] // block
    if n == 0:
        return p.sum() * 0., 0
    valid = mask[:, :n*block].reshape(p.shape[0], n, block).all(-1)
    pp = p[:, :n*block].reshape(p.shape[0], n, block)[valid]
    yy = y[:, :n*block].reshape(p.shape[0], n, block)[valid]
    if not valid.any():
        return p.sum()*0., 0
    error = torch.fft.fft(pp - yy, dim=-1, norm='ortho')
    return error.abs().mean(), int(valid.sum().detach().cpu())
