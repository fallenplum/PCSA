"""Independent implementation of the supplied SMHT layer specification.

Only observed K=100 SOH tensors enter forward. Fixed matrices are buffers;
all 128 nodal degrees of freedom are retained, so the hierarchy changes
coordinates and optimization rather than the represented function space.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
from functools import lru_cache
import torch
from torch import nn


@dataclass
class TrajectoryOutput:
    queries: torch.Tensor
    coefficients: torch.Tensor | None


def query_grid():
    return torch.linspace(100., 4999., 128, dtype=torch.float32)


def interpolate_at(values, knots, positions):
    right = torch.searchsorted(knots, positions.contiguous()).clamp(1, len(knots)-1)
    left = right - 1
    a = (positions-knots[left])/(knots[right]-knots[left])
    return values[..., left] + a * (values[..., right]-values[..., left])


def dense_future(queries):
    return interpolate_at(queries.float(), query_grid().to(queries.device),
                          torch.arange(100, 5000, device=queries.device, dtype=torch.float32))


def basis_at(horizons):
    """Direct FP64 physical hats, matching the supplied reference rounding."""
    x = torch.cat([torch.zeros(1, dtype=torch.float64), query_grid().double()-99.])
    points = horizons.double().cpu()
    if points.ndim != 1 or not torch.isfinite(points).all() or (points < 0).any() or (points > 4900).any():
        raise ValueError("Outside fixed physical prediction interval")
    descriptions = [(0, j-16, j, min(j+16, 128)) for j in range(16, 129, 16)]
    for level, step in enumerate((8, 4, 2, 1), 1):
        descriptions.extend((level, j-step, j, j+step) for j in range(step, 128, 2*step))
    columns = []
    for _, left, apex, right in descriptions:
        rise = (points-x[left])/(x[apex]-x[left])
        values = rise.clamp(0., 1.) if apex == right else torch.minimum(rise, (x[right]-points)/(x[right]-x[apex])).clamp(0., 1.)
        columns.append(values)
    return torch.stack(columns, -1), torch.tensor([v[0] for v in descriptions], dtype=torch.int64)


@lru_cache(maxsize=1)
def fixed_basis():
    transform, groups = basis_at(query_grid().double()-99.)
    require = transform.shape == (128, 128) and torch.linalg.matrix_rank(transform) == 128
    if not require:
        raise RuntimeError("SMHT_BASIS_NOT_FULL_RANK")
    return transform, groups


def validate_prefix(standardized_soh, encoded_prefix, observed):
    if standardized_soh.ndim != 2 or standardized_soh.shape[1] != 100 or encoded_prefix.shape != standardized_soh.shape:
        raise ValueError("SMHT requires two [B,100] SOH tensors")
    if not torch.isfinite(standardized_soh).all() or not torch.isfinite(encoded_prefix).all():
        raise ValueError("Nonfinite observed SOH prefix")
    if observed is not None and (observed.dtype != torch.bool or observed.shape != encoded_prefix.shape or not observed.all()):
        raise ValueError("All K100 SOH observations must be visible")


class FlatSOHMLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(100, hidden), nn.GELU(), nn.Dropout(.1), nn.Linear(hidden, 128))

    def forward(self, standardized_soh, encoded_prefix, observed=None):
        validate_prefix(standardized_soh, encoded_prefix, observed)
        return TrajectoryOutput(self.net(standardized_soh)+encoded_prefix[:, 99, None], None)


class SMHT(nn.Module):
    def __init__(self, parent):
        super().__init__()
        if parent.net[0].out_features != 128:
            raise ValueError("SMHT v0.1 requires the hidden128 parent")
        # deepcopy and deterministic solve consume no training RNG.
        self.net = copy.deepcopy(parent.net)
        t, groups = fixed_basis()
        self.register_buffer("transform", t.float())
        self.register_buffer("inverse_transform", torch.linalg.inv(t).float())
        self.register_buffer("resolution_groups", groups)
        with torch.no_grad():
            self.net[-1].weight.copy_(torch.linalg.solve(t, parent.net[-1].weight.detach().cpu().double()))
            self.net[-1].bias.copy_(torch.linalg.solve(t, parent.net[-1].bias.detach().cpu().double()))

    def forward(self, standardized_soh, encoded_prefix, observed=None):
        validate_prefix(standardized_soh, encoded_prefix, observed)
        theta = self.net(standardized_soh)
        q = theta @ self.transform.T + encoded_prefix[:, 99, None]
        return TrajectoryOutput(q, theta)


def support_prior(mask, domains, role, ids, expected_train_ids):
    """Fit only the domain-balanced coverage proxy of registered source-train.

    Caller must supply the expected registered ID set. No validation/inner mask
    is accepted; neither future masks nor domain IDs enter model.forward.
    """
    if role != "source_train" or sorted(ids) != sorted(expected_train_ids):
        raise ValueError("Support prior requires exact registered source_train IDs")
    if mask.dtype != torch.bool or mask.ndim != 2 or mask.shape != (len(ids), 4900) or len(set(ids)) != len(ids):
        raise ValueError("Invalid source_train mask/ID dimensions")
    t, groups = fixed_basis()
    basis, _ = basis_at(torch.arange(1, 4901, dtype=torch.float64))
    detail_squared = basis.float().double()[:, 8:].square()
    energy = basis[:, 8:].square().mean(0).float().double()
    coverage = mask.double() @ detail_squared / detail_squared.sum(0)
    per_domain = {d: coverage[[i for i, value in enumerate(domains) if value == d]].sum(0)
                  for d in sorted(set(domains))}
    support = torch.stack([v.clamp_max(20.) for v in per_domain.values()]).sum(0)
    u = ((support.max()+20.)/(support+20.)).clamp(1., 10.)
    normalizer = (energy*u).sum()/energy.sum()
    weights = u/normalizer
    return {"weights": weights.float(), "energy": energy.float(), "support": support.float(),
            "coverage": coverage.float(), "per_domain": {d: v.float() for d, v in per_domain.items()},
            "resolution_groups": groups[8:], "normalization_factor": float(normalizer),
            "mask_role": role, "domain_cap": 20, "coverage_proxy_not_effective_sample_size": True}
