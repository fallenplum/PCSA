"""N46 v0.1: chronological prefix-response function adaptation.

Original reference implementation, not copied official FE/NCF/UniCA code.
It plugs into the user's existing N1 C0 core; no dataset/optimizer/test runner
is included. Only synthetic contract tests accompany this file.

Forward consumes observed prefix data only. Future targets belong exclusively
to a training/evaluation function outside forward.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import math
from typing import Literal

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class N46Config:
    context: int = 100
    horizon: int = 5000
    query_count: int = 128
    support_cutoffs: tuple[int, ...] = (50, 75)
    support_offsets: tuple[int, ...] = (1, 5, 10, 15, 20, 25)
    rank: int = 4
    ridge: float = 0.1
    covariance_beta: float = 1.0
    auxiliary_weight: float = 0.1

    def validate(self) -> None:
        if (self.context, self.horizon, self.query_count, self.rank) != (100, 5000, 128, 4):
            raise ValueError('v0.1 fixes K=100, horizon=5000, Q=128, rank=4')
        if self.ridge <= 0 or self.covariance_beta < 0:
            raise ValueError('ridge must be positive; covariance_beta nonnegative')
        if self.support_cutoffs != (50, 75) or self.support_offsets != (1, 5, 10, 15, 20, 25):
            raise ValueError('Changing support locations is a new scientific version')


@contextmanager
def deterministic_support_mode(module: nn.Module):
    """Disable support dropout without freezing parameters or gradients.

    Record every submodule flag so nested custom training states are restored.
    This is not torch.no_grad(): the prefix auxiliary loss still trains theta.
    """
    flags = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, flag in flags:
            child.training = flag


def query_grid(cutoff: int, cfg: N46Config, device: torch.device) -> Tensor:
    """Zero-based index k is physical cycle k+1, the first future point."""
    return torch.linspace(float(cutoff), float(cfg.horizon - 1), cfg.query_count,
                          device=device, dtype=torch.float32)


def interpolate_at(values: Tensor, grid: Tensor, positions: Tensor) -> Tensor:
    """Linear interpolation; values [B,Q] or [B,Q,R], positions [T].

    Extrapolation is disallowed here: all calls use the legal grid interval.
    The main output covers indices 100..4999, never EOL-scaled coordinates.
    """
    if values.ndim not in (2, 3) or grid.ndim != 1 or positions.ndim != 1:
        raise ValueError('Expected [B,Q,(R)], [Q], [T]')
    if values.shape[1] != grid.numel():
        raise ValueError('Query length mismatch')
    if not bool(torch.all(grid[1:] > grid[:-1])):
        raise ValueError('Grid must be strictly increasing')
    if positions.numel() and (bool((positions < grid[0]).any()) or bool((positions > grid[-1]).any())):
        raise ValueError('Requested position outside prediction grid')
    right = torch.searchsorted(grid, positions).clamp(1, grid.numel() - 1)
    left = right - 1
    alpha = (positions - grid[left]) / (grid[right] - grid[left])
    alpha = alpha.view(1, -1, *([1] if values.ndim == 3 else []))
    return values[:, left] + alpha * (values[:, right] - values[:, left])


def support_incidence(cfg: N46Config, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """Each row is q_(k+h)-q_k; includes cross-block reuse of cycle 75."""
    cfg.validate()
    rows = []
    for k in cfg.support_cutoffs:
        for h in cfg.support_offsets:
            row = torch.zeros(cfg.context, dtype=dtype)
            row[k + h - 1] = 1.0
            row[k - 1] = -1.0
            rows.append(row)
    return torch.stack(rows)


def working_covariance(cfg: N46Config, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """A working preconditioner, NOT an estimated/calibrated noise model.

    Under iid measurement errors eps, Cov(C eps)=sigma^2 C C^T.
    Actual forecast innovations also include model and input-dependent errors.
    """
    c = support_incidence(cfg, dtype=dtype)
    identity = torch.eye(c.shape[0], dtype=dtype)
    return (identity + cfg.covariance_beta * (c @ c.T)) / (1 + 2 * cfg.covariance_beta)


def infer_coefficients(
    basis: Tensor, response: Tensor, mask: Tensor, covariance: Tensor,
    ridge: float, mode: Literal['gls', 'isotropic'] = 'gls',
) -> tuple[Tensor, dict[str, Tensor]]:
    """Differentiable masked ridge-GLS; batch independent; no explicit inverse.

    Inputs [B,S,R], [B,S], [B,S], [S,S]. Work in float32 or float64,
    never autocast half precision. Invalid rows may contain NaN and are removed
    BEFORE arithmetic. The covariance is restricted to the valid principal
    submatrix, NOT inverted first and then masked.
    """
    if basis.ndim != 3 or response.shape != basis.shape[:2] or mask.shape != response.shape:
        raise ValueError('Bad support shapes')
    if ridge <= 0 or mode not in ('gls', 'isotropic'):
        raise ValueError('Invalid ridge/mode')
    b, s, r = basis.shape
    if covariance.shape != (s, s):
        raise ValueError('Bad covariance shape')
    dtype = torch.float64 if basis.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=basis.device.type, enabled=False):
        valid = mask.bool()
        a = torch.where(valid[..., None], basis.to(dtype), torch.zeros_like(basis, dtype=dtype))
        y = torch.where(valid, response.to(dtype), torch.zeros_like(response, dtype=dtype))
        if not bool(torch.isfinite(a).all() and torch.isfinite(y).all()):
            raise ValueError('Nonfinite VALID support data')
        rho = covariance.to(device=basis.device, dtype=dtype)
        if not bool(torch.isfinite(rho).all()):
            raise ValueError('Nonfinite covariance')
        v = valid.to(dtype)
        rho_valid = rho[None] * v[:, :, None] * v[:, None, :]
        rho_valid = rho_valid + torch.diag_embed(1.0 - v)
        chol_r = torch.linalg.cholesky(rho_valid)
        n = v.sum(1).clamp_min(1.0)
        aw = torch.linalg.solve_triangular(chol_r, a, upper=False) / n.sqrt()[:, None, None]
        yw = torch.linalg.solve_triangular(chol_r, y[..., None], upper=False) / n.sqrt()[:, None, None]
        gram = aw.transpose(1, 2) @ aw
        rhs = aw.transpose(1, 2) @ yw
        eye = torch.eye(r, device=basis.device, dtype=dtype).expand(b, -1, -1)
        chol_g = torch.linalg.cholesky(gram + ridge * eye)
        if mode == 'gls':
            coeff = torch.cholesky_solve(rhs, chol_g).squeeze(-1)
        else:
            # Capacity-matched isotropic inner-product control; not the exact
            # unnormalized IP variant of the original FE paper.
            scale = torch.diagonal(gram, dim1=-2, dim2=-1).mean(-1) + ridge
            coeff = rhs.squeeze(-1) / scale[:, None]
        effective_df = torch.diagonal(torch.cholesky_solve(gram, chol_g), dim1=-2, dim2=-1).sum(-1)
        info = {'gram': gram, 'effective_df': effective_df,
                'valid_support_count': valid.sum(-1), 'whitened_basis': aw}
        return coeff, info


class ConditionalBasis(nn.Module):
    """One shared contextual function, evaluated on each prefix's query grid.

    130->32, 3->16, 48->64->4. Output norm <=1 by construction.
    It is NONZERO initialized; zeroing both support/query bases kills learning.
    """
    def __init__(self, cfg: N46Config) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.context_proj = nn.Linear(130, 32)
        self.time_proj = nn.Linear(3, 16)
        self.hidden = nn.Linear(48, 64)
        self.output = nn.Linear(64, cfg.rank)
        for module in (self.context_proj, self.time_proj, self.hidden, self.output):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, pooled: Tensor, anchor: Tensor, cutoff: int, grid: Tensor) -> Tensor:
        b = pooled.shape[0]
        if pooled.shape != (b, 128) or anchor.shape != (b,):
            raise ValueError('Bad contextual input shape')
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            # All backbone features are stop-gradient; phi is learned.
            u = torch.cat((pooled.detach().float(), anchor.detach().float()[:, None],
                           pooled.new_full((b, 1), cutoff / 100.0).float()), -1)
            h = grid.float() - (cutoff - 1)
            t = torch.stack((h / 5000.0, torch.log1p(h) / math.log(5001.0),
                             h / (h + 100.0)), -1)
            z = torch.tanh(self.context_proj(u))[:, None].expand(-1, grid.numel(), -1)
            v = torch.tanh(self.time_proj(t))[None].expand(b, -1, -1)
            return torch.tanh(self.output(torch.tanh(self.hidden(torch.cat((z, v), -1))))) / math.sqrt(self.cfg.rank)


class ResponseFunctionHead(nn.Module):
    def __init__(self, cfg: N46Config, mode: Literal['gls', 'isotropic'] = 'gls') -> None:
        super().__init__()
        self.cfg = cfg
        self.basis = ConditionalBasis(cfg)
        self.gamma_raw = nn.Parameter(torch.zeros(()))
        self.register_buffer('rho', working_covariance(cfg), persistent=True)
        self.mode = mode

    def forward(self, support_basis: Tensor, response: Tensor, mask: Tensor,
                query_basis: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # N46 engineering amendment E01: external base AMP also autocasts
        # einsum, despite float32 operands. The full adapter head is FP32 as
        # specified; equations, parameterization and optimizer stay unchanged.
        with torch.autocast(device_type=query_basis.device.type, enabled=False):
            c, info = infer_coefficients(support_basis, response.detach(), mask, self.rho,
                                         self.cfg.ridge, self.mode)
            correction = torch.tanh(self.gamma_raw) * torch.einsum('bqr,br->bq', query_basis.float(), c)
        info = {**info, 'coefficients': c, 'gamma': torch.tanh(self.gamma_raw),
                'query_correction': correction}
        return correction, info


@dataclass
class PrefixSummary:
    pooled: Tensor
    mean_queries: Tensor
    anchor: Tensor
    grid: Tensor
    anchor_valid: Tensor


@dataclass
class N46Output:
    mean_queries: Tensor
    adapted_queries: Tensor
    query_positions: Tensor
    support_mean: Tensor
    support_labels: Tensor
    support_mask: Tensor
    response: Tensor
    diagnostics: dict[str, Tensor]

    def future_encoded(self) -> Tensor:
        positions = torch.arange(100, 5000, device=self.adapted_queries.device, dtype=torch.float32)
        return interpolate_at(self.adapted_queries, self.query_positions, positions)


class N46Adapter(nn.Module):
    """Wrap an existing N1HistoryQueryModel('N1-C0_DIRECT').

    Instantiate the exact private repo core outside this module. Its old unused
    modules must remain for provenance/initial-state parity. The head receives
    stop-gradient features. Base losses are handled outside this class.
    """
    def __init__(self, base: nn.Module, cfg: N46Config | None = None,
                 mode: Literal['gls', 'isotropic'] = 'gls', head_seed: int = 462024,
                 shuffle_response: bool = False) -> None:
        super().__init__()
        self.cfg = cfg or N46Config()
        self.cfg.validate()
        if hasattr(base, 'use_query') and bool(base.use_query):
            raise ValueError('Only the original DIRECT core is supported')
        self.base = base
        self.shuffle_response = bool(shuffle_response)
        # Fork + restore CPU and all initialized CUDA RNG states. New branch
        # construction must not alter the backbone's dropout trajectory.
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(head_seed)
            self.head = ResponseFunctionHead(self.cfg, mode=mode)

    def prefix_summary(self, curves: Tensor, physical: Tensor, cycle_mask: Tensor,
                       encoded_soh_prefix: Tensor, soh_observed_mask: Tensor,
                       cutoff: int) -> PrefixSummary:
        mask = cycle_mask[:, :cutoff].bool()
        if not bool(mask.any(-1).all()):
            raise ValueError('Core requires at least one observed cycle per prefix')
        x = torch.where(mask[:, :, None, None], curves[:, :cutoff], 0.0)
        p = torch.where(mask[:, :, None], physical[:, :cutoff], 0.0)
        if not bool(torch.isfinite(x).all() and torch.isfinite(p).all()):
            raise ValueError('Nonfinite valid backbone input')
        out = self.base(x, p, mask)  # A genuinely separate truncated encoding.
        weights = mask.to(out.history.dtype)[..., None]
        pooled = (out.history * weights).sum(1) / weights.sum(1).clamp_min(1)
        anchor_valid = mask[:, -1] & soh_observed_mask[:, cutoff - 1]
        anchor = torch.where(anchor_valid, encoded_soh_prefix[:, cutoff - 1], 0.0).float()
        mean_queries = out.trajectory_queries.float() + anchor[:, None]
        return PrefixSummary(pooled, mean_queries, anchor,
                             query_grid(cutoff, self.cfg, curves.device), anchor_valid)

    def forward(self, curves: Tensor, physical: Tensor, cycle_mask: Tensor,
                encoded_soh_prefix: Tensor, soh_observed_mask: Tensor | None = None) -> N46Output:
        b = curves.shape[0]
        if curves.shape != (b, 100, 4, 300) or physical.shape != (b, 100, 3):
            raise ValueError('Expected curves[B,100,4,300], physical[B,100,3]')
        if cycle_mask.shape != (b, 100) or encoded_soh_prefix.shape != (b, 100):
            raise ValueError('Expected 100-cycle masks/SOH prefix')
        observed = torch.isfinite(encoded_soh_prefix)
        if soh_observed_mask is not None:
            if soh_observed_mask.shape != (b, 100):
                raise ValueError('Invalid SOH observation mask')
            observed = observed & soh_observed_mask.bool()
        if not bool((observed[:, 99] & cycle_mask[:, 99].bool()).all()):
            raise ValueError('K100 prediction requires the observed cycle-100 anchor')
        if not bool((physical[:, :, 1:][cycle_mask.bool()] == 0).all()):
            raise ValueError('v0.1 input budget fixes physical CE/EE slots to zero')
        # Fixed backbone call order, shared by every mechanism arm.
        prefixes = {100: self.prefix_summary(curves, physical, cycle_mask, encoded_soh_prefix, observed, 100)}
        for k in self.cfg.support_cutoffs:
            # Identification targets are deterministic predictions, not a
            # sample of support-dropout noise. Autograd remains enabled.
            with deterministic_support_mode(self.base), torch.autocast(device_type=curves.device.type, enabled=False):
                prefixes[k] = self.prefix_summary(curves.float(), physical.float(), cycle_mask,
                                                  encoded_soh_prefix, observed, k)
        a_parts, mu_parts, y_parts, m_parts = [], [], [], []
        for k in self.cfg.support_cutoffs:
            part = prefixes[k]
            positions = torch.tensor([k + h - 1 for h in self.cfg.support_offsets], device=curves.device)
            basis_grid = self.head.basis(part.pooled, part.anchor, k, part.grid)
            # The support and future functions use the SAME piecewise-linear
            # grid convention. Do not silently use a denser support decoder.
            a_parts.append(interpolate_at(basis_grid, part.grid, positions.float()))
            mu_parts.append(interpolate_at(part.mean_queries, part.grid, positions.float()))
            valid = (observed[:, positions] & cycle_mask[:, positions].bool() & part.anchor_valid[:, None])
            y_parts.append(torch.where(valid, encoded_soh_prefix[:, positions], 0.0).float())
            m_parts.append(valid)
        support_basis = torch.cat(a_parts, 1)
        support_mean = torch.cat(mu_parts, 1)
        labels = torch.cat(y_parts, 1)
        valid = torch.cat(m_parts, 1)
        response = torch.where(valid, labels - support_mean.detach(), 0.0)
        main = prefixes[100]
        qbasis = self.head.basis(main.pooled, main.anchor, 100, main.grid)
        response_used = response.clone()
        if self.shuffle_response:
            # A preregistered within-battery correspondence control. Valid
            # responses rotate within each cutoff block, masks stay fixed.
            width = len(self.cfg.support_offsets)
            for bi in range(b):
                for block in range(len(self.cfg.support_cutoffs)):
                    start = block * width
                    idx = torch.nonzero(valid[bi, start:start + width], as_tuple=False).flatten() + start
                    if idx.numel() >= 2:
                        response_used[bi, idx] = response[bi, idx.roll(1)]
        correction, diagnostics = self.head(support_basis, response_used, valid, qbasis)
        diagnostics = {**diagnostics, 'pooled_100': main.pooled.detach(),
                       'anchor_100': main.anchor.detach(), 'response_used': response_used.detach()}
        # Final forecasting loss cannot alter the shared predictor.
        adapted = main.mean_queries.detach() + correction
        return N46Output(main.mean_queries, adapted, main.grid, support_mean, labels,
                         valid, response, diagnostics)


def safe_masked_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError('Loss shape mismatch')
    valid = mask.bool()
    if not bool(torch.isfinite(target[valid]).all() and torch.isfinite(prediction[valid]).all()):
        raise ValueError('Nonfinite valid training labels/predictions')
    # Zero invalid entries BEFORE subtraction; NaN * 0 is not safe.
    difference = torch.where(valid, prediction, 0.0) - torch.where(valid, target, 0.0)
    return difference.float().square().sum() / valid.sum().clamp_min(1)


def training_losses(output: N46Output, target_queries: Tensor, query_mask: Tensor,
                    auxiliary_weight: float = 0.1) -> dict[str, Tensor]:
    """Inputs are already selected by the repo's ORIGINAL query target helper.

    Call backward/clip/step separately for base and head parameter groups.
    Head is float32; its loss must not control the base AMP GradScaler.
    """
    main = safe_masked_mse(output.mean_queries, target_queries, query_mask)
    aux = safe_masked_mse(output.support_mean, output.support_labels, output.support_mask)
    head = safe_masked_mse(output.adapted_queries, target_queries, query_mask)
    return {'base': main + auxiliary_weight * aux, 'head': head,
            'base_main': main.detach(), 'prefix_aux': aux.detach()}
