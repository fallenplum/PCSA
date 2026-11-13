"""Source-only P2 operator diagnostics and P3 numerical primitives.

These helpers never load batteries, labels, checkpoints or network resources.
Callers supply tensors from the actual, masked model forward.  K describes the
linear SSM mixing term and excludes D skip, z gate, normalization and residual.
An undefined diagnostic remains NaN with a support flag, and a disconnected
gradient is a failure.  The module contains no optimizer or training loop.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.stats import rankdata


def _require_finite(name: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values on effective support")


def _head_state_view(
    tensor: torch.Tensor, batch: int, length: int, heads: int, name: str
) -> torch.Tensor:
    if tensor.ndim == 3 and tensor.shape[:2] == (batch, length):
        return tensor.unsqueeze(2).expand(-1, -1, heads, -1)
    if tensor.ndim == 4 and tensor.shape[:3] == (batch, length, heads):
        return tensor
    raise ValueError(f"{name} must have shape [B,L,N] or [B,L,H,N]")


def selection_kernel(
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build [batch,head,t,j] causal kernels from effective SSD tensors.

    delta has shape [B,L,H], A is the negative scalar for each head, and B/C
    use [B,L,N] or [B,L,H,N].  With groups>1 the caller must expand the actual
    group-to-head mapping explicitly.  A false mask slot makes no transition
    and no write/read contribution.  No detach is applied to a valid tensor.
    """
    if delta.ndim != 3 or not delta.is_floating_point():
        raise ValueError("delta must be a floating [B,L,H] tensor")
    batch, length, heads = delta.shape
    if length == 0 or A.shape != (heads,):
        raise ValueError("sequence must be nonempty and A must have shape [H]")
    if mask is None:
        mask = torch.ones((batch, length), dtype=torch.bool, device=delta.device)
    if mask.dtype != torch.bool or mask.shape != (batch, length):
        raise ValueError("mask must be bool [B,L]")
    tensors = (A, B, C, mask)
    if any(tensor.device != delta.device for tensor in tensors):
        raise ValueError("all tensors must use the same device")
    if any(tensor.dtype != delta.dtype for tensor in (A, B, C)):
        raise ValueError("A, B, C and delta must use the same floating dtype")

    B_heads = _head_state_view(B, batch, length, heads, "B")
    C_heads = _head_state_view(C, batch, length, heads, "C")
    if B_heads.shape != C_heads.shape:
        raise ValueError("B and C state widths must agree")

    # Clean invalid positions before arithmetic, so NaN * zero is never used.
    effective_delta = torch.where(mask[..., None], delta, torch.zeros_like(delta))
    state_mask = mask[..., None, None]
    effective_B = torch.where(state_mask, B_heads, torch.zeros_like(B_heads))
    effective_C = torch.where(state_mask, C_heads, torch.zeros_like(C_heads))
    for name, tensor in (("delta", effective_delta), ("A", A),
                         ("B", effective_B), ("C", effective_C)):
        _require_finite(name, tensor)
    if bool((effective_delta < 0).any()) or bool((A > 0).any()):
        raise ValueError("effective delta must be nonnegative and A nonpositive")

    cumulative = effective_delta.transpose(1, 2).cumsum(dim=-1)
    duration = cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)
    causal = torch.ones((length, length), dtype=torch.bool, device=delta.device).tril()
    # Upper-triangle durations are negative.  Clean before exp to avoid overflow.
    duration = torch.where(causal, duration, torch.zeros_like(duration))
    decay = torch.exp(A[None, :, None, None] * duration)
    inner = torch.einsum("bths,bjhs->bhtj", effective_C, effective_B)
    write_delta = effective_delta.transpose(1, 2).unsqueeze(-2)
    valid_pairs = causal[None, None] & mask[:, None, :, None] & mask[:, None, None, :]
    kernel = torch.where(valid_pairs, write_delta * inner * decay, torch.zeros_like(inner))
    _require_finite("selection kernel", kernel)
    return kernel


def selection_statistics(
    delta: torch.Tensor,
    A: torch.Tensor,
    kernel: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Summarize each sample/head, preserving empty-support diagnostics as NaN."""
    batch, length, heads = delta.shape
    if kernel.shape != (batch, heads, length, length):
        raise ValueError("kernel shape disagrees with delta")
    if mask.dtype != torch.bool or mask.shape != (batch, length):
        raise ValueError("mask must be bool [B,L]")
    causal = torch.ones((length, length), dtype=torch.bool, device=delta.device).tril()
    pairs = causal[None, None] & mask[:, None, :, None] & mask[:, None, None, :]
    pairs = pairs.expand(-1, heads, -1, -1)
    valid_delta = torch.where(mask[..., None], delta, torch.zeros_like(delta))
    effective_kernel = torch.where(pairs, kernel, torch.zeros_like(kernel))
    _require_finite("effective kernel", effective_kernel)
    _require_finite("effective delta", valid_delta)
    _require_finite("A", A)
    count = mask.sum(dim=-1, keepdim=True).expand(-1, heads)
    pair_count = pairs.sum(dim=(-2, -1))
    nan = torch.full((batch, heads), float("nan"), dtype=delta.dtype, device=delta.device)
    denominator = count.clamp_min(1)
    retention = torch.exp(A[None, None, :] * valid_delta)
    retention = torch.where(mask[..., None], retention, torch.zeros_like(retention))
    absolute_mass = effective_kernel.abs().sum(dim=(-2, -1))
    index = torch.arange(length, dtype=delta.dtype, device=delta.device)
    lag = index[:, None] - index[None, :]
    weighted_lag = (effective_kernel.abs() * lag).sum(dim=(-2, -1))
    return {
        "valid_records": count,
        "valid_causal_pairs": pair_count,
        "support_available": count > 0,
        "delta_mean": torch.where(count > 0, valid_delta.sum(dim=1) / denominator, nan),
        "retention_mean": torch.where(count > 0, retention.sum(dim=1) / denominator, nan),
        "kernel_frobenius": torch.where(
            pair_count > 0, torch.linalg.vector_norm(effective_kernel, dim=(-2, -1)), nan
        ),
        "positive_pair_fraction": torch.where(
            pair_count > 0, (effective_kernel > 0).sum(dim=(-2, -1)) / pair_count.clamp_min(1), nan
        ),
        "negative_pair_fraction": torch.where(
            pair_count > 0, (effective_kernel < 0).sum(dim=(-2, -1)) / pair_count.clamp_min(1), nan
        ),
        "absolute_weighted_lag": torch.where(
            absolute_mass > 0, weighted_lag / absolute_mass.clamp_min(torch.finfo(delta.dtype).tiny), nan
        ),
        "lag_defined": absolute_mass > 0,
    }


def kernel_change(
    original: torch.Tensor, changed: torch.Tensor, epsilon: float = 1e-12
) -> dict[str, torch.Tensor]:
    """Report absolute and registered epsilon-relative Frobenius changes."""
    if original.shape != changed.shape or original.ndim < 2 or epsilon <= 0:
        raise ValueError("kernel shapes must agree and epsilon must be positive")
    _require_finite("original kernel", original)
    _require_finite("changed kernel", changed)
    norm = torch.linalg.vector_norm(original, dim=(-2, -1))
    difference = torch.linalg.vector_norm(changed - original, dim=(-2, -1))
    return {
        "absolute_frobenius_change": difference,
        "reference_frobenius": norm,
        "epsilon_relative_change": difference / (norm + epsilon),
        "zero_reference": norm == 0,
    }


def gradient_cosine(vectors: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pairwise gradient/update cosines with explicit zero-norm support flags."""
    if vectors.ndim != 2 or not vectors.is_floating_point():
        raise ValueError("vectors must be floating [client_or_batch,parameter]")
    _require_finite("gradient vectors", vectors)
    # Double precision prevents small FP32 gradient norms from underflowing.
    values = vectors.to(torch.float64)
    norm = torch.linalg.vector_norm(values, dim=1)
    active = norm > 0
    normalized = values / torch.where(active, norm, torch.ones_like(norm))[:, None]
    cosine = (normalized @ normalized.T).clamp(-1.0, 1.0)
    pairs = active[:, None] & active[None, :]
    return {
        "l2_norm": norm,
        "cosine": torch.where(pairs, cosine, torch.full_like(cosine, float("nan"))),
        "pair_defined": pairs,
        "nonzero_elements": (values != 0).sum(dim=1),
    }


def conditional_source_association(
    proxy: Sequence[float],
    operator: Sequence[float],
    source: Sequence[str],
    conditions: np.ndarray | None = None,
    cell_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Descriptive partial-rank association after source/condition adjustment.

    Source indicators are always adjusted for.  Numeric conditions must come
    from legal observed prefixes and a locked feature dictionary.  The helper
    cannot establish their provenance.  It returns no inferential p-value and
    does not treat repeated cell rows as independent confirmation.
    """
    x = np.asarray(proxy, dtype=np.float64)
    y = np.asarray(operator, dtype=np.float64)
    domains = np.asarray(source, dtype=str)
    if x.ndim != 1 or y.shape != x.shape or domains.shape != x.shape:
        raise ValueError("proxy, operator and source must be aligned vectors")
    if conditions is None:
        nuisance = np.empty((len(x), 0), dtype=np.float64)
    else:
        nuisance = np.asarray(conditions, dtype=np.float64)
        if nuisance.ndim == 1:
            nuisance = nuisance[:, None]
        if nuisance.ndim != 2 or nuisance.shape[0] != len(x):
            raise ValueError("conditions must have one row per observation")
    ids = None if cell_ids is None else np.asarray(cell_ids, dtype=str)
    if ids is not None and ids.shape != x.shape:
        raise ValueError("cell_ids must align with observations")
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(nuisance).all(axis=1)
    x, y, kept_domains, nuisance = x[finite], y[finite], domains[finite], nuisance[finite]
    labels = sorted(set(domains.tolist()))
    result: dict[str, Any] = {
        "status": "UNDEFINED",
        "coefficient": None,
        "rows_total": int(len(finite)),
        "rows_finite": int(finite.sum()),
        "dropped_nonfinite": int((~finite).sum()),
        "source_support": {
            label: {"total": int((domains == label).sum()),
                    "finite": int((kept_domains == label).sum())}
            for label in labels
        },
        "p_value": None,
        "interpretation": "descriptive source-adjusted rank association",
    }
    if ids is not None:
        counts = Counter(ids[finite].tolist())
        result["unique_cells"] = len(counts)
        result["cells_with_repeated_rows"] = sum(count > 1 for count in counts.values())
        result["repeated_rows"] = len(x) - len(counts)
    if len(x) < 3:
        result["reason"] = "INSUFFICIENT_FINITE_SUPPORT"
        return result
    kept_labels = sorted(set(kept_domains.tolist()))
    source_columns = [(kept_domains == label).astype(float) for label in kept_labels[1:]]
    nuisance_ranks = [rankdata(nuisance[:, index]) for index in range(nuisance.shape[1])]
    design = np.column_stack([np.ones(len(x)), *source_columns, *nuisance_ranks])
    rank = int(np.linalg.matrix_rank(design))
    result["adjustment_columns"] = int(design.shape[1])
    result["adjustment_rank"] = rank
    result["residual_degrees_of_freedom"] = int(len(x) - rank)
    if rank != design.shape[1]:
        result["reason"] = "RANK_DEFICIENT_ADJUSTMENT"
        return result
    if len(x) - rank < 2:
        result["reason"] = "INSUFFICIENT_RESIDUAL_DEGREES_OF_FREEDOM"
        return result
    ranked = np.column_stack((rankdata(x), rankdata(y)))
    coefficients = np.linalg.lstsq(design, ranked, rcond=None)[0]
    residual = ranked - design @ coefficients
    norms = np.linalg.norm(residual, axis=0)
    # Numerical regression noise around a constant rank vector is undefined.
    tolerance = np.finfo(np.float64).eps * max(design.shape) * np.linalg.norm(ranked, axis=0)
    if np.any(norms <= tolerance):
        result["reason"] = "ZERO_RESIDUAL_VARIANCE"
        return result
    correlation = np.dot(residual[:, 0], residual[:, 1]) / np.prod(norms)
    result["status"] = "DEFINED"
    result["coefficient"] = float(np.clip(correlation, -1.0, 1.0))
    result["reason"] = None
    return result


class GradientDiagnosticError(RuntimeError):
    """Carries the full diagnostic ledger when a gradient acceptance fails."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        failures = [f"{row['name']}={row['status']}" for row in records if row["failed"]]
        super().__init__("gradient acceptance failed: " + ", ".join(failures))


def gradient_diagnostics(
    loss: torch.Tensor,
    named_tensors: Mapping[str, torch.Tensor],
    *,
    retain_graph: bool = False,
    strict: bool = True,
    require_nonzero: bool = False,
) -> list[dict[str, Any]]:
    """Check actual graph nodes without converting a None gradient to zero."""
    if loss.numel() != 1:
        raise ValueError("loss must be scalar")
    _require_finite("loss", loss)
    names = list(named_tensors)
    requested = [name for name in names if named_tensors[name].requires_grad]
    gradients: dict[str, torch.Tensor | None] = {}
    if loss.requires_grad and requested:
        values = torch.autograd.grad(
            loss, [named_tensors[name] for name in requested],
            allow_unused=True, retain_graph=retain_graph,
        )
        gradients = dict(zip(requested, values))
    records: list[dict[str, Any]] = []
    for name in names:
        tensor = named_tensors[name]
        record: dict[str, Any] = {
            "name": name, "elements": tensor.numel(), "requires_grad": tensor.requires_grad,
            "l2_norm": None, "nonzero_elements": None, "failed": False,
        }
        gradient = gradients.get(name)
        if not tensor.requires_grad:
            record.update(status="REQUIRES_GRAD_FALSE_FAIL", failed=True)
        elif not loss.requires_grad or gradient is None:
            record.update(status="DISCONNECTED_NONE_FAIL", failed=True)
        elif not bool(torch.isfinite(gradient).all()):
            record.update(status="NONFINITE_GRADIENT_FAIL", failed=True)
        else:
            nonzero = int(torch.count_nonzero(gradient).item())
            record.update(
                status="ACTIVE_NONZERO" if nonzero else "CONNECTED_ZERO",
                l2_norm=float(torch.linalg.vector_norm(gradient.detach().double()).item()),
                nonzero_elements=nonzero, failed=require_nonzero and nonzero == 0,
            )
        records.append(record)
    if strict and any(record["failed"] for record in records):
        raise GradientDiagnosticError(records)
    return records


def diffusion_increment(
    rate: torch.Tensor,
    initial: torch.Tensor,
    tau: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Stable d(tau)-d(0) for d'=rate/(d+epsilon), with constant rate.

    Inputs must be broadcast-compatible and nonnegative.  Algebraic rescaling
    avoids forming (initial+epsilon)**2 and avoids sqrt(0) gradient singularity.
    The detached numerical normalizer cancels algebraically for every positive
    value, so model-variable derivatives remain those of the exact expression.
    Overflow is reported without clipping.  The caller transforms the rate.
    """
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not all(value.is_floating_point() for value in (rate, initial, tau)):
        raise ValueError("rate, initial and tau must be floating tensors")
    for name, value in (("rate", rate), ("initial", initial), ("tau", tau)):
        _require_finite(name, value)
        if bool((value < 0).any()):
            raise ValueError(f"{name} must be nonnegative")
    rate, initial, tau = torch.broadcast_tensors(rate, initial, tau)
    scale = initial + epsilon
    twice_growth = 2.0 * (rate * tau)
    _require_finite("initial plus epsilon", scale)
    _require_finite("twice integrated rate", twice_growth)
    numerical_scale = torch.maximum(scale, twice_growth.sqrt()).detach()
    root = numerical_scale * torch.sqrt(
        (scale / numerical_scale).square() + (twice_growth / numerical_scale) / numerical_scale
    )
    # This form also avoids overflow in root + scale for a very large d(0).
    increment = (twice_growth / root) / (1.0 + scale / root)
    _require_finite("diffusion increment", increment)
    return increment


def active_parameter_counts(module: torch.nn.Module) -> dict[str, int]:
    """Count current gradient evidence separately from structural parameters."""
    parameters = list(module.parameters())
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    return {
        "total_parameters": sum(parameter.numel() for parameter in parameters),
        "trainable_parameters": sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
        "parameters_with_gradient": sum(parameter.numel() for parameter in parameters if parameter.grad is not None),
        "nonzero_gradient_elements": sum(int(torch.count_nonzero(gradient).item()) for gradient in gradients),
        "nonfinite_gradient_elements": sum(int((~torch.isfinite(gradient)).sum().item()) for gradient in gradients),
    }
