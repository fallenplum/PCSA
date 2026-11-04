"""Training-only anchor/change coordinates; predictions remain encoded SOH.

This returns the unweighted auxiliary objective. The caller applies 0.25 once,
after the unchanged K100 main objective and independent short-prefix forward.
No label is provided to the model and no prediction branch is detached.
"""
from __future__ import annotations

import operator

import torch
from torch import Tensor


def anchor_change_auxiliary(
    queries: Tensor, anchor: Tensor, target_queries: Tensor, target_anchor: Tensor,
    query_mask: Tensor, anchor_mask: Tensor,
    query_denominator: int, anchor_denominator: int,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return the registered unweighted loss with effective-batch denominators.

    Paired query/anchor support uses squared change error plus point-weighted
    anchor error. Queries without a legal anchor retain the original absolute
    future error. The original anchor MSE is retained on all legal anchors.
    """
    if queries.ndim != 2 or queries.shape != target_queries.shape or query_mask.shape != queries.shape:
        raise ValueError('Matching [B,Q] query tensors are required.')
    if anchor.shape != queries.shape[:1] or anchor.shape != target_anchor.shape or anchor_mask.shape != anchor.shape:
        raise ValueError('Matching [B] anchor tensors are required.')
    if query_mask.dtype != torch.bool or anchor_mask.dtype != torch.bool:
        raise TypeError('Support masks must be boolean.')
    if isinstance(query_denominator, bool) or isinstance(anchor_denominator, bool):
        raise TypeError('Denominators must be nonnegative integers.')
    nq, na = operator.index(query_denominator), operator.index(anchor_denominator)
    if nq < int(query_mask.sum()) or na < int(anchor_mask.sum()):
        raise ValueError('Effective-batch denominators cannot be below microbatch support.')
    dtype = torch.float64 if queries.dtype == torch.float64 else torch.float32
    p, a = queries.to(dtype), anchor.to(dtype)
    y, ak = target_queries.to(dtype), target_anchor.to(dtype)
    for value, mask in ((p, query_mask), (y, query_mask), (a, anchor_mask), (ak, anchor_mask)):
        if not bool(torch.isfinite(value[mask]).all()):
            raise ValueError('Nonfinite value on legal support.')
    pair = query_mask & anchor_mask[:, None]
    unknown_anchor = query_mask & ~anchor_mask[:, None]
    # Missing NaNs must be masked before either subtraction or squaring.
    p_pair = torch.where(pair, p, 0.)
    y_pair = torch.where(pair, y, 0.)
    a_pair = torch.where(pair, a[:, None], 0.)
    ak_pair = torch.where(pair, ak[:, None], 0.)
    e_delta = (p_pair-a_pair)-(y_pair-ak_pair)
    e_anchor_pair = a_pair-ak_pair
    e_fallback = torch.where(unknown_anchor, p, 0.)-torch.where(unknown_anchor, y, 0.)
    e_anchor = torch.where(anchor_mask, a, 0.)-torch.where(anchor_mask, ak, 0.)
    residual = e_delta.square().sum()/max(nq, 1)
    point_anchor = e_anchor_pair.square().sum()/max(nq, 1)
    fallback = e_fallback.square().sum()/max(nq, 1)
    original_anchor = e_anchor.square().sum()/max(na, 1)
    loss = residual+point_anchor+fallback+original_anchor
    return loss, dict(residual=residual, point_anchor=point_anchor,
                     fallback=fallback, original_anchor=original_anchor)
