"""Registered auxiliary objectives on the unchanged encoded O-MULTI outputs.

Inactive targets, masks, denominators and output keys are never inspected. The
training caller supplies a separate model forward and complete effective-batch
denominators. This module neither loads labels nor performs a model forward.
"""
from __future__ import annotations

import operator

import torch


AUXILIARY_WEIGHT = .25
NEW_ARMS = ('O-AUX-FUTURE', 'O-AUX-ANCHOR', 'O-REPEAT100')
_SELECTED = {
    'O-AUX-FUTURE': (True, False),
    'O-AUX-ANCHOR': (False, True),
    'O-REPEAT100': (True, True),
    # Reference-only support permits an exact regression against the reused
    # O-MULTI objective; it does not authorize another O-BOTH training fit.
    'O-BOTH': (True, True),
}


def _masked_component(prediction, target, mask, denominator):
    if not all(isinstance(value, torch.Tensor) for value in (prediction, target, mask)):
        raise TypeError('SELECTED_COMPONENT_REQUIRES_TENSOR_OUTPUT_TARGET_AND_MASK')
    if prediction.shape != target.shape or mask.shape != prediction.shape:
        raise ValueError('SELECTED_COMPONENT_SHAPES_MUST_MATCH')
    if mask.dtype != torch.bool:
        raise TypeError('SELECTED_COMPONENT_REQUIRES_BOOLEAN_MASK')
    if isinstance(denominator, bool):
        raise TypeError('FULL_EFFECTIVE_BATCH_INTEGER_DENOMINATOR_REQUIRED')
    try:
        count = operator.index(denominator)
    except TypeError as error:
        raise TypeError('FULL_EFFECTIVE_BATCH_INTEGER_DENOMINATOR_REQUIRED') from error
    if count < 0:
        raise ValueError('NONNEGATIVE_EFFECTIVE_BATCH_DENOMINATOR_REQUIRED')
    # Match the existing fair.batch_losses arithmetic, including FP32 loss
    # conversion. Mask before subtraction/squaring: missing NaNs must not leak
    # into either the scalar or its gradient. Active NaNs remain nonfinite and
    # are handled by the common finite-loss guard in the training caller.
    truth = torch.where(mask, target.float(), 0.)
    pred = torch.where(mask, prediction.float(), 0.)
    total = (pred-truth).square().sum()
    return total/max(count, 1), total


def auxiliary_loss(arm, output, *, future_targets=None, future_mask=None,
                   anchor_targets=None, anchor_mask=None,
                   query_denominator=None, anchor_denominator=None):
    """Return ``(.25 * selected_objectives, component_tensors)``.

    F-only never accesses ``anchor_*`` or ``output['anchor']``. A-only never
    accesses future arguments or ``output['queries']``. Unselected component
    entries are ``None``. The caller must pass full effective-batch support
    denominators even when this function handles only one microbatch.

    O-REPEAT100 uses the same two terms as O-BOTH, but this function cannot prove
    that its output came from a second stochastic K100 forward; the caller and
    integration acceptance must enforce that distinct-forward requirement.
    """
    if arm not in _SELECTED:
        raise ValueError('REGISTERED_AUXILIARY_LOSS_ARM_REQUIRED')
    use_future, use_anchor = _SELECTED[arm]
    future = future_sum = anchor = anchor_sum = None
    if use_future:
        future, future_sum = _masked_component(output['queries'], future_targets,
                                               future_mask, query_denominator)
    if use_anchor:
        anchor, anchor_sum = _masked_component(output['anchor'], anchor_targets,
                                               anchor_mask, anchor_denominator)
    selected = future if not use_anchor else anchor if not use_future else future+anchor
    return AUXILIARY_WEIGHT*selected, dict(
        future=future, anchor=anchor, future_sum=future_sum, anchor_sum=anchor_sum,
        weight=AUXILIARY_WEIGHT, future_selected=use_future, anchor_selected=use_anchor)
