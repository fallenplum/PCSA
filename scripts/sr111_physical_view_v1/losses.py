"""Original encoded BOTH objective and registered observable Huber loss."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from scripts.mamba_flow_fair_confirmation.train import batch_losses


AUXILIARY_WEIGHT = 0.25
DIAGNOSTIC_WEIGHT = 0.05
DIAGNOSTIC_ANCHOR_INDICES = tuple(range(19, 90))


def hierarchical_per_cell(values, mask):
    """Average valid bins, phases, lags and anchors in that exact order.

    Input geometry is [battery,71 anchors,2 lags,2 phases,50 voltage bins].
    Each level excludes unsupported children and preserves supported zeros.
    """
    if (values.ndim != 5 or values.shape[1:] != (71, 2, 2, 50)
            or mask.shape != values.shape or mask.dtype != torch.bool):
        raise ValueError("DIAGNOSTIC_CELL_ANCHOR_LAG_PHASE_BIN_REQUIRED")
    safe = torch.where(mask, values, 0.)
    if not bool(torch.isfinite(safe).all()):
        raise ValueError("FINITE_SUPPORTED_DIAGNOSTIC_VALUES_REQUIRED")
    valid = mask
    mean = safe
    # Bin, phase, lag and anchor dimensions each become the last dimension.
    for _ in range(4):
        counts = valid.sum(-1)
        mean = torch.where(valid, mean, 0.).sum(-1) / counts.clamp_min(1)
        valid = counts > 0
    return mean, valid


def diagnostic_huber(output, target, mask, effective_batch_cell_denominator):
    """Microbatch contribution to the full-effective-batch diagnostic loss."""
    if output.ndim != 3 or output.shape[1:] != (100, 200):
        raise ValueError("DIAGNOSTIC_OUTPUT_B_100_200_REQUIRED")
    if target.shape != (len(output), 71, 2, 2, 50) or mask.shape != target.shape:
        raise ValueError("DIAGNOSTIC_TARGET_B_71_2_2_50_REQUIRED")
    predictions = output[:, 19:90].reshape_as(target)
    predictions = torch.where(mask, predictions.float(), 0.)
    targets = torch.where(mask, target.float(), 0.)
    element_loss = F.huber_loss(predictions, targets, reduction="none", delta=1.)
    cells, supported = hierarchical_per_cell(element_loss, mask)
    denominator = int(effective_batch_cell_denominator)
    if denominator < int(supported.sum()):
        raise ValueError("DIAGNOSTIC_DENOMINATOR_MUST_COVER_EFFECTIVE_BATCH")
    return cells.sum() / max(denominator, 1)


def microbatch_objective(model, inputs, future_target, future_mask,
                         anchor_target, anchor_mask, query_denominator,
                         anchor_denominator, auxiliary_cutoff,
                         auxiliary_anchor_target, auxiliary_anchor_mask,
                         auxiliary_anchor_denominator, diagnostic_target,
                         diagnostic_mask, diagnostic_cell_denominator):
    """Preserve main-then-auxiliary forward order and original denominators."""
    if auxiliary_cutoff not in (40, 60, 80):
        raise ValueError("REGISTERED_AUXILIARY_CUTOFF_REQUIRED")
    main = model(**inputs)
    main_total, main_query_sum, main_anchor_sum = batch_losses(
        main, future_target, future_mask, anchor_target, anchor_mask,
        query_denominator, anchor_denominator)
    auxiliary = model(**inputs, cutoff=auxiliary_cutoff)
    aux_total, aux_query_sum, aux_anchor_sum = batch_losses(
        auxiliary, future_target, future_mask, auxiliary_anchor_target,
        auxiliary_anchor_mask, query_denominator, auxiliary_anchor_denominator)
    diagnostic = main_total.new_zeros(())
    if model.has_diagnostic_head:
        diagnostic = diagnostic_huber(
            main["diagnostic"], diagnostic_target, diagnostic_mask,
            diagnostic_cell_denominator)
    loss = (main_total + AUXILIARY_WEIGHT * aux_total
            + DIAGNOSTIC_WEIGHT * diagnostic)
    components = dict(
        main_future=main_query_sum / max(int(query_denominator), 1),
        main_anchor=main_anchor_sum / max(int(anchor_denominator), 1),
        auxiliary_future=AUXILIARY_WEIGHT * aux_query_sum / max(int(query_denominator), 1),
        auxiliary_anchor=AUXILIARY_WEIGHT * aux_anchor_sum / max(
            int(auxiliary_anchor_denominator), 1),
        diagnostic_unweighted=diagnostic,
        diagnostic_weighted=DIAGNOSTIC_WEIGHT * diagnostic,
        total=loss)
    return loss, components


def reduction_acceptance():
    """Check registered hierarchy and microbatch gradients without training."""
    import numpy as np

    rng = np.random.default_rng(20261118)
    target = rng.normal(size=(17, 71, 2, 2, 50)).astype(np.float32)
    mask = rng.random(target.shape) < .11
    mask[0] = False
    mask[1] = False
    mask[1, 0, 0, 0, :3] = True
    mask[2, :, :, 1] = False
    target[1, 0, 0, 0, 0] = 0.
    target[~mask] = np.nan
    prediction = torch.tensor(
        rng.normal(size=(17, 100, 200)).astype(np.float32), requires_grad=True)
    truth = torch.as_tensor(target)
    support = torch.as_tensor(mask)
    denominator = int(mask.reshape(17, -1).any(-1).sum())
    complete = diagnostic_huber(prediction, truth, support, denominator)
    pieces = [diagnostic_huber(prediction[first:first + 8], truth[first:first + 8],
                               support[first:first + 8], denominator)
              for first in range(0, 17, 8)]
    accumulated = sum(pieces)
    whole_gradient = torch.autograd.grad(complete, prediction, retain_graph=True)[0]
    accumulated_gradient = torch.autograd.grad(accumulated, prediction)[0]

    errors = (prediction.detach().numpy()[:, 19:90].reshape(target.shape)
              - np.where(mask, target, 0.)).astype(np.float64)
    absolute = np.abs(errors)
    huber = np.where(absolute <= 1., .5 * errors ** 2, absolute - .5)
    cell_means = []
    for cell in range(17):
        anchor_means = []
        for anchor in range(71):
            lag_means = []
            for lag in range(2):
                phase_means = []
                for phase in range(2):
                    valid_bins = mask[cell, anchor, lag, phase]
                    if valid_bins.any():
                        phase_means.append(float(
                            huber[cell, anchor, lag, phase, valid_bins].mean()))
                if phase_means:
                    lag_means.append(float(np.mean(phase_means)))
            if lag_means:
                anchor_means.append(float(np.mean(lag_means)))
        if anchor_means:
            cell_means.append(float(np.mean(anchor_means)))
    independent = float(np.mean(cell_means))
    empty = diagnostic_huber(
        torch.full((2, 100, 200), float("nan"), requires_grad=True),
        torch.full((2, 71, 2, 2, 50), float("nan")),
        torch.zeros((2, 71, 2, 2, 50), dtype=torch.bool), 0)
    gradient_difference = float((whole_gradient - accumulated_gradient).abs().max())
    scalar_difference = abs(float(complete) - float(accumulated))
    independent_difference = abs(float(complete) - independent)
    outside = torch.cat((whole_gradient[:, :19], whole_gradient[:, 90:]), 1)
    checks = dict(
        microbatch_value=scalar_difference <= 1e-6,
        microbatch_gradient=gradient_difference <= 1e-7,
        independent_hierarchical_reference=independent_difference <= 1e-6,
        all_missing_finite_zero=bool(torch.isfinite(empty)) and float(empty) == 0.,
        no_gradient_outside_registered_anchors=bool((outside == 0).all()))
    return dict(
        status="PASS" if all(checks.values()) else "FAIL", checks=checks,
        effective_batch_cells=17, supported_cells=denominator, microbatch=8,
        complete_loss=float(complete), independent_reference=independent,
        microbatch_loss_absolute_difference=scalar_difference,
        microbatch_gradient_max_absolute_difference=gradient_difference,
        independent_reference_absolute_difference=independent_difference,
        successful_optimizer_updates=0, optimizer_constructed=False,
        source_data_or_labels_read=False, target_data_or_labels_read=False)


if __name__ == "__main__":
    from . import common as c

    receipt = reduction_acceptance()
    c.write(c.REPORT / "LOSS_REDUCTION_ACCEPTANCE.json", receipt)
    print(receipt["status"])
    raise SystemExit(0 if receipt["status"] == "PASS" else 1)
