"""Original encoded BOTH auxiliary objective on full effective-batch support."""
from scripts.mamba_flow_fair_confirmation.train import batch_losses


AUXILIARY_WEIGHT = .25


def both_auxiliary(output, target, mask, anchor_target, anchor_mask,
                   query_denominator, anchor_denominator):
    """Return the weighted auxiliary total and its original MSE components."""
    total, query_sum, anchor_sum = batch_losses(
        output, target, mask, anchor_target, anchor_mask,
        query_denominator, anchor_denominator)
    return AUXILIARY_WEIGHT*total, dict(
        future=AUXILIARY_WEIGHT*query_sum/max(int(query_denominator), 1),
        anchor=AUXILIARY_WEIGHT*anchor_sum/max(int(anchor_denominator), 1),
        future_sum=query_sum, anchor_sum=anchor_sum)
