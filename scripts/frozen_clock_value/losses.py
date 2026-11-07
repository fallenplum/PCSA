"""Original encoded BOTH objective using complete effective-batch denominators."""
from scripts.mamba_flow_fair_confirmation.train import batch_losses
from scripts.normalized_clock_flow.losses import both_auxiliary


def cached_objective(model, main_context, auxiliary_context, future_targets,
                     future_mask, anchor_targets, anchor_mask,
                     query_denominator, anchor_denominator, auxiliary_cutoff,
                     auxiliary_anchor_targets, auxiliary_anchor_mask,
                     auxiliary_anchor_denominator):
    main_output = model.forward_cached(main_context, cutoff=100)
    main, future_sum, anchor_sum = batch_losses(
        main_output, future_targets, future_mask, anchor_targets,
        anchor_mask, query_denominator, anchor_denominator)
    auxiliary_output = model.forward_cached(auxiliary_context, cutoff=auxiliary_cutoff)
    auxiliary, parts = both_auxiliary(
        auxiliary_output, future_targets, future_mask,
        auxiliary_anchor_targets, auxiliary_anchor_mask,
        query_denominator, auxiliary_anchor_denominator)
    components = dict(
        public=main, future_query=future_sum / max(int(query_denominator), 1),
        anchor=anchor_sum / max(int(anchor_denominator), 1),
        auxiliary=auxiliary, auxiliary_future=parts["future"],
        auxiliary_anchor=parts["anchor"])
    return main + auxiliary, components
