"""Fixed-population importance coefficients, with full-batch denominators."""
import torch


def terms(output,future_target,future_mask,anchor_target,anchor_mask,
          future_query_coefficient,anchor_coefficient,effective_batch_size):
    assert effective_batch_size>0
    assert future_query_coefficient.shape==anchor_coefficient.shape==output['anchor'].shape
    valid=future_mask.bool()
    predicted=torch.where(valid,output['queries'],0.)
    observed=torch.where(valid,future_target.to(predicted.dtype),0.)
    future=((predicted-observed).square().sum(1)*future_query_coefficient.to(predicted.dtype)).sum()/effective_batch_size
    anchor_valid=anchor_mask.bool()
    anchor_prediction=torch.where(anchor_valid,output['anchor'],0.)
    anchor_observed=torch.where(anchor_valid,anchor_target.to(anchor_prediction.dtype),0.)
    anchor=((anchor_prediction-anchor_observed).square()*anchor_coefficient.to(anchor_prediction.dtype)).sum()/effective_batch_size
    return future,anchor


def microbatch_objective(model,arm,inputs,future_target,future_mask,anchor_target,anchor_mask,
                        query_denominator,anchor_denominator,auxiliary_cutoff,
                        auxiliary_anchor_target,auxiliary_anchor_mask,auxiliary_anchor_denominator,
                        *,future_query_coefficient,main_anchor_coefficient,
                        auxiliary_anchor_coefficient,effective_batch_size):
    assert arm=='PM16-BAL' and auxiliary_cutoff in (40,60,80)
    main=model(**inputs)
    future,anchor=terms(main,future_target,future_mask,anchor_target,anchor_mask,
        future_query_coefficient,main_anchor_coefficient,effective_batch_size)
    auxiliary=model(**inputs,cutoff=auxiliary_cutoff)
    aux_future,aux_anchor=terms(auxiliary,future_target,future_mask,
        auxiliary_anchor_target,auxiliary_anchor_mask,future_query_coefficient,
        auxiliary_anchor_coefficient,effective_batch_size)
    total=future+anchor+.25*(aux_future+aux_anchor)
    return total,dict(public=future+anchor,future_query=future,anchor=anchor,
        auxiliary=.25*(aux_future+aux_anchor),auxiliary_future=aux_future,auxiliary_anchor=aux_anchor)
