"""Finite source-train backward probes with zero optimizer updates."""
from __future__ import annotations

import json
import numpy as np
import torch
from . import common as c
from .train import build, training_mechanism, engine


def main():
    c.math_flags()
    engine.c = c
    from scripts.signal_only_4lodo_epo.train import state_hash, seed_training
    records = []
    for arm in c.NEW_ARMS:
        unit = next(row for row in c.units() if row['arm'] == arm and row['fold'] == 'CALCE'
                    and row['seed'] == 31415)
        pack = c.load_data(unit['fold'], 'train', arm=arm, seed=unit['seed'], encoder=unit.get('encoder'))
        model, metadata = build(unit)
        model = model.cuda().train()
        before = state_hash(model.state_dict())
        seed_training(unit['seed'])
        index = np.arange(min(32, len(pack['ids'])), dtype=np.int64)
        qidx = c.QUERY - 1
        target = pack['target_encoded'][:, qidx]
        valid = pack['loss_mask'][:, qidx]
        amask = pack['anchor_capacity_state'] == 1
        auxcut = 40
        auxmask = pack['capacity_state'][:, auxcut - 1] == 1
        denominators = (int(valid[index].sum()), int(amask[index].sum()), int(auxmask[index].sum()))
        assert denominators[0] > 0
        value = 0.0
        model.zero_grad(set_to_none=True)
        for left in range(0, len(index), 8):
            ix = index[left:left + 8]
            arguments = c.inputs_for(pack, ix)
            future = torch.as_tensor(np.where(valid[ix], target[ix], 0.0), device='cuda')
            mask = torch.as_tensor(valid[ix], device='cuda')
            anchors = torch.as_tensor(np.where(amask[ix], pack['anchor_label_encoded'][ix], 0.0), device='cuda')
            anchor_mask = torch.as_tensor(amask[ix], device='cuda')
            auxiliary = torch.as_tensor(np.where(auxmask[ix], pack['target_encoded'][ix, auxcut-1], 0.0), device='cuda')
            auxiliary_mask = torch.as_tensor(auxmask[ix], device='cuda')
            loss, _ = engine.microbatch_objective(model, arm, arguments, future, mask, anchors,
                anchor_mask, denominators[0], denominators[1], auxcut, auxiliary,
                auxiliary_mask, denominators[2])
            assert torch.isfinite(loss)
            loss.backward()
            value += float(loss.detach())
        gradients = training_mechanism(model, 0)
        assert gradients['all_recorded_gradients_finite']
        assert gradients['parameter_tensors_with_gradient'] == len(list(model.parameters()))
        assert gradients['parameter_tensors_with_nonzero_gradient'] == len(list(model.parameters()))
        assert state_hash(model.state_dict()) == before
        model.eval()
        from .io import predict, archive_prediction, load_candidate
        # Use the same finite fixed source subset with the complete role supervision
        # kept separate. Independent candidate replay is covered by the I/O QA.
        output = predict(model, pack, microbatch=8)
        assert np.isfinite(output['prediction']).all()
        if unit['experiment'] == 'B':
            np.testing.assert_array_equal(output['learned_anchor'], pack['anchor_by_cutoff'][:,3].astype(np.float64))
        records.append(dict(arm=arm, fold=unit['fold'], seed=unit['seed'],
            parameters=metadata['parameters'], loss=value, legal_denominators=denominators,
            gradients=gradients, parameters_and_buffers_unchanged=True,
            inference_cost=model.last_inference_cost, optimizer_updates=0))
        del model, pack
        torch.cuda.empty_cache()
    result = dict(status='PASS_FINITE_SOURCE_GPU_ACCEPTANCE', arms=records, source_train_context='CALCE_seed31415',
        backward_effective_batches=12, optimizer_updates=0, debug_weights_discarded=True,
        target_labels_or_target_prediction_arrays_read=0,
        source_future_labels_read_for_registered_backward_only=True,
        registered_optimizer_parameters_only=True)
    c.write(c.REPORT / 'GPU_ACCEPTANCE.json', result)
    print(json.dumps(dict(status=result['status'], arms=len(records), optimizer_updates=0)))


if __name__ == '__main__':
    main()
