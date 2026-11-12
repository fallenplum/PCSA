"""Finite numerical and source-input checks before the first F0 optimizer step."""
from __future__ import annotations

import copy
import time
import numpy as np
import torch

from . import common as c
from . import parameter_groups as groups
from .train import objective_gradient, cpu_state


def run(device='cuda'):
    c.math_flags()
    started = time.perf_counter()
    pack = c.load_role('RWTH', 'train')
    model, metadata = c.build(device)
    partition = groups.validate_model(model)
    assert not any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules())
    before = cpu_state(model)
    model.eval()
    original = c.inputs(pack, slice(0, 2), device)
    with torch.no_grad():
        baseline = model(**original)
        repeated = model(**original)
        torch.testing.assert_close(baseline['queries'], repeated['queries'], rtol=0, atol=0)
        for cutoff in (40, 60, 80):
            expected = model(**original, cutoff=cutoff)['queries']
            altered = {key: value.clone() for key, value in original.items()}
            altered['raw'][:, cutoff:] = float('nan')
            altered['reference'][:, cutoff:] = float('nan')
            torch.testing.assert_close(expected, model(**altered, cutoff=cutoff)['queries'], rtol=0, atol=0)
        invalid = {key: value.clone() for key, value in original.items()}
        invalid['raw'][~original['point_mask']] = float('nan')
        invalid['reference'][~original['point_mask']] = float('nan')
        torch.testing.assert_close(baseline['queries'], model(**invalid)['queries'], rtol=0, atol=0)
        reverse = model(**original, query_records=c.QUERY[::-1].copy())['queries']
        torch.testing.assert_close(baseline['queries'].flip(-1), reverse, rtol=1e-6, atol=1e-6)
    gradient, loss, counts = objective_gradient(model, pack, np.arange(2), 'RWTH', 'acceptance', 0, 0, device)
    assert all(bool(torch.isfinite(value).all()) for value in gradient.values())
    vectors, receipts = groups.gradient_vectors(model)
    assert all(bool(vector.norm() > 0) for vector in vectors.values())
    after = cpu_state(model)
    assert all(torch.equal(before[key], after[key]) for key in before)
    c.atomic_torch(c.PRIVATE / 'acceptance' / 'untrained_initialization.pt',
                   dict(model=before, metadata=metadata, untrained=True))
    record = dict(status='PASS_FINITE_ENGINEERING_ACCEPTANCE', optimizer_updates=0,
                  source_backward_batches=1, source_sample_presentations=2, source_label_counts=counts,
                  target_archive_reads=0, prefix_future_nan_isolation=True, masked_nan_isolation=True,
                  query_permutation=True, deterministic_eval=True, all_parameter_groups_active=True,
                  parameters_and_buffers_unchanged=True, batchnorm_modules=0,
                  original_initialization=metadata, partition=partition, loss=loss,
                  gradient_receipt=receipts, seconds=time.perf_counter() - started,
                  peak_cuda_memory_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None)
    c.write(c.REPORT / 'ENGINEERING_ACCEPTANCE.json', record)
    print(record['status'], record['seconds'], flush=True)
    return record


if __name__ == '__main__':
    run()
