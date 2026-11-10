"""One native-to-encoded boundary for selection, archives and evaluation."""
from pathlib import Path

import numpy as np
import torch

from . import common as c
from scripts.viq10lodo.io import ARCHIVE_FIELDS, inputs
from scripts.signal_only_4lodo_epo.metrics import dense_from_queries


def encoded_predictions(query, anchor):
    if query.dtype != torch.float32 or anchor.dtype != torch.float32:
        raise ValueError('FP32_NATIVE_OUTPUT_REQUIRED')
    return (query - 0.8) / 0.2, (anchor - 0.8) / 0.2


@torch.no_grad()
def predict(model, pack, device='cuda', microbatch=8):
    if getattr(model, 'native_output', None) is not True:
        raise ValueError('EXPLICIT_NATIVE_MODEL_CONTRACT_REQUIRED')
    np.testing.assert_array_equal(pack['query_records'], c.QUERY)
    model.eval()
    queries, anchors = [], []
    for start in range(0, len(pack['raw']), microbatch):
        arguments = inputs(pack, slice(start, start + microbatch), device)
        result = model(**arguments)
        query, anchor = encoded_predictions(result['queries'].float(), result['anchor'].float())
        if query.shape != (len(arguments['raw']), 128) or anchor.shape != (len(arguments['raw']),):
            raise ValueError('NATIVE_OUTPUT_GEOMETRY')
        if not bool(torch.isfinite(query).all() and torch.isfinite(anchor).all()):
            raise ValueError('NONFINITE_PREDICTION')
        queries.append(query.cpu().numpy().astype(np.float64))
        anchors.append(anchor.cpu().numpy().astype(np.float64))
    query = np.concatenate(queries)
    return dict(queries=query, learned_anchor=np.concatenate(anchors),
                prediction=dense_from_queries(query))


def archive_prediction(path, output, pack):
    if not Path(path).resolve().is_relative_to(c.PRIVATE.resolve()):
        raise ValueError('PRIVATE_ARCHIVE_REQUIRED')
    if output['prediction'].shape != (len(pack['ids']), 5000):
        raise ValueError('DENSE_OUTPUT_GEOMETRY')
    np.testing.assert_array_equal(output['prediction'], dense_from_queries(output['queries']))
    c.save_npz(path, **output, **{key: pack[key] for key in ARCHIVE_FIELDS})
