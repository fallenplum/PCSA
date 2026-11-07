"""Public scalar differences must pass the existing private-field guard."""
import numpy as np

from scripts.frozen_clock_value.evaluate import prediction_difference
from scripts.common_flow_state_encoder_factorial.publication import private_guard


def test_scalar_prediction_differences_are_shareable():
    archive = dict(ids=np.asarray(['synthetic']), domains=np.asarray(['synthetic']),
        score_mask=np.ones((1, 2), dtype=bool), target_encoded=np.zeros((1, 2)),
        queries=np.zeros((1, 2)), learned_anchor=np.zeros(1), prediction=np.zeros((1, 2)))
    result = prediction_difference(archive, archive)
    assert len(result) == 3 and all(value == 0 for value in result.values())
    private_guard(result)
