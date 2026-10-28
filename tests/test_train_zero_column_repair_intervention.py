"""Target-free fixed-weight intervention checks using generated arrays only."""
import numpy as np
import pytest
import torch

from scripts.train_zero_column_repair import intervention
from scripts.train_zero_column_repair.model import build


@pytest.mark.parametrize("arm", ("Summary-MLP-NM", "Summary-MLP-AM"))
def test_fixed_weights_primary_full_subset_and_secondary_actual_arm_subset(arm):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model, _ = build(arm, 42)
        # Nonzero synthetic fixed weights allow the intervention to be visible
        # without fitting any real or synthetic model.
        with torch.no_grad():
            model.output.weight.fill_(.01)
            model.output.bias.fill_(.02)
        features = np.zeros((4, 882), np.float64)
        features[:, 0] = 1.
        features[1, 10] = 100.
        features[2, 550] = 200.
        features[3, 10] = np.nextafter(np.float64(0), np.float64(1))
        original = features.copy()
        pack = {"features": features, "anchor": np.asarray([.1, .2, .3, .4], np.float32),
            "ids": np.asarray(["synthetic0", "synthetic1", "synthetic2", "synthetic3"]),
            "guard_zero_columns": np.asarray([10, 550], np.int64)}
        model.train()
        before_rng = torch.get_rng_state().clone()
        result = intervention.predict_model_pair(model, pack, device="cpu")
        assert model.training
        assert torch.equal(before_rng, torch.get_rng_state())
        assert result["target_arrays_read"] is result["scoring_performed"] is False
        assert result["old_queries"].shape == result["guard_queries"].shape == (4, 128)
        assert result["old_prediction"].shape == result["guard_prediction"].shape == (4, 5000)
        assert result["affected_full"].tolist() == [False, True, True, True]
        assert result["affected_effective"].tolist() == [False, True, arm.endswith("-AM"), False]
        assert result["comparisons"]["unaffected_full_fp64"]["queries"]["exact_equal"]
        assert result["comparisons"]["unaffected_effective_arm_fp32"]["queries"]["exact_equal"]
        assert not np.array_equal(result["old_queries"][1], result["guard_queries"][1])
        np.testing.assert_array_equal(features, original)
    finally:
        torch.set_num_threads(threads)


def test_intervention_rejects_nonfinite_before_erasing_guarded_column():
    model, _ = build("Summary-MLP-AM", 42)
    features = np.zeros((1, 882), np.float64)
    features[0, 10] = np.inf
    pack = {"features": features, "anchor": np.zeros(1, np.float32),
        "ids": np.asarray(["synthetic"]), "guard_zero_columns": np.asarray([10], np.int64)}
    with pytest.raises(RuntimeError, match="NONFINITE_ORIGINAL"):
        intervention.predict_model_pair(model, pack, device="cpu")
