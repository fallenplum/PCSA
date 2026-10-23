"""Small fabricated source queues only; no optimizer, private array or fit."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.hcr_v1.data import SourceRoles
from scripts.hcr_v1.source_batches import SourceArrays, sample_batch
from scripts.hcr_v1 import frozen_diagnostics as diagnostic
from src.models.hcr_v1.model import HCRConfig, HCRModel


def fixture(*, mode="dynamic", bridge=False):
    torch.manual_seed(752)
    config = HCRConfig(horizon=120, history_length=100, curve_length=4,
                       d_model=8, d_ff=16, n_heads=2, intra_layers=1,
                       history_layers=1, depth=2, dropout=.2)
    model = HCRModel(config, mode, bridge=bridge)
    rng = np.random.default_rng(91)
    X = rng.normal(size=(3, 100, 3, 4)).astype(np.float32)
    S = np.tile(np.linspace(1, .95, 100, dtype=np.float32)[None, :, None], (3, 1, 1))
    Y = np.full((3, 120), .94, dtype=np.float32)
    Y[:, :100] = S[..., 0]
    names, domains = ("train", "validationA", "validationB", "outer"), ("sA", "sA", "sB", "held")
    roles = SourceRoles("held", (0,), (1, 2), (0, 1, 2), names, domains, "synthetic_split_hash")
    arrays = SourceArrays((0, 1, 2), X, S, Y, np.ones((3, 120), dtype=bool),
                          names[:3], domains[:3], np.full(3, 120, dtype=np.int64))
    options = SimpleNamespace(microbatch=256, query_chunk_size=31, device="cpu",
                              amp_fp16=False, use_checkpoint=False)
    return model, arrays, roles, options


@pytest.mark.parametrize("mode", ["static", "dynamic"])
def test_actual_layer_snapshots_and_static_dynamic_q_sensitivity(tmp_path, mode):
    model, arrays, roles, options = fixture(mode=mode)
    prior_flags = [module.training for module in model.modules()]
    out = tmp_path / mode
    receipt = diagnostic.capture(model, arrays, roles, options, out)
    assert receipt["counters"]["future_label_metrics_computed"] == 0
    assert receipt["counters"]["optimizer_updates"] == 0
    assert [module.training for module in model.modules()] == prior_flags
    assert all(not block._forward_hooks for block in model.blocks)
    with np.load(out / "frozen_diagnostics.npz", allow_pickle=False) as saved:
        assert saved["q_native"].shape == saved["delta_native"].shape == (2, 2, 120)
        assert np.array_equal(saved["battery_id"], ["validationA", "validationB"])
        assert np.array_equal(saved["target_native"], arrays.Y[[1, 2]])
        applied = saved["q_before_native"] + (np.arange(120)[None, None, :] >= 100) * saved["delta_native"]
        np.testing.assert_array_equal(saved["q_native"], applied)
        np.testing.assert_allclose(saved["delta_native"], (.2 / 2) * saved["G_replayed"], rtol=0, atol=1e-7)
        np.testing.assert_array_equal(saved["counterfactual_hidden_rms"][:, :, :100], 0)
        if mode == "static":
            np.testing.assert_array_equal(saved["counterfactual_hidden_rms"], 0)
        else:
            assert np.max(saved["counterfactual_hidden_rms"][:, :, 100:]) > 0


def test_only_soh100_is_perturbed_and_future_values_never_forward(tmp_path, monkeypatch):
    model, arrays, roles, options = fixture()
    original = model.forward
    calls = []
    def spy(X, S, M, K, **kwargs):
        assert set(kwargs) == {"query_chunk_size", "use_checkpoint"}
        calls.append({"X": X.clone(), "S": S.clone(), "M": M.clone(), "K": K.clone()})
        return original(X, S, M, K, **kwargs)
    monkeypatch.setattr(model, "forward", spy)
    original_S = arrays.S.copy()
    diagnostic.capture(model, arrays, roles, options, tmp_path / "capture")
    assert len(calls) == 3
    selected = calls[0]["K"] == 100
    assert int(selected.sum()) == 2 and len(selected) == 200
    for index, shift in enumerate(diagnostic.NOISE_NATIVE, 1):
        for key in ("X", "M", "K"):
            torch.testing.assert_close(calls[index][key], calls[0][key], rtol=0, atol=0)
        torch.testing.assert_close(calls[index]["S"][:, :99], calls[0]["S"][:, :99], rtol=0, atol=0)
        torch.testing.assert_close(calls[index]["S"][selected, 99, 0] - calls[0]["S"][selected, 99, 0],
                                   torch.full((2,), shift), rtol=0, atol=1e-7)
        torch.testing.assert_close(calls[index]["S"][~selected], calls[0]["S"][~selected], rtol=0, atol=0)
    np.testing.assert_array_equal(arrays.S, original_S)


def test_inputs_match_the_main_adapter_before_any_forward():
    _, arrays, _, _ = fixture()
    indices = np.asarray([100, 199, 202], dtype=np.int64)
    main = sample_batch(arrays, indices, device="cpu")
    actual = diagnostic._inputs(arrays, indices, torch.device("cpu"))
    assert set(actual) == {"X", "S", "M", "K"}
    for key in actual:
        torch.testing.assert_close(actual[key], main[key], rtol=0, atol=0)


def test_full_all_k_microbatch_shapes_replayed_but_only_k100_saved(tmp_path, monkeypatch):
    model, arrays, roles, options = fixture()
    options.microbatch = 128
    original = model.forward
    contexts = []
    def spy(X, S, M, K, **kwargs):
        contexts.append(K.detach().cpu().numpy().copy())
        return original(X, S, M, K, **kwargs)
    monkeypatch.setattr(model, "forward", spy)
    out = tmp_path / "same_batch_shapes"
    result = diagnostic.capture(model, arrays, roles, options, out)
    full = np.tile(np.arange(1, 101), 2)
    assert [len(value) for value in contexts] == [128, 128, 128, 72, 72, 72]
    for index in (0, 1, 2): np.testing.assert_array_equal(contexts[index], full[:128])
    for index in (3, 4, 5): np.testing.assert_array_equal(contexts[index], full[128:])
    assert result["main_export_all_K_batch_shape_replayed"] is True
    assert result["counters"]["original_forward_sample_rows"] == 200
    assert result["counters"]["noise_forward_sample_rows"] == 400
    assert result["counters"]["original_K100_rows_saved"] == 2
    assert result["counters"]["noise_K100_rows_saved"] == 4
    with np.load(out / "frozen_diagnostics.npz", allow_pickle=False) as saved:
        assert saved["prediction_native"].shape == (2, 120)
        np.testing.assert_array_equal(saved["context_cycles"], [100, 100])


def test_bridge_preserves_prediction_with_empty_internal_layer_axis(tmp_path):
    model, arrays, roles, options = fixture(bridge=True)
    out = tmp_path / "bridge"
    result = diagnostic.capture(model, arrays, roles, options, out)
    assert result["layers"] == 0 and result["bridge"] is True
    assert result["counters"]["block_counterfactual_update_hidden_calls"] == 0
    with np.load(out / "frozen_diagnostics.npz", allow_pickle=False) as saved:
        for key in ("q_native", "q_before_native", "delta_native", "G_replayed", "counterfactual_hidden_rms"):
            assert saved[key].shape == (2, 0, 120)
        assert saved["prediction_native"].shape == (2, 120)
        assert saved["noise_prediction_native"].shape == (2, 2, 120)


def test_unsafe_outer_queue_fails_before_forward_or_directory_creation(tmp_path, monkeypatch):
    model, arrays, roles, options = fixture()
    bad = replace(arrays, rows=(0, 1, 3), names=("train", "validationA", "outer"),
                  domains=("sA", "sA", "held"))
    def forbidden(*args, **kwargs):
        raise AssertionError("unsafe queue reached forward")
    monkeypatch.setattr(model, "forward", forbidden)
    out = tmp_path / "unsafe"
    with pytest.raises(ValueError, match="SOURCE_MEMBERSHIP"):
        diagnostic.capture(model, bad, roles, options, out)
    assert not out.exists()


def test_hooks_removed_and_training_state_restored_on_forward_exception(tmp_path, monkeypatch):
    model, arrays, roles, options = fixture()
    original = model.forward
    def fail_after_forward(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("synthetic failure after block hooks")
    monkeypatch.setattr(model, "forward", fail_after_forward)
    out = tmp_path / "failure"
    with pytest.raises(RuntimeError, match="synthetic failure"):
        diagnostic.capture(model, arrays, roles, options, out)
    assert all(not block._forward_hooks for block in model.blocks)
    assert model.training is True
    assert json.loads((out / "CAPTURE_FAILURE.json").read_text())["status"] == "FAILED_NO_AUTOMATIC_RETRY"
    with pytest.raises(ValueError, match="ALREADY_EXISTS"):
        diagnostic.capture(model, arrays, roles, options, out)


def test_main_export_comparison_uses_fixed_native_tolerance_and_no_replacement(tmp_path):
    model, arrays, roles, options = fixture()
    first = tmp_path / "first"
    diagnostic.capture(model, arrays, roles, options, first)
    with np.load(first / "frozen_diagnostics.npz", allow_pickle=False) as saved:
        reference = saved["prediction_native"].copy()
    result = diagnostic.capture(model, arrays, roles, options, tmp_path / "checked",
                                reference_prediction_native=reference)
    assert result["reference_prediction_checked"] is True
    assert result["reference_max_abs_native"] == 0
    assert result["reference_native_atol"] == 1e-6
    bad = reference + np.float32(1e-4)
    with pytest.raises(ValueError, match="MAIN_EXPORT"):
        diagnostic.capture(model, arrays, roles, options, tmp_path / "mismatch",
                           reference_prediction_native=bad)
