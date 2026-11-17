"""Finite regression checks tied to this experiment's extraction contract."""
import importlib.util
from pathlib import Path

import numpy as np


SPEC = importlib.util.spec_from_file_location("physical_views_under_test", Path(__file__).with_name("views.py"))
views = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(views)


def _battery():
    value = np.zeros((100, 2, 150, 3), dtype=np.float64)
    for record in range(100):
        for phase in range(2):
            voltage = np.linspace(3.0, 4.5, 150)
            if phase == 1:
                voltage = voltage[::-1]
            value[record, phase, :, 0] = voltage
            value[record, phase, :, 1] = 1.0 if phase == 0 else -1.0
            value[record, phase, :, 2] = (np.linspace(0.0, 2.0, 150)
                                          * (1.0 - 0.001 * record))
    return value, np.ones((100, 2, 150), dtype=bool)


def _brute_segment(value, mask):
    candidates = []
    for start in range(150):
        for stop in range(start + 12, 151):
            part = value[start:stop]
            current = part[:, 1]
            absolute = np.abs(current)
            if not (mask[start:stop].all() and np.isfinite(part).all()
                    and np.all(absolute > 1e-3)
                    and np.all(np.sign(current) == np.sign(current[0]))):
                continue
            if np.ptp(absolute) > max(1e-3, 0.05 * absolute.min()):
                continue
            span = float(np.ptp(part[:, 0]))
            if span >= 0.30:
                candidates.append(((span, stop - start, -start), (start, stop)))
    return max(candidates)[1] if candidates else None


def run_checks():
    values, mask = _battery()
    view = views.construct_physical_view(values, mask)
    assert view["reference"]["valid"].all()
    assert np.isfinite(view["physical_features"]).all()
    assert np.all(view["physical_mask"] <= mask)
    assert np.all(view["physical_features"][~view["physical_mask"]] == 0)
    for phase in range(2):
        reference = view["reference"]
        np.testing.assert_allclose(reference["c_ref"][phase].sum() / reference["q_star"][phase], 1.0, atol=1e-10, rtol=0)
        valid = view["bin_valid"][10, phase]
        np.testing.assert_allclose(view["bin_features"][10, phase, valid, 0].sum(),
                                   1 + view["bin_features"][10, phase, valid, 1].sum(), atol=1e-10)
        for record in (0, 10, 99):
            for first, stop in views._contiguous_runs(view["raw_bin_valid"][record, phase]):
                expected = abs(view["boundary_Q_Ah"][record, phase, stop]
                               - view["boundary_Q_Ah"][record, phase, first])
                actual = view["bin_values"][record, phase, first:stop].sum()
                np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-5)
    shifted = values.copy()
    shifted[:, 0, :, 2] += 17.0
    shifted[:, 1, :, 2] -= 11.0
    shifted_view = views.construct_physical_view(shifted, mask)
    np.testing.assert_allclose(view["bin_values"], shifted_view["bin_values"], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(view["physical_features"], shifted_view["physical_features"], atol=1e-7, rtol=1e-6)
    suffix = values.copy()
    suffix[20:, :, :, 2] *= 1.2
    suffix_view = views.construct_physical_view(suffix, mask)
    for key in view["reference"]:
        np.testing.assert_array_equal(view["reference"][key], suffix_view["reference"][key])
    broken_mask = mask.copy()
    broken_mask[:, :, 73:77] = False
    broken_view = views.construct_physical_view(values, broken_mask)
    assert not broken_view["physical_mask"][:, :, 73:77].any()
    for record in (0, 99):
        first, stop = broken_view["selected_segments"][record, 0]
        assert (stop <= 73) or (first >= 77)
    reset = values.copy()
    reset[:, :, 70:, 2] -= 1.0
    reset_view = views.construct_physical_view(reset, mask)
    assert not reset_view["physical_mask"].any()
    empty = views.construct_physical_view(np.full_like(values, np.nan), np.zeros_like(mask))
    assert not empty["physical_mask"].any()
    assert np.isfinite(empty["physical_features"]).all()
    target, support = views.diagnostic_targets(view)
    assert target.shape == (71, 2, 2, 50)
    assert target.dtype == np.float64
    assert support.any() and np.any(target[support] != 0)
    diag_scaler = views.fit_diagnostic_scaler(np.stack([target] * 3), np.stack([support] * 3))
    assert np.asarray(diag_scaler["active"]).any()
    physical_scaler = views.fit_physical_scaler([view])
    assert physical_scaler["unique_bin_observations"] == int(view["bin_valid"].sum())
    scaled, scaled_mask = views.apply_physical_scaler(view, physical_scaler)
    assert np.isfinite(scaled).all() and np.all(scaled[~scaled_mask] == 0)
    assert np.all(view["point_bin_ids"][~view["physical_mask"]] == -1)
    exact_values = values.copy()
    exact_values[:, :, :, 0] = 3.0 + np.arange(150) * 0.01
    exact_view = views.construct_physical_view(exact_values, mask)
    assert exact_view["point_bin_ids"][0, 0, 110] == 41
    # Changing the rounded display array cannot change FP64 scaling.
    rounded_display_changed = dict(view)
    rounded_display_changed["physical_features"] = np.zeros_like(view["physical_features"])
    unrounded_scaled, _ = views.apply_physical_scaler(rounded_display_changed, physical_scaler)
    np.testing.assert_array_equal(scaled, unrounded_scaled)
    # Crossing one boundary twice invalidates its adjacent bins.
    repeated = values[0, 0].copy()
    repeated[48:54, 0] = [3.49, 3.52, 3.48, 3.51, 3.53, 3.55]
    repeated_bins = views.extract_bin_observations(repeated, mask[0, 0])
    assert not repeated_bins["boundary_valid"][35]
    assert not repeated_bins["valid"][34:36].any()
    # Check the optimized interval selection against exhaustive enumeration.
    rng = np.random.default_rng(8311)
    for trial in range(5):
        part = values[0, 0].copy()
        part[:, 1] = np.repeat(rng.uniform(0.7, 1.3, 10), 15)
        part[:, 0] += rng.normal(0, 0.01, 150)
        local_mask = rng.random(150) > (0.02 if trial else 0.0)
        assert views.select_cc_segment(part, local_mask) == _brute_segment(part, local_mask)
    return {"status": "PASS", "checks": ["reference_normalization", "bin_chain_identity",
            "Q_origin_translation", "frozen_first20_reference", "mask_gap_no_bridge",
            "Q_reset_rejected", "all_missing_finite_zero", "diagnostic_layout_and_support",
            "unique_bin_scaler_weighting", "optimized_CC_matches_exhaustive",
            "exact_grid_boundary_mapping", "FP64_standardization_and_diagnostic_targets",
            "repeated_boundary_crossing_rejected"]}


if __name__ == "__main__":
    import json
    print(json.dumps(run_checks(), ensure_ascii=False))
