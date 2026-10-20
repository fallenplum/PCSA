"""Artificial information-boundary and numerical checks; exactly two fits."""
import copy

import joblib
import numpy as np
import pytest

from scripts import farasis_capacity_information_core as core


def prefix():
    return dict(constructible=True, nominal_capacity_Ah=73,
                capacity_history=[
                    dict(capacity_valid=True, capacity_over_nominal=1.0,
                         record_offset_from_reference_seconds=-8640,
                         available_offset_to_cutoff_seconds=-604800),
                    dict(capacity_valid=True, capacity_over_nominal=.99,
                         record_offset_from_reference_seconds=345600,
                         available_offset_to_cutoff_seconds=-172800)],
                observed_age_seconds=691200, cutoff_offset_from_reference_seconds=604800,
                observed_absolute_charge_exposure=10, integrated_coverage_seconds=680000,
                unintegrated_observed_seconds=11199, observed_tail_to_cutoff_seconds=1,
                RAW_rpt_missing_rows=4, RAW_support_mask=True,
                RAW_valid_counts=dict(current=4, voltage=4, temperature=3))


def raw():
    return dict(offset_from_reference_seconds=np.array([0, 3600, 7200, 10800]),
                offset_to_cutoff_seconds=np.array([-604800, -601200, -597600, -594000]),
                current_A=np.array([1., -1., 0., 2.]), current_valid=np.ones(4, bool),
                voltage_V=np.array([3.2, 3.5, 4., 4.1]), voltage_valid=np.ones(4, bool),
                temperature_C=np.array([20., np.nan, 25., 30.]),
                temperature_valid=np.array([True, False, True, True]))


def targets(h, q):
    return dict(provided_records=[dict(relative_calendar_day=t, capacity_over_nominal=v,
                                      query_support=True) for t, v in zip(h, q)])


def test_history_control_ignores_raw_and_future_payload():
    r = prefix()
    names, x = core.prefix_features(r, None, "H")
    r["future_capacity"] = [0.1, 1e99]
    poisoned = raw(); poisoned["voltage_V"][:] = 99999
    names2, x2 = core.prefix_features(r, poisoned, "H")
    assert names == names2
    np.testing.assert_array_equal(x, x2)
    assert x[names.index("measurement_age_days")] == 3
    assert x[names.index("availability_age_days")] == 2


def test_staged_information_and_population_statistics():
    r, a = prefix(), raw()
    _, it = core.prefix_features(r, a, "IT")
    b = copy.deepcopy(a); b["voltage_V"] += .4
    names, v1 = core.prefix_features(r, a, "ITV")
    _, v2 = core.prefix_features(r, b, "ITV")
    np.testing.assert_array_equal(it, core.prefix_features(r, b, "IT")[1])
    assert len(v1) - len(it) == 8
    assert v2[names.index("V_mean")] - v1[names.index("V_mean")] == pytest.approx(.4)
    assert v2[names.index("V_change")] == pytest.approx(v1[names.index("V_change")])
    assert v1[names.index("T_mean")] == 25


@pytest.mark.parametrize("violation", ["future", "mask", "count", "rpt_window"])
def test_illegal_raw_fails_closed(violation):
    r, a = prefix(), raw()
    if violation == "future": a["offset_to_cutoff_seconds"][0] = 1
    elif violation == "mask": a["current_valid"][0] = False
    elif violation == "count": r["RAW_valid_counts"]["voltage"] = 3
    else: a["offset_from_reference_seconds"][0] = -1
    with pytest.raises(ValueError): core.prefix_features(r, a, "ITV")


def test_empty_raw_preserved_with_common_mask():
    r = prefix(); r.update(RAW_rpt_missing_rows=0, RAW_support_mask=False,
                           RAW_valid_counts=dict(current=0, voltage=0, temperature=0))
    a = {k: np.empty(0, dtype=bool if k.endswith("valid") else float) for k in raw()}
    names, x = core.prefix_features(r, a, "ITV")
    assert np.isfinite(x).all()
    assert x[names.index("RAW_support")] == 0
    assert x[names.index("V_first")] == 0


def test_single_history_does_not_invent_slope():
    r = prefix(); r["capacity_history"] = r["capacity_history"][:1]
    names, x = core.prefix_features(r, None, "H")
    assert x[names.index("slope_estimable")] == 0
    grids = core.direct_grids(r)
    np.testing.assert_array_equal(grids["HOLD"], grids["OLS"])


def test_direct_function_uses_measurement_age_without_false_current_anchor():
    r = prefix()
    q, t, _ = core.capacity_history(r)
    slope, _ = core.history_slope(q, t)
    grids = core.direct_grids(r)
    assert grids["OLS"][0] == pytest.approx(q[-1] + slope * (7 - t[-1]))
    assert grids["OLS"][0] != grids["HOLD"][0]


def test_group_cell_point_weights_and_group_risk():
    cells = [dict(group="a", h=np.arange(n)) for n in [1, 3]] + [dict(group="b", h=np.arange(2))]
    np.testing.assert_allclose(core.weights_for_cells(cells), [.25, 1/12, 1/12, 1/12, .25, .25])
    rows = [dict(group="a", support=100, mae=1), dict(group="a", support=1, mae=3),
            dict(group="b", support=2, mae=8)]
    assert core.group_metric(rows, "mae") == 5


def test_fixed_grid_interpolation_and_full_mse_identity():
    grid = np.arange(366) / 1000 + .8
    t = targets([1.5, 10.5, 40.5], [.9, .91, .94])
    result = core.score_grid(grid, t, "g", "u")
    expected = np.array([.8015, .8105, .8405]) - np.array([.9, .91, .94])
    assert result["mae"] == pytest.approx(np.abs(expected).mean())
    assert result["mse"] == pytest.approx(result["level_mse"] + result["residual_mse"])
    assert core.score_grid(grid, t, "g", "u", "near")["support"] == 2


def test_duplicate_times_do_not_create_shape_support_and_outside_excluded():
    t = targets([0, 2, 2, 366], [1, .9, .8, .7])
    result = core.score_grid(np.ones(366), t, "g", "u")
    assert result["support"] == 2
    assert result["distinct_measurement_times"] == 1
    assert not result["shape_support"]


def test_paired_group_bootstrap_does_not_treat_points_as_cells():
    a = [dict(group="a", unit="u1", support=100, mae=3),
         dict(group="a", unit="u2", support=1, mae=1),
         dict(group="b", unit="u3", support=8, mae=5)]
    b = [dict(r, mae=r["mae"] - delta) for r, delta in zip(a, [1, 1, 2])]
    result = core.paired_group_interval(a, b)
    assert result["groups"] == 2 and result["cells"] == 3
    assert result["mean_gain"] == 1.5
    assert result["ci95"] == [1, 2]
    b[0]["support"] = 99
    with pytest.raises(ValueError): core.paired_group_interval(a, b)


@pytest.mark.parametrize("candidate", [core.CANDIDATES[0], core.CANDIDATES[3]])
def test_two_artificial_fits_checkpoint_replay_and_fitting_side_scaler(candidate, tmp_path):
    cells = [dict(group="a" if i < 2 else "b", x=np.array([float(i)]), anchor=1.,
                  h=np.array([10., 30., 90., 180.]),
                  q=np.array([.89, .87, .81, .72]) + .01 * i) for i in range(3)]
    fitted = core.fit(cells, candidate)
    np.testing.assert_array_equal(fitted["mean"], [1])
    prediction = core.predict_grid(fitted, np.array([1.]), 1.)
    assert prediction.shape == (366,) and np.isfinite(prediction).all()
    assert prediction[0] < 1  # stale observed capacity is not a hard current anchor
    path = tmp_path / "model.joblib"; joblib.dump(fitted, path)
    np.testing.assert_array_equal(core.predict_grid(joblib.load(path), np.array([1.]), 1.), prediction)
    core.predict_grid(fitted, np.array([1000.]), 1.)
    np.testing.assert_array_equal(fitted["mean"], [1])
