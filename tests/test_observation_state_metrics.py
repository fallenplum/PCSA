"""Hand-computed artificial metrics/contracts; no real files or optimization."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/observation_state_metrics.py"
SPEC = importlib.util.spec_from_file_location("observation_state_metrics_artificial", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def arrays(errors, *, indices=(100, 101), domains=None):
    """Use constant real target 1, constructing encoded errors from hand values."""
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim == 1:
        errors = errors[:, None].repeat(len(indices), axis=1)
    n = len(errors)
    y = np.ones((n, 5000), dtype=np.float64)
    p = y.copy()
    mask = np.zeros(y.shape, dtype=bool)
    mask[:, list(indices)] = True
    p[:, list(indices)] += errors / .2
    ids = [f"PRIVATE_BATTERY_{i}" for i in range(n)]
    return p, y, mask, ids, domains or ["A"] * n


def test_domain_weighting_is_not_micro_and_rmse_is_mean_of_battery_roots():
    args = arrays([[.01, .01], [.01, .01], [.01, .01], [.08, .10]], domains=["A", "A", "A", "B"])
    rows = m.compute_rows(*args)
    result = m.aggregate_rows(rows)
    assert result["primary_mape_percent"] == pytest.approx(5.)
    assert result["mae"] == pytest.approx(.05)
    assert result["rmse"] == pytest.approx((.01 + np.sqrt(.0082)) / 2)
    assert result["mse"] == pytest.approx((.0001 + .0082) / 2)
    assert result["rmse"] != pytest.approx(np.sqrt(result["mse"]))
    assert result["battery_count"] == 4 and result["domain_count"] == 2
    assert result["by_domain"]["A"]["battery_count"] == 3
    assert result["valid_point_count"] == 8
    published = json.dumps(result, allow_nan=False)
    assert "PRIVATE_BATTERY" not in published
    assert "valid_support_sha256" not in published and "valid_target_sha256" not in published


def test_real_soh_units_signed_bias_and_level_residual_identity():
    p, y, mask, ids, domains = arrays([[.02, -.01]])
    y[0, 101] = -1.5  # real target .5, not encoded absolute-value denominator.
    p[0, 101] = y[0, 101] - .05
    row = m.compute_rows(p, y, mask, ids, domains)[0]
    assert row["mape_percent"] == pytest.approx(2.)
    assert row["mae"] == pytest.approx(.015)
    assert row["rmse"] == pytest.approx(np.sqrt(.00025))
    assert row["bias"] == pytest.approx(.005)
    assert row["level_mse"] == pytest.approx(.000025)
    assert row["residual_mse"] == pytest.approx(.000225)
    assert abs(row["total_mse"] - row["level_mse"] - row["residual_mse"]) < 1e-18
    aggregate = m.aggregate_rows([row])
    assert abs(aggregate["mse"] - aggregate["level_mse"] - aggregate["residual_mse"]) < 1e-18


def test_tau_is_99_plus_offset_and_unsupported_domains_are_explicit():
    p, y, mask, ids, domains = arrays([[.01, .20, .02, .03, .04], [.05] * 5],
                                      indices=(149, 150, 199, 299, 499), domains=["A", "B"])
    mask[1] = False
    mask[1, 101] = True
    mask[:, 99] = True
    p[:, 99] = np.inf  # prefix is always excluded, even if declared true.
    rows = m.compute_rows(p, y, mask, ids, domains)
    assert rows[0]["valid_points"] == 5
    assert rows[0]["tau50_index"] == 149
    assert rows[0]["tau50_mape_percent"] == pytest.approx(1.)
    assert rows[0]["tau100_mape_percent"] == pytest.approx(2.)
    assert rows[0]["tau200_mape_percent"] == pytest.approx(3.)
    assert rows[0]["tau400_mape_percent"] == pytest.approx(4.)
    assert rows[1]["tau50_valid"] is False and rows[1]["tau50_mape_percent"] is None
    result = m.aggregate_rows(rows)
    assert result["tau50_mape_percent"] == pytest.approx(1.)
    assert result["tau50_support_batteries"] == 1 and result["tau50_support_domains"] == 1
    assert result["by_domain"]["B"]["tau50_mape_percent"] is None


def test_masked_nans_and_nonpositive_real_targets_are_not_scored_or_mutated():
    p, y, mask, ids, domains = arrays([.02])
    p[0, 102] = np.nan
    y[0, 102] = np.nan
    p[0, :100] = np.inf
    y[0, :100] = np.nan
    mask[0, :100] = True
    mask[0, 103] = True
    y[0, 103] = -4.  # real target 0, final invalid; NaN prediction is irrelevant.
    p[0, 103] = np.nan
    before = [x.copy() for x in (p, y, mask)]
    row = m.compute_rows(p, y, mask, ids, domains)[0]
    assert row["valid_points"] == 2 and row["mape_percent"] == pytest.approx(2.)
    for value, old in zip((p, y, mask), before):
        assert np.array_equal(value, old, equal_nan=True)


@pytest.mark.parametrize("which,value,message", [("prediction", np.nan, "NONFINITE_VALID_PREDICTION"),
                                                 ("target", np.nan, "NONFINITE_DECLARED_TARGET"),
                                                 ("target", np.inf, "NONFINITE_DECLARED_TARGET"),
                                                 ("prediction", 1e308, "NONFINITE_DERIVED_METRIC")])
def test_valid_nonfinite_or_overflow_is_an_error(which, value, message):
    p, y, mask, ids, domains = arrays([.02])
    (p if which == "prediction" else y)[0, 100] = value
    with pytest.raises(m.MetricsContractError, match=message):
        m.compute_rows(p, y, mask, ids, domains)


def test_empty_support_is_not_zero_risk_or_an_improvement():
    p, y, mask, ids, domains = arrays([.02])
    mask[:] = False
    with pytest.raises(m.MetricsContractError, match="EMPTY_BATTERY_SCORE_SUPPORT"):
        m.compute_rows(p, y, mask, ids, domains)
    with pytest.raises(m.MetricsContractError, match="EMPTY_ROWS"):
        m.aggregate_rows([])


def test_paired_gain_and_domain_equal_vs_raw_strict_improvement():
    args = arrays([.02, .02, .02, .01], domains=["A", "A", "A", "B"])
    before = m.compute_rows(*args)
    after_args = arrays([.01, .01, .01, .02], domains=["A", "A", "A", "B"])
    after = m.compute_rows(*after_args)
    pair = m.paired_rows(before, list(reversed(after)))
    assert pair["mape_gain_pp"] == pytest.approx(0., abs=1e-14)
    assert pair["mae_gain"] == pytest.approx(0., abs=1e-16)
    assert pair["by_domain"]["A"]["mape_gain_pp"] == pytest.approx(1.)
    assert pair["by_domain"]["B"]["mape_gain_pp"] == pytest.approx(-1.)
    assert pair["battery_improvement_fraction_domain_equal"] == .5
    assert pair["battery_improvement_fraction_raw"] == .75
    assert pair["tau50_mape_gain_pp"] is None
    assert pair["tau50_support_batteries"] == 0
    assert "PRIVATE_BATTERY" not in json.dumps(pair, allow_nan=False)
    ties = m.paired_rows(before, copy.deepcopy(before))
    assert ties["battery_improvement_fraction_raw"] == 0.


def test_paired_rejects_same_count_different_positions_labels_or_cohort():
    args = arrays([.02])
    before = m.compute_rows(*args)
    p, y, mask, ids, domains = args
    other_mask = mask.copy()
    other_mask[0, 101], other_mask[0, 102] = False, True
    with pytest.raises(m.MetricsContractError, match="LABEL_OR_SUPPORT"):
        m.paired_rows(before, m.compute_rows(p, y, other_mask, ids, domains))
    other_y = y.copy()
    other_y[0, 100] += .01
    with pytest.raises(m.MetricsContractError, match="LABEL_OR_SUPPORT"):
        m.paired_rows(before, m.compute_rows(p, other_y, mask, ids, domains))
    with pytest.raises(m.MetricsContractError, match="COHORT_MISMATCH"):
        m.paired_rows(before, m.compute_rows(p, y, mask, ["OTHER_PRIVATE"], domains))


def test_duplicate_ids_rejected_even_across_domains_and_by_summary_pairing():
    p, y, mask, _, domains = arrays([.01, .02], domains=["A", "B"])
    with pytest.raises(m.MetricsContractError, match="DUPLICATE_BATTERY_ID"):
        m.compute_rows(p, y, mask, ["SAME", "SAME"], domains)
    row = m.compute_rows(*arrays([.01]))[0]
    with pytest.raises(m.MetricsContractError, match="DUPLICATE_BATTERY_ID"):
        m.aggregate_rows([row, row])
    with pytest.raises(m.MetricsContractError, match="DUPLICATE_BATTERY_ID"):
        m.paired_rows([row, row], [row, row])


def test_invalid_shape_nonbinary_mask_and_no_battery_rejected():
    p, y, mask, ids, domains = arrays([.02])
    with pytest.raises(m.MetricsContractError, match="N_BY_5000"):
        m.compute_rows(p[:, :-1], y[:, :-1], mask[:, :-1], ids, domains)
    with pytest.raises(m.MetricsContractError, match="N_BY_5000"):
        m.compute_rows(p[:0], y[:0], mask[:0], [], [])
    bad_mask = mask.astype(float)
    bad_mask[0, 100] = .5
    with pytest.raises(m.MetricsContractError, match="NON_BINARY_MASK"):
        m.compute_rows(p, y, bad_mask, ids, domains)


def test_independent_pack_comparison_and_float32_reference_tolerances():
    p, y, mask, ids, domains = arrays([.02], indices=(149, 199))
    pack = dict(prediction=p, target=y, mask=mask, ids=ids, domains=domains, control_prediction=p.copy())
    reference = dict(dataset_macro_mape_percent=2. + 5e-5, mae=.02 + 5e-8, rmse=.02 + 5e-8)
    result = m.independent_recompute(pack, reference)
    assert result["status"] == "PASS" and all(x["passed"] for x in result["legacy_comparison"].values())
    assert result["paired"]["mape_gain_pp"] == 0.
    assert result["paired"]["tau50_mape_gain_pp"] == 0.
    reference["dataset_macro_mape_percent"] = 2.01
    with pytest.raises(m.MetricsContractError, match="LEGACY_SUMMARY_COMPARISON_FAILED"):
        m.independent_recompute(pack, reference)
    with pytest.raises(m.MetricsContractError, match="INVALID_COMPARISON_TOLERANCE"):
        m.independent_recompute(pack, mape_atol=float("nan"))
