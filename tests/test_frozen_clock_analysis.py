"""Regression checks for the frozen-clock scoring and contrast definitions."""
import numpy as np
import pytest

from scripts.frozen_clock_value import common as c
from scripts.frozen_clock_value.diagnostic import clock_geometry
from scripts.frozen_clock_value.independent_review import score_arrays
from scripts.frozen_clock_value.report import matched_intervals


def test_independent_native_units_and_missing_support():
    queries = np.full((1, 128), .2, dtype=np.float64)
    prediction = np.full((1, 5000), .2, dtype=np.float64)
    truth = np.full((1, 5000), .5, dtype=np.float64)
    support = np.zeros((1, 5000), dtype=bool)
    support[:, 100:200] = True
    support[:, 102] = False
    truth[:, 102] = np.nan
    archive = dict(
        queries=queries, prediction=prediction, query_records=c.QUERY,
        target_encoded=truth, score_mask=support,
        ids=np.asarray(['synthetic']), domains=np.asarray(['synthetic_domain']),
    )
    scores, cells = score_arrays(archive)
    p = float(np.float32(.8) + np.float32(.2) * np.float32(.2))
    y = float(np.float32(.8) + np.float32(.2) * np.float32(.5))
    expected = abs(p - y)
    assert scores['full']['points'] == 99
    assert scores['full']['MAE'] == pytest.approx(expected)
    assert scores['full']['RMSE'] == pytest.approx(expected)
    assert scores['full']['MAPE'] == pytest.approx(100 * expected / y)
    assert scores['full']['centered_MSE'] == 0
    assert scores['full']['level_MSE'] == pytest.approx(expected ** 2)
    assert len(cells) == 2
    assert scores['far1000']['cells'] == 0


def test_interpolation_is_independently_verified():
    queries = np.zeros((1, 128))
    archive = dict(
        queries=queries, prediction=np.ones((1, 5000)), query_records=c.QUERY,
        target_encoded=np.zeros((1, 5000)), score_mask=np.ones((1, 5000), dtype=bool),
        ids=np.asarray(['synthetic']), domains=np.asarray(['synthetic_domain']),
    )
    with pytest.raises(AssertionError):
        score_arrays(archive)


def test_affine_clock_geometry_uses_only_fixed_query_coordinates():
    tau = (c.QUERY - 100) / 1000.
    T = np.stack((tau, 2 * tau))
    k, nonaffinity = clock_geometry(T, tau)
    np.testing.assert_allclose(k, [1, 2], atol=1e-15)
    np.testing.assert_allclose(nonaffinity, 0, atol=1e-15)
    curved = tau[None] + .1 * np.square(tau[None])
    _, nonaffinity = clock_geometry(curved, tau)
    assert nonaffinity[0] > 0


def test_primary_and_practical_contrasts_have_registered_orientation():
    class SyntheticTable:
        def cells(self, arm, seeds):
            offsets = {'PM16': 2., 'FNC-RATE': 2.2, 'FNC-CLOCK': 1.8}
            return {
                fold: {
                    str(index): dict(points=7, domain=fold,
                                     MAPE=offsets[arm] + index / 10,
                                     MAE=offsets[arm] / 100 + index / 1000,
                                     RMSE=offsets[arm] / 50 + index / 500)
                    for index in range(number + 1)
                }
                for number, fold in enumerate(c.FOLDS)
            }

    first = matched_intervals(SyntheticTable())
    second = matched_intervals(SyntheticTable())
    assert first == second
    mechanism = first['RATE_VS_CLOCK']['MAPE']
    practical = first['PM16_VS_CLOCK']['MAPE']
    assert mechanism['estimate'] == pytest.approx(.4)
    assert mechanism['lower'] == pytest.approx(.4)
    assert mechanism['upper'] == pytest.approx(.4)
    assert practical['estimate'] == pytest.approx(.2)
    assert mechanism['primary']
    assert not practical['primary'] and practical['practical']
    assert mechanism['all_three_arms_share_draws']
