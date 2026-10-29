import numpy as np
import pytest

from scripts.signal_only_4lodo_epo.path import describe_phase, describe_prefix, signed_area


def test_area_matches_direct_line_integral():
    rng = np.random.default_rng(14)
    points = rng.normal(size=(31, 3)).cumsum(0)
    origin = points[0]
    shifted = points - origin
    delta = np.diff(shifted, axis=0)
    mid = .5 * (shifted[:-1] + shifted[1:])
    expected = [.5 * np.sum(mid[:, r]*delta[:, s] - mid[:, s]*delta[:, r])
                for r, s in ((0, 1), (0, 2), (1, 2))]
    np.testing.assert_allclose(signed_area(points), expected, rtol=1e-13, atol=1e-13)


def test_area_orientation_and_translation():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    np.testing.assert_allclose(signed_area(points), [.5, 0., 0.])
    np.testing.assert_allclose(signed_area(points + [30., -7., 9.]), [.5, 0., 0.])
    np.testing.assert_allclose(signed_area(points[::-1]), [-.5, 0., 0.])


def test_collinear_insertion_preserves_all_descriptors():
    rng = np.random.default_rng(2024)
    points = rng.normal(size=(13, 3)).cumsum(0)
    refined = []
    for left, right in zip(points[:-1], points[1:]):
        refined.extend([left, left + .173*(right-left), left + .69*(right-left)])
    refined.append(points[-1])
    refined = np.array(refined)
    original = describe_phase(points, np.ones(len(points), dtype=bool))
    inserted = describe_phase(refined, np.ones(len(refined), dtype=bool))
    assert original["token_count"] == inserted["token_count"] == 15
    np.testing.assert_allclose(original["features"], inserted["features"], rtol=1e-12, atol=1e-12)


def test_missing_gap_is_not_an_observed_segment():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [np.nan]*3, [100., 0., 0.], [101., 0., 0.]])
    item = describe_phase(points, np.array([True, True, False, True, True]))
    assert item["total_length"] == 2.
    assert item["token_count"] == 16  # the middle length bin intersects two runs
    assert item["run_starts"].sum() == 2
    np.testing.assert_allclose(item["features"][:, 12:15], 0.)
    np.testing.assert_allclose(item["features"][:, 15].sum(), 2.)
    assert not ((item["features"][:, 0] < 2) & (item["features"][:, 3] > 99)).any()


def test_many_runs_are_padded_without_merging():
    points = np.arange(27*3, dtype=float).reshape(27, 3)
    mask = np.arange(27) % 2 == 0
    item = describe_phase(points, mask)
    assert item["token_count"] == item["static_token_count"] == 14
    assert item["total_length"] == 0.
    np.testing.assert_allclose(item["features"][:, 0:3], points[mask])
    assert len(np.unique(item["run_ids"])) == 14


def test_constant_and_missing_differ():
    constant = describe_phase(np.full((17, 3), 2.), np.ones(17, dtype=bool))
    missing = describe_phase(np.full((17, 3), np.nan), np.zeros(17, dtype=bool))
    assert constant["phase_valid"] and not missing["phase_valid"]
    assert constant["token_count"] == 1 and missing["token_count"] == 0
    assert constant["features"][0, -1] == 0
    np.testing.assert_array_equal(constant["features"][0, :9], 2.)


def test_batch_padding_and_mask_counts():
    raw = np.zeros((2, 3, 2, 8, 3))
    raw[0, :, :, :, 0] = np.arange(8)
    mask = np.ones(raw.shape[:-1], dtype=bool)
    mask[1, 0] = False
    output = describe_prefix(raw, mask)
    assert output["features"].shape == (2, 3, 2, 15, 16)
    np.testing.assert_array_equal(output["mask"].sum(-1), output["token_count"])
    np.testing.assert_allclose(output["features"][~output["mask"]], 0.)


def test_repeated_identical_points_do_not_change_geometry():
    points = np.array([[0., 0., 0.], [1., 2., 0.], [3., 2., 1.]])
    repeated = np.repeat(points, 3, axis=0)
    a = describe_phase(points, np.ones(len(points), dtype=bool))
    b = describe_phase(repeated, np.ones(len(repeated), dtype=bool))
    np.testing.assert_allclose(a["features"], b["features"], atol=1e-12)


def test_deleting_bends_is_not_claimed_invariant():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    original = describe_phase(points, np.ones(3, dtype=bool))
    deleted = describe_phase(points[[0, 2]], np.ones(2, dtype=bool))
    assert not np.allclose(original["features"], deleted["features"])


def test_observed_nan_rejected_missing_nan_ignored():
    raw = np.array([[np.nan]*3, [1., 2., 3.]])
    with pytest.raises(ValueError, match="NONFINITE_OBSERVED"):
        describe_phase(raw, np.ones(2, dtype=bool))
    item = describe_phase(raw, np.array([False, True]))
    assert np.isfinite(item["features"]).all()
