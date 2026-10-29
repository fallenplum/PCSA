import numpy as np
from scripts.signal_only_4lodo_epo import features as f

def test_raw_summary_has_no_soh_or_external_input():
    x = np.ones((2, 100, 2, 150, 3))
    m = np.ones(x.shape[:-1], bool)
    assert f.raw_summary(x, m).shape == (2, 480)
    np.testing.assert_array_equal(f.raw_summary(x, m), 1)
    m[:] = False
    x[:] = np.nan
    np.testing.assert_array_equal(f.raw_summary(x, m), 0)

def test_path_static_and_dynamic_are_distinct():
    x = np.zeros((2, 100, 2, 3, 16))
    m = np.ones(x.shape[:-1], bool)
    bins = np.broadcast_to(np.array([0, 1, -1]), m.shape).copy()
    x[..., :2, :] = 1
    x[..., 2, 0] = 2
    y = f.path_summary(x, m, bins)
    assert y.shape == (2, 2176)
    assert np.isfinite(y).all()
    assert y.max() == 2

def test_train_constant_guard_does_not_fit_validation():
    x = np.array([[0., 2., 1.], [0., 2., 3.]])
    scaler = f.fit_scaler(x)
    val = f.transform(np.array([[1e10, 9., 2.]]), scaler)
    np.testing.assert_array_equal(val, 0)
