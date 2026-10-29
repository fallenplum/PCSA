import numpy as np
from scripts.signal_only_4lodo_epo import ridge as r, common as c

def test_centered_dual_matches_primal_and_one_observation_rule():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(9, 4))
    y = rng.normal(size=(9, 128))
    mask = np.ones_like(y, bool)
    mask[:, 0] = False
    mask[0, 1] = True
    mask[1:, 1] = False
    co, inter, count, factors = r.fit_grid(x, y, mask)
    for i, a in enumerate(c.ALPHAS):
        xc, yc = x - x.mean(0), y[:, 2] - y[:, 2].mean()
        expected = np.linalg.solve(xc.T @ xc + a * np.eye(4), xc.T @ yc)
        np.testing.assert_allclose(co[i, 2], expected, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(inter[i, 2], y[:, 2].mean() - x.mean(0) @ expected, atol=1e-8)
        np.testing.assert_array_equal(co[i, 1], 0.)
        assert inter[i, 1] == y[0, 1]
    assert factors == 1
    assert count[0] == 0
    pp = r.predict_grid(x, co, inter, count)
    np.testing.assert_array_equal(pp[:, :, 0], pp[:, :, 1])

def test_no_observed_anchor_or_labels_at_inference():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(5, 8))
    y = rng.normal(size=(5, 128))
    fitted = r.fit_grid(x, y, np.ones_like(y, bool))
    p = r.predict_grid(x[:2], *fitted[:3])
    assert p.shape == (9, 2, 128)
    assert np.isfinite(p).all()
