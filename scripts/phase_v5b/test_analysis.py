"""Synthetic checks only. No model output or data cache is opened."""
import unittest

import numpy as np

import analyze_oof as a


class TestAnalysis(unittest.TestCase):
    def test_bands(self):
        y = np.ones(1110)
        v = np.ones_like(y, bool)
        d = np.broadcast_to(np.array([[0], [.001], [.002]]), (3, 1010))
        p, c = a.attribute(y, v, 1101, 100, d, np.array([0., 1., 4.]))
        np.testing.assert_allclose(p.sum(1), [1., 4., 3.])
        np.testing.assert_allclose(p[0]*1001, [200, 300, 500, 1])
        p, c = a.attribute(y, v, 200, 100, d, np.array([0., 1., 4.]))
        assert np.isnan(c[:,1:]).all() and (p[:,1:] == 0).all()
        v[99] = False
        p, c = a.attribute(y, v, 200, 100, d, np.full(3, np.nan))
        assert np.isnan(c).all() and np.isnan(p).all()

    def test_cluster(self):
        x = np.broadcast_to(np.array([1., 1., 4.])[:,None,None], (3, 5, 1))
        groups = np.array([0,0,1])
        ds = np.array(["A","A","B"])
        for equal, value, interval in [(False, 2., [1.,4.]), (True, 2.5, [2.5,2.5])]:
            means, ci = a.paired(x, groups, ds, equal)
            np.testing.assert_allclose(means, value)
            np.testing.assert_allclose(ci[:,0], interval)

    def test_pipeline(self):
        # Exercise all folds, roles, prefixes and seeds with virtual checkpoints.
        class Label:
            def __init__(self, x):
                self.x = x
            def numpy(self):
                return self.x
        n = 578
        valid = np.ones((n, 102), bool)
        valid[:3,49] = False
        data = dict(fold=np.arange(n)%5, groups=np.arange(n)%20,
                    domains=np.tile(sorted(a.CORE | {"MICH","RWTH","UL_PUR"}), 58)[:n],
                    labels=dict(soh_target=Label(np.ones_like(valid, float)),
                                soh_label_valid=Label(valid), eol_cycle_number=Label(np.full(n,102))))
        prefixes, seeds = [10,25,50,100], [7,42,123,2024,3407]
        arms, checks = ["A0","Local","G7"], [10,30,60]
        class Unit:
            def __init__(self, k, arm):
                self.k, self.arm = k, arm
            def __truediv__(self, filename):
                return self
        jobs = {(k,s,m):Unit(k,m) for k in range(5) for s in seeds for m in arms}
        def fake(unit):
            held = data["fold"] == unit.k
            v = arms.index(unit.arm)
            scores = np.where(valid[:,np.array(prefixes)-1], float(v*v), np.nan)
            return dict(train=scores[~held], outer=scores[held], delta=np.full((held.sum(),4,102), v*.001))
        arrays = a.collect(data, jobs, fake, seeds, arms, checks, prefixes)
        tables = a.aggregate(data, *arrays, seeds, arms, checks)
        assert len(tables["by_domain"]) == 10 and len(tables["seeds"]) == 80
        np.testing.assert_allclose(tables["overall"][0]["Local-A0"], 1)
        assert "Local" in a.report(tables)


if __name__ == "__main__":
    unittest.main()
