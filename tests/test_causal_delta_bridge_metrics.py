"""Scoring-contract tests, without model construction or optimizer updates."""
import unittest
import numpy as np
from scripts.causal_delta_bridge import metrics
from scripts.causal_delta_bridge.common import query_indices


class BridgeMetricsTests(unittest.TestCase):
    def test_integral_query_knots_and_no_floating_grid(self):
        values = np.arange(256, dtype=np.float32).reshape(2, 128)
        dense = metrics.dense_from_queries(values)
        np.testing.assert_array_equal(dense[:, query_indices()], values)
        self.assertEqual(dense.shape, (2, 5000))
        self.assertEqual(query_indices()[0], 100)
        self.assertEqual(query_indices()[-1], 4999)

    def test_equal_domains_not_pooled_batteries_or_points(self):
        y = np.zeros((3, 5000)); p = y.copy(); m = np.zeros_like(y, dtype=bool)
        m[:, 100:200] = True
        p[0:2, 100:200] = 1.; p[2, 100:200] = 3.
        summary, _ = metrics.score(p, y, m, ['a','b','c'], ['X','X','Y'])
        self.assertAlmostEqual(summary['full']['mae'], .4)
        self.assertAlmostEqual(summary['full']['mape'], 50.)
        self.assertEqual(summary['full']['domains'], 2)
        self.assertIsNone(summary['far']['mae'])

    def test_original_full_bias_is_shared_by_all_windows(self):
        y = np.zeros((1, 5000)); p = y.copy(); m = np.zeros_like(y, dtype=bool)
        m[:, 100] = True; m[:, 500] = True
        p[:,100] = 0.; p[:,500] = 2.
        summary, _ = metrics.score(p,y,m,['a'],['X'])
        self.assertAlmostEqual(summary['full']['level_mse'], .04)
        self.assertAlmostEqual(summary['near']['level_mse'], .04)
        self.assertAlmostEqual(summary['near']['shape_mse'], .04)
        self.assertAlmostEqual(summary['near']['cross_term'], -.08)
        self.assertAlmostEqual(summary['near']['mse'], 0.)
        self.assertAlmostEqual(summary['far']['mse'], .16)

    def test_missing_nan_and_low_soh_do_not_change_frozen_support(self):
        y = np.full((1,5000), np.nan); p = y.copy(); m=np.zeros_like(y,dtype=bool)
        m[:,100]=True; y[:,100]=-3.999; p[:,100]=-3.999
        summary,_=metrics.score(p,y,m,['a'],['X'])
        self.assertEqual(summary['full']['points'],1)
        self.assertEqual(summary['full']['mae'],0.)
        self.assertEqual(summary['full']['mape'],0.)

    def test_unsupported_batteries_are_na_not_removed_or_zero_risk(self):
        y=np.zeros((2,5000)); p=y.copy(); m=np.zeros_like(y,dtype=bool);m[0,100]=True
        summary,rows=metrics.score(p,y,m,['a','b'],['X','Y'])
        self.assertEqual(summary['full']['unsupported_batteries'],1)
        self.assertEqual(summary['full']['domains'],1)
        self.assertEqual(sum(r['points']==0 for r in rows if r['window']=='full'),1)


if __name__ == '__main__': unittest.main()
