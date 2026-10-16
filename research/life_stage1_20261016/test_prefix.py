import copy
import json
from pathlib import Path
import unittest
import numpy as np
from prefix import BUDGETS, prefix_features, masked_standardize, cache_identity, assert_disjoint
from baselines import fit_model, predict, metrics

class InaccessibleFuture:
    def get(self,*args): raise AssertionError('Future values were accessed')

def raw_cell(n=110):
    return {'nominal_capacity_in_Ah':2.,'cycle_data':[{
        'discharge_capacity_in_Ah':[0,2-i*.001], 'charge_capacity_in_Ah':[0,2.01-i*.001],
        'voltage_in_V':[3.,4.2], 'current_in_A':[2.,-1.], 'time_in_s':[0.,3600.]}
        for i in range(n)]}

class PrefixTests(unittest.TestCase):
    def test_all_absolute_budgets_ignore_future_values(self):
        for k in BUDGETS:
            a=raw_cell(); expected=prefix_features(a,k)
            for c in a['cycle_data'][k:]:
                for key in c: c[key]=[float('nan'),1e30]
            np.testing.assert_array_equal(expected,prefix_features(a,k))

    def test_future_is_never_accessed(self):
        a=raw_cell(); expected=prefix_features(a,20)
        a['cycle_data'][20:]=[InaccessibleFuture()]*100
        np.testing.assert_array_equal(expected,prefix_features(a,20))

    def test_padding_length_does_not_change_features_or_prediction(self):
        rng=np.random.default_rng(42); x=rng.normal(size=(32,62)); y=np.exp(rng.normal(7,.1,32))
        s,m,_=fit_model('Ridge',x,y,42)
        a=raw_cell(); b=raw_cell(20); b['cycle_data'] += [InaccessibleFuture()]*300
        np.testing.assert_array_equal(predict(s,m,[prefix_features(a,20)]),predict(s,m,[prefix_features(b,20)]))

    def test_visible_only_normalization(self):
        a=np.arange(18).reshape(6,3); valid=np.array([1,1,1,0,0,0],bool)
        b=a.copy(); b[~valid]=1000000
        np.testing.assert_array_equal(masked_standardize(a,valid),masked_standardize(b,valid))
        long=np.vstack([a,np.full((12,3),np.nan)])
        np.testing.assert_array_equal(masked_standardize(a,valid)[:3],masked_standardize(long,np.r_[valid,[False]*12])[:3])

    def test_scaler_fits_only_training_cells(self):
        rng=np.random.default_rng(1); x=rng.normal(size=(20,62)); y=np.exp(rng.normal(7,.2,20))
        s,m,_=fit_model('Ridge',x,y,42); before=s.mean_.copy()
        predict(s,m,np.ones((5,62))*1e10)
        np.testing.assert_array_equal(s.mean_,before)
        np.testing.assert_allclose(before,x.mean(0))

    def test_same_cell_all_prefixes_share_split(self):
        p=Path(__file__).resolve().parent/'artifacts/development_split.json'
        if not p.exists(): self.skipTest('Audit not run')
        for groups in json.loads(p.read_text())['roles'].values(): assert_disjoint(groups)
        with self.assertRaises(ValueError): assert_disjoint({'train':['x'],'val':['x']})

    def test_budget_not_based_on_life(self):
        a=raw_cell(); b=copy.deepcopy(a); a['eol']=110; b['eol']=100000
        np.testing.assert_array_equal(prefix_features(a,20),prefix_features(b,20))

    def test_capacity_amplitude_preserved(self):
        a=raw_cell(); b=copy.deepcopy(a)
        b['cycle_data'][0]['discharge_capacity_in_Ah']=[0,1.5]
        self.assertNotEqual(prefix_features(a,20)[0],prefix_features(b,20)[0])

    def test_cache_identity_separates_alignment_budget_labels(self):
        keys={cache_identity('a'*64,k,a,l) for k in [10,20] for a in ['capacity','protocol_soc'] for l in ['v10','v11-derived']}
        self.assertEqual(len(keys),8)

    def test_unavailable_budget_fails(self):
        with self.assertRaises(ValueError):prefix_features(raw_cell(19),20)

    def test_metric_is_total_life_not_rul(self):
        self.assertEqual(metrics([100,200],[110,180])['mape_percent'],10.)

if __name__=='__main__': unittest.main(verbosity=2)
