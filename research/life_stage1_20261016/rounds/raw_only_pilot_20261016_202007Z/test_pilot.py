import io
import pickle
import unittest
import numpy as np
from pilot_core import summarize_cycle, extract_inputs, extract_target, predictions, metrics, fixed_pairs, unit_status, coverage_gate
from prefix_reader import read_prefix

def cycle(i):
    return {"cycle_number": i*2, "discharge_capacity_in_Ah": np.array([0., 2.-i/1000]),
            "current_in_A": np.array([0., -1.])}

def rows(n=200):
    return [summarize_cycle(cycle(i), i) for i in range(1,n+1)]

def forbidden_future():
    raise AssertionError("record201 decoded")

class ForbiddenFuture:
    def __reduce__(self):
        return forbidden_future, ()

class PilotTests(unittest.TestCase):
    def test_01_supplied_finite_peak_only(self):
        r=summarize_cycle({"discharge_capacity_in_Ah":[0., float('nan'), 2., float('inf')]},1)
        self.assertEqual(r['Q'],2.)
        self.assertEqual(r['nonfinite_samples'],2)
    def test_02_no_SOH_or_charge_substitution(self):
        self.assertFalse(summarize_cycle({'SOH':[1.], 'charge_capacity_in_Ah':[2.]},1)['usable'])
    def test_03_unit_conflict_rejected(self):
        self.assertFalse(unit_status({'capacity_unit':'mAh'})[0])
        self.assertTrue(unit_status({'capacity_unit':'Ah'})[0])
        self.assertFalse(summarize_cycle({'discharge_capacity_in_Ah':[2.], 'capacity_unit':'mAh'},1)['usable'])
    def test_04_nonpositive_or_empty_rejected(self):
        for q in ([],[0.],[-1.],[float('nan')]):
            self.assertFalse(summarize_cycle({'discharge_capacity_in_Ah':q},1)['usable'])
    def test_05_prefix_truncation_exact(self):
        r=rows()
        np.testing.assert_array_equal(extract_inputs(r),extract_inputs(r[:100]))
        self.assertEqual(extract_inputs(r)[99],1.)
    def test_06_future_fields_never_read_by_inputs(self):
        class Forbidden(dict):
            def __getitem__(self,key):
                raise AssertionError('future field read')
        np.testing.assert_array_equal(extract_inputs(rows(100)+[Forbidden()]*100),extract_inputs(rows(100)))
    def test_07_Q100_normalization_no_lifetime_peak(self):
        r=rows()
        x=extract_inputs(r)
        r[199]['Q']=100000.
        np.testing.assert_array_equal(x,extract_inputs(r))
    def test_08_exact_target_horizon_no_skipping(self):
        r=rows()
        self.assertEqual(extract_target(r),r[199]['Q']/r[99]['Q'])
        r[199]['usable']=False
        with self.assertRaisesRegex(ValueError,'INVALID_Q200'):
            extract_target(r)
    def test_09_short_record_no_padding(self):
        with self.assertRaisesRegex(ValueError,'FEWER_THAN_200'):
            extract_target(rows(199))
    def test_10_invalid_middle_not_borrowed(self):
        r=rows(); expected=extract_target(r)
        r[149]=summarize_cycle({},150)
        self.assertEqual(extract_target(r),expected)
    def test_11_original_cycle_numbers_preserved(self):
        self.assertEqual(rows()[0]['cycle_number'],2)
        self.assertEqual(rows()[0]['retained_ordinal'],1)
    def test_12_prefix_reader_stops_before_record201(self):
        obj={'cell_id':'synthetic', 'cycle_data':[cycle(i) for i in range(1,201)]+[ForbiddenFuture()]}
        for protocol in (2,3,4,5):
            with self.subTest(protocol=protocol):
                result=read_prefix(io.BytesIO(pickle.dumps(obj,protocol=protocol)),200)
                self.assertEqual(result['decoded_retained_records'],200)
                self.assertEqual(result['header']['cell_id'],'synthetic')
                self.assertTrue(result['stopped_at_requested_prefix'])
    def test_13_reader_100_200_prefixes_exact(self):
        data=pickle.dumps({'cell_id':'synthetic','cycle_data':[cycle(i) for i in range(1,231)]},protocol=4)
        a=read_prefix(io.BytesIO(data),100)
        b=read_prefix(io.BytesIO(data),200)
        np.testing.assert_array_equal(extract_inputs(a['rows']),extract_inputs(b['rows']))
    def test_14_reader_short_and_missing_field_preserved(self):
        c=[cycle(i) for i in range(1,40)]+[{}]
        result=read_prefix(io.BytesIO(pickle.dumps({'cell_id':'synthetic','cycle_data':c},protocol=4)))
        self.assertEqual(result['decoded_retained_records'],40)
        self.assertFalse(result['rows'][-1]['usable'])
        self.assertFalse(result['stopped_at_requested_prefix'])
    def test_15_linear_OLS_no_clipping(self):
        x=1.-.02*(np.arange(1,101)-100)
        self.assertAlmostEqual(predictions(x)['linear'],-1.)
        self.assertEqual(predictions(x)['persistence'],1.)
    def test_16_metric_bias_sign_and_points(self):
        m=metrics([1.,1.],[1.1,1.1])
        self.assertAlmostEqual(m['signed_bias_pred_minus_Y'],.1)
        self.assertAlmostEqual(m['MAE_capacity_ratio_percentage_points'],10.)
    def test_17_pairs_no_reuse_stable_order_no_Y(self):
        records=[{'stable_id':str(i),'domain':str(i%2),'X':np.ones(100)+i*.001} for i in range(8)]
        pairs,_=fixed_pairs(records,'near')
        ids=[p[k] for p in pairs for k in ('first','second')]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(pairs,fixed_pairs(list(reversed(records)),'near')[0])
        self.assertEqual(len(pairs),4)
    def test_18_fixed_distance_thresholds(self):
        base={'stable_id':'a','domain':'A','X':np.zeros(100)}
        near={'stable_id':'b','domain':'B','X':np.full(100,.009)}
        middle={'stable_id':'b','domain':'B','X':np.full(100,.03)}
        far={'stable_id':'b','domain':'B','X':np.full(100,.051)}
        self.assertEqual(len(fixed_pairs([base,near],'near')[0]),1)
        self.assertEqual(len(fixed_pairs([base,middle],'near')[0]),0)
        self.assertEqual(len(fixed_pairs([base,middle],'far')[0]),0)
        self.assertEqual(len(fixed_pairs([base,far],'far')[0]),1)
    def test_19_coverage_gate_counts_qualifying_domains_only(self):
        self.assertFalse(coverage_gate({str(i):10 for i in range(5)})['pass'])
        self.assertTrue(coverage_gate({str(i):10 for i in range(6)})['pass'])
        gate=coverage_gate({**{str(i):9 for i in range(6)},'small':4})
        self.assertFalse(gate['pass'])
        self.assertEqual(gate['usable_records_in_counted_domains'],54)

if __name__=='__main__':
    unittest.main(verbosity=2)
