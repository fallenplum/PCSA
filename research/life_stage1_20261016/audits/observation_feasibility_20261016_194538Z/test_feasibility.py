import unittest
import numpy as np
from feasibility_core import safe_basename,id_matches,capacity_record,prefix_capacity_audit,exact_cycle_map,rpt_dependency

class FeasibilityTests(unittest.TestCase):
    def test_exact_ID_no_numeric_approximation(self):
        self.assertTrue(id_matches('synthetic_01.pkl','synthetic_01'))
        self.assertFalse(id_matches('synthetic_01.pkl','synthetic_1'))
    def test_basename_rejects_path_escape(self):
        with self.assertRaises(ValueError):safe_basename('../other.pkl')
    def test_no_charge_or_SOH_substitution(self):
        self.assertFalse(capacity_record({'charge_capacity_in_Ah':[1.],'SOH':[1.]})['usable'])
    def test_cutoff_does_not_read_future(self):
        class Forbidden(dict):
            def __getitem__(self,k):raise AssertionError('Future field read')
        cycles=[{'discharge_capacity_in_Ah':[0.,1.]} for _ in range(100)]+[Forbidden()]
        self.assertTrue(prefix_capacity_audit(cycles,100)['complete'])
    def test_no_padding_for_short_prefix(self):
        self.assertFalse(prefix_capacity_audit([{}]*99,100)['complete'])
    def test_exact_coordinate_join_keeps_unmatched_unknown(self):
        self.assertEqual(exact_cycle_map([1,3,7],[1,7,8]),[0,2,None])
    def test_duplicate_cycle_mapping_rejected(self):
        with self.assertRaises(ValueError):exact_cycle_map([1,1],[1])
        with self.assertRaises(ValueError):exact_cycle_map([1,2],[1,1])
    def test_PCHIP_potential_future_anchor_not_historical_certification(self):
        r=rpt_dependency([{'start_idx':90,'end_idx':98}],{'anchor_count':5},150,list(range(150)),100)
        self.assertEqual(r['potential_cross_cutoff_by_current_code'],1)
        self.assertFalse(r['actual_producer_dependency_certified'])
    def test_RPT_region_after_cutoff_does_not_touch_prefix(self):
        r=rpt_dependency([{'start_idx':110,'end_idx':120}],{'anchor_count':5},150,list(range(150)),100)
        self.assertEqual(r['regions_intersecting_prefix'],0)

if __name__=='__main__':unittest.main(verbosity=2)
