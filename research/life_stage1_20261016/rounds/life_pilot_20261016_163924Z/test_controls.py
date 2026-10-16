import unittest
import numpy as np
from analyze_controls import simplex_grid,policy_metrics,choose_best


class ControlTests(unittest.TestCase):
    def test_all_35_predeclared_mixtures(self):
        grid=simplex_grid();self.assertEqual(len(grid),35)
        self.assertTrue(all(sum(x)==4 and min(x)>=0 for x in grid))
        self.assertEqual(sum(sum(v>0 for v in x)>1 for x in grid),31)

    def test_rejected_cells_still_pay_observation_cost(self):
        error=np.array([[.1,.1,.1,.1],[.3,.3,.3,.3]])
        accepted=np.array([[1,1,1,1],[0,0,0,0]])
        r=policy_metrics(error,accepted,[.5,0,0,.5])
        self.assertEqual(r['mean_observed_cycles'],55)
        self.assertEqual(r['coverage'],.5);self.assertEqual(r['risk20'],0)

    def test_random_risk_is_conditioned_on_expected_acceptance(self):
        error=np.array([[.3,.1,.1,.1]])
        accepted=np.array([[1,0,0,0]])
        r=policy_metrics(error,accepted,[.5,0,0,.5])
        self.assertEqual(r['coverage'],.5);self.assertEqual(r['risk20'],1)

    def test_no_feasible_policy_is_not_fabricated(self):
        row=dict(kind='fixed',gate='all',coverage=1,risk20=.2,mean_observed_cycles=10,
                 mape_accepted_percent=10,policy_id='a')
        self.assertIsNone(choose_best([row],'fixed'))

    def test_event_boundary_is_strictly_over_20percent(self):
        r=policy_metrics(np.full((2,4),.2),np.ones((2,4)),[1,0,0,0])
        self.assertEqual(r['risk20'],0)


if __name__=='__main__':unittest.main()
