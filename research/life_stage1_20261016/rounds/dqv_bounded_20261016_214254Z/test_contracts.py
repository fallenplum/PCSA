"""Synthetic-only tests; no real plan, raw record, or cached label is opened."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import pickle
import time
import unittest
import numpy as np
from numpy.testing import assert_allclose,assert_array_equal
from dqv_core import *
from prefix_reader import read_prefix

def fixture(n=61,qmax=1.,start=4.2,end=3.):
    return {'current_in_A':-np.ones(n),'voltage_in_V':np.linspace(start,end,n),
      'time_in_s':np.arange(n,dtype=float),'discharge_capacity_in_Ah':np.linspace(0,qmax,n)}

class ContractTests(unittest.TestCase):
    def stage(self,c=None):return extract_stage(c or fixture(),1.,1.)
    def test_01_field_shapes(self):
        c=fixture();c['voltage_in_V']=c['voltage_in_V'][None]
        with self.assertRaises(GateFailure):self.stage(c)
    def test_02_aligned_lengths(self):
        c=fixture();c['time_in_s']=c['time_in_s'][:-1]
        with self.assertRaisesRegex(GateFailure,'UNALIGNED'):self.stage(c)
    def test_03_unit_conflict_no_conversion(self):
        c=fixture();c['voltage_unit']='mV'
        with self.assertRaisesRegex(GateFailure,'CONFLICTING'):self.stage(c)
    def test_04_finite_channels(self):
        c=fixture();c['voltage_in_V'][5]=np.nan
        with self.assertRaisesRegex(GateFailure,'NONFINITE'):self.stage(c)
    def test_05_time_order_only(self):
        c=fixture();c['time_in_s'][10]=0
        with self.assertRaisesRegex(GateFailure,'TIME_NONMONOTONIC'):self.stage(c)
    def test_06_phase_requires_negative_current(self):
        c=fixture();c['current_in_A'][:]=1
        with self.assertRaisesRegex(GateFailure,'NO_DISCHARGE'):self.stage(c)
    def test_07_multiple_runs_not_joined(self):
        c=fixture();c['current_in_A'][30]=0
        with self.assertRaisesRegex(GateFailure,'MULTIPLE_DISCHARGE'):self.stage(c)
    def test_08_minimum32_samples(self):
        with self.assertRaisesRegex(GateFailure,'BELOW32'):self.stage(fixture(31))
    def test_09_capacity_reset_rejected(self):
        c=fixture();c['discharge_capacity_in_Ah'][30]=0
        with self.assertRaisesRegex(GateFailure,'COUNTER'):self.stage(c)
    def test_10_phase_max_must_match_record(self):
        with self.assertRaisesRegex(GateFailure,'PHASE_MAX'):extract_stage(fixture(),1.,1.1)
    def test_11_small_upturn_keeps_original_first_downcross(self):
        c=fixture();c['voltage_in_V'][20]=c['voltage_in_V'][19]+.005
        s=self.stage(c)
        self.assertNotIn(20,s['j']);self.assertIn(21,s['j'])
        assert_array_equal(s['Q'],c['discharge_capacity_in_Ah'][s['j'].astype(int)])
        assert_array_equal(s['V'],c['voltage_in_V'][s['j'].astype(int)])
    def test_12_large_upturn_not_sorted_away(self):
        c=fixture();c['voltage_in_V'][20]=c['voltage_in_V'][19]+.02
        with self.assertRaisesRegex(GateFailure,'NONMONOTONE'):self.stage(c)
    def test_13_duplicate_first_observation(self):
        c=fixture(121);c['voltage_in_V'][20]=c['voltage_in_V'][19];c['discharge_capacity_in_Ah'][20]=c['discharge_capacity_in_Ah'][19]+.001
        s=self.stage(c);self.assertIn(19,s['j']);self.assertNotIn(20,s['j'])
    def test_14_duplicate_voltage_ambiguity(self):
        c=fixture();c['voltage_in_V'][20]=c['voltage_in_V'][19]
        with self.assertRaisesRegex(GateFailure,'DUPLICATE_V'):self.stage(c)
    def test_15_minimum16_distinct_points(self):
        c=fixture();c['voltage_in_V'][:]=4.;c['discharge_capacity_in_Ah'][:]=np.linspace(0,.001,61)
        with self.assertRaisesRegex(GateFailure,'BELOW16'):extract_stage(c,1.,.001)
    def test_16_true_units_not_minmax_normalized(self):
        s=self.stage();assert_array_equal(s['V'],fixture()['voltage_in_V'])
        assert_array_equal(s['Q'],fixture()['discharge_capacity_in_Ah'])
    def test_17_grid_fitted_only_on_training(self):
        s=self.stage();stages=[{10:s,100:s},{10:s,100:s}]
        first=make_grid(stages,[0])
        narrow=self.stage(fixture(start=4.,end=3.5));stages[1]={10:narrow,100:narrow}
        assert_array_equal(make_grid(stages,[0]),first)
        self.assertFalse(np.array_equal(make_grid(stages,[0,1]),first))
    def test_18_train_common_span_uses_both_observations(self):
        s=self.stage();narrow=self.stage(fixture(start=3.9,end=3.5))
        grid=make_grid([{10:s,100:narrow}],[0])
        assert_allclose(grid[[0,-1]],[3.5,3.9]);self.assertEqual(len(grid),16)
    def test_19_insufficient_common_span(self):
        s=self.stage(fixture(start=3.7,end=3.5))
        with self.assertRaisesRegex(GateFailure,'SPAN'):make_grid([{10:s,100:s}],[0])
    def test_20_eval_extrapolation_never_clipped(self):
        s=self.stage(fixture(start=4.,end=3.2))
        with self.assertRaisesRegex(GateFailure,'EXTRAPOLATION'):curve_features(s,np.linspace(3.,4.2,16))
    def test_21_bracketing_voltage_gap_rejected(self):
        with self.assertRaisesRegex(GateFailure,'GAP'):interpolate_checked(np.array([3.,3.2]),np.array([0.,1.]),np.array([3.1]))
    def test_22_exact_observed_query_does_not_extrapolate(self):
        assert_array_equal(interpolate_checked(np.array([3.,3.2]),np.array([0.,1.]),np.array([3.,3.2])),[0.,1.])
    def test_23_physical_and_index_feature_shapes(self):
        s=self.stage();t=extract_stage(fixture(qmax=.95),1.,.95)
        b,c=differences([{10:t,100:s}],[1.],np.linspace(3.,4.2,16))
        self.assertEqual(b.shape,(1,16));self.assertEqual(c.shape,(1,16));assert_allclose(b,c[:,::-1],atol=1e-15)
    def test_24_only_visible_Q100_normalizes(self):
        s=self.stage();t=extract_stage(fixture(qmax=.95),1.,.95)
        b,_=differences([{10:t,100:s}],[1.],np.linspace(3.,4.2,16))
        b2,_=differences([{10:t,100:s}],[2.],np.linspace(3.,4.2,16));assert_allclose(b2,b/2)
    def test_25_rms_and_maxabs_and_absolute_capacity_gates(self):
        a=np.ones((2,100));a[1,0]=1.03
        with self.assertRaisesRegex(GateFailure,'SWAP_SUPPORT'):perfect_pairs([0,1],a,np.ones(2),['HUST']*2,['a','b'])
        a[:]=1
        with self.assertRaisesRegex(GateFailure,'SWAP_SUPPORT'):perfect_pairs([0,1],a,np.array([1.,1.1]),['HUST']*2,['a','b'])
        a[1,:]=1.011
        with self.assertRaisesRegex(GateFailure,'SWAP_SUPPORT'):perfect_pairs([0,1],a,np.ones(2),['HUST']*2,['a','b'])
    def test_26_perfect_pairing_no_self_or_reuse(self):
        pairs=perfect_pairs(range(6),np.ones((6,100)),np.ones(6),['HUST']*6,list('abcdef'))
        self.assertEqual(pairs,[(0,1),(2,3),(4,5)])
        donors=donor_map(pairs,set(range(6)))
        self.assertTrue(all(donors[donors[i]]==i and donors[i]!=i for i in donors))
    def test_27_odd_group_cannot_match(self):
        with self.assertRaisesRegex(GateFailure,'SWAP_SUPPORT'):perfect_pairs(range(5),np.ones((5,100)),np.ones(5),['HUST']*5,list('abcde'))
    def test_28_no_cross_source_fallback(self):
        with self.assertRaisesRegex(GateFailure,'SWAP_SUPPORT'):perfect_pairs([0,1],np.ones((2,100)),np.ones(2),['HUST','RWTH'],['a','b'])
    def test_29_no_cross_role_donor(self):
        with self.assertRaisesRegex(GateFailure,'CROSSES_ROLE'):donor_map([(0,2)],{0,1})
    def test_30_weak_exchange_is_infeasible_no_repair(self):
        with self.assertRaisesRegex(GateFailure,'WEAK_SWAP'):check_swap_strength([(0,1)],np.zeros((2,16)))
        self.assertEqual(check_swap_strength([(0,1)],np.stack([np.zeros(16),np.full(16,.002)]))['pairs'],1)
    def test_31_d_swaps_normalized_vector_not_recipient_denominator(self):
        a=np.ones((2,100));b=np.stack([np.ones(16),np.full(16,2.)]);c=b.copy()
        x=design_matrix('D',[0,1],a,b,c,{0:1,1:0})
        self.assertEqual(x.shape,(2,116));assert_array_equal(x[0,100:],b[1]);assert_array_equal(x[:,:100],a)
    def test_32_split_repeatable_six_four_disjoint(self):
        domains=[d for d in SOURCES for _ in range(10)];ids=[f'{i:03}' for i in range(30)]
        roles=fixed_roles(ids,domains);self.assertEqual(roles,fixed_roles(ids,domains))
        for d,r in roles.items():
            self.assertEqual(len(r['fit']),6);self.assertEqual(len(r['validation']),4)
            self.assertFalse(set(r['fit'])&set(r['validation']))
            self.assertTrue(all(domains[i]==d for i in r['fit']+r['validation']))
    def test_33_label_access_denied_before_loader(self):
        calls=[];access=LabelPermissions(lambda i:calls.append(i) or .9,{'fit':[0,1],'validation':[2]})
        with self.assertRaises(PermissionError):access.get('fit',[3])
        with self.assertRaises(PermissionError):access.get('held_score',[3])
        self.assertEqual(calls,[])
        assert_array_equal(access.get('validation',[2]),[.9]);self.assertEqual(calls,[2])
    def test_34_rotation_is_fold_local_not_global_blindness(self):
        f1=LabelPermissions(lambda i:float(i),{'fit':[1],'held_score':[0]})
        f2=LabelPermissions(lambda i:float(i),{'fit':[0],'held_score':[1]})
        assert_array_equal(f2.get('fit',[0]),[0.])
        with self.assertRaises(PermissionError):f1.get('fit',[0])
    def test_35_scale_fitted_only_training(self):
        fit=np.array([[1.,2.,7.],[3.,4.,7.]])
        mean,std=fit_scale(fit);assert_allclose(mean,[2.,3.,7.]);assert_allclose(std,[1.,1.,1.])
        val=np.array([[100.,200.,7.]])
        assert_array_equal(mean,fit_scale(fit)[0]);assert_allclose(((val-mean)/std)[0],[98.,197.,0.])
    def test_36_ridge_solver_matches_normal_equations_synthetic(self):
        x=np.array([[-1.,-1.],[0.,0.],[1.,1.]])
        y=np.array([.7,.8,1.1]);model=ridge_fit(x,y,1.)
        expected=np.linalg.solve(x.T@x+np.eye(2),x.T@(y-y.mean()))
        assert_allclose(model[1],expected);self.assertAlmostEqual(model[0],y.mean())
    def test_37_alpha_tie_uses_larger_fixed_candidate(self):
        self.assertEqual(select_alpha({.1:.2,1.:.2+5e-13,10.:.3,100.:.4}),1.)
    def test_38_budget48_plus12_and_reject61(self):
        counter=FitCounter()
        for _fold in range(3):
            for _branch in range(4):
                for _alpha in range(4):counter.start_fit()
                counter.start_fit()
        self.assertEqual(counter.count,48+12)
        with self.assertRaisesRegex(RuntimeError,'BUDGET'):counter.start_fit()
    def sample_metrics(self):
        return {d:{b:{'MAE':v,'RMSE':v+.01,'bias':0.} for b,v in [('A',.03),('B',.024),('C',.031),('D',.032)]} for d in SOURCES}
    def test_39_GO_requires_all_comparators(self):
        table=self.sample_metrics();self.assertEqual(performance_decision(table)[2],'GO_KEEP_COORDINATE_FOR_REVIEW')
        for d in SOURCES:table[d]['D']['MAE']=.023
        self.assertEqual(performance_decision(table)[2],'NO_GO_INCREMENTAL_PHYSICAL_COORDINATE')
    def test_40_RMSE_tradeoff_blocks_GO(self):
        table=self.sample_metrics()
        for d in SOURCES:table[d]['B']['RMSE']=.09
        self.assertEqual(performance_decision(table)[2],'NO_GO_INCREMENTAL_PHYSICAL_COORDINATE')
    def test_41_prefix_reader_stops_before101_global(self):
        rows=[fixture() for _ in range(100)]+[{'forbidden_future_global':complex(1,2)}]
        payload=pickle.dumps({'cell_id':'synthetic','cycle_data':rows},protocol=4)
        result=read_prefix(io.BytesIO(payload),100)
        self.assertEqual(result['decoded_retained_records'],100)
        self.assertTrue(result['stopped_at_requested_prefix'])
        self.assertEqual([i+1 for i,r in enumerate(result['rows']) if 'curve_capture' in r],[10,100])
    def test_42_capture_excludes_unrelated_future_metadata(self):
        c=fixture();c['future_metadata']=999
        row=summarize_cycle(c,10)
        self.assertNotIn('future_metadata',row['curve_capture'])
        self.assertNotIn('curve_capture',summarize_cycle(c,9))

class RecordingResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.passed=[]
    def addSuccess(self,test):super().addSuccess(test);self.passed.append(test.id())

if __name__=='__main__':
    start=time.perf_counter()
    result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests))
    root=Path(__file__).resolve().parent
    sources=['dqv_core.py','prefix_reader.py','run_experiment.py','test_contracts.py']
    payload={'status':'PASS' if result.wasSuccessful() else 'FAIL','tests_run':result.testsRun,'passed':result.passed,
      'failures':[str(t) for t,_ in result.failures],'errors':[str(t) for t,_ in result.errors],
      'wall_time_seconds':time.perf_counter()-start,'real_raw_reads':0,'real_cached_label_reads':0,
      'real_model_fits':0,'synthetic_solver_unit_calls':1,'GPU':False,
      'finished_utc':datetime.now(timezone.utc).isoformat(),
      'executable_source_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources}}
    (root/'TESTS_DONE.json').write_bytes((json.dumps(payload,indent=2,ensure_ascii=True)+'\n').encode())
    raise SystemExit(0 if result.wasSuccessful() else 1)
