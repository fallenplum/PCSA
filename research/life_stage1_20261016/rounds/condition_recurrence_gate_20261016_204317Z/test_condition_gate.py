import io
import pickle
import unittest
from condition_core import summarize_cycle,make_windows,changed,matches,first_event,selected_capacity_available,gate,capacity_displacement
from prefix_reader import read_prefix

def cycle(index=1,charge=1.,discharge=-1.,endV=3.0,startV=4.0,Q=1.):
    return {'cycle_number':index,'current_in_A':[charge,charge,0.,discharge,discharge],
            'voltage_in_V':[4.2,4.2,4.1,startV,endV],'time_in_s':[0.,1.,2.,3.,4.],
            'discharge_capacity_in_Ah':[0.,0.,0.,Q/2,Q]}

def block(start=1,**kwargs):
    return [summarize_cycle(cycle(start+i,**kwargs),start+i,True)['condition'] for i in range(5)]

def windows_A_B_C():
    return make_windows(block()+block(6,discharge=-1.5)+block(11))

def bomb():raise AssertionError('record201 decoded')
class ForbiddenFuture:
    def __reduce__(self):return bomb,()

class ConditionGateTests(unittest.TestCase):
    def test_01_unknown_phase_not_guessed(self):
        r=summarize_cycle(cycle(),1,False)
        self.assertFalse(r['condition']['usable'])
        self.assertIsNone(r['condition']['discharge_current_A'])
        self.assertTrue(r['capacity']['usable'])
    def test_02_verified_sign_current_A_and_voltage_endpoints(self):
        r=summarize_cycle(cycle(),1,True)['condition']
        self.assertEqual(r['charge_current_A'],1.)
        self.assertEqual(r['discharge_current_A'],-1.)
        self.assertEqual((r['discharge_start_V'],r['discharge_end_V']),(4.,3.))
    def test_03_no_nominal_or_SOC_dependency(self):
        a=cycle();b={**a,'nominal_capacity_in_Ah':999,'SOC_interval':[.4,.5]}
        self.assertEqual(summarize_cycle(a,1,True),summarize_cycle(b,1,True))
    def test_04_missing_temperature_rest_still_unknown(self):
        r=summarize_cycle(cycle(),1,True)['condition']
        self.assertFalse(r['temperature_available'])
        self.assertEqual(r['rest_control'],'UNKNOWN')
        self.assertTrue(r['usable'])
    def test_05_invalid_channels_no_trim_or_imputation(self):
        a=cycle();a['current_in_A'][0]=float('nan')
        self.assertFalse(summarize_cycle(a,1,True)['condition']['usable'])
        a=cycle();a['time_in_s']=[0,1,0,1,2]
        self.assertFalse(summarize_cycle(a,1,True)['condition']['usable'])
    def test_06_fixed_grid_no_sliding_terminal_drop(self):
        w=make_windows(block()+block(6)+block(11)[:4])
        self.assertEqual([(x['first_ordinal'],x['last_ordinal']) for x in w],[(1,5),(6,10)])
    def test_07_requires_all_five_original_records(self):
        rows=block();rows[2]['usable']=False
        self.assertFalse(make_windows(rows)[0]['usable'])
    def test_08_stage_current_change_above_threshold(self):
        a=make_windows(block())[0];b=make_windows(block(discharge=-1.5))[0]
        self.assertTrue(changed(a,b))
        self.assertFalse(changed(a,make_windows(block(discharge=-1.1))[0]))
    def test_09_voltage_change_can_trigger(self):
        self.assertTrue(changed(make_windows(block())[0],make_windows(block(endV=2.9))[0]))
    def test_10_unstable_AB_rejected(self):
        a=make_windows(block())[0];rows=block(discharge=-1.5);rows[0]['discharge_current_A']=-3.
        self.assertFalse(changed(a,make_windows(rows)[0]))
    def test_11_return_checks_all_available_phase_currents(self):
        a=make_windows(block())[0]
        self.assertFalse(matches(a,make_windows(block(charge=1.1))[0]))
        self.assertTrue(matches(a,make_windows(block(charge=1.02))[0]))
    def test_12_return_checks_both_voltage_endpoints(self):
        a=make_windows(block())[0]
        self.assertFalse(matches(a,make_windows(block(startV=3.9))[0]))
        self.assertFalse(matches(a,make_windows(block(endV=2.9))[0]))
    def test_13_first_complete_event_is_fixed(self):
        w=windows_A_B_C()+make_windows(block(16,discharge=-1.5)+block(21))
        event,_=first_event(w)
        self.assertEqual(event,{'A':0,'B':1,'C':2})
    def test_14_no_future_windows_needed_after_C(self):
        w=windows_A_B_C()+make_windows(block(16,discharge=-2.))
        event,_=first_event(w)
        self.assertEqual(first_event(w[:event['C']+1])[0],event)
    def test_15_Q_does_not_select_event(self):
        left=block(Q=1.)+block(6,discharge=-1.5,Q=.5)+block(11,Q=2.)
        right=block(Q=999.)+block(6,discharge=-1.5,Q=.01)+block(11,Q=.1)
        self.assertEqual(first_event(make_windows(left))[0],first_event(make_windows(right))[0])
    def test_16_invalid_selected_capacity_does_not_replace_C(self):
        w=windows_A_B_C()+make_windows(block(16))
        event,_=first_event(w)
        q=[{'usable':True,'Q_Ah':1.} for _ in range(20)]
        q[10]['usable']=False
        self.assertFalse(selected_capacity_available(event,q))
        self.assertEqual(event['C'],2)
    def test_17_coverage_gate_entities_and_sources(self):
        events=[{'condition_event':True,'capacity_available':True,'domain':'A' if i<10 else 'B'} for i in range(20)]
        self.assertFalse(gate(events[:19])['pass'])
        self.assertTrue(gate(events)['pass'])
        for e in events:e['domain']='A'
        self.assertFalse(gate(events)['pass'])
    def test_18_zero_fluctuation_is_unjudgeable(self):
        w=windows_A_B_C();q=[{'usable':True,'Q_Ah':1.} for _ in range(5)]+[{'usable':True,'Q_Ah':.9} for _ in range(5)]+[{'usable':True,'Q_Ah':1.} for _ in range(5)]
        r=capacity_displacement({'A':0,'B':1,'C':2},w,q)
        self.assertEqual(r['transition_to_within_A_fluctuation']['status'],'UNJUDGEABLE_ZERO_FLUCTUATION')
        self.assertIsNone(r['transition_to_within_A_fluctuation']['value'])
    def test_19_no_event_without_recurrence(self):
        self.assertIsNone(first_event(make_windows(block()+block(6,discharge=-1.5)+block(11,discharge=-2.)))[0])
    def test_20_prefix_reader_stops_before201(self):
        obj={'cell_id':'synthetic','cycle_data':[cycle(i) for i in range(1,201)]+[ForbiddenFuture()]}
        for protocol in (2,3,4,5):
            result=read_prefix(io.BytesIO(pickle.dumps(obj,protocol=protocol)),lambda c,i:summarize_cycle(c,i,True))
            self.assertEqual(result['decoded_retained_records'],200)
            self.assertEqual(result['rows'][-1]['condition']['ordinal'],200)
    def test_21_capacity_is_own_finite_max_not_SOH(self):
        a=cycle();a['discharge_capacity_in_Ah']=[0.,.8,float('nan'),.9];a['SOH']=[100.]
        self.assertEqual(summarize_cycle(a,1,True)['capacity']['Q_Ah'],.9)
    def test_22_same_condition_local_reference_is_adjacent_only(self):
        w=make_windows(block()+block(6)+block(11,discharge=-1.5)+block(16))
        event={'A':1,'B':2,'C':3};q=[{'usable':True,'Q_Ah':1.} for _ in range(20)]
        r=capacity_displacement(event,w,q)
        self.assertEqual(r['same_condition_adjacent_D_fluctuation_Ah'],0.)
        self.assertEqual(r['transition_to_same_condition_local_fluctuation']['status'],'UNJUDGEABLE_ZERO_FLUCTUATION')

if __name__=='__main__':unittest.main(verbosity=2)
