import copy
import unittest
import numpy as np
import torch
from wave_core import (resample_physical,wave_statistics,fit_wave_scaler,normalize_wave,
                       oof_log_predictions,SmallModel,ARMS,ROOT,read)


def cell(n=3):
    cycles=[]
    for i in range(n):
        cycles.append({'cycle_number':i+3,'voltage_in_V':[3.,3.4,3.8,4.2,4.1,3.7,3.3,3.],
                       'current_in_A':[1.,1.,1.,1.,-1.,-1.,-1.,-1.],
                       'charge_capacity_in_Ah':[0.,.5,1.,2.,2.,2.,2.,2.],
                       'discharge_capacity_in_Ah':[0.,0.,0.,0.,0.,.5,1.,2.-.05*i]})
    return {'nominal_capacity_in_Ah':2.,'cycle_data':cycles,'life_label':9999}


class InputTests(unittest.TestCase):
    def test_future_cycles_not_accessed(self):
        raw=cell();a,_=resample_physical(raw,2)
        raw['cycle_data'][2:]=[None,{'malformed':True}]
        b,_=resample_physical(raw,2);np.testing.assert_array_equal(a,b)

    def test_label_is_not_an_input(self):
        raw=cell();a,_=resample_physical(raw,2)
        raw['life_label']=-1;b,_=resample_physical(raw,2)
        np.testing.assert_array_equal(a,b)

    def test_physical_units_and_amplitude_survive(self):
        w,_=resample_physical(cell(),2)
        self.assertEqual(w.shape,(2,3,300))
        self.assertAlmostEqual(float(w[0,0,:150].max()),4.2,places=5)
        self.assertAlmostEqual(float(w[0,1,0]),1.)
        self.assertAlmostEqual(float(w[0,2,149]),2.)
        self.assertLess(w[1,2,-1],w[0,2,-1])

    def test_scaler_fit_only_and_invertible(self):
        w,_=resample_physical(cell(),2);fit=np.stack([w,w+.1])
        mean,std=fit_wave_scaler(fit);before=mean.copy()
        heldout=np.full_like(fit,100000.);normalize_wave(heldout,mean,std)
        np.testing.assert_array_equal(mean,before)
        z=normalize_wave(fit,mean,std)
        np.testing.assert_allclose(z*std[None,None,:,None]+mean[None,None,:,None],fit,atol=1e-6)

    def test_masked_statistics_ignore_nan_padding(self):
        w,_=resample_physical(cell(),2)
        padded=np.concatenate([w,np.full((3,3,300),np.nan)],axis=0)
        np.testing.assert_array_equal(wave_statistics(w),wave_statistics(padded,[1,1,0,0,0]))
        self.assertEqual(wave_statistics(w).shape,(180,))

    def test_invalid_or_unavailable_phases_fail_without_cell_drop(self):
        raw=cell();raw['cycle_data'][0]['current_in_A']=[1.]*8
        with self.assertRaises(ValueError):resample_physical(raw,2)
        with self.assertRaises(ValueError):resample_physical(cell(1),2)

    def test_nonprefix_mask_and_noncanonical_points_rejected(self):
        model=SmallModel('wave_cnn').eval();stats=torch.zeros(1,242)
        with self.assertRaises(ValueError):model(torch.zeros(1,3,3,300),stats,torch.tensor([[1,0,1]],dtype=torch.bool))
        with self.assertRaises(ValueError):model(torch.zeros(1,2,3,301),stats,torch.ones(1,2,dtype=torch.bool))

    def test_model_padding_and_hidden_value_invariance(self):
        torch.set_num_threads(2);torch.manual_seed(1)
        x=torch.randn(2,5,3,300);stats=torch.randn(2,242)
        padded=torch.cat([x,torch.full((2,4,3,300),float('nan'))],dim=1)
        for arm in ARMS:
            model=SmallModel(arm).eval()
            with torch.no_grad():
                a=model(x,stats,torch.ones(2,5,dtype=torch.bool))
                b=model(padded,stats,torch.tensor([[1]*5+[0]*4]*2,dtype=torch.bool))
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)

    def test_parameter_counts_are_close_not_compute_claim(self):
        counts=[sum(p.numel() for p in SmallModel(a).parameters()) for a in ARMS]
        self.assertLess(max(counts)/min(counts),1.1)

    def test_oof_never_fits_its_held_cell(self):
        x=np.arange(12)[:,None];y=np.arange(12)+100;cells=['cell'+str(i) for i in range(12)]
        def predictor(xt,yt,xh,seed):
            self.assertFalse(set(xt[:,0])&set(xh[:,0]));return np.zeros(len(xh))
        pred,trace=oof_log_predictions(x,y,cells,42,predictor)
        self.assertEqual(len(pred),12)
        self.assertEqual(sorted(n for t in trace for n in t['held_cells']),sorted(cells))
        self.assertTrue(all(not set(t['train_cells'])&set(t['held_cells']) for t in trace))

    def test_frozen_cell_roles_disjoint(self):
        cfg=read(ROOT/'protocol.json')
        for groups in cfg['roles'].values():
            lists=list(groups.values())
            for i,a in enumerate(lists):
                for b in lists[i+1:]:self.assertFalse(set(a)&set(b))


if __name__=='__main__':unittest.main()
